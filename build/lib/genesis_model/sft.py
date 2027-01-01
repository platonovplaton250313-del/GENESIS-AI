"""Supervised instruction fine-tuning for an existing GENESIS checkpoint."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import shutil
import tempfile
import os
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
import torch.nn.functional as F

from .instruction_data import (
    EncodedInstructionExample,
    encode_instruction_example,
    load_instruction_splits,
)
from .model import GenesisTransformer
from .tokenizer import load_tokenizer
from .training import (
    _atomic_torch_save,
    _autocast_context,
    _perplexity,
    _synchronize_device,
    _validate_precision,
)
from .safe_checkpoint import save_safe_checkpoint, load_safe_checkpoint
from .seed_control import (
    apply_seed_configuration,
    build_training_reproducibility_record,
    capture_numpy_rng_state,
    restore_numpy_rng_state,
    validate_resume_reproducibility_record,
)


@dataclass(frozen=True)
class SFTConfig:
    steps: int = 1000
    batch_size: int = 8
    learning_rate: float = 5e-5
    gradient_accumulation_steps: int = 1
    eval_interval: int = 100
    checkpoint_interval: int = 100
    lr_scheduler: str = "cosine"
    warmup_steps: int = 0
    seed: int = 42
    mixed_precision: str = "none"
    weight_decay: float = 0.01
    deterministic_algorithms: bool = False

    def validate(self) -> None:
        if self.steps < 1 or self.batch_size < 1 or self.gradient_accumulation_steps < 1:
            raise ValueError("steps, batch_size and gradient_accumulation_steps must be positive")
        if self.learning_rate <= 0 or self.weight_decay < 0:
            raise ValueError("learning_rate must be positive and weight_decay non-negative")
        if self.eval_interval < 1 or self.checkpoint_interval < 1:
            raise ValueError("eval_interval and checkpoint_interval must be positive")
        if self.lr_scheduler not in {"constant", "cosine"}:
            raise ValueError("lr_scheduler must be 'constant' or 'cosine'")
        if self.warmup_steps < 0 or self.warmup_steps >= self.steps:
            raise ValueError("warmup_steps must be >= 0 and less than steps")
        if self.mixed_precision not in {"none", "fp16", "bf16"}:
            raise ValueError("mixed_precision must be 'none', 'fp16' or 'bf16'")
        if type(self.deterministic_algorithms) is not bool:
            raise ValueError("deterministic_algorithms must be boolean")


def _sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _atomic_json_write(payload: dict, destination: str | Path) -> None:
    path = Path(destination)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.is_symlink():
        raise ValueError("Refusing to overwrite a symlinked JSON destination")
    fd, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=path.parent
    )
    temporary = Path(temporary_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as stream:
            stream.write(json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _atomic_copy_verified(source: Path, destination: Path, expected_sha256: str) -> None:
    if source.is_symlink() or not source.is_file():
        raise ValueError("Best-validation checkpoint source is missing or symlinked")
    if _sha256_file(source) != expected_sha256:
        raise ValueError("Best-validation checkpoint hash mismatch")
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.is_symlink():
        raise ValueError("Refusing to overwrite a symlinked best-checkpoint destination")
    fd, temporary_name = tempfile.mkstemp(
        prefix=f".{destination.name}.", suffix=".tmp", dir=destination.parent
    )
    os.close(fd)
    temporary = Path(temporary_name)
    try:
        shutil.copyfile(source, temporary)
        with temporary.open("rb") as stream:
            os.fsync(stream.fileno())
        if _sha256_file(temporary) != expected_sha256:
            raise ValueError("Copied best-validation checkpoint hash mismatch")
        os.replace(temporary, destination)
    finally:
        temporary.unlink(missing_ok=True)


def _validate_best_validation_record(record: object, validation_sha256: str) -> dict:
    required = {
        "schema_version", "metric", "direction", "step", "value",
        "validation_dataset_sha256", "checkpoint_file", "checkpoint_sha256",
        "safetensors_file", "safetensors_sha256",
    }
    if not isinstance(record, dict) or set(record) != required:
        raise ValueError("Best-validation checkpoint record schema mismatch")
    if (record["schema_version"] != 1 or record["metric"] != "validation_loss"
            or record["direction"] != "minimize"):
        raise ValueError("Unsupported best-validation checkpoint contract")
    if type(record["step"]) is not int or record["step"] < 1:
        raise ValueError("Best-validation step must be a positive integer")
    if (type(record["value"]) not in (int, float)
            or not math.isfinite(float(record["value"])) or record["value"] < 0):
        raise ValueError("Best-validation metric must be finite and non-negative")
    if record["validation_dataset_sha256"] != validation_sha256:
        raise ValueError("Best-validation record belongs to a different validation dataset")
    for key in ("checkpoint_file", "safetensors_file"):
        value = record[key]
        if not isinstance(value, str) or not value or Path(value).name != value:
            raise ValueError("Best-validation checkpoint filenames must be simple basenames")
    for key in ("checkpoint_sha256", "safetensors_sha256"):
        value = record[key]
        if (not isinstance(value, str) or len(value) != 64
                or any(char not in "0123456789abcdef" for char in value)):
            raise ValueError("Best-validation checkpoint digest is invalid")
    return dict(record)


def _lr(step: int, config: SFTConfig) -> float:
    if config.warmup_steps and step <= config.warmup_steps:
        multiplier = step / config.warmup_steps
    elif config.lr_scheduler == "cosine":
        denominator = max(1, config.steps - config.warmup_steps - 1)
        progress = min(1.0, max(0.0, (step - config.warmup_steps - 1) / denominator))
        multiplier = 0.5 * (1.0 + math.cos(math.pi * progress))
    else:
        multiplier = 1.0
    return config.learning_rate * multiplier


def _windows(example: EncodedInstructionExample, block_size: int) -> list[int]:
    """Return every context window containing at least one assistant target.

    Short instruction examples are valid: the batch builder pads them on the
    right and masks padding targets. Longer examples use overlapping windows,
    including the final possible window (which was previously omitted).
    """
    if type(block_size) is not int or block_size < 2:
        raise ValueError("block_size must be an integer >= 2")
    max_start = max(0, len(example.input_ids) - block_size)
    valid: list[int] = []
    for start in range(max_start + 1):
        target_labels = example.labels[start + 1:start + block_size + 1]
        if any(label != -100 for label in target_labels):
            valid.append(start)
    return valid


def _prepare_examples(examples, tokenizer, block_size: int, split_name: str):
    encoded: list[EncodedInstructionExample] = []
    windows: list[tuple[int, int]] = []
    supervised_tokens = 0
    for example in examples:
        item = encode_instruction_example(example, tokenizer)
        item_windows = _windows(item, block_size)
        if not item_windows:
            raise ValueError(
                f"{split_name} example {example.example_id!r} is too short for model context "
                f"{block_size} or has no assistant targets inside a training window"
            )
        index = len(encoded)
        encoded.append(item)
        supervised_tokens += item.supervised_tokens
        windows.extend((index, start) for start in item_windows)
    if not windows:
        raise ValueError(f"{split_name} split has no valid SFT windows")
    return encoded, windows, supervised_tokens


def _evaluation_windows(encoded_examples: list[EncodedInstructionExample], block_size: int):
    """Cover each assistant target once, using a half-context overlap between windows."""
    stride = max(1, block_size // 2)
    windows: list[tuple[int, int, int]] = []
    for example_index, example in enumerate(encoded_examples):
        last_target = len(example.input_ids) - 1
        previously_scored = 0
        start = 0
        while previously_scored < last_target:
            end_target = min(start + block_size, last_target)
            if end_target > previously_scored:
                windows.append((example_index, start, previously_scored + 1))
                previously_scored = end_target
            start += stride
    return windows


def _make_batch(encoded, windows, config: SFTConfig, block_size: int, device):
    selections = torch.randint(len(windows), (config.batch_size,)).tolist()
    input_batch = []
    target_batch = []
    for selection in selections:
        example_index, start = windows[selection]
        example = encoded[example_index]
        input_ids = list(example.input_ids[start:start + block_size])
        target_ids = list(example.labels[start + 1:start + block_size + 1])
        if len(input_ids) < block_size:
            input_ids.extend([0] * (block_size - len(input_ids)))
            target_ids.extend([-100] * (block_size - len(target_ids)))
        input_batch.append(input_ids)
        target_batch.append(target_ids)
    x = torch.tensor(input_batch, dtype=torch.long, device=device)
    y = torch.tensor(target_batch, dtype=torch.long, device=device)
    return x, y


def _evaluate(model, encoded, windows, config: SFTConfig, block_size: int,
              device: torch.device, precision: str) -> dict:
    model.eval()
    total_loss = 0.0
    total_targets = 0
    with torch.inference_mode():
        for offset in range(0, len(windows), config.batch_size):
            current = windows[offset:offset + config.batch_size]
            input_batch = []
            target_batch = []
            for example_index, start, first_new_target in current:
                example = encoded[example_index]
                input_ids = list(example.input_ids[start:start + block_size])
                target_ids = list(example.labels[start + 1:start + block_size + 1])
                # Do not score overlap targets already measured by the previous window.
                for local_index in range(len(target_ids)):
                    absolute_target_index = start + local_index + 1
                    if absolute_target_index < first_new_target:
                        target_ids[local_index] = -100
                if len(target_ids) < len(input_ids):
                    target_ids.extend([-100] * (len(input_ids) - len(target_ids)))
                if len(input_ids) < block_size:
                    pad = block_size - len(input_ids)
                    input_ids.extend([0] * pad)
                    target_ids.extend([-100] * pad)
                input_batch.append(input_ids)
                target_batch.append(target_ids)
            x = torch.tensor(input_batch, dtype=torch.long, device=device)
            y = torch.tensor(target_batch, dtype=torch.long, device=device)
            with _autocast_context(device, precision):
                logits, _ = model(x)
                loss_sum = F.cross_entropy(
                    logits.reshape(-1, model.vocab_size), y.reshape(-1),
                    ignore_index=-100, reduction="sum",
                )
            token_count = int(y.ne(-100).sum().item())
            total_loss += float(loss_sum.item())
            total_targets += token_count
    model.train()
    if total_targets < 1:
        raise ValueError("Evaluation split contains no supervised assistant targets")
    mean_loss = total_loss / total_targets
    return {
        "loss": mean_loss,
        "perplexity": _perplexity(mean_loss),
        "supervised_tokens": total_targets,
        "windows": len(windows),
    }


def fine_tune_from_jsonl(checkpoint_path: str | Path,
                         tokenizer_path: str | Path,
                         train_path: str | Path,
                         validation_path: str | Path,
                         output_dir: str | Path,
                         config: SFTConfig | None = None,
                         device_name: str | None = None,
                         test_path: str | Path | None = None,
                         resume_from: str | Path | None = None) -> dict:
    """Fine-tune a native GENESIS checkpoint using assistant-only SFT targets."""
    config = config or SFTConfig()
    config.validate()
    device = torch.device(device_name or ("cuda" if torch.cuda.is_available() else "cpu"))
    _validate_precision(device, config.mixed_precision)
    seed_application = apply_seed_configuration(config.seed, config.deterministic_algorithms)
    source_files = [Path(__file__), Path(__file__).with_name("model.py"),
                    Path(__file__).with_name("training.py"),
                    Path(__file__).with_name("seed_control.py")]
    reproducibility_record = build_training_reproducibility_record(
        seed_application=seed_application, training_config=asdict(config),
        source_files=source_files,
    )
    resume_reproducibility_status = "new_run"

    checkpoint_file = Path(checkpoint_path)
    tokenizer_file = Path(tokenizer_path)
    if checkpoint_file.suffix.lower() == ".safetensors":
        loaded_model, model_config, _ = load_safe_checkpoint(checkpoint_file, str(device))
        if not isinstance(loaded_model, GenesisTransformer):
            raise ValueError("Native SFT currently supports GENESIS v1 checkpoints only")
        model = loaded_model
    else:
        try:
            base_payload = torch.load(checkpoint_file, map_location=device, weights_only=True)
        except Exception as exc:
            raise ValueError(f"Unable to safely load base GENESIS checkpoint: {type(exc).__name__}") from exc
        if (not isinstance(base_payload, dict)
                or set(base_payload) != {"model_state_dict", "model_config"}
                or not isinstance(base_payload["model_config"], dict)):
            raise ValueError("Base checkpoint must contain model_state_dict and model_config")
        model_config = base_payload["model_config"]
        if "architecture" in model_config:
            raise ValueError("Native SFT currently supports GENESIS v1 checkpoints only")
        model = GenesisTransformer(**model_config).to(device)
        model.load_state_dict(base_payload["model_state_dict"], strict=True)
    tokenizer = load_tokenizer(tokenizer_file)
    if tokenizer.vocab_size != model.vocab_size:
        raise ValueError("Tokenizer vocabulary size does not match the base model checkpoint")

    splits = load_instruction_splits(train_path, validation_path, test_path)
    train_encoded, train_windows, train_supervised = _prepare_examples(
        splits.train.examples, tokenizer, model.block_size, "train"
    )
    validation_encoded, _, validation_supervised = _prepare_examples(
        splits.validation.examples, tokenizer, model.block_size, "validation"
    )
    validation_windows = _evaluation_windows(validation_encoded, model.block_size)
    test_encoded = test_windows = None
    test_supervised = 0
    if splits.test is not None:
        test_encoded, _, test_supervised = _prepare_examples(
            splits.test.examples, tokenizer, model.block_size, "test"
        )
        test_windows = _evaluation_windows(test_encoded, model.block_size)

    base_checkpoint_hash = _sha256_file(checkpoint_file)
    tokenizer_hash = _sha256_file(tokenizer_file)
    train_hash = splits.train.sha256
    validation_hash = splits.validation.sha256
    test_hash = splits.test.sha256 if splits.test else None

    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    sft_checkpoint = output / "genesis_sft.pt"
    safe_sft_checkpoint = output / "genesis_sft.safetensors"
    safe_checkpoint: dict[str, object] | None = None
    saved_tokenizer = output / "tokenizer.json"
    metadata_path = output / "sft_metadata.json"
    state_output_path = output / "sft_training_state.pt"
    best_checkpoint = output / "genesis_sft_best_validation.pt"
    best_safe_checkpoint = output / "genesis_sft_best_validation.safetensors"
    best_metadata_path = output / "best_validation.json"
    best_validation_loss = math.inf
    best_validation_history: dict[str, object] | None = None
    best_validation_record: dict[str, object] | None = None
    tokenizer.save(saved_tokenizer)
    if resume_from is None:
        for stale in (best_checkpoint, best_safe_checkpoint, best_metadata_path):
            if stale.is_symlink():
                raise ValueError("Refusing to overwrite a symlinked best-validation artifact")
            stale.unlink(missing_ok=True)

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay
    )
    scaler_enabled = device.type == "cuda" and config.mixed_precision == "fp16"
    scaler = torch.amp.GradScaler("cuda", enabled=scaler_enabled)
    history: list[dict] = []
    start_step = 0
    if resume_from is None:
        pass
    else:
        resume_candidate = Path(resume_from)
        resume_state_path = (resume_candidate / "sft_training_state.pt"
                             if resume_candidate.is_dir() else resume_candidate)
        if not resume_state_path.is_file():
            raise ValueError("resume_from must be an SFT run directory or sft_training_state.pt")
        try:
            resume_state = torch.load(resume_state_path, map_location=device, weights_only=True)
        except Exception as exc:
            raise ValueError(f"Unable to safely load SFT training state: {exc}") from exc
        required_keys = {
            "model_state_dict", "model_config", "optimizer_state_dict", "scaler_state",
            "global_step", "training_config", "history", "base_checkpoint_sha256",
            "tokenizer_sha256", "train_dataset_sha256", "validation_dataset_sha256",
            "test_dataset_sha256", "torch_rng_state", "cuda_rng_state", "device_type",
            "scheduler_state",
        }
        optional_keys = {
            "python_rng_state", "numpy_rng_state", "reproducibility_record",
            "best_validation_record", "best_validation_history",
        }
        if (not isinstance(resume_state, dict)
                or not required_keys.issubset(resume_state)
                or set(resume_state) - required_keys - optional_keys):
            raise ValueError("Unsupported or incomplete SFT training state")
        expected_fingerprints = {
            "base_checkpoint_sha256": base_checkpoint_hash,
            "tokenizer_sha256": tokenizer_hash,
            "train_dataset_sha256": train_hash,
            "validation_dataset_sha256": validation_hash,
            "test_dataset_sha256": test_hash,
        }
        for key, expected in expected_fingerprints.items():
            if resume_state[key] != expected:
                raise ValueError(f"Cannot resume SFT: {key} changed")
        if resume_state["device_type"] != device.type:
            raise ValueError("Cannot resume SFT: device type changed")
        previous_config = dict(resume_state["training_config"])
        previous_config.setdefault("deterministic_algorithms", False)
        current_config = asdict(config)
        old_comparable = {key: value for key, value in previous_config.items() if key != "steps"}
        new_comparable = {key: value for key, value in current_config.items() if key != "steps"}
        if old_comparable != new_comparable:
            raise ValueError("Cannot resume SFT: training settings changed (only steps may be extended)")
        if resume_state["model_config"] != model_config:
            raise ValueError("Cannot resume SFT: model architecture changed")
        start_step = resume_state["global_step"]
        if type(start_step) is not int or start_step < 0 or config.steps <= start_step:
            raise ValueError("Resume SFT requires steps to exceed the saved global_step")
        model.load_state_dict(resume_state["model_state_dict"], strict=True)
        optimizer.load_state_dict(resume_state["optimizer_state_dict"])
        if scaler.is_enabled():
            scaler.load_state_dict(resume_state["scaler_state"])
        expected_scheduler = {
            "type": config.lr_scheduler,
            "warmup_steps": config.warmup_steps,
            "global_step": start_step,
        }
        if resume_state["scheduler_state"] != expected_scheduler:
            raise ValueError("Cannot resume SFT: scheduler state is inconsistent")
        history = list(resume_state["history"])
        if history:
            valid_history = [
                row for row in history
                if isinstance(row, dict) and type(row.get("loss")) in (int, float)
                and math.isfinite(float(row["loss"]))
            ]
            if valid_history:
                historical_best = min(valid_history, key=lambda row: float(row["loss"]))
                best_validation_loss = float(historical_best["loss"])
                best_validation_history = {
                    "step": historical_best.get("step"),
                    "loss": best_validation_loss,
                    "validation_dataset_sha256": validation_hash,
                    "checkpoint_available": False,
                    "reason": "legacy_resume_state_has_no_best_checkpoint_artifact",
                }
        saved_best_record = resume_state.get("best_validation_record")
        if saved_best_record is not None:
            checked_best = _validate_best_validation_record(saved_best_record, validation_hash)
            source_dir = resume_state_path.parent
            source_pt = source_dir / checked_best["checkpoint_file"]
            source_safe = source_dir / checked_best["safetensors_file"]
            _atomic_copy_verified(source_pt, best_checkpoint, checked_best["checkpoint_sha256"])
            _atomic_copy_verified(source_safe, best_safe_checkpoint, checked_best["safetensors_sha256"])
            # Inspect both formats safely and confirm the same architecture/state.
            best_payload = torch.load(best_checkpoint, map_location="cpu", weights_only=True)
            if (not isinstance(best_payload, dict)
                    or set(best_payload) != {"model_state_dict", "model_config"}
                    or best_payload["model_config"] != model_config):
                raise ValueError("Best-validation .pt checkpoint architecture is invalid")
            safe_model, safe_config, _ = load_safe_checkpoint(best_safe_checkpoint, "cpu")
            if safe_config != model_config:
                raise ValueError("Best-validation Safetensors architecture is invalid")
            pt_state = best_payload["model_state_dict"]
            safe_state = safe_model.state_dict()
            if set(pt_state) != set(safe_state) or any(
                not torch.equal(pt_state[name].cpu(), safe_state[name].cpu()) for name in pt_state
            ):
                raise ValueError("Best-validation .pt and Safetensors weights differ")
            best_validation_record = {
                **checked_best,
                "checkpoint_file": best_checkpoint.name,
                "safetensors_file": best_safe_checkpoint.name,
            }
            best_validation_loss = float(checked_best["value"])
            best_validation_history = {
                "step": checked_best["step"], "loss": best_validation_loss,
                "validation_dataset_sha256": validation_hash,
                "checkpoint_available": True,
            }
            _atomic_json_write(best_validation_record, best_metadata_path)
        elif resume_state.get("best_validation_history") is not None:
            prior_history = resume_state["best_validation_history"]
            if (not isinstance(prior_history, dict)
                    or prior_history.get("validation_dataset_sha256") != validation_hash):
                raise ValueError("Saved best-validation history does not match the validation dataset")
            if type(prior_history.get("loss")) in (int, float) and math.isfinite(float(prior_history["loss"])):
                if float(prior_history["loss"]) < best_validation_loss:
                    best_validation_loss = float(prior_history["loss"])
                    best_validation_history = dict(prior_history)
        saved_reproducibility_record = resume_state.get("reproducibility_record")
        if saved_reproducibility_record is not None:
            validate_resume_reproducibility_record(
                saved_reproducibility_record,
                seed_application=seed_application,
                training_config=asdict(config),
                source_files=source_files,
            )
            reproducibility_record = saved_reproducibility_record
            resume_reproducibility_status = "verified"
        else:
            resume_reproducibility_status = "legacy_checkpoint_without_seed_evidence"
        if "python_rng_state" in resume_state:
            random.setstate(resume_state["python_rng_state"])
        if "numpy_rng_state" in resume_state:
            restore_numpy_rng_state(resume_state["numpy_rng_state"])
        torch.set_rng_state(resume_state["torch_rng_state"].cpu())
        if device.type == "cuda" and resume_state["cuda_rng_state"] is not None:
            torch.cuda.set_rng_state_all(resume_state["cuda_rng_state"])
    _synchronize_device(device)
    started = time.perf_counter()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    def save_artifacts(step: int) -> None:
        nonlocal safe_checkpoint
        state_dict = {key: value.detach().cpu() for key, value in model.state_dict().items()}
        _atomic_torch_save({"model_state_dict": state_dict, "model_config": model_config}, sft_checkpoint)
        safe_checkpoint = save_safe_checkpoint(model, model_config, safe_sft_checkpoint)
        _atomic_torch_save({
            "model_state_dict": state_dict,
            "model_config": model_config,
            "optimizer_state_dict": optimizer.state_dict(),
            "scaler_state": scaler.state_dict(),
            "global_step": step,
            "training_config": asdict(config),
            "history": history,
            "best_validation_record": best_validation_record,
            "best_validation_history": best_validation_history,
            "base_checkpoint_sha256": base_checkpoint_hash,
            "tokenizer_sha256": tokenizer_hash,
            "train_dataset_sha256": train_hash,
            "validation_dataset_sha256": validation_hash,
            "test_dataset_sha256": test_hash,
            "python_rng_state": random.getstate(),
            "numpy_rng_state": capture_numpy_rng_state(),
            "reproducibility_record": reproducibility_record,
            "torch_rng_state": torch.get_rng_state().clone(),
            "cuda_rng_state": torch.cuda.get_rng_state_all() if device.type == "cuda" else None,
            "device_type": device.type,
            "scheduler_state": {
                "type": config.lr_scheduler,
                "warmup_steps": config.warmup_steps,
                "global_step": step,
            },
        }, state_output_path)

    for step in range(start_step + 1, config.steps + 1):
        current_lr = _lr(step, config)
        for group in optimizer.param_groups:
            group["lr"] = current_lr
        model.train()
        optimizer.zero_grad(set_to_none=True)
        for _ in range(config.gradient_accumulation_steps):
            x, y = _make_batch(train_encoded, train_windows, config, model.block_size, device)
            with _autocast_context(device, config.mixed_precision):
                _, loss = model(x, y)
                loss = loss / config.gradient_accumulation_steps
            if scaler.is_enabled():
                scaler.scale(loss).backward()
            else:
                loss.backward()
        if scaler.is_enabled():
            scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        if scaler.is_enabled():
            scaler.step(optimizer)
            scaler.update()
        else:
            optimizer.step()

        if step == 1 or step % config.eval_interval == 0 or step == config.steps:
            validation_metrics = _evaluate(
                model, validation_encoded, validation_windows, config,
                model.block_size, device, config.mixed_precision,
            )
            _synchronize_device(device)
            elapsed = max(time.perf_counter() - started, 1e-9)
            validation_metrics.update({
                "step": step,
                "learning_rate": current_lr,
                "elapsed_seconds": elapsed,
                "approximate_input_tokens_per_second": (
                    (step - start_step) * config.batch_size * model.block_size * config.gradient_accumulation_steps / elapsed
                ),
            })
            history.append(validation_metrics)
            validation_loss = float(validation_metrics["loss"])
            if not math.isfinite(validation_loss) or validation_loss < 0:
                raise ValueError("Validation loss must be finite and non-negative")
            if validation_loss < best_validation_loss:
                # Selection is intentionally based only on validation loss. Test data
                # are not consulted until after training has finished.
                state_dict = {key: value.detach().cpu() for key, value in model.state_dict().items()}
                _atomic_torch_save({
                    "model_state_dict": state_dict, "model_config": model_config,
                }, best_checkpoint)
                safe_best_info = save_safe_checkpoint(
                    model, model_config, best_safe_checkpoint
                )
                best_validation_loss = validation_loss
                best_validation_record = {
                    "schema_version": 1,
                    "metric": "validation_loss",
                    "direction": "minimize",
                    "step": step,
                    "value": validation_loss,
                    "validation_dataset_sha256": validation_hash,
                    "checkpoint_file": best_checkpoint.name,
                    "checkpoint_sha256": _sha256_file(best_checkpoint),
                    "safetensors_file": best_safe_checkpoint.name,
                    "safetensors_sha256": safe_best_info["sha256"],
                }
                best_validation_history = {
                    "step": step, "loss": validation_loss,
                    "validation_dataset_sha256": validation_hash,
                    "checkpoint_available": True,
                }
                _atomic_json_write(best_validation_record, best_metadata_path)
                # Persist resume state immediately with the promoted validation artifact.
                save_artifacts(step)
        if step % config.checkpoint_interval == 0 or step == config.steps:
            save_artifacts(step)

    # A resume request may target a checkpoint already at the requested step.
    # Keep the exported inference artifact present even when no optimizer update ran.
    if safe_checkpoint is None:
        safe_checkpoint = save_safe_checkpoint(model, model_config, safe_sft_checkpoint)

    test_metrics = None
    if test_encoded is not None and test_windows is not None:
        test_metrics = _evaluate(
            model, test_encoded, test_windows, config,
            model.block_size, device, config.mixed_precision,
        )
    _synchronize_device(device)
    elapsed = max(time.perf_counter() - started, 1e-9)

    metadata = {
        "model": "GENESIS native Transformer supervised fine-tuning",
        "sft_version": "0.1.0",
        "base_checkpoint_sha256": _sha256_file(checkpoint_file),
        "tokenizer_sha256": _sha256_file(tokenizer_file),
        "device": str(device),
        "training_config": asdict(config),
        "reproducibility_record": reproducibility_record,
        "resume_reproducibility_status": resume_reproducibility_status,
        "seed_application": seed_application,
        "safe_checkpoint": safe_checkpoint,
        "resumed_from_step": start_step,
        "global_step": config.steps,
        "train_examples": len(train_encoded),
        "validation_examples": len(validation_encoded),
        "test_examples": len(test_encoded) if test_encoded is not None else None,
        "train_supervised_assistant_tokens": train_supervised,
        "validation_supervised_assistant_tokens": validation_supervised,
        "test_supervised_assistant_tokens": test_supervised if test_encoded is not None else None,
        "train_dataset_sha256": splits.train.sha256,
        "validation_dataset_sha256": splits.validation.sha256,
        "test_dataset_sha256": splits.test.sha256 if splits.test else None,
        "validation_metrics": history,
        "best_validation": best_validation_history,
        "best_validation_checkpoint": best_validation_record,
        "checkpoint_selection": {
            "metric": "validation_loss",
            "direction": "minimize",
            "test_split_used_for_selection": False,
            "validation_dataset_sha256": validation_hash,
        },
        "test_metrics": test_metrics,
        "performance": {
            "wall_seconds_including_validation_and_checkpoint_io": elapsed,
            "optimizer_step_attempts": config.steps - start_step,
            "approximate_input_tokens_per_second": (
                (config.steps - start_step) * config.batch_size * model.block_size * config.gradient_accumulation_steps / elapsed
            ),
            "peak_cuda_memory_bytes": (torch.cuda.max_memory_allocated(device)
                                       if device.type == "cuda" else None),
        },
        "gradient_scaler_enabled": scaler.is_enabled(),
        "warning": "Experimental SFT run; instruction quality, safety and generalization are not production validated.",
    }
    metadata_path.write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
    return {
        "checkpoint": str(sft_checkpoint),
        "safe_checkpoint": str(safe_sft_checkpoint),
        "tokenizer": str(saved_tokenizer),
        "metadata": str(metadata_path),
        "training_state": str(state_output_path),
        "best_validation_checkpoint": str(best_checkpoint) if best_validation_record else None,
        "best_validation_safetensors": str(best_safe_checkpoint) if best_validation_record else None,
        "best_validation_metadata": str(best_metadata_path) if best_validation_record else None,
        "best_validation": best_validation_history,
        "best_validation_record": best_validation_record,
        "validation_metrics": history,
        "global_step": config.steps,
        "resumed_from_step": start_step,
        "parameters": sum(parameter.numel() for parameter in model.parameters()),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Supervised fine-tune a native GENESIS Transformer")
    parser.add_argument("--checkpoint", required=True, help="Base genesis_transformer.pt")
    parser.add_argument("--tokenizer", required=True, help="Tokenizer JSON paired with the base checkpoint")
    parser.add_argument("--train", required=True, help="Training instruction JSONL")
    parser.add_argument("--validation", required=True, help="Validation instruction JSONL")
    parser.add_argument("--test", default=None, help="Optional held-out test instruction JSONL")
    parser.add_argument("--output", required=True)
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--learning-rate", type=float, default=5e-5)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=1)
    parser.add_argument("--eval-interval", type=int, default=100)
    parser.add_argument("--checkpoint-interval", type=int, default=100)
    parser.add_argument("--lr-scheduler", choices=("constant", "cosine"), default="cosine")
    parser.add_argument("--warmup-steps", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--deterministic-algorithms", action="store_true",
                        help="require deterministic PyTorch algorithms (may be slower or unsupported)")
    parser.add_argument("--mixed-precision", choices=("none", "fp16", "bf16"), default="none")
    parser.add_argument("--device", default=None)
    parser.add_argument("--resume-from", default=None,
                        help="SFT run directory or sft_training_state.pt; only total steps may be extended")
    args = parser.parse_args()
    config = SFTConfig(
        steps=args.steps, batch_size=args.batch_size, learning_rate=args.learning_rate,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        eval_interval=args.eval_interval, checkpoint_interval=args.checkpoint_interval,
        lr_scheduler=args.lr_scheduler, warmup_steps=args.warmup_steps,
        seed=args.seed, mixed_precision=args.mixed_precision,
        deterministic_algorithms=args.deterministic_algorithms,
    )
    result = fine_tune_from_jsonl(
        args.checkpoint, args.tokenizer, args.train, args.validation, args.output,
        config=config, device_name=args.device, test_path=args.test,
        resume_from=args.resume_from,
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
