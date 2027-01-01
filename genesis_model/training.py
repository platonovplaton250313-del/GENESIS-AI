"""Reproducible and resumable training utilities for the GENESIS research Transformer."""
from __future__ import annotations

import hashlib
import json
import math
import os
import random
import time
from contextlib import nullcontext
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import torch

from .bpe_tokenizer import ByteBPETokenizer
from .dataset import load_dataset_manifest
from .model import GenesisTransformer
from .architecture_v2 import GenesisTransformerV2
from .preprocessing import PREPROCESSING_VERSION, preprocess_text
from .tokenizer import CharacterTokenizer, load_tokenizer
from .seed_control import (
    apply_seed_configuration,
    build_training_reproducibility_record,
    capture_numpy_rng_state,
    restore_numpy_rng_state,
    validate_resume_reproducibility_record,
)
from .safe_checkpoint import save_safe_checkpoint



@dataclass(frozen=True)
class TrainingConfig:
    block_size: int = 128
    d_model: int = 128
    n_heads: int = 4
    n_layers: int = 4
    dropout: float = 0.1
    batch_size: int = 32
    steps: int = 1000
    learning_rate: float = 3e-4
    eval_interval: int = 100
    seed: int = 42
    tokenizer_type: str = "byte_bpe"
    bpe_vocab_size: int = 512
    bpe_min_frequency: int = 2
    gradient_accumulation_steps: int = 1
    lr_scheduler: str = "constant"
    warmup_steps: int = 0
    checkpoint_interval: int = 100
    mixed_precision: str = "none"
    architecture: str = "v1"
    n_kv_heads: int = 2
    mlp_multiplier: float = 8 / 3
    deterministic_algorithms: bool = False

    def validate(self) -> None:
        if self.block_size < 2 or self.batch_size < 1 or self.steps < 1:
            raise ValueError("block_size, batch_size and steps must be positive (block_size >= 2)")
        if self.eval_interval < 1 or self.learning_rate <= 0:
            raise ValueError("eval_interval and learning_rate must be positive")
        if self.d_model < 4 or self.n_heads < 1 or self.n_layers < 1:
            raise ValueError("d_model, n_heads and n_layers must be positive")
        if self.d_model % self.n_heads:
            raise ValueError("d_model must be divisible by n_heads")
        if not 0.0 <= self.dropout < 1.0:
            raise ValueError("dropout must be in the range [0, 1)")
        if self.tokenizer_type not in {"byte_bpe", "character"}:
            raise ValueError("tokenizer_type must be 'byte_bpe' or 'character'")
        if not 256 <= self.bpe_vocab_size <= 65536 or self.bpe_min_frequency < 2:
            raise ValueError("Invalid byte-BPE vocabulary settings")
        if self.gradient_accumulation_steps < 1:
            raise ValueError("gradient_accumulation_steps must be at least 1")
        if self.lr_scheduler not in {"constant", "cosine"}:
            raise ValueError("lr_scheduler must be 'constant' or 'cosine'")
        if self.warmup_steps < 0 or self.warmup_steps >= self.steps:
            raise ValueError("warmup_steps must be >= 0 and less than total steps")
        if self.checkpoint_interval < 1:
            raise ValueError("checkpoint_interval must be at least 1")
        if self.mixed_precision not in {"none", "fp16", "bf16"}:
            raise ValueError("mixed_precision must be 'none', 'fp16' or 'bf16'")
        if type(self.deterministic_algorithms) is not bool:
            raise ValueError("deterministic_algorithms must be boolean")
        if self.architecture not in {"v1", "v2"}:
            raise ValueError("architecture must be 'v1' or 'v2'")
        if self.architecture == "v2":
            if self.n_kv_heads < 1 or self.n_heads % self.n_kv_heads:
                raise ValueError("n_kv_heads must be positive and divide n_heads for architecture v2")
            if (self.d_model // self.n_heads) % 2:
                raise ValueError("architecture v2 requires an even attention head dimension for RoPE")
            if not math.isfinite(self.mlp_multiplier) or self.mlp_multiplier <= 0:
                raise ValueError("mlp_multiplier must be finite and positive")


def load_corpus(path: str | Path) -> str:
    text = preprocess_text(Path(path).read_text(encoding="utf-8"))
    if len(text.strip()) < 100:
        raise ValueError("Corpus must contain at least 100 non-whitespace characters")
    return text


def _perplexity(loss: float) -> float | None:
    if not math.isfinite(loss) or loss >= 80:
        return None
    return math.exp(loss)


def _batch(data: torch.Tensor, config: TrainingConfig, device: torch.device):
    if len(data) <= config.block_size:
        raise ValueError("Corpus split is shorter than block_size + 1")
    starts = torch.randint(len(data) - config.block_size, (config.batch_size,))
    x = torch.stack([data[i:i + config.block_size] for i in starts.tolist()]).to(device)
    y = torch.stack([data[i + 1:i + config.block_size + 1] for i in starts.tolist()]).to(device)
    return x, y


def _autocast_context(device: torch.device, precision: str):
    if precision == "none":
        return nullcontext()
    dtype = torch.float16 if precision == "fp16" else torch.bfloat16
    return torch.amp.autocast(device_type=device.type, dtype=dtype)


def _synchronize_device(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _validate_precision(device: torch.device, precision: str) -> None:
    if precision == "none":
        return
    if device.type not in {"cpu", "cuda"}:
        raise ValueError("Mixed precision is currently supported only on CPU (bf16) and CUDA")
    if precision == "fp16" and device.type != "cuda":
        raise ValueError("fp16 mixed precision requires a CUDA device; use bf16 on supported CPUs")
    if precision == "bf16" and device.type == "cuda":
        if not torch.cuda.is_bf16_supported():
            raise ValueError("This CUDA device does not report bfloat16 support")


def _estimate_loss(model, train_data, val_data, config, device, batches=8,
                   precision: str = "none"):
    model.eval()
    result = {}
    with torch.inference_mode(), _autocast_context(device, precision):
        for name, split in (("train", train_data), ("validation", val_data)):
            losses = []
            for _ in range(batches):
                x, y = _batch(split, config, device)
                _, loss = model(x, y)
                losses.append(float(loss.item()))
            result[name] = sum(losses) / len(losses)
            result[f"{name}_perplexity"] = _perplexity(result[name])
    model.train()
    return result


def _estimate_test_loss(model, test_data, config, device, batches=8,
                        precision: str = "none") -> float:
    model.eval()
    losses = []
    with torch.inference_mode(), _autocast_context(device, precision):
        for _ in range(batches):
            x, y = _batch(test_data, config, device)
            _, loss = model(x, y)
            losses.append(float(loss.item()))
    return sum(losses) / len(losses)


def _join_documents(documents: tuple[str, ...] | list[str]) -> str:
    return "\n\n".join(documents)


def _dataset_fingerprint(train_texts, validation_texts, test_texts) -> str:
    payload = {
        "train": list(train_texts),
        "validation": list(validation_texts),
        "test": list(test_texts),
        "preprocessing_version": PREPROCESSING_VERSION,
    }
    encoded = json.dumps(payload, ensure_ascii=False, sort_keys=True,
                         separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _model_config(tokenizer, config: TrainingConfig) -> dict[str, Any]:
    result = {
        "vocab_size": tokenizer.vocab_size,
        "block_size": config.block_size,
        "d_model": config.d_model,
        "n_heads": config.n_heads,
        "n_layers": config.n_layers,
        "dropout": config.dropout,
    }
    if config.architecture == "v2":
        result.update({
            "architecture": "genesis_v2",
            "n_kv_heads": config.n_kv_heads,
            "mlp_multiplier": config.mlp_multiplier,
        })
    return result


def _build_model(model_config: dict[str, Any]) -> torch.nn.Module:
    """Instantiate only the two explicitly supported native architectures."""
    config = dict(model_config)
    architecture = config.pop("architecture", "genesis_v1")
    if architecture == "genesis_v1":
        return GenesisTransformer(**config)
    if architecture == "genesis_v2":
        return GenesisTransformerV2(**config)
    raise ValueError(f"Unsupported GENESIS architecture: {architecture!r}")


def _lr_for_step(step: int, config: TrainingConfig) -> float:
    """Learning rate for an optimizer update; `steps` is the total target step."""
    if config.warmup_steps and step <= config.warmup_steps:
        multiplier = step / config.warmup_steps
    elif config.lr_scheduler == "cosine":
        denominator = max(1, config.steps - config.warmup_steps - 1)
        progress = min(1.0, max(0.0, (step - config.warmup_steps - 1) / denominator))
        multiplier = 0.5 * (1.0 + math.cos(math.pi * progress))
    else:
        multiplier = 1.0
    return config.learning_rate * multiplier


def _resolve_resume_paths(resume_from: str | Path) -> tuple[Path, Path]:
    candidate = Path(resume_from)
    state_path = candidate / "training_state.pt" if candidate.is_dir() else candidate
    tokenizer_path = state_path.parent / "tokenizer.json"
    if not state_path.is_file() or not tokenizer_path.is_file():
        raise ValueError("resume_from must point to a run directory or training_state.pt with tokenizer.json")
    return state_path, tokenizer_path


def _atomic_torch_save(payload: dict, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    try:
        torch.save(payload, temporary)
        os.replace(temporary, destination)
    finally:
        try:
            temporary.unlink(missing_ok=True)
        except OSError:
            pass


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _train_from_splits(train_texts: tuple[str, ...] | list[str],
                       validation_texts: tuple[str, ...] | list[str],
                       test_texts: tuple[str, ...] | list[str],
                       output_dir: str | Path,
                       config: TrainingConfig | None = None,
                       device_name: str | None = None,
                       dataset_records: list[dict] | None = None,
                       split_strategy: str = "explicit_document_splits",
                       resume_from: str | Path | None = None,
                       max_duration_seconds: float | None = None) -> dict:
    config = config or TrainingConfig()
    config.validate()
    if max_duration_seconds is not None:
        if (isinstance(max_duration_seconds, bool)
                or not isinstance(max_duration_seconds, (int, float))
                or not math.isfinite(max_duration_seconds)
                or max_duration_seconds <= 0):
            raise ValueError("max_duration_seconds must be a finite positive number")
        max_duration_seconds = float(max_duration_seconds)
    device = torch.device(device_name or ("cuda" if torch.cuda.is_available() else "cpu"))
    _validate_precision(device, config.mixed_precision)
    seed_application = apply_seed_configuration(config.seed, config.deterministic_algorithms)
    source_files = [Path(__file__), Path(__file__).with_name("model.py"),
                    Path(__file__).with_name("architecture_v2.py"),
                    Path(__file__).with_name("seed_control.py")]
    reproducibility_record = build_training_reproducibility_record(
        seed_application=seed_application, training_config=asdict(config),
        source_files=source_files,
    )
    resume_reproducibility_status = "new_run"
    scaler_enabled = device.type == "cuda" and config.mixed_precision == "fp16"
    scaler = torch.amp.GradScaler("cuda", enabled=scaler_enabled)

    train_text = _join_documents(train_texts)
    validation_text = _join_documents(validation_texts)
    test_text = _join_documents(test_texts)
    if len(train_text.strip()) < 100:
        raise ValueError("Training split must contain at least 100 non-whitespace characters")

    fingerprint = _dataset_fingerprint(train_texts, validation_texts, test_texts)
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    tokenizer_path = output / "tokenizer.json"
    checkpoint_path = output / ("genesis_transformer_v2.pt" if config.architecture == "v2"
                                else "genesis_transformer.pt")
    safe_checkpoint_path = checkpoint_path.with_suffix(".safetensors")
    metadata_path = output / "training_metadata.json"
    training_state_path = output / "training_state.pt"
    best_validation_loss: float | None = None
    best_step: int | None = None
    best_checkpoint_name: str | None = None
    best_checkpoint_sha256: str | None = None
    safe_checkpoint: dict[str, Any] | None = None

    start_step = 0
    optimizer_steps_skipped = 0
    history: list[dict] = []
    resume_python_rng_state = None
    resume_torch_rng_state = None
    resume_cuda_rng_state = None
    resume_numpy_rng_state = None
    initial_baseline: dict[str, float | None] | None = None

    if resume_from is None:
        if config.tokenizer_type == "byte_bpe":
            tokenizer = ByteBPETokenizer.train(
                train_texts, vocab_size=config.bpe_vocab_size,
                min_frequency=config.bpe_min_frequency
            )
        else:
            # The legacy symbol inventory includes holdout symbols but never learns merges.
            tokenizer = CharacterTokenizer.from_text(train_text + validation_text + test_text)
        model = _build_model(_model_config(tokenizer, config)).to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate)
    else:
        state_path, saved_tokenizer_path = _resolve_resume_paths(resume_from)
        try:
            state = torch.load(state_path, map_location=device, weights_only=True)
        except Exception as exc:
            raise ValueError(f"Unable to safely load training state: {exc}") from exc
        required_state_keys = {
            "model_state_dict", "model_config", "optimizer_state_dict", "global_step",
            "training_config", "dataset_fingerprint", "device_type", "python_rng_state",
            "torch_rng_state", "cuda_rng_state", "history", "scheduler_state",
        }
        optional_state_keys = {
            "scaler_state", "optimizer_steps_skipped", "initial_baseline",
            "best_validation_loss", "best_step", "best_checkpoint",
            "best_checkpoint_sha256", "numpy_rng_state", "reproducibility_record",
        }
        if (not isinstance(state, dict)
                or not required_state_keys.issubset(state)
                or (set(state) - required_state_keys - optional_state_keys)):
            raise ValueError("Unsupported or incomplete GENESIS training_state.pt")
        if state["dataset_fingerprint"] != fingerprint:
            raise ValueError("Cannot resume: normalized training/validation/test data changed")
        if state["device_type"] != device.type:
            raise ValueError("Cannot resume: device type differs from the saved training run")
        previous_config = dict(state["training_config"])
        # Legacy checkpoints predate the optional deterministic-kernel policy.
        previous_config.setdefault("deterministic_algorithms", False)
        # Checkpoints created before M0.4c used full precision by default.
        previous_config.setdefault("mixed_precision", "none")
        current_config = asdict(config)
        comparable_current = {key: value for key, value in current_config.items() if key != "steps"}
        comparable_previous = {key: value for key, value in previous_config.items() if key != "steps"}
        if comparable_current != comparable_previous:
            raise ValueError("Cannot resume: training settings changed (only total steps may be extended)")
        start_step = state["global_step"]
        if type(start_step) is not int or start_step < 0 or config.steps <= start_step:
            raise ValueError("Resume requires config.steps to exceed the saved global_step")
        tokenizer = load_tokenizer(saved_tokenizer_path)
        tokenizer_type = "byte_bpe" if isinstance(tokenizer, ByteBPETokenizer) else "character"
        if tokenizer_type != config.tokenizer_type:
            raise ValueError("Cannot resume: tokenizer type differs from training configuration")
        model = _build_model(state["model_config"]).to(device)
        model.load_state_dict(state["model_state_dict"], strict=True)
        optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate)
        optimizer.load_state_dict(state["optimizer_state_dict"])
        if scaler.is_enabled() and state.get("scaler_state"):
            scaler.load_state_dict(state["scaler_state"])
        expected_scheduler = {"type": config.lr_scheduler, "warmup_steps": config.warmup_steps,
                              "global_step": start_step}
        if state["scheduler_state"] != expected_scheduler:
            raise ValueError("Cannot resume: learning-rate scheduler state is inconsistent")
        history = list(state["history"])
        initial_baseline = state.get("initial_baseline")
        optimizer_steps_skipped = int(state.get("optimizer_steps_skipped", 0))

        # Older M0.4/M0.9 checkpoints remain resumable. Newer checkpoints
        # carry a versioned best-weight file so an interrupted update cannot
        # overwrite the last committed best model.
        best_fields = ("best_validation_loss", "best_step", "best_checkpoint",
                       "best_checkpoint_sha256")
        present_best_fields = [key in state for key in best_fields]
        if any(present_best_fields) and not all(present_best_fields):
            raise ValueError("Cannot resume: best-checkpoint metadata is incomplete")
        if all(present_best_fields):
            best_validation_loss = state["best_validation_loss"]
            best_step = state["best_step"]
            best_checkpoint_name = state["best_checkpoint"]
            best_checkpoint_sha256 = state["best_checkpoint_sha256"]
            if best_step is not None:
                if (type(best_step) is not int or best_step < 1
                        or not isinstance(best_validation_loss, (int, float))
                        or not math.isfinite(float(best_validation_loss))
                        or not isinstance(best_checkpoint_name, str)
                        or Path(best_checkpoint_name).name != best_checkpoint_name
                        or not best_checkpoint_name.startswith("best_checkpoint_step_")
                        or not isinstance(best_checkpoint_sha256, str)):
                    raise ValueError("Cannot resume: best-checkpoint metadata is invalid")
                best_file = output / best_checkpoint_name
                if not best_file.is_file():
                    raise ValueError("Cannot resume: recorded best checkpoint file is missing")
                if _sha256_file(best_file) != best_checkpoint_sha256:
                    raise ValueError("Cannot resume: recorded best checkpoint SHA-256 hash does not match")
            elif any(value is not None for value in
                     (best_validation_loss, best_checkpoint_name, best_checkpoint_sha256)):
                raise ValueError("Cannot resume: empty best-checkpoint record is inconsistent")
        resume_python_rng_state = state["python_rng_state"]
        resume_torch_rng_state = state["torch_rng_state"]
        resume_cuda_rng_state = state["cuda_rng_state"]
        resume_numpy_rng_state = state.get("numpy_rng_state")
        saved_reproducibility_record = state.get("reproducibility_record")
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
            # Preserve compatibility with historical checkpoints, but explicitly
            # avoid claiming they had full NumPy/source/determinism evidence.
            resume_reproducibility_status = "legacy_checkpoint_without_seed_evidence"
        random.setstate(resume_python_rng_state)
        torch.set_rng_state(resume_torch_rng_state.cpu())
        restore_numpy_rng_state(resume_numpy_rng_state)
        if device.type == "cuda" and resume_cuda_rng_state is not None:
            torch.cuda.set_rng_state_all(resume_cuda_rng_state)

    train_data = torch.tensor(tokenizer.encode(train_text), dtype=torch.long)
    val_data = torch.tensor(tokenizer.encode(validation_text), dtype=torch.long)
    test_data = torch.tensor(tokenizer.encode(test_text), dtype=torch.long) if test_text else None
    if min(len(train_data), len(val_data)) <= config.block_size:
        raise ValueError("Training/validation split is too short for the configured block_size")
    if test_data is not None and len(test_data) <= config.block_size:
        raise ValueError("Test split is too short for the configured block_size")

    tokenizer.save(tokenizer_path)
    config_for_model = _model_config(tokenizer, config)

    def save_training_artifacts(global_step: int) -> None:
        nonlocal safe_checkpoint
        model_state = {key: value.detach().cpu() for key, value in model.state_dict().items()}
        _atomic_torch_save({"model_state_dict": model_state,
                            "model_config": config_for_model}, checkpoint_path)
        safe_checkpoint = save_safe_checkpoint(model, config_for_model, safe_checkpoint_path)
        training_state = {
            "model_state_dict": model_state,
            "model_config": config_for_model,
            "optimizer_state_dict": optimizer.state_dict(),
            "global_step": global_step,
            "training_config": asdict(config),
            "dataset_fingerprint": fingerprint,
            "device_type": device.type,
            "python_rng_state": random.getstate(),
            "numpy_rng_state": capture_numpy_rng_state(),
            "torch_rng_state": torch.get_rng_state().clone(),
            "cuda_rng_state": torch.cuda.get_rng_state_all() if device.type == "cuda" else None,
            "reproducibility_record": reproducibility_record,
            "history": history,
            "initial_baseline": initial_baseline,
            "best_validation_loss": best_validation_loss,
            "best_step": best_step,
            "best_checkpoint": best_checkpoint_name,
            "best_checkpoint_sha256": best_checkpoint_sha256,
            "scaler_state": scaler.state_dict(),
            "optimizer_steps_skipped": optimizer_steps_skipped,
            "scheduler_state": {"type": config.lr_scheduler, "warmup_steps": config.warmup_steps,
                                "global_step": global_step},
        }
        _atomic_torch_save(training_state, training_state_path)

    # Performance telemetry includes training, periodic evaluation and checkpoint I/O.
    skipped_steps_at_start = optimizer_steps_skipped
    _synchronize_device(device)
    training_started = time.perf_counter()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    if start_step == 0:
        # Capture a same-split pre-training baseline for before/after comparison.
        initial_baseline = _estimate_loss(model, train_data, val_data, config, device,
                                          batches=8, precision=config.mixed_precision)

    # A wall-clock limit is checked between optimizer updates. The current update
    # is always completed before stopping, so checkpoints never capture half an update.
    last_completed_step = start_step
    stopped_by_duration = False
    for step in range(start_step + 1, config.steps + 1):
        if (max_duration_seconds is not None
                and time.perf_counter() - training_started >= max_duration_seconds):
            stopped_by_duration = True
            break
        current_lr = _lr_for_step(step, config)
        for group in optimizer.param_groups:
            group["lr"] = current_lr
        model.train()
        optimizer.zero_grad(set_to_none=True)
        for _ in range(config.gradient_accumulation_steps):
            x, y = _batch(train_data, config, device)
            with _autocast_context(device, config.mixed_precision):
                _, loss = model(x, y)
                scaled_loss = loss / config.gradient_accumulation_steps
            if scaler.is_enabled():
                scaler.scale(scaled_loss).backward()
            else:
                scaled_loss.backward()
        if scaler.is_enabled():
            scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        if scaler.is_enabled():
            previous_scale = scaler.get_scale()
            scaler.step(optimizer)
            scaler.update()
            if scaler.get_scale() < previous_scale:
                optimizer_steps_skipped += 1
        else:
            optimizer.step()
        last_completed_step = step
        if step == 1 or step % config.eval_interval == 0 or step == config.steps:
            metrics = _estimate_loss(model, train_data, val_data, config, device,
                                     precision=config.mixed_precision)
            _synchronize_device(device)
            elapsed = max(time.perf_counter() - training_started, 1e-9)
            processed_tokens = (step - start_step) * config.batch_size * config.block_size * config.gradient_accumulation_steps
            metrics["step"] = step
            metrics["learning_rate"] = current_lr
            metrics["elapsed_seconds"] = elapsed
            metrics["tokens_per_second"] = processed_tokens / elapsed
            history.append(metrics)

            validation_loss = metrics.get("validation")
            if (isinstance(validation_loss, (int, float))
                    and math.isfinite(float(validation_loss))
                    and (best_validation_loss is None
                         or float(validation_loss) < best_validation_loss)):
                best_validation_loss = float(validation_loss)
                best_step = step
                best_checkpoint_name = f"best_checkpoint_step_{step:09d}.pt"
                best_file = output / best_checkpoint_name
                model_state = {key: value.detach().cpu()
                               for key, value in model.state_dict().items()}
                # Keep the inference checkpoint schema exactly compatible with
                # the strict native loader. Step/loss/provenance live in metadata.
                _atomic_torch_save({
                    "model_state_dict": model_state,
                    "model_config": config_for_model,
                }, best_file)
                best_checkpoint_sha256 = _sha256_file(best_file)
                # Commit the best-file pointer and its hash into the resumable
                # state immediately; historical weights are never reconstructed
                # from metric history.
                save_training_artifacts(step)

        if step % config.checkpoint_interval == 0 or step == config.steps:
            save_training_artifacts(step)

    # Always persist the final completed optimizer step, including a time-budget stop.
    if last_completed_step == start_step or last_completed_step % config.checkpoint_interval != 0:
        save_training_artifacts(last_completed_step)

    # Run the held-out test exactly once after training has stopped. This final
    # report-only pass can extend total session wall time beyond the training budget.
    held_out_test_loss = (_estimate_test_loss(model, test_data, config, device,
                                              precision=config.mixed_precision)
                          if test_data is not None else None)
    _synchronize_device(device)
    training_elapsed = max(time.perf_counter() - training_started, 1e-9)
    processed_tokens = (last_completed_step - start_step) * config.batch_size * config.block_size * config.gradient_accumulation_steps
    skipped_this_run = optimizer_steps_skipped - skipped_steps_at_start
    attempted_this_run = last_completed_step - start_step
    performance = {
        "training_wall_seconds_including_eval_and_checkpoint_io": training_elapsed,
        "optimizer_step_attempts_this_run": attempted_this_run,
        "optimizer_steps_skipped_this_run": skipped_this_run,
        "optimizer_steps_skipped_total": optimizer_steps_skipped,
        "optimizer_steps_applied_this_run": attempted_this_run - skipped_this_run,
        "approximate_input_tokens_processed": processed_tokens,
        "approximate_input_tokens_per_second": processed_tokens / training_elapsed,
        "peak_cuda_memory_bytes": (torch.cuda.max_memory_allocated(device)
                                   if device.type == "cuda" else None),
    }

    metadata = {
        "model": f"GENESIS experimental {config.architecture.upper()} {config.tokenizer_type} Transformer",
        "architecture": config.architecture,
        "model_version": "0.3.0", "pretrained": False,
        "preprocessing_version": PREPROCESSING_VERSION,
        "training_config": asdict(config), "device": str(device),
        "split_strategy": split_strategy,
        "corpus_characters": len(train_text + validation_text + test_text),
        "corpus_utf8_bytes": len((train_text + validation_text + test_text).encode("utf-8")),
        "train_tokens": len(train_data), "validation_tokens": len(val_data),
        "test_tokens": len(test_data) if test_data is not None else None,
        "tokenizer_type": config.tokenizer_type,
        "vocabulary_size": tokenizer.vocab_size,
        "metrics": history,
        "initial_baseline": initial_baseline,
        "best_validation_loss": best_validation_loss,
        "best_step": best_step,
        "best_checkpoint": best_checkpoint_name,
        "best_checkpoint_sha256": best_checkpoint_sha256,
        "best_checkpoint_selection_metric": "validation_loss",
        "evaluation_batches_per_split": 8,
        "held_out_test_loss": held_out_test_loss,
        "held_out_test_perplexity": (_perplexity(held_out_test_loss)
                                      if held_out_test_loss is not None else None),
        "global_step": last_completed_step,
        "target_steps": config.steps,
        "stopped_by_duration": stopped_by_duration,
        "duration_budget_seconds": max_duration_seconds,
        "held_out_test_evaluation_skipped": False,
        "gradient_accumulation_steps": config.gradient_accumulation_steps,
        "effective_batch_size": config.batch_size * config.gradient_accumulation_steps,
        "lr_scheduler": config.lr_scheduler,
        "warmup_steps": config.warmup_steps,
        "checkpoint_interval": config.checkpoint_interval,
        "mixed_precision": config.mixed_precision,
        "deterministic_algorithms": config.deterministic_algorithms,
        "reproducibility_record": reproducibility_record,
        "resume_reproducibility_status": resume_reproducibility_status,
        "seed_application": seed_application,
        "gradient_scaler_enabled": scaler.is_enabled(),
        "performance": performance,
        "training_state": str(training_state_path),
        "safe_checkpoint": safe_checkpoint,
        "dataset_fingerprint": fingerprint,
        "dataset_manifest": dataset_records,
        "warning": "Research prototype; quality and safety are not production validated.",
    }
    metadata_path.write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
    return {
        "checkpoint": str(checkpoint_path), "safe_checkpoint": str(safe_checkpoint_path),
        "tokenizer": str(tokenizer_path),
        "metadata": str(metadata_path), "training_state": str(training_state_path),
        "best_checkpoint": (str(output / best_checkpoint_name)
                             if best_checkpoint_name else None),
        "best_validation_loss": best_validation_loss,
        "best_step": best_step,
        "metrics": history, "initial_baseline": initial_baseline,
        "global_step": last_completed_step,
        "target_steps": config.steps, "stopped_by_duration": stopped_by_duration,
        "held_out_test_loss": held_out_test_loss,
        "held_out_test_perplexity": (_perplexity(held_out_test_loss)
                                      if held_out_test_loss is not None else None),
        "parameters": sum(p.numel() for p in model.parameters()),
        "resumed_from_step": start_step,
        "mixed_precision": config.mixed_precision,
        "performance": performance,
        "optimizer_steps_skipped_total": optimizer_steps_skipped,
    }


def train_from_corpus(corpus_path: str | Path, output_dir: str | Path,
                      config: TrainingConfig | None = None,
                      device_name: str | None = None,
                      resume_from: str | Path | None = None,
                      max_duration_seconds: float | None = None) -> dict:
    """Train from a single file using a simple sequential 90/10 split."""
    text = load_corpus(corpus_path)
    split_at = int(len(text) * 0.9)
    return _train_from_splits([text[:split_at]], [text[split_at:]], [], output_dir,
                              config, device_name,
                              split_strategy="sequential_character_90_10_not_document_level",
                              resume_from=resume_from,
                              max_duration_seconds=max_duration_seconds)


def train_from_manifest(manifest_path: str | Path, output_dir: str | Path,
                        config: TrainingConfig | None = None,
                        device_name: str | None = None,
                        resume_from: str | Path | None = None,
                        max_duration_seconds: float | None = None) -> dict:
    """Train using explicit, provenance-tracked, document-level data splits."""
    manifest = load_dataset_manifest(manifest_path)
    return _train_from_splits(
        list(manifest.train_texts), list(manifest.validation_texts),
        list(manifest.test_texts), output_dir, config, device_name,
        dataset_records=list(manifest.records),
        split_strategy="manifest_document_level_train_validation_test",
        resume_from=resume_from,
        max_duration_seconds=max_duration_seconds,
    )
