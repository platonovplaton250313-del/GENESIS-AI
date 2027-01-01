"""Resource-aware, resumable wall-clock training supervisor for GENESIS AI.

This module never downloads data or invents a corpus. A reviewed, provenance-
tracked manifest is required before any weights can be trained.
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import shutil
import sys
import time
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch

from .dataset import load_dataset_manifest
from .training import TrainingConfig, train_from_manifest


def _available_ram_bytes() -> int | None:
    try:
        import psutil  # type: ignore
        return int(psutil.virtual_memory().available)
    except Exception:
        try:
            for line in Path("/proc/meminfo").read_text().splitlines():
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) * 1024
        except OSError:
            return None
    return None


def collect_hardware_diagnostics(root: str | Path = ".") -> dict[str, Any]:
    root_path = Path(root).resolve()
    usage = shutil.disk_usage(root_path if root_path.exists() else root_path.parent)
    cuda_available = bool(torch.cuda.is_available())
    devices = []
    if cuda_available:
        for index in range(torch.cuda.device_count()):
            props = torch.cuda.get_device_properties(index)
            devices.append({
                "index": index,
                "name": props.name,
                "vram_total_bytes": int(props.total_memory),
            })
    ram_total = None
    try:
        ram_total = int(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES"))
    except (AttributeError, ValueError, OSError):
        pass
    return {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "python": sys.version,
        "platform": platform.platform(),
        "processor": platform.processor() or None,
        "cpu_logical_count": os.cpu_count(),
        "ram_total_bytes": ram_total,
        "ram_available_bytes": _available_ram_bytes(),
        "disk_free_bytes": int(usage.free),
        "torch_version": torch.__version__,
        "cuda_available": cuda_available,
        "cuda_device_count": torch.cuda.device_count() if cuda_available else 0,
        "cuda_devices": devices,
    }


def preflight(manifest_path: str | Path, output_dir: str | Path,
              block_size: int = 128, allow_existing_output: bool = False) -> dict[str, Any]:
    """Read-only preflight: validates resources, data splits and output safety."""
    root = Path.cwd()
    diagnostics = collect_hardware_diagnostics(root)
    checks: list[dict[str, Any]] = []

    def add(name: str, passed: bool, detail: str) -> None:
        checks.append({"name": name, "status": "pass" if passed else "blocked", "detail": detail})

    ram_available = diagnostics["ram_available_bytes"]
    add("available_ram", ram_available is None or ram_available >= 1024**3,
        "At least 1 GiB available RAM" if ram_available is not None else "RAM availability could not be measured")
    add("free_disk", diagnostics["disk_free_bytes"] >= 1024**3,
        "At least 1 GiB free disk space" if diagnostics["disk_free_bytes"] >= 1024**3 else "Less than 1 GiB free disk space")
    add("cpu_or_gpu", bool(diagnostics["cpu_logical_count"]), "A CPU execution device is available")

    manifest = None
    manifest_error = None
    manifest_file = Path(manifest_path)
    try:
        manifest = load_dataset_manifest(manifest_file)
        add("manifest", True, "Manifest parsed; paths, UTF-8 documents, metadata and duplicate content validated")
    except Exception as exc:
        manifest_error = f"{type(exc).__name__}: {exc}"
        add("manifest", False, manifest_error)

    data_summary = None
    if manifest is not None:
        lengths = {
            "train_characters": sum(map(len, manifest.train_texts)),
            "validation_characters": sum(map(len, manifest.validation_texts)),
            "test_characters": sum(map(len, manifest.test_texts)),
            "document_counts": {
                "train": len(manifest.train_texts),
                "validation": len(manifest.validation_texts),
                "test": len(manifest.test_texts),
            },
            "license_verification": "not_performed; manifest labels are not legal verification",
            "source_review": "required",
        }
        data_summary = lengths
        splits_long_enough = all(lengths[key] > block_size
                                 for key in ("train_characters", "validation_characters", "test_characters"))
        add("split_lengths", splits_long_enough,
            f"Each split must exceed the configured block size ({block_size} characters) at minimum")

    target = Path(output_dir)
    if target.exists():
        contents = list(target.iterdir())
        resume_pair_present = ((target / "training_state.pt").is_file()
                               and (target / "tokenizer.json").is_file())
        only_preflight_report = bool(contents) and all(item.name == "preflight.json" for item in contents)
        output_ok = (not contents) or only_preflight_report or (allow_existing_output and resume_pair_present)
        detail = ("Output directory is empty" if not contents else
                  "Only a previous preflight report is present" if only_preflight_report else
                  "Existing training state and tokenizer found for explicit resume" if output_ok else
                  "Output directory already contains files; use a dedicated run directory or explicit resume")
        add("output_safety", output_ok, detail)
    else:
        add("output_safety", True, "A new, separate experiment directory will be created")

    blocked = [item for item in checks if item["status"] != "pass"]
    return {
        "project": "GENESIS AI",
        "stage": "11-hour training preflight",
        "status": "ready" if not blocked else "blocked",
        "hardware": diagnostics,
        "dataset": data_summary,
        "manifest_path": str(manifest_file.resolve()),
        "output_dir": str(target.resolve()),
        "checks": checks,
        "blocked_checks": len(blocked),
        "manifest_error": manifest_error,
        "training_started": False,
    }


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run resumable GENESIS AI model training.")
    parser.add_argument("--manifest", required=True, help="Reviewed dataset manifest JSON")
    parser.add_argument("--output-dir", default="artifacts/GENESIS_11H_TRAINED_EDITION")
    parser.add_argument("--hours", type=float, default=11.0)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--resume", action="store_true", help="Resume from output-dir/training_state.pt")
    parser.add_argument("--steps", type=int, default=2_000_000_000)
    parser.add_argument("--block-size", type=int, default=128)
    parser.add_argument("--architecture", choices=("v1", "v2"), default="v1")
    parser.add_argument("--kv-heads", type=int, default=2)
    parser.add_argument("--d-model", type=int, default=64)
    parser.add_argument("--heads", type=int, default=4)
    parser.add_argument("--layers", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--gradient-accumulation", type=int, default=4)
    parser.add_argument("--checkpoint-interval", type=int, default=50)
    parser.add_argument("--eval-interval", type=int, default=50)
    parser.add_argument("--threads", type=int, default=max(1, min(os.cpu_count() or 1, 4)))
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    if args.hours <= 0 or args.steps < 1 or args.threads < 1:
        print("ERROR: hours, steps and threads must be positive", file=sys.stderr)
        return 2

    output = Path(args.output_dir)
    report_path = output / "session_report.json"
    output.mkdir(parents=True, exist_ok=True)
    report = preflight(args.manifest, output, block_size=args.block_size,
                       allow_existing_output=args.resume)
    (output / "preflight.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    state_path = output / "training_state.pt"
    tokenizer_path = output / "tokenizer.json"
    if args.resume:
        if not state_path.is_file() or not tokenizer_path.is_file():
            print("ERROR: resume requested but the training state/tokenizer is missing", file=sys.stderr)
            return 2
    elif any(path.name not in {"preflight.json"} for path in output.iterdir()):
        print("ERROR: output directory is not empty; use a fresh run directory or --resume", file=sys.stderr)
        return 2

    if report["status"] != "ready":
        print(json.dumps({"status": "blocked", "report": str(output / "preflight.json"),
                          "blocked_checks": report["blocked_checks"]}, ensure_ascii=False))
        return 2

    if args.device == "cuda" and not torch.cuda.is_available():
        print("ERROR: CUDA was requested but no CUDA device is available", file=sys.stderr)
        return 2
    device = ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    torch.set_num_threads(args.threads)

    config = TrainingConfig(
        block_size=args.block_size, d_model=args.d_model, n_heads=args.heads,
        n_layers=args.layers, batch_size=args.batch_size, steps=args.steps,
        learning_rate=3e-4, eval_interval=args.eval_interval,
        seed=42, tokenizer_type="byte_bpe", bpe_vocab_size=512,
        bpe_min_frequency=2, gradient_accumulation_steps=args.gradient_accumulation,
        lr_scheduler="constant", warmup_steps=min(100, max(0, args.steps - 1)),
        checkpoint_interval=args.checkpoint_interval, mixed_precision="none",
        architecture=args.architecture, n_kv_heads=args.kv_heads,
    )
    config.validate()

    start_wall = time.time()
    start_utc = datetime.now(timezone.utc).isoformat()
    target_seconds = args.hours * 3600.0
    session = {
        "project": "GENESIS AI",
        "edition": "GENESIS 11H TRAINED EDITION",
        "status": "running",
        "start_utc": start_utc,
        "target_duration_seconds": target_seconds,
        "hardware": report["hardware"],
        "device": device,
        "training_config": asdict(config),
        "dataset": report["dataset"],
        "training_started": False,
        "notes": [
            "Training only uses the reviewed manifest supplied by the user.",
            "Manifest license labels are recorded but not legally verified by this program.",
            "CPU-only fallback is used when CUDA is unavailable.",
            "The wall-clock limit is checked between optimizer updates; one update and checkpoint I/O can exceed the limit slightly.",
        ],
    }
    (output / "session_config.json").write_text(
        json.dumps(session, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    try:
        remaining = max(1.0, target_seconds - (time.time() - start_wall))
        result = train_from_manifest(
            args.manifest, output, config=config, device_name=device,
            resume_from=state_path if args.resume else None,
            max_duration_seconds=remaining,
        )
        elapsed = time.time() - start_wall
        session.update({
            "status": "duration_reached" if result["stopped_by_duration"] else "step_target_reached",
            "training_started": True,
            "end_utc": datetime.now(timezone.utc).isoformat(),
            "actual_wall_seconds": elapsed,
            "actual_wall_hours": elapsed / 3600.0,
            "training_result": result,
            "report_path": str(report_path.resolve()),
        })
        (output / "session_report.json").write_text(
            json.dumps(session, ensure_ascii=False, indent=2, default=str) + "\n", encoding="utf-8")
        print(json.dumps({"status": session["status"], "actual_wall_seconds": elapsed,
                          "global_step": result["global_step"],
                          "checkpoint": result["checkpoint"],
                          "report": str(report_path)}, ensure_ascii=False))
        return 0
    except KeyboardInterrupt:
        session.update({"status": "interrupted", "training_started": True,
                        "actual_wall_seconds": time.time() - start_wall,
                        "end_utc": datetime.now(timezone.utc).isoformat(),
                        "resume_instruction": f"Re-run with --resume --manifest {args.manifest}"})
        (output / "session_report.json").write_text(
            json.dumps(session, ensure_ascii=False, indent=2, default=str) + "\n", encoding="utf-8")
        print("Training interrupted. Resume from the last periodic checkpoint with --resume.", file=sys.stderr)
        return 130
    except Exception as exc:
        session.update({"status": "failed", "training_started": True,
                        "actual_wall_seconds": time.time() - start_wall,
                        "end_utc": datetime.now(timezone.utc).isoformat(),
                        "error": f"{type(exc).__name__}: {exc}"})
        (output / "session_report.json").write_text(
            json.dumps(session, ensure_ascii=False, indent=2, default=str) + "\n", encoding="utf-8")
        raise


if __name__ == "__main__":
    raise SystemExit(main())
