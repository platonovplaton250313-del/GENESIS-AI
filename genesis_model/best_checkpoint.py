"""Verify the trainer-selected best checkpoint from validation history.

The selector never infers weights from metrics. The training loop must create a
real checkpoint file and record its step, loss, relative path, and SHA-256 hash.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
from typing import Any


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _validation_loss(row: Any) -> float | None:
    if not isinstance(row, dict):
        return None
    value = row.get("validation", row.get("validation_loss", row.get("val_loss")))
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    value = float(value)
    return value if math.isfinite(value) and value >= 0 else None


def select_best_checkpoint(metadata_path: str | Path) -> dict[str, Any]:
    path = Path(metadata_path).resolve()
    metadata = json.loads(path.read_text(encoding="utf-8"))
    history = metadata.get("metrics")
    if not isinstance(history, list) or not history:
        raise ValueError("No validation history is available")

    candidates: list[tuple[float, int]] = []
    for row in history:
        loss = _validation_loss(row)
        step = row.get("step") if isinstance(row, dict) else None
        if loss is not None and type(step) is int and step >= 1:
            candidates.append((loss, step))
    if not candidates:
        raise ValueError("No valid validation-loss records found")

    computed_loss, computed_step = min(candidates, key=lambda item: (item[0], item[1]))
    best_step = metadata.get("best_step")
    best_loss = metadata.get("best_validation_loss")
    checkpoint_name = metadata.get("best_checkpoint")
    checkpoint_hash = metadata.get("best_checkpoint_sha256")

    if not checkpoint_name:
        raise RuntimeError(
            f"Best validation point is step {computed_step} (loss={computed_loss}), "
            "but the trainer did not save weights for that step. A historical "
            "best checkpoint cannot be reconstructed from metrics alone."
        )
    if type(best_step) is not int or best_step != computed_step:
        raise ValueError("Recorded best checkpoint step does not match validation history")
    if (isinstance(best_loss, bool) or not isinstance(best_loss, (int, float))
            or not math.isclose(float(best_loss), computed_loss, rel_tol=1e-9, abs_tol=1e-12)):
        raise ValueError("Recorded best validation loss does not match validation history")
    if not isinstance(checkpoint_name, str):
        raise ValueError("Best checkpoint path must be a relative string")

    parent = path.parent.resolve()
    candidate = Path(checkpoint_name)
    if candidate.is_absolute():
        raise ValueError("Best checkpoint path must be relative to the metadata directory")
    checkpoint_path = (parent / candidate).resolve()
    try:
        checkpoint_path.relative_to(parent)
    except ValueError as exc:
        raise ValueError("Best checkpoint path escapes the run directory") from exc
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Declared best checkpoint is missing: {checkpoint_path}")

    actual_hash = _sha256_file(checkpoint_path)
    if not isinstance(checkpoint_hash, str) or actual_hash != checkpoint_hash:
        raise ValueError("Best checkpoint SHA-256 verification failed")

    return {
        "status": "best_checkpoint_verified",
        "step": computed_step,
        "validation_loss": computed_loss,
        "checkpoint": str(checkpoint_path),
        "sha256": actual_hash,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("metadata")
    args = parser.parse_args()
    print(json.dumps(select_best_checkpoint(args.metadata), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
