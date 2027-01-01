"""Safe tensor-only GENESIS inference checkpoint export and loading.

The training resume state remains a separate PyTorch ``weights_only`` artifact.
Only model tensors and a small, validated JSON architecture config are stored in
Safetensors. No pickle deserialization or dynamic class loading is used here.
"""
from __future__ import annotations

import hashlib
import json
import os
import tempfile
from pathlib import Path
from typing import Any

import torch
from safetensors import safe_open
from safetensors.torch import load_model, save_model

from .architecture_v2 import GenesisTransformerV2
from .model import GenesisTransformer

FORMAT = "genesis.safetensors.v1"
MODEL_ID = "genesis-native"


def _canonical(value: Any) -> str:
    return json.dumps(value, sort_keys=True, ensure_ascii=False,
                      separators=(",", ":"), allow_nan=False)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _validate_model_config(config: dict[str, Any]) -> str:
    if not isinstance(config, dict):
        raise ValueError("Safetensors model_config must be an object")
    architecture = config.get("architecture", "genesis_v1")
    common = {"vocab_size", "block_size", "d_model", "n_heads", "n_layers", "dropout"}
    if architecture == "genesis_v1":
        if set(config) != common:
            raise ValueError("Invalid GENESIS v1 model_config fields")
    elif architecture == "genesis_v2":
        required = common | {"architecture", "n_kv_heads", "mlp_multiplier"}
        if set(config) != required:
            raise ValueError("Invalid GENESIS v2 model_config fields")
    else:
        raise ValueError(f"Unsupported GENESIS model architecture: {architecture!r}")

    for name in ("vocab_size", "block_size", "d_model", "n_heads", "n_layers"):
        value = config[name]
        if type(value) is not int or value < 1:
            raise ValueError(f"model_config[{name!r}] must be a positive integer")
    dropout = config["dropout"]
    if (type(dropout) not in (int, float) or not 0.0 <= float(dropout) < 1.0):
        raise ValueError("model_config['dropout'] must be a number in [0, 1)")
    if config["d_model"] % config["n_heads"]:
        raise ValueError("model_config d_model must be divisible by n_heads")
    if architecture == "genesis_v2":
        kv_heads = config["n_kv_heads"]
        multiplier = config["mlp_multiplier"]
        if type(kv_heads) is not int or kv_heads < 1 or config["n_heads"] % kv_heads:
            raise ValueError("model_config n_kv_heads must divide n_heads")
        if (config["d_model"] // config["n_heads"]) % 2:
            raise ValueError("GENESIS v2 requires an even attention head dimension")
        if (type(multiplier) not in (int, float) or not 0.0 < float(multiplier) < 100.0):
            raise ValueError("model_config mlp_multiplier must be a finite positive number below 100")
    return architecture


def _model_from_config(config: dict[str, Any]) -> torch.nn.Module:
    architecture = _validate_model_config(config)
    if architecture == "genesis_v1":
        return GenesisTransformer(**config)
    kwargs = {key: value for key, value in config.items() if key != "architecture"}
    return GenesisTransformerV2(**kwargs)


def save_safe_checkpoint(
    model: torch.nn.Module,
    model_config: dict[str, Any],
    destination: str | Path,
) -> dict[str, Any]:
    """Atomically save model weights plus a strict architecture config.

    ``safetensors.save_model`` handles tied/shared weights (notably the V2
    embedding/lm_head tie) without storing unsafe Python objects.
    """
    if not isinstance(model_config, dict):
        raise ValueError("model_config must be an object")
    # Validate config without constructing a throwaway model: initialization would
    # consume the training RNG stream and make checkpoint I/O perturb the run.
    architecture = _validate_model_config(model_config)
    expected_class = GenesisTransformer if architecture == "genesis_v1" else GenesisTransformerV2
    if type(model) is not expected_class:
        raise ValueError("model class does not match the declared GENESIS architecture")
    for key in ("vocab_size", "block_size", "d_model", "n_heads", "n_layers"):
        if getattr(model, key, None) != model_config[key]:
            raise ValueError(f"model instance does not match model_config field {key!r}")
    path = Path(destination)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.is_symlink():
        raise ValueError("Refusing to overwrite a symlinked checkpoint destination")
    metadata = {
        "format": FORMAT,
        "model_id": MODEL_ID,
        "model_config": _canonical(model_config),
    }
    fd, temporary_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    os.close(fd)
    temporary = Path(temporary_name)
    try:
        save_model(model, str(temporary), metadata=metadata, force_contiguous=True)
        # Re-open and verify the header before publishing the artifact.
        with safe_open(str(temporary), framework="pt", device="cpu") as handle:
            written = handle.metadata() or {}
            if written != metadata:
                raise ValueError("Safetensors metadata did not round-trip")
            if not handle.keys():
                raise ValueError("Safetensors checkpoint contains no tensors")
        with temporary.open("rb") as stream:
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)
    return {
        "path": str(path),
        "sha256": _sha256(path),
        "size_bytes": path.stat().st_size,
        "format": FORMAT,
        "model_id": MODEL_ID,
    }


def load_safe_checkpoint(
    checkpoint_path: str | Path,
    device_name: str = "cpu",
) -> tuple[torch.nn.Module, dict[str, Any], dict[str, Any]]:
    """Load a validated native GENESIS v1/v2 model from Safetensors."""
    path = Path(checkpoint_path)
    if not path.is_file() or path.is_symlink():
        raise FileNotFoundError("Safetensors checkpoint must be a regular, non-symlink file")
    device = torch.device(device_name)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA was requested but is not available")
    try:
        with safe_open(str(path), framework="pt", device="cpu") as handle:
            metadata = handle.metadata() or {}
            keys = list(handle.keys())
    except Exception as exc:
        raise ValueError(f"Invalid Safetensors checkpoint: {type(exc).__name__}") from exc
    if metadata.get("format") != FORMAT or metadata.get("model_id") != MODEL_ID:
        raise ValueError("Unsupported GENESIS Safetensors metadata")
    if not keys:
        raise ValueError("Safetensors checkpoint contains no tensors")
    try:
        config = json.loads(metadata["model_config"])
    except (KeyError, TypeError, json.JSONDecodeError) as exc:
        raise ValueError("Safetensors model_config metadata is missing or malformed") from exc
    model = _model_from_config(config).to(device)
    try:
        missing, unexpected = load_model(model, str(path), strict=True, device=str(device))
    except Exception as exc:
        raise ValueError(f"Unable to load GENESIS Safetensors weights: {type(exc).__name__}") from exc
    if missing or unexpected:
        raise ValueError("Safetensors tensor names do not match the declared architecture")
    model.eval()
    evidence = {
        "format": FORMAT,
        "model_id": MODEL_ID,
        "architecture": config.get("architecture", "genesis_v1"),
        "tensor_count": len(keys),
        "sha256": _sha256(path),
        "size_bytes": path.stat().st_size,
    }
    return model, config, evidence
