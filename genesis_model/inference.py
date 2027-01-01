"""Safe local checkpoint loading and text generation for GENESIS experiments."""
from __future__ import annotations

from pathlib import Path

import torch

from .model import GenesisTransformer
from .tokenizer import load_tokenizer
from .safe_checkpoint import load_safe_checkpoint


def load_model(checkpoint_path: str | Path, tokenizer_path: str | Path,
               device_name: str = "cpu") -> tuple[GenesisTransformer, object]:
    checkpoint = Path(checkpoint_path)
    device = torch.device(device_name)
    if checkpoint.suffix.lower() == ".safetensors":
        model, config, _ = load_safe_checkpoint(checkpoint, str(device))
    else:
        # weights_only avoids unpickling arbitrary Python objects from a checkpoint.
        payload = torch.load(checkpoint, map_location=device, weights_only=True)
        if not isinstance(payload, dict) or set(payload) != {"model_state_dict", "model_config"}:
            raise ValueError("Unsupported GENESIS checkpoint structure")
        config = payload["model_config"]
        if not isinstance(config, dict):
            raise ValueError("Invalid model configuration in checkpoint")
        from .training import _build_model
        model = _build_model(config).to(device)
        model.load_state_dict(payload["model_state_dict"], strict=True)
        model.eval()
    tokenizer = load_tokenizer(tokenizer_path)
    if tokenizer.vocab_size != config["vocab_size"]:
        raise ValueError("Tokenizer vocabulary does not match checkpoint")
    return model, tokenizer


def generate_text(checkpoint_path: str | Path, tokenizer_path: str | Path,
                  prompt: str, max_new_tokens: int = 120,
                  temperature: float = 0.8, device_name: str = "cpu") -> str:
    if max_new_tokens < 0 or max_new_tokens > 2048:
        raise ValueError("max_new_tokens must be between 0 and 2048")
    model, tokenizer = load_model(checkpoint_path, tokenizer_path, device_name)
    prompt_ids = tokenizer.encode(prompt)
    if not prompt_ids:
        raise ValueError("Prompt must not be empty")
    tokens = torch.tensor([prompt_ids], dtype=torch.long, device=device_name)
    generated = model.generate(tokens, max_new_tokens, temperature)
    return tokenizer.decode(generated[0].tolist())
