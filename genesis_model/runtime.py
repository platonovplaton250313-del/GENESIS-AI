"""Bounded in-process runtime adapter for the native GENESIS research model.

This adapter is intentionally separate from the incomplete application snapshot.
It does not expose tools, network access, file access, or agent permissions.
"""
from __future__ import annotations

import hashlib
import math
import threading
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal

import torch

from .inference import load_model


@dataclass(frozen=True)
class RuntimeResult:
    text: str
    prompt_tokens: int
    completion_tokens: int
    elapsed_seconds: float
    decoding: str


class GenesisRuntime:
    """Load one local checkpoint and serve bounded text completions."""

    def __init__(
        self,
        checkpoint_path: str | Path,
        tokenizer_path: str | Path,
        *,
        device_name: str = "cpu",
        default_max_new_tokens: int = 96,
        default_temperature: float = 0.8,
        max_prompt_characters: int = 8000,
    ) -> None:
        self.checkpoint_path = Path(checkpoint_path)
        self.tokenizer_path = Path(tokenizer_path)
        if not self.checkpoint_path.is_file() or not self.tokenizer_path.is_file():
            raise FileNotFoundError("Checkpoint and tokenizer files must both exist")
        if not 1 <= default_max_new_tokens <= 256:
            raise ValueError("default_max_new_tokens must be between 1 and 256")
        if not math.isfinite(default_temperature) or default_temperature <= 0:
            raise ValueError("default_temperature must be a finite positive number")
        if not 1 <= max_prompt_characters <= 100_000:
            raise ValueError("max_prompt_characters must be between 1 and 100000")

        self.device = torch.device(device_name)
        if self.device.type == "cuda" and not torch.cuda.is_available():
            raise ValueError("CUDA was requested but is not available")
        self.default_max_new_tokens = default_max_new_tokens
        self.default_temperature = float(default_temperature)
        self.max_prompt_characters = max_prompt_characters
        self._lock = threading.RLock()
        self._closed = False
        self.model, self.tokenizer = load_model(
            self.checkpoint_path, self.tokenizer_path, str(self.device)
        )
        self._checkpoint_sha256 = self._sha256(self.checkpoint_path)
        self._tokenizer_sha256 = self._sha256(self.tokenizer_path)

    @staticmethod
    def _sha256(path: Path) -> str:
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(chunk)
        return digest.hexdigest()

    def health(self) -> dict[str, Any]:
        """Return non-sensitive backend status and explicit research limitations."""
        with self._lock:
            return {
                "backend": "genesis-native-local",
                "loaded": not self._closed,
                "device": str(self.device),
                "architecture": {
                    "vocab_size": self.model.vocab_size,
                    "block_size": self.model.block_size,
                    "parameters": sum(parameter.numel() for parameter in self.model.parameters()),
                },
                "checkpoint_sha256": self._checkpoint_sha256,
                "tokenizer_sha256": self._tokenizer_sha256,
                "safety_status": "not_production_validated",
                "network_access": False,
                "tools_enabled": False,
            }

    def generate(
        self,
        prompt: str,
        *,
        max_new_tokens: int | None = None,
        temperature: float | None = None,
        decoding: Literal["sample", "greedy"] = "sample",
    ) -> RuntimeResult:
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError("prompt must be a non-empty string")
        if "\x00" in prompt:
            raise ValueError("prompt must not contain NUL characters")
        if len(prompt) > self.max_prompt_characters:
            raise ValueError("prompt exceeds max_prompt_characters")
        token_limit = self.default_max_new_tokens if max_new_tokens is None else max_new_tokens
        if not isinstance(token_limit, int) or isinstance(token_limit, bool) or not 1 <= token_limit <= 256:
            raise ValueError("max_new_tokens must be an integer between 1 and 256")
        temp = self.default_temperature if temperature is None else temperature
        if (not isinstance(temp, (int, float)) or isinstance(temp, bool)
                or not math.isfinite(temp) or temp <= 0):
            raise ValueError("temperature must be a finite positive number")
        if decoding not in {"sample", "greedy"}:
            raise ValueError("decoding must be 'sample' or 'greedy'")

        prompt_ids = self.tokenizer.encode(prompt)
        if not prompt_ids:
            raise ValueError("prompt must produce at least one token")
        if len(prompt_ids) > self.model.block_size:
            raise ValueError(
                f"prompt has {len(prompt_ids)} tokens but model block_size is {self.model.block_size}"
            )

        with self._lock:
            if self._closed:
                raise RuntimeError("GENESIS runtime is closed")
            self.model.eval()
            tokens = torch.tensor([prompt_ids], dtype=torch.long, device=self.device)
            started = time.perf_counter()
            generated: list[int] = []
            with torch.inference_mode():
                for _ in range(token_limit):
                    logits, _ = self.model(tokens)
                    next_logits = logits[:, -1, :]
                    if decoding == "greedy":
                        next_token = torch.argmax(next_logits, dim=-1, keepdim=True)
                    else:
                        probabilities = torch.softmax(next_logits / float(temp), dim=-1)
                        next_token = torch.multinomial(probabilities, num_samples=1)
                    generated_id = int(next_token.item())
                    generated.append(generated_id)
                    tokens = torch.cat((tokens, next_token), dim=1)
                    if tokens.size(1) > self.model.block_size:
                        tokens = tokens[:, -self.model.block_size:]
            elapsed = time.perf_counter() - started
            return RuntimeResult(
                text=self.tokenizer.decode(generated),
                prompt_tokens=len(prompt_ids),
                completion_tokens=len(generated),
                elapsed_seconds=elapsed,
                decoding=decoding,
            )

    def close(self) -> None:
        """Release the model and reject subsequent requests."""
        with self._lock:
            if self._closed:
                return
            self.model.to("cpu")
            self._closed = True
