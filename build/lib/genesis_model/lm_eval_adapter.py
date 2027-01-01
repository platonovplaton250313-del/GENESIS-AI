"""Optional EleutherAI lm-evaluation-harness backend for native GENESIS models.

The adapter intentionally depends only on the harness' small LM interface when
that optional package is installed. GENESIS remains the model implementation;
this module only exposes its local checkpoint/tokenizer through a standard eval
contract. GENESIS tokenizers have no BOS/EOS token, so rolling likelihood skips
only the first token of an otherwise unconditioned string and records that
limitation in ``model_info``.
"""
from __future__ import annotations

import hashlib
import math
from pathlib import Path
from typing import Any, Iterable

import torch
from torch.nn import functional as F

from .inference import load_model

try:  # Optional integration: core GENESIS does not require lm-eval.
    from lm_eval.api.model import LM as _HarnessLM
    from lm_eval.api.registry import register_model as _register_model
    HARNESS_AVAILABLE = True
except ImportError:  # Keep local imports and unit tests functional without lm-eval.
    HARNESS_AVAILABLE = False

    class _HarnessLM:  # type: ignore[no-redef]
        def __init__(self) -> None:
            self.cache_hook = None

    def _register_model(*names: str):
        def decorate(cls):
            return cls
        return decorate


def _finite_number(value: Any, label: str, *, minimum: float | None = None,
                   maximum: float | None = None) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{label} must be a finite number")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{label} must be a finite number")
    if minimum is not None and result < minimum:
        raise ValueError(f"{label} must be >= {minimum}")
    if maximum is not None and result > maximum:
        raise ValueError(f"{label} must be <= {maximum}")
    return result


def _stop_text(text: str, stops: Iterable[str]) -> str:
    positions = [text.find(stop) for stop in stops if stop and text.find(stop) >= 0]
    return text[:min(positions)] if positions else text


@_register_model("genesis-native")
class GenesisLM(_HarnessLM):
    """Evaluate a native GENESIS checkpoint with lm-evaluation-harness.

    Parameters match the harness' ``--model_args`` convention:
    ``pretrained=/path/model.safetensors,tokenizer=/path/tokenizer.json``.
    Only local checkpoint files are accepted; no model downloads or remote code
    execution are performed.
    """

    def __init__(
        self,
        pretrained: str,
        tokenizer: str,
        device: str = "cpu",
        batch_size: int = 1,
        max_length: int | None = None,
        max_gen_toks: int = 128,
        **kwargs: Any,
    ) -> None:
        super().__init__()
        if kwargs:
            unsupported = ", ".join(sorted(kwargs))
            raise ValueError(f"Unsupported GENESIS lm-eval model arguments: {unsupported}")
        checkpoint_path = Path(pretrained).expanduser()
        tokenizer_path = Path(tokenizer).expanduser()
        for path, label in ((checkpoint_path, "checkpoint"), (tokenizer_path, "tokenizer")):
            if path.is_symlink() or not path.is_file():
                raise FileNotFoundError(f"GENESIS {label} must be a local regular file")
        if type(batch_size) is not int or batch_size != 1:
            raise ValueError("this GENESIS backend is single-request; batch_size must be 1")
        if type(max_gen_toks) is not int or not 0 <= max_gen_toks <= 2048:
            raise ValueError("max_gen_toks must be an integer between 0 and 2048")

        self.model, self.tokenizer = load_model(checkpoint_path, tokenizer_path, device)
        self._device = torch.device(device)
        self.checkpoint_format = checkpoint_path.suffix.lower().lstrip(".")
        self._tokenizer_path = tokenizer_path
        model_context = getattr(self.model, "block_size", None)
        if type(model_context) is not int or model_context < 2:
            raise ValueError("Loaded GENESIS model has no valid block_size")
        if max_length is None:
            max_length = model_context
        if type(max_length) is not int or not 2 <= max_length <= model_context:
            raise ValueError(f"max_length must be between 2 and model block_size ({model_context})")

        self._batch_size = batch_size
        self._max_length = max_length
        self.max_gen_toks = max_gen_toks
        self.model.eval()
        self._rank = 0
        self._world_size = 1

    @property
    def device(self) -> torch.device:
        return self._device

    @property
    def batch_size(self) -> int:
        return self._batch_size

    @property
    def max_length(self) -> int:
        return self._max_length

    @property
    def tokenizer_name(self) -> str:
        digest = hashlib.sha256(self._tokenizer_path.read_bytes()).hexdigest()
        return f"genesis-{type(self.tokenizer).__name__}-{digest[:16]}"

    @property
    def eot_token_id(self) -> None:
        # The current native GENESIS tokenizer has no dedicated EOS/BOS token.
        return None

    def tok_encode(self, text: str, add_special_tokens: bool | None = None,
                   **kwargs: Any) -> list[int]:
        if kwargs:
            raise ValueError(f"Unsupported tokenizer options: {', '.join(sorted(kwargs))}")
        if not isinstance(text, str):
            raise TypeError("text must be a string")
        return self.tokenizer.encode(text)

    def tok_decode(self, token_ids: list[int]) -> str:
        return self.tokenizer.decode(list(token_ids))

    @torch.inference_mode()
    def _score_token_range(self, token_ids: list[int], start: int, end: int) -> tuple[float, bool, int]:
        """Score target positions [start, end), each with maximal causal context.

        Targets are grouped into small batches. Each row contains exactly the
        preceding context available to that target (up to ``max_length``), with
        right padding to the longest context in the batch. Because GENESIS is
        causal, later right-padding tokens cannot affect the last valid logit.
        Every target is scored once and receives the same context it would get
        from an individual rolling-window request.
        """
        if not token_ids or start < 1 or end < start or end > len(token_ids):
            raise ValueError("Invalid token scoring range")
        if start == end:
            return 0.0, True, 0

        total_logprob = 0.0
        all_greedy = True
        scored = 0
        batch_width = max(1, self.max_length // 2)
        target_start = start
        while target_start < end:
            target_end = min(end, target_start + batch_width)
            positions = list(range(target_start, target_end))
            contexts = [token_ids[max(0, pos - self.max_length):pos] for pos in positions]
            context_lengths = [len(context) for context in contexts]
            if any(length < 1 or length > self.max_length for length in context_lengths):
                raise RuntimeError("Invalid causal context length in scoring batch")
            padded_width = max(context_lengths)
            padded = [context + [0] * (padded_width - len(context)) for context in contexts]
            inputs = torch.tensor(padded, dtype=torch.long, device=self.device)
            logits, _ = self.model(inputs)

            row_indices = torch.arange(len(positions), dtype=torch.long, device=self.device)
            last_positions = torch.tensor(
                [length - 1 for length in context_lengths], dtype=torch.long, device=self.device
            )
            target_ids = torch.tensor(
                [token_ids[pos] for pos in positions], dtype=torch.long, device=self.device
            )
            # Select each row's last valid causal logit. Right-padding is
            # strictly after that position and is masked by the causal model.
            target_logits = logits[row_indices, last_positions].float()
            target_logprobs = F.log_softmax(target_logits, dim=-1)
            selected = target_logprobs.gather(1, target_ids.unsqueeze(1)).squeeze(1)
            total_logprob += float(selected.sum().item())
            all_greedy = all_greedy and bool(
                target_logits.argmax(dim=-1).eq(target_ids).all().item()
            )
            scored += len(positions)
            target_start = target_end
        return total_logprob, all_greedy, scored

    def _encode_pair(self, context: str, continuation: str) -> tuple[list[int], list[int]]:
        # Match the harness causal-tokenizer convention: encode the joined text,
        # then split at the context token count so BPE merges across the boundary
        # are represented exactly as they occur in the full prompt.
        trailing_spaces = len(context) - len(context.rstrip())
        if trailing_spaces:
            continuation = context[-trailing_spaces:] + continuation
            context = context[:-trailing_spaces]
        if not context:
            return [], self.tok_encode(continuation)
        whole = self.tok_encode(context + continuation)
        context_ids = self.tok_encode(context)
        return context_ids, whole[len(context_ids):]

    def loglikelihood(self, requests: list[Any], disable_tqdm: bool = False) -> list[tuple[float, bool]]:
        results: list[tuple[float, bool]] = []
        for request in requests:
            context, continuation = request.args
            context_ids, continuation_ids = self._encode_pair(context, continuation)
            if not continuation_ids:
                results.append((0.0, True))
                continue
            full_ids = context_ids + continuation_ids
            # Without a BOS token the first token of an empty-context request
            # has no conditioning state and cannot be scored faithfully.
            first_target = max(1, len(context_ids))
            score, greedy, count = self._score_token_range(full_ids, first_target, len(full_ids))
            results.append((score, greedy if count else False))
        return results

    def loglikelihood_rolling(self, requests: list[Any], disable_tqdm: bool = False) -> list[float]:
        results: list[float] = []
        for request in requests:
            (text,) = request.args
            token_ids = self.tok_encode(text)
            if len(token_ids) < 2:
                results.append(0.0)
                continue
            score, _, _ = self._score_token_range(token_ids, 1, len(token_ids))
            results.append(score)
        return results

    @torch.inference_mode()
    def _generate_one(self, prompt: str, gen_kwargs: dict[str, Any]) -> str:
        if not isinstance(gen_kwargs, dict):
            raise ValueError("Generation arguments must be a dictionary")
        allowed = {"until", "max_gen_toks", "temperature", "do_sample", "top_k", "top_p"}
        unknown = set(gen_kwargs) - allowed
        if unknown:
            raise ValueError("Unsupported generation arguments: " + ", ".join(sorted(unknown)))
        prompt_ids = self.tok_encode(prompt)
        if not prompt_ids:
            raise ValueError("GENESIS cannot generate from an empty prompt: no BOS token exists")

        max_new = gen_kwargs.get("max_gen_toks", self.max_gen_toks)
        if type(max_new) is not int or not 0 <= max_new <= 2048:
            raise ValueError("max_gen_toks must be an integer between 0 and 2048")
        temperature = _finite_number(gen_kwargs.get("temperature", 1.0), "temperature", minimum=0.0)
        do_sample = gen_kwargs.get("do_sample", False)
        if type(do_sample) is not bool:
            raise ValueError("do_sample must be a boolean")
        if do_sample and temperature <= 0:
            raise ValueError("temperature must be > 0 when do_sample is enabled")
        top_k = gen_kwargs.get("top_k")
        if top_k is not None and (type(top_k) is not int or top_k < 1):
            raise ValueError("top_k must be a positive integer")
        top_p = _finite_number(gen_kwargs.get("top_p", 1.0), "top_p", minimum=0.0, maximum=1.0)
        if do_sample and top_p <= 0:
            raise ValueError("top_p must be > 0 when sampling is enabled")
        stops = gen_kwargs.get("until", [])
        if isinstance(stops, str):
            stops = [stops]
        if not isinstance(stops, (list, tuple)) or any(not isinstance(item, str) for item in stops):
            raise ValueError("until must be a string or a sequence of strings")

        generated = list(prompt_ids)
        for _ in range(max_new):
            context = generated[-self.max_length:]
            inputs = torch.tensor([context], dtype=torch.long, device=self.device)
            logits, _ = self.model(inputs)
            next_logits = logits[0, -1].float()
            if do_sample:
                next_logits = next_logits / temperature
                if top_k is not None and top_k < next_logits.numel():
                    threshold = torch.topk(next_logits, top_k).values[-1]
                    next_logits = next_logits.masked_fill(next_logits < threshold, float("-inf"))
                probabilities = F.softmax(next_logits, dim=-1)
                if top_p < 1.0:
                    sorted_probs, sorted_indices = torch.sort(probabilities, descending=True)
                    cumulative = torch.cumsum(sorted_probs, dim=-1)
                    remove = cumulative - sorted_probs >= top_p
                    sorted_probs[remove] = 0
                    sorted_probs = sorted_probs / sorted_probs.sum()
                    token_id = int(sorted_indices[torch.multinomial(sorted_probs, 1)].item())
                else:
                    token_id = int(torch.multinomial(probabilities, 1).item())
            else:
                token_id = int(torch.argmax(next_logits).item())
            generated.append(token_id)
            decoded = self.tok_decode(generated[len(prompt_ids):])
            if any(stop and stop in decoded for stop in stops):
                break

        return _stop_text(self.tok_decode(generated[len(prompt_ids):]), stops)

    def generate_until(self, requests: list[Any], disable_tqdm: bool = False) -> list[str]:
        return [self._generate_one(prompt, kwargs) for prompt, kwargs in (r.args for r in requests)]

    def model_info(self) -> dict[str, Any]:
        return {
            "model_id": "genesis-native",
            "checkpoint_format": self.checkpoint_format,
            "architecture": type(self.model).__name__,
            "tokenizer": type(self.tokenizer).__name__,
            "max_length": self.max_length,
            "batch_size": self.batch_size,
            "has_bos_token": False,
            "has_eos_token": False,
            "empty_context_first_token_scored": False,
            "harness_available_at_import": HARNESS_AVAILABLE,
        }
