"""Optional Hugging Face LightEval adapter for native GENESIS checkpoints.

LightEval is optional. This module imports cleanly without it so that the core
GENESIS package and unit tests remain usable in minimal environments. The
adapter loads only local GENESIS Safetensors/weights-only checkpoints; it never
resolves model IDs, downloads weights, or executes remote model code.

LightEval custom-model API reference:
https://huggingface.co/docs/lighteval/main/evaluating-a-custom-model
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable

import torch
from torch.nn import functional as F

from genesis_model.lm_eval_adapter import GenesisLM

try:  # Optional runtime dependency.
    from lighteval.models.abstract_model import LightevalModel
    from lighteval.models.model_output import ModelResponse
    LIGHTEVAL_AVAILABLE = True
except ImportError:  # Keep the native package importable without LightEval.
    LIGHTEVAL_AVAILABLE = False

    class LightevalModel:  # type: ignore[no-redef]
        """Import-time stub; real evaluation requires the optional package."""

    @dataclass
    class ModelResponse:  # type: ignore[no-redef]
        input: str | list | None = None
        input_tokens: list = field(default_factory=list)
        text: list = field(default_factory=list)
        output_tokens: list = field(default_factory=list)
        text_post_processed: list[str] | None = None
        reasonings: list = field(default_factory=list)
        logprobs: list = field(default_factory=list)
        argmax_logits_eq_gold: list = field(default_factory=list)
        logits: list[list[float]] | None = None
        unconditioned_logprobs: list[float] | None = None
        truncated_tokens_count: int = 0
        padded_tokens_count: int = 0


class _TokenizerProxy:
    """Adapt GENESIS tokenizers to the small interface LightEval expects."""

    def __init__(self, tokenizer: Any, max_length: int):
        self._tokenizer = tokenizer
        self.model_max_length = max_length
        self.vocab_size = tokenizer.vocab_size
        self.eos_token_id = None
        self.pad_token_id = 0
        self.padding_side = "right"

    def encode(self, text: str, add_special_tokens: bool = False, **kwargs: Any) -> list[int]:
        if kwargs:
            raise ValueError(f"Unsupported tokenizer options: {', '.join(sorted(kwargs))}")
        # GENESIS tokenizers currently define no BOS/EOS tokens, so this flag
        # is a safe no-op rather than a reason to break the evaluator contract.
        if not isinstance(add_special_tokens, bool):
            raise TypeError("add_special_tokens must be a boolean")
        return self._tokenizer.encode(text)

    def decode(self, token_ids: Iterable[int], skip_special_tokens: bool = False, **kwargs: Any) -> str:
        if kwargs:
            raise ValueError(f"Unsupported tokenizer options: {', '.join(sorted(kwargs))}")
        # There are no special tokens to remove; accept the standard HF flag.
        if not isinstance(skip_special_tokens, bool):
            raise TypeError("skip_special_tokens must be a boolean")
        if isinstance(token_ids, torch.Tensor):
            token_ids = token_ids.detach().cpu().tolist()
        return self._tokenizer.decode(list(token_ids))

    def batch_decode(
        self, sequences: Iterable[Iterable[int]], skip_special_tokens: bool = False, **kwargs: Any
    ) -> list[str]:
        if kwargs:
            raise ValueError(f"Unsupported tokenizer options: {', '.join(sorted(kwargs))}")
        if not isinstance(skip_special_tokens, bool):
            raise TypeError("skip_special_tokens must be a boolean")
        if isinstance(sequences, torch.Tensor):
            sequences = sequences.detach().cpu().tolist()
        return [self.decode(sequence, skip_special_tokens=skip_special_tokens) for sequence in sequences]


class GenesisLightEvalModel(LightevalModel):
    """Expose local GENESIS checkpoints through LightEval's custom-model API.

    The LightEval custom model loader passes a config and environment config.
    Checkpoint locations are intentionally supplied through environment
    variables so they are not embedded into task YAML or model names:

      GENESIS_CHECKPOINT=/absolute/path/model.safetensors
      GENESIS_TOKENIZER=/absolute/path/tokenizer.json
      GENESIS_DEVICE=cpu  (or cuda when available)

    Current GENESIS tokenizers have no BOS/EOS token. The first token in a
    context-free rolling sequence is therefore not scored, matching GENESIS'
    existing likelihood adapter semantics.
    """

    def __init__(self, config: Any, env_config: Any | None = None):
        if not LIGHTEVAL_AVAILABLE:
            raise RuntimeError(
                "LightEval is not installed. Install the optional 'lighteval' extra "
                "before constructing GenesisLightEvalModel."
            )
        checkpoint = os.environ.get("GENESIS_CHECKPOINT")
        tokenizer_path = os.environ.get("GENESIS_TOKENIZER")
        if not checkpoint or not tokenizer_path:
            raise RuntimeError(
                "Set GENESIS_CHECKPOINT and GENESIS_TOKENIZER to local files before evaluation."
            )
        device = os.environ.get("GENESIS_DEVICE", "cpu")
        max_gen_toks = _positive_env_int("GENESIS_MAX_GEN_TOKS", 128, maximum=2048)
        self._backend = GenesisLM(
            pretrained=checkpoint,
            tokenizer=tokenizer_path,
            device=device,
            batch_size=1,
            max_gen_toks=max_gen_toks,
        )
        self.config = config
        self.env_config = env_config
        system_prompt = getattr(config, "system_prompt", None)
        if system_prompt is not None and not isinstance(system_prompt, str):
            raise TypeError("LightEval system_prompt must be a string when provided")
        self._system_prompt = system_prompt.strip() if system_prompt else None
        self._tokenizer_proxy = _TokenizerProxy(self._backend.tokenizer, self._backend.max_length)
        self._max_gen_toks = max_gen_toks

    @property
    def tokenizer(self):
        return self._tokenizer_proxy

    @property
    def add_special_tokens(self) -> bool:
        return False

    @property
    def max_length(self) -> int:
        return self._backend.max_length

    @property
    def disable_tqdm(self) -> bool:
        return True

    def _query(self, doc: Any) -> str:
        query = getattr(doc, "query", None)
        if not isinstance(query, str):
            raise TypeError("LightEval Doc.query must be a string")
        instruction = getattr(doc, "instruction", None)
        if instruction is not None and not isinstance(instruction, str):
            raise TypeError("LightEval Doc.instruction must be a string when provided")
        parts = [part.strip() for part in (self._system_prompt, instruction, query) if part]
        return "\n".join(parts)

    @staticmethod
    def _reject_multimodal(doc: Any) -> None:
        images = getattr(doc, "images", None)
        if images:
            raise NotImplementedError(
                "This GENESIS checkpoint is text-only; LightEval image inputs are not supported."
            )

    @staticmethod
    def _reject_full_logits(doc: Any) -> None:
        if bool(getattr(doc, "use_logits", False)):
            raise NotImplementedError(
                "GENESIS LightEval backend returns continuation log-probabilities, "
                "not full vocabulary logits"
            )

    @torch.inference_mode()
    def _score_token_details(
        self, token_ids: list[int], start: int, end: int
    ) -> tuple[list[float], list[bool]]:
        """Return one target log-probability and greedy-match flag per token."""
        if not token_ids or start < 1 or end < start or end > len(token_ids):
            raise ValueError("Invalid token scoring range")
        if start == end:
            return [], []

        backend = self._backend
        batch_width = max(1, backend.max_length // 2)
        scores: list[float] = []
        greedy: list[bool] = []
        target_start = start
        while target_start < end:
            target_end = min(end, target_start + batch_width)
            positions = list(range(target_start, target_end))
            contexts = [token_ids[max(0, pos - backend.max_length):pos] for pos in positions]
            lengths = [len(context) for context in contexts]
            if any(length < 1 or length > backend.max_length for length in lengths):
                raise RuntimeError("Invalid causal context length in LightEval scoring batch")
            width = max(lengths)
            rows = [context + [0] * (width - len(context)) for context in contexts]
            inputs = torch.tensor(rows, dtype=torch.long, device=backend.device)
            logits, _ = backend.model(inputs)
            row_indices = torch.arange(len(positions), dtype=torch.long, device=backend.device)
            last_positions = torch.tensor([length - 1 for length in lengths], dtype=torch.long,
                                           device=backend.device)
            targets = torch.tensor([token_ids[pos] for pos in positions], dtype=torch.long,
                                   device=backend.device)
            target_logits = logits[row_indices, last_positions].float()
            logprobs = F.log_softmax(target_logits, dim=-1)
            selected = logprobs.gather(1, targets.unsqueeze(1)).squeeze(1)
            scores.extend(float(value) for value in selected.cpu().tolist())
            greedy.extend(bool(value) for value in target_logits.argmax(dim=-1).eq(targets).cpu().tolist())
            target_start = target_end
        return scores, greedy

    def loglikelihood(self, docs: list[Any]) -> list[ModelResponse]:
        results: list[ModelResponse] = []
        for doc in docs:
            self._reject_multimodal(doc)
            self._reject_full_logits(doc)
            query = self._query(doc)
            choices = getattr(doc, "choices", None)
            if not isinstance(choices, (list, tuple)) or not choices:
                raise ValueError("LightEval loglikelihood requires at least one choice")
            context_ids = self._backend.tok_encode(query)
            choice_ids: list[list[int]] = []
            choice_scores: list[float] = []
            choice_greedy: list[bool] = []
            unconditioned_scores: list[float] | None = None
            unconditioned_query = getattr(doc, "unconditioned_query", None)
            if unconditioned_query is not None and not isinstance(unconditioned_query, str):
                raise TypeError("LightEval Doc.unconditioned_query must be a string when provided")
            if unconditioned_query is not None:
                unconditioned_scores = []
            for choice in choices:
                if not isinstance(choice, str):
                    raise TypeError("LightEval choices must contain strings")
                joined_context, continuation_ids = self._backend._encode_pair(query, choice)
                full_ids = joined_context + continuation_ids
                score_start = max(1, len(joined_context))
                token_scores, token_greedy = self._score_token_details(
                    full_ids, score_start, len(full_ids)
                ) if len(full_ids) > score_start else ([], [])
                choice_ids.append(continuation_ids)
                choice_scores.append(float(sum(token_scores)))
                choice_greedy.append(all(token_greedy))

                if unconditioned_query is not None:
                    unconditioned_context, unconditioned_continuation = self._backend._encode_pair(
                        unconditioned_query, choice
                    )
                    unconditioned_full = unconditioned_context + unconditioned_continuation
                    unconditioned_start = max(1, len(unconditioned_context))
                    unconditioned_tokens, _ = self._score_token_details(
                        unconditioned_full, unconditioned_start, len(unconditioned_full)
                    ) if len(unconditioned_full) > unconditioned_start else ([], [])
                    unconditioned_scores.append(float(sum(unconditioned_tokens)))
            response_fields: dict[str, Any] = {
                "input": query,
                "input_tokens": context_ids,
                "output_tokens": choice_ids,
                "logprobs": choice_scores,
                "argmax_logits_eq_gold": choice_greedy,
            }
            if unconditioned_scores is not None:
                response_fields["unconditioned_logprobs"] = unconditioned_scores
            results.append(ModelResponse(**response_fields))
        return results

    def loglikelihood_rolling(self, docs: list[Any]) -> list[ModelResponse]:
        results: list[ModelResponse] = []
        for doc in docs:
            self._reject_multimodal(doc)
            self._reject_full_logits(doc)
            text = self._query(doc)
            token_ids = self._backend.tok_encode(text)
            scores, _ = self._score_token_details(token_ids, 1, len(token_ids)) if len(token_ids) > 1 else ([], [])
            results.append(ModelResponse(
                input=text,
                input_tokens=token_ids[:-1],
                output_tokens=[token_ids[1:]],
                logprobs=scores,
            ))
        return results

    @torch.inference_mode()
    def greedy_until(self, docs: list[Any]) -> list[ModelResponse]:
        results: list[ModelResponse] = []
        for doc in docs:
            self._reject_multimodal(doc)
            self._reject_full_logits(doc)
            prompt = self._query(doc)
            prompt_ids = self._backend.tok_encode(prompt)
            if not prompt_ids:
                raise ValueError("GENESIS greedy generation requires a non-empty prompt")
            requested = getattr(doc, "generation_size", None)
            max_new_tokens = self._max_gen_toks if requested is None else requested
            if type(max_new_tokens) is not int or not 0 <= max_new_tokens <= self._max_gen_toks:
                raise ValueError(f"generation_size must be between 0 and {self._max_gen_toks}")
            if getattr(doc, "num_samples", 1) != 1:
                raise NotImplementedError("GENESIS LightEval backend currently supports one greedy sample")
            if getattr(doc, "generation_grammar", None) is not None:
                raise NotImplementedError("GENESIS LightEval backend does not support grammar constraints")

            stop_sequences = getattr(doc, "stop_sequences", None) or []
            if any(not isinstance(stop, str) for stop in stop_sequences):
                raise TypeError("stop_sequences must contain strings")
            generated: list[int] = []
            all_ids = list(prompt_ids)
            for _ in range(max_new_tokens):
                context = all_ids[-self.max_length:]
                inputs = torch.tensor([context], dtype=torch.long, device=self._backend.device)
                logits, _ = self._backend.model(inputs)
                next_id = int(logits[0, -1].argmax(dim=-1).item())
                generated.append(next_id)
                all_ids.append(next_id)
                decoded = self._backend.tok_decode(generated)
                stop_positions = [decoded.find(stop) for stop in stop_sequences
                                  if stop and decoded.find(stop) >= 0]
                if stop_positions:
                    break
            generated_text = self._backend.tok_decode(generated)
            if stop_sequences:
                positions = [generated_text.find(stop) for stop in stop_sequences
                             if stop and generated_text.find(stop) >= 0]
                if positions:
                    generated_text = generated_text[:min(positions)]
            results.append(ModelResponse(
                input=prompt,
                input_tokens=prompt_ids,
                text=[generated_text],
                output_tokens=[generated],
            ))
        return results


def _positive_env_int(name: str, default: int, *, maximum: int) -> int:
    raw = os.environ.get(name)
    if raw is None:
        return default
    try:
        value = int(raw)
    except ValueError as exc:
        raise ValueError(f"{name} must be an integer") from exc
    if not 0 <= value <= maximum:
        raise ValueError(f"{name} must be between 0 and {maximum}")
    return value
