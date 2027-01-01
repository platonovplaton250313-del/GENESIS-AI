# M5.1.26 — lm-evaluation-harness Native GENESIS Adapter

**Status:** adapter implemented; external harness execution pending.

## Why this integration

The EleutherAI project supports model backends through the `lm_eval.models` entry-point group and an `LM` interface with `loglikelihood`, `loglikelihood_rolling` and `generate_until`. This lets GENESIS expose its own native model to a widely used evaluation harness without replacing its architecture.

## Changes

- Added `genesis_model/lm_eval_adapter.py`, registered as `genesis-native`.
- Added `pyproject.toml` with an optional `evaluation` extra sourced from the upstream Git repository because the documented plug-in entry-point capability is present on current upstream main; consumers should pin the resolved Git commit in a lockfile.
- Adapter loads local GENESIS checkpoint/tokenizer paths only; no model downloads or remote code are allowed.
- Implements conditional likelihood, rolling likelihood and stop-string generation for V1/V2 models.
- Supports basic greedy generation and optional temperature/top-k/top-p sampling; rejects unknown generation options rather than silently ignoring them.
- Records that the current tokenizers do not define BOS/EOS token IDs. Empty-context scoring cannot score the first token; generation rejects empty prompts rather than fabricating a special token.
- Adapter is single-request (`batch_size=1`); chat templates, multimodal inputs and distributed evaluation are not implemented.

## Verification

- Eight isolated adapter tests passed. They cover scoring, empty-context behavior, rolling likelihood over text longer than context, stop-string generation, rejection of unsupported arguments, optional-import behavior and the package entry-point declaration.
- Full suite: 79 tests passed.
- `python -m compileall -q genesis_model tests`: passed.
- `pip wheel --no-deps --no-build-isolation .`: built `genesis_ai_research-0.1.0-py3-none-any.whl` successfully.

## Not yet verified

`lm_eval` is not installed in the current environment. No `lm-eval` CLI run, task benchmark, dataset download or external result was executed. This milestone is a local adapter and packaging integration, not an external benchmark result.
