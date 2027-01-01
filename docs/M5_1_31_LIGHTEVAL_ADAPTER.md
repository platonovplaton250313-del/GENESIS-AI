# M5.1.31-B — LightEval v0.13.0 adapter contract hardening

## Implemented

- Added `Doc.unconditioned_query` handling to `GenesisLightEvalModel.loglikelihood`; the resulting per-choice scores are returned in `ModelResponse.unconditioned_logprobs` for PMI-style evaluation.
- Explicitly reject `Doc.use_logits=True` in `loglikelihood`, `loglikelihood_rolling` and `greedy_until`. The adapter returns token/continuation log-probabilities, not full vocabulary logits.
- Added preflight schema checks for `Doc.unconditioned_query`, `Doc.use_logits` and `ModelResponse.unconditioned_logprobs`.
- Preserved text-only model scope, local-only checkpoint loading, generation budget limits, stop sequences, and dynamic loading by the v0.13.0 custom-model file mechanism.

## Upstream compatibility evidence

The adapter was compared with the official tagged LightEval v0.13.0 source and version-specific docs. `LightevalModel` defines three abstract methods and three abstract properties; `Doc` declares `query`, `choices`, `unconditioned_query`, `use_logits`, `generation_size`, `stop_sequences` and `generation_grammar`; `ModelResponse` declares `logprobs`, `unconditioned_logprobs`, `argmax_logits_eq_gold`, token fields and optional `logits`. The custom CLI syntax is `lighteval custom <model_name> <model_definition_file_path> <tasks>`.

## Verification

- Targeted LightEval adapter/preflight tests: 16 passed.
- Full suite: 126 passed, 0 failed.
- `python -m compileall -q genesis_model tests`: passed.
- Real external preflight: `blocked`; LightEval 0.13.0 is not installed.
- No external LightEval task was run.

## Limitations

- The current tokenizer has no BOS token; unconditioned empty-context likelihood cannot score the first token.
- Raw full vocabulary logits are not exposed; requests using `use_logits=True` are rejected.
- The adapter does not support image inputs, grammar-constrained decoding or multiple generation samples.
- No production checkpoint or approved production training corpus is present. No training was run and no model weights changed.
