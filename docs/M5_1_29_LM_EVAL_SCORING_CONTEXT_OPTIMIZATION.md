# M5.1.29 — lm-evaluation-harness Adapter Scoring Correctness & Batching

## Change

`genesis_model/lm_eval_adapter.py::_score_token_range` now batches target-token scoring while preserving the maximum available causal context for each target.

For every target token, its row contains the preceding token context, capped at `max_length`. Rows are right-padded to the longest context in that batch; logits are gathered at each row's last valid context position. The GENESIS V1 and V2 implementations use causal attention, so later right-padding positions cannot influence the selected prior logits.

The previous implementation shared one long context across multiple target positions in a block. Earlier targets in those blocks could receive less context than was available. The new implementation gives every target the same rolling context it would receive from individual per-token scoring.

## Verification

- Targeted adapter suite: 10 tests passed.
- Added parity checks against per-token reference scoring for both GENESIS V1 and V2.
- Added exact token-count, greedy-match, and batched-forward-count checks.
- Full suite: 104 passed, 0 failed (`python -W error::ResourceWarning -m unittest discover -s tests -v`).
- `python -m compileall -q genesis_model tests`: passed.

## Scope

- This is an evaluation adapter correctness/performance-structure improvement, not a model-weight update.
- No model training, optimizer steps, checkpoint creation, or capability gain occurred.
- No external `lm-eval` package was installed and no upstream evaluator task was executed; the external runtime gate remains blocked by unavailable package-host DNS.
- Batching reduces Python scalar operations and repeated `.item()` device synchronizations. No wall-clock speedup is claimed; target hardware benchmarking is still required.
