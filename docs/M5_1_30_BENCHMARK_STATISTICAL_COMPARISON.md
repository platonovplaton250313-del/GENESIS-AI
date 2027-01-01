# M5.1.30 — Benchmark Uncertainty & Paired Checkpoint Comparison

Date: 2026-12-29
Package: `genesis-ai-research` 0.1.4
Benchmark implementation: 1.2.0

## Change summary

`genesis_model/independent_benchmark.py` now reports two-sided 95% Wilson score intervals for overall and per-category pass rates, alongside the exact sample sizes. `compare_independent_reports` validates per-case IDs and Boolean outcomes, checks aggregate counts/rates against the underlying cases, and compares checkpoints using paired exact McNemar tests.

The paired comparison is tied to identical case IDs and reports candidate wins/losses, both-pass/both-fail counts, discordant cases and a two-sided exact p-value. It does not choose a checkpoint automatically.

## Interpretation constraints

- The current benchmark is a small, fixed, GENESIS-authored diagnostic suite, not a random representative sample of all user tasks.
- Wilson intervals and exact McNemar p-values are descriptive statistical tools; low sample sizes imply low power.
- Statistical significance on this suite does not establish general intelligence improvement.
- The code benchmark only parses Python syntax and does not execute generated code.

## Verification

- Targeted benchmark suite: 17 tests passed.
- Full suite with `ResourceWarning` treated as errors: 110 passed, 0 failed.
- Python compileall: passed.
- Wheel 0.1.4: built and installed into a disposable target; package version, benchmark version 1.2.0 and `genesis-native` entry-point metadata verified.
- External `lm-evaluation-harness`: not installed; actual discovery and official evaluation remain blocked.

## Model and training status

No training run, optimizer step, production checkpoint or model-weight update occurred. The project contains no retained checkpoint and no approved production training corpus.
