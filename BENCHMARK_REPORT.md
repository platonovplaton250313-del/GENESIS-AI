# GENESIS AI — benchmark status

## GENESIS-owned native suite — M5.1.28

Added `data/benchmark/independent_v1.jsonl` with 12 original fixed cases across:
- math;
- logic;
- language;
- programming syntax;
- instruction following.

Added `data/benchmark/heldout_lm_v1.txt` as a separate original next-token/perplexity test input. It is not in the training manifest and must not be added to training by default.

The runner `genesis_model.independent_benchmark` now records hashes for the task suite, model checkpoint, tokenizer, optional held-out text and training manifest. It measures next-token mean negative log-likelihood and perplexity using overlapping causal windows, with each target scored once. Python outputs are parsed with `ast.parse` and are never executed. The CLI requires a training manifest; the evaluator rejects evaluation files that share a path, byte hash or normalized-document hash with any manifest record. This guard does not detect semantic/paraphrase overlap or an evaluation example embedded inside a larger training document.

### Verification scope

- Eleven benchmark tests pass, including a full benchmark API smoke using a temporary randomly initialized checkpoint and tests for train/evaluation separation, exact-content reuse and normalized duplicate detection.
- The fixture checkpoint and reports are deleted with the test temporary directory. A separate 12-case CLI smoke also passed with a temporary random checkpoint and a temporary training manifest; only pipeline and separation status were retained, not a model-quality score.
- This confirms only the benchmark pipeline and report contract. It is not a GENESIS capability score.
- No retained real checkpoint was present; no real checkpoint benchmark was run.

## External benchmark integration

The optional EleutherAI `lm-evaluation-harness` model backend exposes:
- `loglikelihood`;
- `loglikelihood_rolling`;
- `generate_until`.

GENESIS declares the `genesis-native` entry point under `lm_eval.models`. The upstream README documents external model plugins through that entry-point group. The harness is not installed here, so no external CLI invocation or official task result is claimed.

The current upstream release page shows v0.4.13, while the plugin guide documents newer main-branch functionality. The current pyproject extra uses upstream Git main and is not immutable; a commit pin must be resolved only after approved network access is restored. Upstream documentation shows the `lm_eval.models` group and lazy entry-point plugin resolution. The harness itself remains unavailable here, so actual runtime discovery is unverified.

## Previous native model measurements

The latest two-step smoke training run is a pipeline check on original synthetic text, not a held-out capability benchmark. It is not entered as a model quality baseline. No before/after reasoning, math, coding or factuality improvement is confirmed.

## Reporting policy

Benchmark comparisons require identical model/task suite, dataset version and hashes, tokenizer, runtime fingerprint, deterministic flags, and seed/config evidence. Only a separate held-out set can support improvement claims. Record accuracy/pass@k, perplexity/loss, latency and throughput where meaningful; do not infer general intelligence from one aggregate score.


## Statistical reporting — M5.1.30

- Overall and category pass rates now include sample counts and two-sided 95% Wilson score intervals.
- Report comparison validates unique per-case IDs, Boolean outcomes, the case count, `passed_cases`, and `pass_rate` before comparing models.
- Paired comparisons report both-pass, both-fail, candidate wins/losses, discordant count, and a two-sided exact McNemar p-value relative to the first report.
- A small discordant count has low statistical power. The fixed 12-case suite is not a representative random sample; intervals and p-values are descriptive diagnostics and do not establish general capability gains.
- No real retained checkpoint was available, so this cycle validated the statistical reporting contract through tests, not a model-quality comparison.


## M5.1.30 execution record

- Benchmark implementation version: 1.2.0.
- Tests validate Wilson interval calculations and per-case paired comparison accounting.
- A real model benchmark was not run because no retained checkpoint and no approved training manifest/corpus were found.
- The 12-task suite remains a small project-authored diagnostic. Statistical outputs do not turn it into a broad representative evaluation.

## M5.1.34 compact arithmetic SFT benchmark (research-only)

- 119 held-out exact-answer cases, operands 0–19, group-disjoint split; test cases were not used for optimizer updates.
- Baseline: 0/119. SFT candidate: 8/119 (6.72%). 8 paired wins, 0 losses, 111 both fail; exact two-sided McNemar p=0.0078125 (unadjusted, one fixed comparison).
- Operation results: subtraction 8/40 (20%); addition 0/40; multiplication 0/39.
- Candidate Wilson 95% interval: 3.45%–12.71%. This interval describes only the fixed synthetic suite.
- Independent next-token PPL: 2.3277 baseline -> 12.9102 candidate (5.55× worse). The SFT candidate narrows distribution toward instruction answers at a substantial general LM cost.
- Interpretation: a narrow subtraction-specific gain, not a broad reasoning/math capability claim. No multiple-testing correction; a new untouched suite is required before further tuning.



## M5.1.35 validation-selected SFT and fresh generalization results

- In-domain held-out SFT test (135 examples, operands 275–299): M5.1.34 baseline loss 4.2577994 / PPL 70.6543; M5.1.35 best-validation checkpoint loss 1.8440762 / PPL 6.3223. This only measures supervised assistant-token likelihood on the same narrow synthetic instruction distribution.
- Fresh exact arithmetic suite: 120 cases, 40 per operation; 2,849 prior exact expression triples scanned after SFT data existed; exact overlap 0. Baseline exact 0/120, candidate exact 0/120; paired McNemar p=1.0, 120 both-fail.
- Held-out text PPL on the fresh synthetic text: 482.3995 baseline vs 488.9077 candidate (slightly worse).
- Conclusion: the SFT run fit the in-domain answer distribution, but no general arithmetic accuracy improvement was demonstrated. This is not a standardized mathematics benchmark or a broad reasoning score.
- Full machine-readable results: `artifacts/experiments/m5_1_35_balanced_arithmetic_sft/experiment_report.json`; checkpoint evidence: `artifacts/M5_1_35_CHECKPOINT_AUDIT.json`; final decontamination: `data/experiments/m5_1_35_fresh_generalization/decontamination_report_final_v2.json`.


## M5.1.36 tokenizer/context diagnostic — not a model benchmark

- Character tokenizer: 22-token vocabulary; 120/120 fresh natural-language prompts are OOV.
- Byte-BPE: 384-token vocabulary; 120/120 fresh prompts encode, but prompt length median is 111 tokens (range 89–117). Coverage: 0/120 at context 64 and 120/120 at context 128.
- Parameter-matched V1 shapes: 37,804 vs 37,800 parameters (0.0106% difference), one layer/four heads/block 64.
- No model was trained and no accuracy/loss/benchmark improvement is claimed. Full machine-readable evidence: `artifacts/experiments/m5_1_36_tokenizer_audit/tokenizer_context_comparison.json`.
