# M5.1.28 — External Evaluation Runtime & Native Benchmark Suite

**Status:** partially complete. The GENESIS-owned native suite and its end-to-end fixture pipeline are implemented and tested. External `lm-evaluation-harness` installation/discovery remains blocked by DNS.

## What changed

- Extended `genesis_model/independent_benchmark.py` to benchmark `instruction` alongside math, logic, language and programming.
- Added separate held-out next-token negative log-likelihood/perplexity scoring. It uses bounded causal windows and scores each target token once.
- The report binds the task-suite SHA-256, checkpoint SHA-256, tokenizer SHA-256 and (when supplied) held-out LM-text SHA-256.
- Report comparisons reject mismatched held-out text hashes.
- Python code scoring uses `ast.parse` only; generated source is never executed.
- Added an original 12-case suite at `data/benchmark/independent_v1.jsonl` and a separate original held-out text file at `data/benchmark/heldout_lm_v1.txt`. Both are evaluation-only and are not part of any training manifest.
- Added end-to-end tests that construct a temporary random GENESIS checkpoint, run generation + perplexity, and validate report integrity. The temporary model is deleted at test teardown.

## Verification

- Baseline reconstructed suite before changes: 85 tests passed.
- New benchmark tests: 6 tests passed.
- Full suite after changes: 91 tests passed, 0 failed.
- `python -m compileall -q genesis_model tests`: passed.
- End-to-end benchmark API smoke: passed with a temporary random fixture checkpoint and fixture task file.

## External harness research

- EleutherAI `lm-evaluation-harness` source is MIT licensed.
- Current upstream main documents external plugins via `lm_eval.models` entry points and the `@register_model` decorator. GENESIS already declares `genesis-native` in this group.
- The latest tagged release page still shows v0.4.13 (2026-08-31); current main's metadata identifies a development version, while the plugin guide documents newer entry-point discovery. Do not silently treat the moving main branch as a released, pinned integration.
- `lm_eval` is not installed. `git ls-remote` and `pip index versions lm-eval` both failed because the execution environment cannot resolve `github.com` or PyPI. No external CLI run or official task was executed.

## Explicit non-results

- No real retained GENESIS checkpoint was available, so no model accuracy or real perplexity baseline was produced.
- The 12 benchmark prompts are a small GENESIS-authored engineering suite, not a standardized academic benchmark.
- The synthetic fixture end-to-end run validates only the evaluator pipeline; it is not a capability result.
- No model training, optimizer step or model-weight update occurred.

## Next

Restore approved network/package-mirror access, resolve an immutable upstream `lm-evaluation-harness` commit that contains the documented plugin API, install it in a disposable environment, and verify `genesis-native` entry-point discovery. Then evaluate a real approved checkpoint on the fixed suite and a separately governed held-out language-modeling corpus.
