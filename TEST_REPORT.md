# GENESIS AI — Test Report

**Workspace:** selected reconstructed source bundle; not the full canonical application checkout.

## Final verification — 2026-12-29 (M5.1.28-C)

- Python: 3.13.5
- PyTorch: 2.10.0+cpu; CUDA unavailable (0 devices).
- Command: `python -m compileall -q genesis_model tests` — passed, exit code 0.
- Command: `python -W error::ResourceWarning -m unittest discover -s tests -v` — **102 passed, 0 failed**, exit code 0.
- New tests in `tests/test_independent_benchmark.py`: 11 total; this cycle added five tests for manifest-backed separation, copied content, normalized duplicates and fail-closed comparison and different-training-manifest comparison rejection.
- Native benchmark CLI help: `python -m genesis_model.independent_benchmark --help` — passed; `--training-manifest` is required.
- CLI end-to-end smoke: 12 cases completed with a temporary random GENESIS V1 checkpoint and temporary synthetic training manifest; separation passed and 389 held-out tokens were scored. Temporary checkpoint, manifest and report were deleted; no model-quality score was retained.
- Wheel build: passed; `genesis_ai_research-0.1.1-py3-none-any.whl`, 126288 bytes, SHA-256 `a2de238ac6c04069ad8eaa15780955bdcac454d65fb1a103ca474b273ffb9a72`.
- Wheel CRC: passed; package installed into a temporary target, `genesis_model.__version__ == 0.1.1`, benchmark version 1.1.0, and `lm_eval.models` entry-point metadata `genesis-native` verified. External `lm_eval` package discovery remains unverified because the harness is not installed.

## Scope limitations

- `lm_eval` is not installed; no external harness CLI, plugin discovery, official task or external benchmark was executed.
- `faiss` is not installed; only the NumPy semantic-memory backend is tested.
- No live Claude/OpenAI request; credentials are absent.
- No CUDA test; environment has CPU-only PyTorch.
- The benchmark integration test uses temporary random weights and validates the evaluator pipeline only. It is not a capability score.
- Train/evaluation separation checks catch exact path, raw hash and preprocessing-normalized document hash reuse only; they do not prove semantic decontamination.
- No retained production checkpoint, approved production dataset, production pretraining/SFT/distillation run or measured capability gain exists in this snapshot.
- The selected reconstructed snapshot is not the complete canonical GENESIS application.

Detailed logs: `artifacts/unit_test_output_m5_1_28c.txt`, `artifacts/compileall_output.txt`, and `artifacts/native_benchmark_help.txt`.


## Final verification — 2026-12-29 (M5.1.28-B immutable evaluator pin)

- Baseline before M5.1.28-B changes: 96 tests passed, 0 failed.
- New tests: `tests/test_lm_eval_preflight.py` — 6 passed. The fake harness case tests preflight logic only; it is not external lm-eval runtime verification.
- Full suite after changes: **102 passed, 0 failed** (`python -m unittest discover -s tests -v`).
- `python -m compileall -q genesis_model tests`: passed.
- Immutable upstream pin: `9da15d3c8b63e9558c30623c84eded26d27d6fb2` (upstream `lm_eval` `0.4.14.dev0`, MIT); the `lm_eval.models` entry-point discovery and required `LM` API were reviewed at this exact commit.
- Actual `python -m genesis_model.lm_eval_preflight --output artifacts/M5_1_28B_PREFLIGHT.json`: **blocked**, exit code 2 because `lm-eval` is not installed. DNS to GitHub and PyPI failed in the container; no external CLI or task run is claimed.
- Wheel `genesis_ai_research-0.1.2-py3-none-any.whl`: build passed, 128641 bytes, SHA-256 `a3a694ad12dbe7e3d68e43dff9d40b7c68cef0faf99535e8ed23d297b9d8a6ff`; CRC passed; temporary install verified import version and `lm_eval.models` entry-point metadata.
- No production checkpoint, approved corpus, live teacher response, training run, optimizer step or model-weight update was created.


## Final verification — M5.1.29 scoring correction (2026-12-29)

- `python -W error::ResourceWarning -m unittest discover -s tests -v`: **104 passed, 0 failed**.
- `python -m compileall -q genesis_model tests`: passed.
- Added reference parity checks for maximal-context likelihood scoring in GENESIS V1 and V2.
- Real external `lm-eval` runtime remains blocked (package not installed; network DNS unavailable). Shim tests validate only local preflight behavior.
- No model training, optimizer steps, retained checkpoints or weight updates occurred.

- Wheel `genesis_ai_research-0.1.3-py3-none-any.whl` built successfully and installed without dependencies into a disposable target. Package import version, distribution metadata version, and `lm_eval.models:genesis-native` entry-point metadata were verified. This is package metadata validation, not external harness discovery.


## M5.1.30 verification

See `artifacts/unit_test_output_m5_1_30.txt`, `artifacts/compileall_output_m5_1_30.txt`, `artifacts/package_build_m5_1_30_output.txt`, and `artifacts/package_install_check_m5_1_30.json` for commands and captured results.


## Final verification — M5.1.30 (2026-12-29)

- `PYTHONWARNINGS=error::ResourceWarning python -m unittest discover -s tests -v`: **110 passed, 0 failed**.
- `python -m compileall -q genesis_model tests`: passed.
- Targeted benchmark test module: 17 passed.
- Built wheel `genesis_ai_research-0.1.4-py3-none-any.whl`: 131005 bytes, SHA-256 `762f90bdbd8c453b07f8f759aa329bc8597c03e65f3626a83538a0e0f468bb1e`.
- Installed the wheel into a disposable target and confirmed import version 0.1.4, distribution version 0.1.4, benchmark version 1.2.0 and `lm_eval.models` entry-point metadata for `genesis-native`. This does not prove external `lm_eval` discovery.
- Actual `lm-eval` preflight: blocked; package is not installed. No external harness CLI, model registration, or official task was executed.
- No model training, optimizer steps, production checkpoint creation, or model-weight changes occurred.

- Final wheel verification (M5.1.30): 131005 bytes, SHA-256 `762f90bdbd8c453b07f8f759aa329bc8597c03e65f3626a83538a0e0f468bb1e`; installed to a disposable target and confirmed package version 0.1.4, benchmark version 1.2.0 and `genesis-native` entry-point metadata.


## M5.1.31-B verification — LightEval custom adapter hardening

- Command: `PYTHONWARNINGS=error::ResourceWarning python -m unittest discover -s tests -v`
- Result: **126 passed, 0 failed**. Full captured output: `artifacts/unit_test_output_m5_1_31.txt`.
- Targeted adapter/preflight tests: **16 passed**.
- `python -m compileall -q genesis_model tests`: passed; see `artifacts/compileall_output_m5_1_31.txt`.
- Wheel: `genesis_ai_research-0.1.7-py3-none-any.whl`, 138358 bytes, SHA-256 `85878a8fd68775698c387a7e885c8e5683a3ca97f9f941f51ba7c6465a8655d5`. Installed into a disposable target and confirmed import/distribution version 0.1.7, `lm_eval.models` entry-point metadata, and the optional extra requirement `lighteval==0.13.0`.
- Real LightEval preflight: **blocked** because `lighteval==0.13.0` is not installed; no external CLI/model loader/task was run. Output: `artifacts/M5_1_31_LIGHTEVAL_PREFLIGHT.json`.
- No training was performed; no production checkpoint was created or modified.


## Archive and recovery integrity verification

- Repacked the selected reconstructed project and its wheelhouse into `GENESIS_AI_M5_1_31_20261229.zip`.
- `ZipFile.testzip()` returned no corrupt entry.
- The project SHA-256 manifest was checked after extraction: every listed file matched its recorded size and SHA-256.
- Full unittest discovery from the extracted archive: **126 passed, 0 failed**.
- Archive check details: `artifacts/M5_1_31_ARCHIVE_CHECK.json`.

## M5.1.34 final verification

- `PYTHONWARNINGS=error::ResourceWarning python -m unittest discover -s tests -v`: **141 passed, 0 failed**.
- `python -m compileall -q genesis_model experiments tests`: passed.
- Added five SFT windowing tests, including actual short-instruction preparation/right padding and final-window inclusion.
- Added two benchmark-separation tests for allowing an explicit held-out test split and rejecting validation overlap.
- A real local experiment trained GENESIS V1 for 1,600 total optimizer steps and created a Safetensors SFT checkpoint; the benchmark evaluated 119 held-out synthetic arithmetic cases.
- External LightEval and lm-evaluation-harness were not installed or executed.

## M5.1.34 package verification

- Built `genesis_ai_research-0.1.9-py3-none-any.whl` using `pip wheel --no-deps --no-build-isolation`: 139462 bytes, SHA-256 `80a1193421896c248a28d295ae988a545e986f4fddfec7be86a5fbf6ee686f2c`.
- Installed the wheel into a disposable target with no dependency installation; import version and distribution version are both 0.1.9.
- Verified metadata entry point `lm_eval.models:genesis-native`. This does not prove that the absent external `lm_eval` runtime can discover or execute the plugin.
- Safetensors checkpoint and paired `.pt` model state were loaded and all 19 tensors compared equal.



## M5.1.35 final verification — 2026-12-29

- Command: `PYTHONWARNINGS=error::ResourceWarning python -m unittest discover -s tests -v` — **150 passed, 0 failed**.
- New integrity tests: 4 passed (`tests/test_m5_1_35_integrity.py`), covering post-training decontamination, split uniqueness/balance/context fit, best checkpoint hashes/tensor parity and honest generalization result records.
- Existing best-checkpoint suite: 5 passed; includes test-split independence, validation minimum selection, resume preservation and tamper rejection.
- `python -m compileall -q genesis_model experiments tests` — passed.
- Wheel `genesis_ai_research-0.1.10-py3-none-any.whl`: 141609 bytes; SHA-256 `c8417182b2370586bbc43332935ef82b4782e624c9d61580a2480cb414d5302f`.
- Installed the wheel into disposable target `/tmp/genesis_ai_install_0_1_10` using `--no-deps --no-index`; import/distribution version 0.1.10 and `lm_eval.models:genesis-native` entry-point metadata verified. `lighteval` and `lm_eval` runtimes remain absent, so no external task was run.
- Checkpoint verification: best-validation `.pt` and Safetensors states match tensor-for-tensor (19 tensors, 23,840 parameters); hash-bound best record references validation SHA and step250.
- Final arithmetic decontamination: 2,849 previously observed exact expression triples; 120 evaluation triples; 0 overlap. This is exact-form decontamination only, not semantic decontamination.
- No production training, production checkpoint promotion or live teacher API calls occurred.


## M5.1.36 verification (2026-12-29)

- Baseline before M5.1.36 changes: **150 passed, 0 failed**.
- New targeted tests: `python -m unittest tests.test_tokenizer_diagnostics -v` — **3 passed, 0 failed**.
- `python -m compileall -q genesis_model experiments tests` — passed after implementation.
- The CLI `python experiments/run_m5_1_36_tokenizer_audit.py` executed successfully and wrote tokenizer artifacts and a JSON report.
- The first CLI invocation exposed direct-script import-path handling; fixed by adding the project root to `sys.path`. The next run exposed the fresh-evaluation JSONL schema difference; the loader now supports both `{messages:[...]}` and `{prompt, expected}` formats. A later test exposed false character context coverage for OOV prompts; accounting was corrected to mark unencodable prompts as not covered.
- Full post-change suite: **153 passed, 0 failed** with `ResourceWarning` treated as an error; `compileall` passed.
- Wheel `genesis_ai_research-0.1.11-py3-none-any.whl`: 144874 bytes; SHA-256 `c0af2c9eca403a342fcb30f7e81cf127c2177c6de415cf0837bde0c31e511263`.
- Disposable target installation passed with `--no-deps --no-index`; module/distribution version 0.1.11, tokenizer diagnostics import and `genesis-native` entry-point metadata verified. This is not a real external `lm_eval` runtime test.
- Machine-readable status: `artifacts/M5_1_36_STATUS.json`; package evidence: `artifacts/package_build_m5_1_36.json`.
- No training or weight changes occurred.

- Final release ZIP was extracted into a clean verification directory. SHA-256 manifest: **325/325 files verified, 0 mismatches**. Full suite from extracted archive: **153 passed, 0 failed** with `ResourceWarning` treated as an error. `compileall` from extracted archive passed. Test output: `artifacts/unit_test_output_m5_1_36_archive.txt`.


## M5.1.37-A verification (2026-12-29)

- Dataset source registry tests: **2 passed, 0 failed**.
- Full suite with `PYTHONWARNINGS=error::ResourceWarning`: **155 passed, 0 failed**; output: `artifacts/unit_test_output_m5_1_37a.txt`.
- `python -m compileall -q genesis_model experiments tests`: passed.
- No dataset downloads/imports and no training/weight changes occurred. Status: `artifacts/M5_1_37A_STATUS.json`.

- Release ZIP was extracted into a clean directory; its SHA-256 manifest verified all 331 files with 0 mismatches. Full test suite from extracted archive: **155 passed, 0 failed**; compileall passed. Extracted output: `artifacts/unit_test_output_m5_1_37a_archive.txt`.


## M5.1.37-B verification — 2026-12-29

- Recovered `GENESIS_AI_M5_1_37A_20261229.zip` from Library; SHA-256 matched `9ffe6410c392cebd41d17eee34a1993a21d6cf916762aac548aeb1eb17e2f4af`; ZIP CRC passed; 333 entries.
- Added `genesis_model/dataset_ingestion_gate.py` and 7 regression tests for pinned-source attestations, local evidence hashes, OASST1 message pairing/metadata filtering, PII-pattern rejection, exact/near duplicates, deterministic split assignment, sample bounds and audit output.
- Targeted suite: **7 passed, 0 failed**.
- Full suite: `PYTHONWARNINGS=error::ResourceWarning python -m unittest discover -s tests` — **162 passed, 0 failed**.
- `python -m compileall -q genesis_model experiments tests` — passed.
- Wheel `genesis_ai_research-0.1.12-py3-none-any.whl`: 148901 bytes; SHA-256 `38be09eb8127c23c27e18fcf5e154becac151bfa3c6d28d9456223db45790a26`. Disposable install/import verified module and distribution version 0.1.12, new gate module import, and `genesis-native` entry-point metadata. External lm-eval runtime remains untested.
- OASST1 live viewer schema was inspected; it exposes message-tree, review, deletion, language, labels and detoxify fields and currently declares Apache-2.0. No immutable revision, local dataset card/licence bytes or sample were acquired.
- No dataset bytes downloaded/imported; no training, optimizer steps, weight changes or new checkpoints.
