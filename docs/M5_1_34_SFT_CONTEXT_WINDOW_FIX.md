# M5.1.34 — SFT context-window correction and operand-stratified arithmetic experiment

## Scope

Research-only experiment. The base checkpoint is the GENESIS V1 research checkpoint from M5.1.32. No production corpus or production model is involved.

## Root cause

The prior M5.1.33 instruction records encoded to 76–77 tokens, while the base model context was 64 tokens. The previous window builder selected only windows containing assistant targets; the windows that included the answer did not preserve the beginning of the prompt. The model was therefore trained/evaluated without the complete operand expression. The window builder also rejected examples shorter than the model context, preventing a simple fix through compact prompts.

## Code changes

- `genesis_model/sft.py::_windows` now accepts examples shorter than `block_size`, returns their single context window, and includes the final possible window for long examples.
- Short examples are right-padded by the existing batch builder; all padding labels remain `-100` and do not contribute to loss.
- `genesis_model/independent_benchmark.py::_verify_eval_data_separation` now protects `train` and `validation` documents, while permitting a declared `test` split to serve as an evaluation-only source. This corrects the previous overly broad rule that treated every manifest split, including test, as training data.
- Added `tests/test_sft_windowing.py` for short, exact-context, long, final-window, invalid-block and end-to-end padding behavior.
- Added benchmark tests proving train/validation overlap is rejected and an explicit test-split source is permitted.

## Dataset

- Generator: repository-authored deterministic integer operation generator, CC0-1.0.
- Operands: integers 0–19; operators `+`, `-`, `*`.
- Group split is 80/10/10 by operator. Addition and multiplication reverse-pairs are kept together so commutative equivalents do not cross splits.
- Train: 963 examples; validation: 118; test: 119.
- Test benchmark: 119 examples, generated only from the held-out test split.
- Independent next-token text uses operands 20–29 and is not included in the manifest.
- Both the M5.1.32 pretraining train/validation/test sources and M5.1.34 SFT train/validation/test sources are recorded in the manifest.
- All instruction examples fit the 64-token context: minimum 45, maximum 49 tokens.

## Training

- Base checkpoint: `fd316798edf3115af33aac132fdaf2902d2c35f6d91d8c20f42dfea65b4ccc7d`.
- Architecture: GENESIS V1; 23,840 parameters; context 64; CPU; deterministic seed 20261231.
- Total optimizer steps: 1,600 (run resumed from saved optimizer/RNG state; no restart from zero).
- Training data: 963 examples; validation: 118; held-out test: 119.
- Validation loss at final step: 1.3940920690.
- SFT held-out assistant-token loss: 1.3667240361; perplexity 3.9224797225.
- New inference checkpoint: `artifacts/experiments/m5_1_34_compact_arithmetic_sft/genesis_sft.safetensors`.
- SHA-256: `28d5683aec2daa9fa4f5c733ab3c981153737be107c13f1cd05082d95ee9f82d`.

## Held-out evaluation

- Baseline pre-SFT: 0/119 exact answers (0%).
- Candidate after SFT: 8/119 exact answers (6.72%).
- Paired outcomes: 8 candidate wins, 0 losses, 111 both fail, 0 both pass.
- Exact two-sided McNemar p-value: 0.0078125 (unadjusted; one fixed comparison).
- Operation breakdown: subtraction 8/40 (20%); addition 0/40; multiplication 0/39.
- Wilson 95% interval for candidate pass rate: 3.45%–12.71%.
- Independent next-token perplexity changed from 2.3277 to 12.9102 (5.55× higher), showing a substantial language-modeling regression after this narrow SFT.

## Interpretation

The change produced a statistically detectable improvement on this one fixed, small, GENESIS-generated arithmetic test suite, entirely from subtraction cases. It did not improve addition or multiplication and caused a large regression on a separate next-token perplexity probe. This is a narrow task-specific gain with a clear trade-off, not evidence that general reasoning or overall intelligence improved. The p-value is unadjusted for repeated experiments and must not be generalized beyond this suite.

## Verification

- Full unittest discovery with `ResourceWarning` treated as errors: 141 passed, 0 failed.
- `python -m compileall -q genesis_model experiments tests`: passed.
- The training experiment used an actual GENESIS checkpoint, updated model weights for 1,600 optimizer steps, saved PyTorch and Safetensors checkpoints, and ran the native benchmark before/after.
- External LightEval was not run; package installation remains blocked by missing network/DNS access.

## Status

M5.1.34 completed as a research experiment. The candidate checkpoint is experimental only and is not promoted as a production model.
