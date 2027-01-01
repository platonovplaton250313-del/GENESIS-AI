# GENESIS AI — recovered research source bundle

This bundle was assembled from individual GENESIS files saved in the ChatGPT Library. It is a **selected reconstructed source snapshot**, not a verified full canonical checkout.

## Included

- `genesis_model/`: native GENESIS V1/V2 decoder-only Transformers, character/byte-BPE tokenizers, pretraining, SFT, inference/runtime, evaluation, memory, dataset and readiness modules.
- `genesis_model/dual_teacher/`: Claude/OpenAI adapters, routing, provider contract audit, dataset validation, provenance, checkpoint/schema and benchmark metadata utilities.
- `genesis_model/safe_checkpoint.py`: Safetensors export/load for native inference weights; optimizer and RNG resume state remains in a separate `.pt` artifact.
- `genesis_model/lm_eval_adapter.py`: optional native GENESIS backend for EleutherAI's lm-evaluation-harness.
- `genesis_model/semantic_memory.py`: provenance-aware vector memory with a NumPy exact-search backend and optional FAISS acceleration; embeddings must be supplied by an encoder.
- `tests/`: selected regression tests matching the recovered source set.
- `docs/`: roadmap, engineering milestones and open-source research.
- `MODEL_SELECTION_AUDIT.md`: open-weight model candidate comparison and selection gates.
- `OPEN_SOURCE_RESEARCH.md`, `INTEGRATION_REGISTRY.md`, `THIRD_PARTY_NOTICES.md`: project and licence review.

## Environment and tests

Python 3.11+ and PyTorch are expected.

```bash
python -m compileall -q genesis_model tests
python -W error::ResourceWarning -m unittest discover -s tests -v
```

M5.1.36 added train-only tokenizer/context diagnostics and parameter-matched V1 configurations. M5.1.37-A added a licence/provenance-aware multilingual dataset candidate registry; no dataset was imported. M5.1.37-B added a bounded provenance-preserving dataset ingestion gate; no external dataset has been downloaded or approved. Latest full local suite: 162 tests passed; see `TEST_REPORT.md`. Package version: 0.1.12. No model weights changed in these diagnostic/research stages; M5.1.35 checkpoints remain research-only.

## Optional external evaluation backend

The optional evaluation extra is pinned to immutable upstream commit `9da15d3c8b63e9558c30623c84eded26d27d6fb2` (upstream version `0.4.14.dev0`, MIT). This commit contains the `lm_eval.models` entry-point discovery in `get_model()` and the LM interface used by GENESIS. The pin is reproducible; installation/runtime are still unverified in this network-restricted environment.

```bash
pip install -e ".[evaluation]"
python -m genesis_model.lm_eval_preflight --output artifacts/M5_1_28B_PREFLIGHT.json
lm-eval run --model genesis-native \
  --model_args pretrained=/path/to/genesis.safetensors,tokenizer=/path/to/tokenizer.json,device=cpu \
  --tasks <task_name>
```

Supported backend methods: `loglikelihood`, `loglikelihood_rolling`, `generate_until`. This backend is currently single-request (`batch_size=1`). Native GENESIS tokenizers have no BOS/EOS token IDs, so empty-context scoring skips the first token and empty-prompt generation is rejected. Chat templates and multimodal evaluation are not implemented.

The harness is not installed in this environment, so preflight currently reports `blocked` and no external `lm-eval` benchmark result is claimed. The preflight exits 0 only after the installed harness actually resolves `genesis-native` through its registry and confirms the adapter subclass/method contract; an absent harness exits 2, and a broken declaration or registry exits 1.

## Optional semantic-memory acceleration

The NumPy cosine-search backend works with the core dependencies. To enable the optional FAISS `IndexFlatIP` backend, install `pip install -e ".[memory-faiss]"`. The FAISS extra could not be installed in this restricted network environment and its execution path is therefore unverified. `SemanticMemoryIndex` accepts caller-provided embeddings; it does not create embeddings and does not by itself provide semantic understanding. Stored vectors use NPZ with `allow_pickle=False`, sidecar metadata and SHA-256 integrity manifests.

## Explicit limitations

- The original canonical application package and complete source checkout were not recovered.
- Some historical M5 helper dependencies remain missing and are intentionally not replaced with stubs.
- No production model weights/checkpoints or production datasets are included.
- No live Claude/OpenAI API calls were made; API credentials are not embedded.
- The two-step synthetic smoke run is pipeline verification only, not a model quality result.
- The reconstructed package is a research baseline, not a deployed autonomous agent platform.

## Native independent benchmark (M5.1.28)

The fixed evaluation-only suite covers math, logic, language, Python syntax and instruction following. A separate held-out UTF-8 text file can be used to calculate next-token negative log-likelihood/perplexity. The task suite and held-out text are not part of training manifests.

```bash
python -m genesis_model.independent_benchmark \
  --checkpoint /path/to/genesis.safetensors \
  --tokenizer /path/to/tokenizer.json \
  --suite data/benchmark/independent_v1.jsonl \
  --perplexity-text data/benchmark/heldout_lm_v1.txt \
  --training-manifest /path/to/approved-training/manifest.json \
  --device cpu \
  --output artifacts/independent_benchmark/report.json
```

The report binds the checkpoint, tokenizer, task-suite, held-out text and training-manifest hashes. The runner checks exact evaluation/training separation by path, byte hash and normalized-document hash. This is not semantic decontamination: content embedded in larger documents or paraphrased content still requires a separate contamination review. The CLI requires a training manifest, and report comparisons reject unverified separation. The 12-case suite is an engineering smoke suite, not a standardized academic benchmark. No capability score is available until a real approved checkpoint is evaluated.


Likelihood scoring in `genesis_model/lm_eval_adapter.py` now batches target positions while giving each target its maximum available causal context. V1/V2 parity is covered by local unit tests. This does not substitute for running the externally pinned lm-evaluation-harness, which remains blocked until its package source can be installed.


## Benchmark uncertainty and paired comparisons (M5.1.30)

The native benchmark reports Wilson score intervals for overall and per-category pass rates. The report comparator validates every per-case outcome against the aggregate totals and emits paired exact McNemar statistics when comparing checkpoints on the same case IDs. The intervals are approximate binomial summaries; this small fixed GENESIS-authored suite is not a random representative sample of all tasks and cannot establish general intelligence improvement.


## Optional Hugging Face LightEval backend (M5.1.31)

GENESIS includes a separate custom-model adapter for the stable LightEval `0.13.0` API. It is independent of the EleutherAI `lm_eval.models` entry-point backend. The optional dependency is pinned as `lighteval==0.13.0` (MIT); no LightEval source or model weights are vendored.

Install from an approved package source:

```bash
python -m pip install -e ".[evaluation-lighteval]"
python -m genesis_model.lighteval_preflight --output artifacts/M5_1_31_LIGHTEVAL_PREFLIGHT.json
```

Set local model artifacts explicitly before evaluation:

```bash
export GENESIS_CHECKPOINT=/absolute/path/to/model.safetensors
export GENESIS_TOKENIZER=/absolute/path/to/tokenizer.json
export GENESIS_DEVICE=cpu
export GENESIS_MAX_GEN_TOKS=128
lighteval custom genesis-native genesis_model/lighteval_adapter.py "math_500" --max-samples 10
```

The adapter supports text-only local checkpoints, greedy generation, continuation likelihood, rolling likelihood and `unconditioned_logprobs` for PMI-style normalization. It applies the configured LightEval system prompt and document instruction. It rejects images, grammar constraints, multi-sample generation and `use_logits=True` rather than silently returning an incomplete response. Full vocabulary logits are not currently exposed. It does not download model IDs or execute remote model code.

**Runtime status:** local unit tests exercise the adapter with temporary GENESIS V1 Safetensors checkpoints, PMI normalization and dynamic file loading. LightEval itself is absent in this environment and package-host DNS is unavailable, so real CLI discovery and a LightEval task remain unverified. Local adapter tests are not an external benchmark result. The v0.13.0 `Doc` and `ModelResponse` contracts are checked by the preflight when the optional dependency is installed.

## M5.1.34 compact arithmetic SFT research experiment

A context-window defect was found in the initial SFT probe: instruction records encoded longer than the 64-token GENESIS V1 context. SFT windowing now accepts short prompts and pads/masks them correctly; the dataset generator uses compact prompts (45–49 tokens). The `test` split is evaluation-only; benchmark checks protect `train` and `validation` sources.

To inspect the reproducible local experiment, see:

- `experiments/m5_1_34_compact_arithmetic_sft.py`
- `data/experiments/m5_1_34_compact_arithmetic_sft/`
- `artifacts/experiments/m5_1_34_compact_arithmetic_sft/experiment_report.json`
- `docs/M5_1_34_SFT_CONTEXT_WINDOW_FIX.md`

The 1,600-step research candidate scored 8/119 on a fixed synthetic arithmetic test, all subtraction; addition and multiplication scored 0. Its independent next-token perplexity worsened substantially. This is not a general intelligence improvement and the candidate is not production-promoted.

