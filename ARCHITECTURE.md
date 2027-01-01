# GENESIS AI — architecture snapshot

**Snapshot date:** 2026-12-29  
**Scope:** selected reconstructed source bundle; not a verified full canonical application checkout.

## Native model track

- `genesis_model/model.py`: GENESIS V1 decoder-only causal Transformer.
- `genesis_model/architecture_v2.py`: experimental V2 with RMSNorm, RoPE, grouped-query attention and SwiGLU. V2 is a separate architecture/checkpoint family.
- `genesis_model/tokenizer.py`: character tokenizer retained for compatibility.
- `genesis_model/bpe_tokenizer.py`: GENESIS byte-level BPE tokenizer.
- `genesis_model/training.py`: causal language-model training loop, checkpoint/resume and reproducibility state.
- `genesis_model/sft.py`: supervised fine-tuning path with split and resume controls.
- `genesis_model/inference.py` / `runtime.py`: local model loading and bounded generation.
- `genesis_model/safe_checkpoint.py`: tensor-only Safetensors inference export; optimizer/RNG resume state remains a separate PyTorch artifact.
- `genesis_model/evaluation.py` / `independent_benchmark.py`: local capability probes and independent evaluation.
- `genesis_model/knowledge_memory.py`: local memory utilities; not yet evidence of a complete product memory service.

## Data and training governance

`dataset.py`, `dataset_intake.py`, `corpus_audit.py`, `corpus_integrity.py`, `corpus_quality.py`, `final_corpus_approval.py`, `instruction_data.py` and Dual Teacher provenance modules provide data intake, schema, integrity, quality and approval utilities. The recovered bundle does not contain an approved production corpus, so production training remains blocked.

## External teacher adapters

`genesis_model/dual_teacher/` contains Claude and OpenAI adapters, routing, HTTP controls, verification and evidence helpers. No API credentials are stored in the repository. No live teacher call is currently evidenced.

## External evaluation adapter

`genesis_model/lm_eval_adapter.py` exposes native GENESIS checkpoints to EleutherAI's optional `lm-evaluation-harness` plugin API. It supports token likelihood, rolling likelihood and greedy/sampled generation. GENESIS tokenizers currently do not define BOS/EOS token IDs; the adapter records this and skips the unconditioned first token when computing likelihood for empty-context inputs. The backend is single-request (`batch_size=1`) and does not implement chat templates or multimodal evaluation.

## Snapshot boundary

The full `genesis/` service package, application orchestrator, complete M5 execution-gate dependencies, production corpus, production model weights, provider credentials and verified production checkpoints are not included. Do not equate this reconstructed research package with a deployed autonomous platform.


## Retrieval memory extension (M5.1.27)

`KnowledgeMemory` remains a provenance-aware lexical SQLite store. `SemanticMemoryIndex` is a separate, optional vector index that accepts embeddings from a caller-owned encoder and ranks by cosine similarity. NumPy exact search is the tested baseline; FAISS `IndexFlatIP` can accelerate the same normalized-vector search when `faiss-cpu` is installed. The vector index is not implicitly wired to token embeddings, and no sentence encoder is currently shipped.

Persistence consists of non-pickle NPZ vector arrays, JSON metadata and a SHA-256 manifest. Loading verifies all file hashes, vector shape/finiteness/normalization, unique IDs and per-entry content hashes.


## External open-weight model track

Third-party open-weight models are evaluated in a separate backend/teacher track. They do not replace the GENESIS-native architecture or checkpoint identity. `MODEL_SELECTION_AUDIT.md` records current candidates and caveats. The first benchmark candidate selected for evaluation is Gemma 4 E2B; no model weights have been downloaded and no Transformers backend is integrated yet.


## External evaluation runtime gate (M5.1.28-B)

The optional `lm-eval` dependency is pinned to immutable upstream commit `9da15d3c8b63e9558c30623c84eded26d27d6fb2`. `genesis_model/lm_eval_preflight.py` checks the installed harness package, the `lm_eval.models` distribution entry point, actual `get_model("genesis-native")` registry resolution and the required LM methods. Its current real environment result is blocked because the harness is not installed; shim unit tests are not external runtime proof.


## Optional LightEval evaluation backend (M5.1.31)

`genesis_model/lighteval_adapter.py` exposes local GENESIS checkpoints through LightEval v0.13.0 custom-model methods. The adapter shares `GenesisLM`'s safe local checkpoint loader but implements LightEval `ModelResponse` contracts separately. It is text-only, single-sample, greedy generation; images and grammar constraints are rejected explicitly. `genesis_model/lighteval_preflight.py` verifies installed version range, base-class inheritance, abstract methods, response/doc fields and CLI availability. External package loading and task execution remain unverified until the optional dependency can be installed from an approved source.


## LightEval v0.13.0 adapter contract

The optional adapter is a separate text-only backend. It exposes native GENESIS local checkpoints through the three `LightevalModel` abstract methods. Choice scoring returns one log-probability per choice and optional unconditioned scores for PMI normalization. Rolling likelihood uses target-token scores. Greedy generation honours document token budgets and stop sequences. Requests for raw full-vocabulary logits, grammar-constrained generation, multiple samples and image inputs are rejected explicitly. LightEval runtime discovery and execution remain blocked until the optional package is installed from an approved source.

## M5.1.34 — SFT and evaluation data flow

The native SFT pipeline now supports examples shorter than `block_size` by padding input batches and masking padded target positions with `-100`. Long examples use overlapping windows and include the final possible context window. Benchmark separation treats manifest `train` and `validation` documents as protected, while an explicit `test` split is evaluation-only. This is exact-document provenance checking, not semantic decontamination.

The M5.1.34 experiment reused the GENESIS V1 BPE checkpoint and changed only its weights via assistant-only SFT. The result is a research-only checkpoint and does not change the default production model.

