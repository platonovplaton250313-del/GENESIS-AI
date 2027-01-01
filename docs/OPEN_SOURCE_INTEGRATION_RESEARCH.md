# GENESIS AI — Open-source integration research

**Research date:** 2026-12-29  
**Purpose:** improve GENESIS engineering quality without replacing its own model identity or copying code without provenance.

## Selected projects

| Project | Repository | Observed repository licence | Useful subsystem | GENESIS decision |
|---|---|---|---|---|
| LitGPT | https://github.com/Lightning-AI/litgpt | Apache-2.0 | Readable model implementations, pretraining/fine-tuning recipes, checkpoint conversion, precision and memory optimisations | Primary architecture/training reference; compare selected ideas and tests, do not wholesale replace GENESIS model |
| Hugging Face TRL | https://github.com/huggingface/trl | Apache-2.0 | SFT, DPO, GRPO and other post-training algorithms | Optional future post-training backend after local Trainer contract and dataset gates are stable |
| Hugging Face Transformers | https://github.com/huggingface/transformers | Apache-2.0 | Interoperability with existing model definitions, configs and checkpoint formats; multimodal model ecosystem | Optional model import/export and interoperability layer; not the source of GENESIS's own weights |
| Hugging Face Tokenizers | https://github.com/huggingface/tokenizers | Apache-2.0 | Fast BPE, WordPiece, Unigram, normalizers and serializable tokenizer assets | Benchmark against current byte-BPE tokenizer before replacing or wrapping it |
| EleutherAI lm-evaluation-harness | https://github.com/EleutherAI/lm-evaluation-harness | MIT | Standardized independent language-model evaluations and custom model backends | Recommended external evaluator; preserve GENESIS's current independent test firewall |
| PyTorch torchtune | https://github.com/meta-pytorch/torchtune | BSD-3-Clause | Native-PyTorch model components and fine-tuning recipes | Reference only: upstream README states active development wound down in 2025; do not make it the new project foundation |

## Evidence and limits

The repository pages were checked on 2026-12-29. LitGPT describes pretraining, fine-tuning, inference, LoRA/QLoRA and multi-model implementations. TRL describes a post-training toolkit and its current README highlights SFT, DPO and GRPO. Tokenizers describes production-oriented fast tokenization. lm-evaluation-harness describes a standardized evaluation framework and current plugin interface. torchtune's upstream repository explicitly says active development wound down in 2025.

The repository's code licence does **not** automatically grant rights to the model weights, training datasets, benchmarks, or assets hosted by third parties. Each such artifact requires its own licence/terms and provenance review. This research step did not copy upstream source files or download upstream weights. Safetensors is an installed dependency used by the native checkpoint adapter. The lm-evaluation-harness adapter has been implemented, but the external harness itself remains uninstalled because package-host DNS is unavailable in this environment.

## Integration order

1. Keep `genesis_model/model.py` and `architecture_v2.py` as GENESIS-owned architecture implementations.
2. Compare GENESIS model blocks against LitGPT with shape, causal-mask, gradient, and numerical parity tests before adopting any individual optimisation.
3. Evaluate the current `ByteBPETokenizer` against Hugging Face Tokenizers on an approved, fixed multilingual corpus; compare round-trip correctness, vocabulary coverage, tokens/byte and throughput. Do not silently change tokenizer IDs for existing checkpoints.
4. Add an optional TRL bridge only after the GENESIS SFT/checkpoint/data contracts can export and import without losing hashes, split identity, or optimizer metadata.
5. Add lm-eval as a separate evaluation adapter over a fixed held-out suite. The external harness must never read training files or alter model weights.
6. Import external model weights only when their model card and weight licence permit the intended use; preserve upstream attribution and model identity separately from GENESIS-native checkpoints.

## Current environment compatibility

Observed local runtime: Python 3.13.5, PyTorch 2.10.0+cpu, CPU only, CUDA unavailable. `transformers`, `tokenizers`, `trl`, and `datasets` are not installed. `safetensors` and `lightning` are present. No external framework was installed during this cycle.

**Current decision:** no third-party framework is added as a required dependency yet. The highest-value near-term integration is the reproducibility/evaluation contract, followed by a small isolated tokenizer benchmark. Large framework installation before a measured need would add dependencies without proving that GENESIS becomes more capable.


## Additional candidates reviewed on 2026-12-29

| Project | Repository licence | Potential use | Decision now |
|---|---|---|---|
| PEFT | Apache-2.0 | LoRA and parameter-efficient fine-tuning | Research only; current custom native GENESIS model is not a drop-in Transformers PEFT model |
| FAISS | MIT | Exact/approximate dense-vector retrieval | Optional `faiss-cpu` acceleration is declared; NumPy exact vector search is the currently tested backend |
| Haystack | Apache-2.0 | RAG pipelines and agent workflows | Defer until canonical application service layer is restored |
| LangGraph | MIT | Stateful orchestration, durable workflows and human-in-the-loop | Defer until agent permissions, state and tool boundaries are implemented |
| OpenHands | MIT for community repository | AI coding-agent workflows | Research reference only; any later execution requires an isolated disposable workspace and limited command permissions |

The vector-memory module requires a separately supplied embedding model/function. GENESIS' token embedding layer is not automatically a sentence-embedding encoder. The vector store alone cannot provide semantic retrieval without suitable embeddings.

## Compatibility observations

- Python 3.13.5 / PyTorch 2.10.0+cpu is the current observed environment. FAISS and lm-eval are not installed. Package-index access failed due network DNS resolution, so these optional backends could not be installed or tested.
- The current tested path remains NumPy exact cosine search. The FAISS path is implemented as an optional `IndexFlatIP` backend but remains unverified until the package can be installed.
- Haystack/LangGraph/OpenHands are application- or workflow-level frameworks. Adding them into `genesis_model` now would increase dependency scope without restoring the missing canonical service package.
