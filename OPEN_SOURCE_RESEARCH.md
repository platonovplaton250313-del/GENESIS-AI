# GENESIS AI — open-source research registry

**Research date:** 2026-12-29. Check upstream pages again before upgrading or importing source.

| Project | Licence (repository) | Relevant capability | GENESIS disposition | Evidence |
|---|---|---|---|---|
| [LitGPT](https://github.com/Lightning-AI/litgpt) | Apache-2.0 | Readable architectures, pretraining and fine-tuning recipes, checkpoint conversion | Architecture/training reference; no wholesale replacement | `docs/OPEN_SOURCE_INTEGRATION_RESEARCH.md` |
| [TRL](https://github.com/huggingface/trl) | Apache-2.0 | SFT, DPO, GRPO, reward and distillation trainers | Optional future bridge; current runtime not installed/validated | https://github.com/huggingface/trl |
| [Transformers](https://github.com/huggingface/transformers) | Apache-2.0 | Model interoperability and broad model ecosystem | Future interoperability layer; not GENESIS core | https://github.com/huggingface/transformers |
| [Tokenizers](https://github.com/huggingface/tokenizers) | Apache-2.0 | Fast tokenizer runtime and serialization | Benchmark against current byte-BPE first; Python training API absent from v1.0 release | https://github.com/huggingface/tokenizers |
| [lm-evaluation-harness](https://github.com/EleutherAI/lm-evaluation-harness) | MIT | Standardized independent evaluation; plugin entry point `lm_eval.models` | Optional native GENESIS model backend added; external harness runtime not installed, so end-to-end harness run remains unverified | https://github.com/EleutherAI/lm-evaluation-harness |
| [Safetensors](https://github.com/huggingface/safetensors) | Apache-2.0 | Tensor-only safe checkpoint storage | Integrated for inference checkpoints; resume optimizer/RNG state remains separate | https://github.com/huggingface/safetensors |
| [Axolotl](https://github.com/axolotl-ai-cloud/axolotl) | Apache-2.0 | Large-scale fine-tuning, LoRA/QLoRA and distributed training workflows | Not installed: current CPU-only constrained environment; use as future reference after hardware upgrade | https://github.com/axolotl-ai-cloud/axolotl |
| [vLLM](https://github.com/vllm-project/vllm) | Apache-2.0 | High-throughput serving for larger supported models | Not suitable for current tiny CPU-only local model path; no installation | https://github.com/vllm-project/vllm |
| [llama.cpp](https://github.com/ggml-org/llama.cpp) | MIT | GGUF quantized local inference | Future deployment/export study; not integrated | https://github.com/ggml-org/llama.cpp |
| [torchtune](https://github.com/meta-pytorch/torchtune) | BSD-3-Clause | PyTorch-native fine-tuning recipes | Historical reference only; upstream explicitly says active development wound down in 2025 | https://github.com/meta-pytorch/torchtune |
| [TorchTitan](https://github.com/pytorch/torchtitan) | BSD-3-Clause | PyTorch-native large-scale pretraining and post-training; composable FSDP2/TP/PP/CP/EP and TitanRL workflows | Active upstream reference; do not integrate into the current CPU-only research runtime. Evaluate a narrow model recipe only after recovering a GPU environment and verifying architecture/optimizer compatibility | https://github.com/pytorch/torchtitan |

| [PEFT](https://github.com/huggingface/peft) | Apache-2.0 | LoRA and parameter-efficient adaptation | Research only; custom GENESIS V1/V2 classes are not a drop-in Transformers model | https://github.com/huggingface/peft |
| [FAISS](https://github.com/facebookresearch/faiss) | MIT | Dense-vector similarity search | Optional backend declared; tested NumPy baseline works, FAISS package unavailable | https://github.com/facebookresearch/faiss |
| [Haystack](https://github.com/deepset-ai/haystack) | Apache-2.0 | RAG pipelines, retrieval and agent orchestration | Defer until canonical service layer is restored | https://github.com/deepset-ai/haystack |
| [LangGraph](https://github.com/langchain-ai/langgraph) | MIT | Stateful agent workflow orchestration | Defer until agent tool permissions and application boundary are defined | https://github.com/langchain-ai/langgraph |
| [OpenHands](https://github.com/OpenHands/OpenHands) | MIT (community repository) | AI-assisted coding-agent workflows | Research reference only; any later execution needs a disposable sandbox | https://github.com/OpenHands/OpenHands |
| [Accelerate](https://github.com/huggingface/accelerate) | Apache-2.0 | PyTorch device, mixed-precision and distributed launch | Future thin wrapper when GPU/multi-device target exists | https://github.com/huggingface/accelerate |
| [DeepSpeed](https://github.com/deepspeedai/DeepSpeed) | Apache-2.0 | Distributed training and inference optimisation | Defer: too much for current CPU-only research model | https://github.com/deepspeedai/DeepSpeed |
| [LLaMA-Factory](https://github.com/hiyouga/LLaMA-Factory) | Apache-2.0 | External HF model SFT/LoRA/QLoRA workflows | Separate external-model experiment only; not GENESIS core Trainer | https://github.com/hiyouga/LLaMA-Factory |
| [Unsloth](https://github.com/unslothai/unsloth) | Apache-2.0 core; AGPL-3.0 desktop/studio UI | GPU-efficient fine-tuning and quantization | Future GPU candidate; component-level licence review required | https://github.com/unslothai/unsloth |

## lm-evaluation-harness compatibility notes

The current upstream README describes plug-ins for model backends through an `lm_eval.models` entry point group, and the plugin guide documents `@register_model` registration. The upstream `LM` interface requires `loglikelihood`, `loglikelihood_rolling` and `generate_until`; GENESIS implements these in `genesis_model/lm_eval_adapter.py`. The project is MIT-licensed. The harness is optional and is deliberately not installed into the CPU research environment as part of this cycle.

Primary upstream references:
- Plugin registration guide: https://github.com/EleutherAI/lm-evaluation-harness/blob/main/docs/plugins.md
- Model API: https://github.com/EleutherAI/lm-evaluation-harness/blob/main/docs/model_guide.md
- `LM` interface: https://github.com/EleutherAI/lm-evaluation-harness/blob/main/lm_eval/api/model.py
- Current upstream project metadata (observed version `0.4.14.dev0`): https://raw.githubusercontent.com/EleutherAI/lm-evaluation-harness/main/pyproject.toml

## Compatibility limits

The repository licence covers repository code only. It does not grant training rights to separately hosted model weights, benchmark datasets, web-crawled corpora or assets. Each asset needs its own provenance/licence review. No upstream source files, third-party model weights or datasets were copied into this integration. The Safetensors dependency is installed as a package; the GENESIS adapter source itself is original project code.


## Additional research and M5.1.27 decisions

- **PEFT** is useful for low-rank and parameter-efficient adaptation, but it does not become a drop-in adapter for the current custom GENESIS V1/V2 modules automatically. A GENESIS-native adapter implementation or a verified Transformers model wrapper is required first.
- **FAISS** is the preferred vector-search candidate for larger memory collections. A new `SemanticMemoryIndex` now provides an exact NumPy cosine baseline and an optional FAISS `IndexFlatIP` path. The current host cannot access PyPI, so the optional FAISS execution path is not yet installed or verified. The module takes embeddings from an external encoder; the existing token embedding matrix is not claimed to be a semantic sentence encoder.
- **Haystack** is a useful candidate for a future service-level RAG layer, but it would add an orchestration framework before the canonical application/service tree is restored.
- **LangGraph** offers a stateful graph runtime and human-in-the-loop orchestration, but should remain outside the native model core until the actual agent service boundary and permissions are defined.
- **OpenHands** can inform coding-agent workflow design; it must not be embedded as an unrestricted process executor. Any later integration needs a disposable workspace, narrow filesystem scope, command allowlists and approval gates.

No external repositories, model weights, or datasets were cloned or copied in this work cycle. The research decisions rely on upstream descriptions and license files; recheck them at the moment of future adoption.


## Training/inference framework comparisons

- **Accelerate** is the least invasive candidate for a future device/distributed wrapper because it targets raw PyTorch loops and mixed precision; it should be introduced only when a GPU or multi-device use case exists.
- **DeepSpeed** is a larger distributed systems dependency with a stronger scale-out use case. It is not justified by this CPU-only small-model environment.
- **LLaMA-Factory** and **Unsloth** are useful external-model post-training systems. GENESIS should not replace its verified native Trainer with either wholesale; use them in a separate adapter/model track when experimenting with a supported HF model. Unsloth has component-level dual licensing: core package Apache-2.0, desktop/studio UI AGPL-3.0.

## 2026-12-29 — M5.1.28 upstream re-check

- **EleutherAI/lm-evaluation-harness (MIT):** current upstream README documents third-party model/filter/metric/aggregation plugins through `lm_eval.*` entry points. The model guide explicitly shows `lm_eval.models` plus `@register_model`. GENESIS's `pyproject.toml` declares `genesis-native` under that group. The current releases page still lists v0.4.13 as the latest tagged release, while plugin support is documented in current main and the main-branch package metadata reports a development version. Therefore the moving `main` dependency is not yet a reproducible pin. No external install was possible because DNS to GitHub and PyPI failed.
- **PyTorch quantization / TorchAO:** PyTorch's quantization docs (last updated 2026-10-28) direct new quantization work toward `torchao` and describe migration away from legacy eager/FX/PT2E APIs. However, the current `pytorch/ao` README now says new feature development is being minimized and high-level workflows consolidated into consuming repositories or PyTorch itself. TorchAO is BSD-3-Clause. Decision: do not add it as a hard GENESIS dependency; test quantization candidates only when a specific GENESIS module/hardware target is known and quality/latency/size trade-offs can be measured.
- **PEFT (Apache-2.0):** retain as an optional research dependency. Its standard integration targets Transformers models; native GENESIS V1/V2 are custom classes and need an explicit adapter before PEFT can be considered drop-in.
- **TRL (Apache-2.0):** retain for future SFT/DPO/GRPO research. No integration was attempted because data approval and a compatible post-training runtime are absent.


## 2026-12-29 — TorchTitan status re-check

- PyTorch `torchtitan` is actively developed in upstream main and describes a PyTorch-native stack for pretraining through SFT/RL, with composable FSDP2, tensor, pipeline, context and expert parallelism. Its repository declares BSD-3-Clause.
- Decision: add as the preferred future reference for scaling GENESIS's native training loop, but do not integrate now. The current host has CPU-only PyTorch and no distributed accelerator topology; TorchTitan targets large-scale training and its current README recommends a recent PyTorch nightly for newest functionality.
- `torchtune` is not an alternative to adopt for new work: its upstream README says active development wound down in 2025. Keep it as a historical recipe reference only.
- No TorchTitan or torchtune source was copied or installed.


## M5.1.28-B — lm-evaluation-harness immutable revision review (2026-12-29)

- Repository: https://github.com/EleutherAI/lm-evaluation-harness
- Reviewed commit: `9da15d3c8b63e9558c30623c84eded26d27d6fb2` (main branch history showed this commit authored 2026-12-14).
- Upstream `pyproject.toml` at this commit declares `lm_eval` version `0.4.14.dev0` and MIT licensing.
- `lm_eval.api.registry.get_model()` invokes `load_plugins("lm_eval.models", model_registry)`; the registry materializes entry-point objects lazily and explicitly supports the matching `@register_model` decorator upgrading its own placeholder.
- `lm_eval.api.model.LM` requires `loglikelihood`, `loglikelihood_rolling` and `generate_until`; the GENESIS adapter implements these methods.
- The official model guide specifies `[project.entry-points."lm_eval.models"]` for third-party model backends.
- Disposition: optional dependency pinned to this full commit SHA. No upstream code copied into GENESIS.
- Runtime verification remains blocked: `lm_eval` is not installed, and container DNS cannot resolve GitHub or PyPI. The new preflight makes this distinction explicit.

Sources reviewed: GitHub commit patch, pinned `registry.py`, pinned `model.py`, pinned `pyproject.toml`, and upstream model/plugin guide.


## 2026-12-29 — upstream status refresh after M5.1.29

### TorchTitan 0.5.0

- PyPI lists `torchtitan 0.5.0`, released 2026-12-22, under BSD 3-Clause, with Python >=3.11 metadata and provenance for both source and wheel distributions.
- The current upstream README describes a single PyTorch-native pretraining-to-SFT-to-RL stack with FSDP2, tensor/pipeline/context/expert parallelism, DTensor/DeviceMesh, and TitanRL's batch-invariant mode. It asks users of the latest features to use a recent PyTorch nightly.
- Decision: keep TorchTitan as the preferred large-scale-training reference, not a hard dependency and not an import into the native GENESIS Trainer. The current GENESIS runtime is `torch 2.10.0+cpu`, has no CUDA device, and does not have the accelerator/distributed topology expected by TorchTitan recipes. An integration would require a dedicated adapter, a supported PyTorch/nightly matrix, and accelerator CI.

### lm-evaluation-harness plugin and revision status

- The currently visible GitHub main history shows commit `9da15d3` at the top of the 2026-12-14 history. This matches the immutable full SHA already pinned in `pyproject.toml`: `9da15d3c8b63e9558c30623c84eded26d27d6fb2`.
- The GitHub releases page continues to show v0.4.13 as the latest tagged release in the surfaced results, while current main documents the September 2026 `lm_eval.*` plugin entry-point mechanism.
- Decision: keep the full-SHA dependency pin rather than use the older tagged release or a mutable `main` branch. External installation remains blocked by container DNS, so the real plugin runtime is still unverified.

No third-party code or model weights were copied during this research refresh.

Sources reviewed: PyPI `torchtitan==0.5.0`, TorchTitan upstream README, lm-evaluation-harness main history/releases/plugin guide/license.


## Additional evaluation-framework review — 2026-12-29

| Project | Repository licence/status | Useful properties | Decision for GENESIS |
|---|---|---|---|
| [LightEval](https://github.com/huggingface/lighteval) | MIT; active upstream repository | Multiple backends, custom tasks/metrics, detailed sample-level outputs; Hugging Face docs recommend it as a more actively maintained evaluation approach | Strong alternative to evaluate if `lm-evaluation-harness` cannot be installed; do not guess its runtime API or claim integration without a pinned revision and tests |
| [HELM](https://github.com/stanford-crfm/helm) | Apache-2.0; entered maintenance mode on 2026-06-01 | Holistic evaluation across accuracy, efficiency, bias, toxicity and multimodal scenarios | Use as a methodology/reference; not the first integration target while in maintenance mode |
| [BIG-bench](https://github.com/google/BIG-bench) | Apache-2.0; repository archived on 2026-04-17 | Broad collection of reasoning and language tasks | Historical benchmark catalogue only; upstream is archived, and every dataset/task still needs its own provenance review |

Sources checked: upstream repository pages and Hugging Face evaluation documentation. The repository code licence does not automatically grant licences for separately hosted benchmark datasets. No external framework was installed or integrated in this cycle.


## 2026-12-29 — LightEval v0.13.0 adapter review (M5.1.31)

- Reviewed the version-specific v0.13.0 custom-model documentation, `Doc` schema, `ModelResponse` schema, `LightevalModel` abstract interface and `main_custom.py` CLI contract. The custom model API requires `greedy_until`, `loglikelihood` and `loglikelihood_rolling`. `Doc` includes `query`, `choices`, optional `instruction/images`, `generation_size`, `stop_sequences`, `num_samples` and `generation_grammar`.
- Official docs identify v0.13.0 as the stable package; current `main` docs require source installation. GENESIS pins the stable release rather than the development branch.
- Repository licence: MIT. `pyproject.toml` exposes it through `evaluation-lighteval = ["lighteval==0.13.0"]`. No LightEval source, datasets or model weights were copied.
- Added `genesis_model/lighteval_adapter.py` and `lighteval_preflight.py`. Local tests cover tokenization, system prompt composition, likelihood, rolling likelihood, stop sequence handling, generation limits, text-only enforcement, and dynamic file loading.
- Runtime remains unverified because LightEval is not installed and package-host DNS is unavailable. The adapter is locally implemented; it is not claimed as a working external LightEval session.


## 2026-12-29 — LightEval v0.13.0 contract follow-up

- Rechecked the tagged v0.13.0 `LightevalModel`, `Doc`, `ModelResponse` and `main_custom.py` sources. `LightevalModel` has three abstract methods (`greedy_until`, `loglikelihood`, `loglikelihood_rolling`) and three abstract properties (`tokenizer`, `add_special_tokens`, `max_length`).
- `Doc` includes `unconditioned_query` and `use_logits`; `ModelResponse` includes `unconditioned_logprobs` and optional full `logits`. GENESIS now computes unconditioned log-probabilities for PMI-style evaluation and rejects full-logit requests instead of silently omitting data.
- CLI custom model invocation is `lighteval custom <model_name> <model_definition_file_path> <tasks>`.
- Stable package is pinned exactly to `lighteval==0.13.0`; repository licence is MIT. External runtime remains unavailable locally.

## Research refresh — 2026-12-29 (M5.1.34)

- **LightEval:** official installation docs still identify `v0.13.0` as the latest stable PyPI version; current main docs require source installation for newer features. Python >=3.10 and PyTorch >=2,<3 are documented. Repository releases page lists `v0.13.0` as latest stable. MIT. No local installation was possible because DNS/package-host access is unavailable. Sources: https://huggingface.co/docs/lighteval/main/installation and https://github.com/huggingface/lighteval/releases.
- **TorchTitan:** upstream describes a PyTorch-native pretraining/post-training stack with FSDP2, tensor/pipeline/context/expert parallelism and TitanRL; `torchtitan 0.5.0` was published 2026-12-22 under BSD-3-Clause. Upstream notes that latest features require a recent PyTorch nightly. Research reference only; not appropriate for the current CPU-only `torch 2.10.0+cpu` environment. Sources: https://github.com/pytorch/torchtitan and https://pypi.org/project/torchtitan/0.5.0/.
- **TRL:** GitHub release v1.20.0 exposes stable AsyncGRPO support; upstream positions TRL for SFT, GRPO and DPO post-training. No install or integration performed. Source: https://github.com/huggingface/trl/releases.
- **Unsloth:** core package remains Apache-2.0; Desktop/Studio UI is AGPL-3.0. This distinction must be preserved if ever integrating more than the core package. Source: https://github.com/unslothai/unsloth.



## 2026-12-29 — M5.1.35 model-training and framework research refresh

- **TorchTitan 0.5.0**: reviewed official repository and PyPI release; BSD-3-Clause. It is a PyTorch-native pretraining/post-training stack with FSDP2 and multi-dimensional parallelism. It is not integrated: this environment is CPU-only PyTorch 2.10.0+cpu, has no CUDA devices, and does not have the accelerator topology required to validate distributed execution. Source: https://github.com/pytorch/torchtitan and https://pypi.org/project/torchtitan/0.5.0/.
- **TRL v1.20.0**: reviewed official release and docs; Apache-2.0. The stable library covers SFT, DPO, GRPO, KTO, reward modelling and distillation; package metadata requires `torch>=2.6.0` and a compatible Transformers release. Basic torch lower bound includes installed torch2.10, but the full stack is uninstalled and runtime compatibility is not verified. Source: https://github.com/huggingface/trl/releases/tag/v1.20.0 and https://huggingface.co/docs/trl/.
- **Axolotl v0.22.0**: reviewed repository release and licence; Apache-2.0. It is a broader fine-tuning framework but has a heavier dependency/configuration footprint; no code or model weights were copied and no integration was attempted. Source: https://github.com/axolotl-ai-cloud/axolotl/releases/tag/v0.22.0.
- **Unsloth**: rechecked licensing distinction: core package Apache-2.0; Desktop/Studio UI AGPL-3.0. No UI components were copied. Source: https://github.com/unslothai/unsloth.
- **LightEval**: adapter remains pinned to v0.13.0 (MIT), but package/CLI are absent. No external runtime result is claimed. Source: https://github.com/huggingface/lighteval/releases/tag/v0.13.0.

The M5.1.35 SFT experiment used native GENESIS Trainer only; none of these external training frameworks were installed or used.

## 2026-12-29 — same-day upstream release correction (after M5.1.35)

- **TRL v1.21.0** supersedes the earlier v1.20.0 snapshot in this document. The v1.21.0 GitHub release is dated 2026-12-29 and highlights tree-attention reuse for AsyncGRPO rollouts and corrected checkpoint-name/layout synchronization with vLLM. Repository metadata declares Apache-2.0; current upstream pyproject requires Python >=3.11, torch >=2.6.0, Transformers >=4.56.2 (with an explicit excluded version), and additional dependencies including Accelerate/Datasets/PyArrow. This is a useful post-training research reference, but not a drop-in integration: GENESIS V1/V2 are not Transformers PreTrainedModel instances and the current host has no GPU/vLLM. No package install or adapter was performed. Sources: https://github.com/huggingface/trl/releases/tag/v1.21.0, https://github.com/huggingface/trl/blob/main/pyproject.toml, https://github.com/huggingface/trl/blob/main/LICENSE.
- **TorchTitan 0.5.0** remains the more relevant reference for a future native distributed-training backend: PyPI metadata shows Python >=3.11 and BSD-3-Clause; upstream lists FSDP2, HSDP/DDP, tensor/pipeline/context/expert parallelism, activation checkpointing/offload, MXFP8/NVFP4, and pretraining/SFT/LoRA recipes. Its own installation guide recommends matching nightly Torch/TorchAO builds for current features. This is not suitable for the existing CPU-only runtime. Sources: https://pypi.org/project/torchtitan/0.5.0/, https://github.com/pytorch/torchtitan.
- **Axolotl v0.22.0** remains current in the checked GitHub release listing (2026-12-14), Apache-2.0. Release notes highlight Qwen4, speech fine-tuning, expert-parallel MoE and AsyncGRPO on TRL. It is an alternative full fine-tuning stack, not a component to copy into the native GENESIS Trainer. Sources: https://github.com/axolotl-ai-cloud/axolotl/releases/tag/v0.22.0, https://github.com/axolotl-ai-cloud/axolotl/blob/main/LICENSE.
- **Unsloth licensing boundary** was rechecked: the core Python package is Apache-2.0 while optional Desktop/Studio UI components are AGPL-3.0. No UI source was copied. Sources: https://github.com/unslothai/unsloth/blob/main/README.md, https://github.com/unslothai/unsloth/blob/main/LICENSE.
- **LightEval** current repository license remains MIT; the optional v0.13.0 adapter in GENESIS is still not externally runtime-validated because the package and CLI are not installed. Source: https://github.com/huggingface/lighteval/blob/main/LICENSE.

No third-party source files or external model weights were imported as part of this research refresh. All assessed projects remain registered as research-only until a pinned dependency, licence/provenance record, compatibility tests and actual runtime integration are present.


## 2026-12-29 — SUIN.AI / Superintellect and agent-memory research (M5.1.36)

### SUIN.AI

- Official site: https://suin.ai/ . The public product description presents SUIN.AI as a multi-model workspace/platform: access to third-party model families (ChatGPT, Claude, Gemini, Grok, Perplexity and media-generation services), chats, configurable assistants, shared knowledge bases, workspaces/teams, document processing and MediaLab.
- The site describes API/MCP/webhook integrations as upcoming and lists a planned “Superintellect” mode for 2027 with autonomous agents, advanced reasoning, creative work and research. This is a roadmap statement, not evidence that the mode is currently available.
- The public site and the linked documentation landing page do not expose enough implementation detail to verify a proprietary base-model architecture, model weights, training recipe, agent runtime internals or benchmark methodology. Therefore SUIN.AI is treated as a product/UX reference, not as a reproducible model architecture or an open-source dependency.
- Useful product patterns for GENESIS: provider/model routing, workspace-scoped knowledge bases, assistant profiles, document ingestion, audit/access controls, and a distinct orchestration layer above model providers.
- No scraping, account access, reverse engineering or integration was performed.

### Open-source implementation candidates

- **mem0ai/mem0 — Apache-2.0.** The repository describes a persistent agent-memory layer. Its documented architecture combines SQL facts/metadata, vector retrieval and entity linking; its retrieval flow can fuse semantic, keyword and entity signals. Candidate for a future optional adapter behind GENESIS's existing `SemanticMemoryIndex`, not a replacement of the native memory contract. No package installed and no code copied.
- **microsoft/Agensh — MIT.** The repository describes a decentralized multi-agent harness with task claiming, shared workspace/context and asynchronous result verification/merging. The repository page shows an MIT license. Candidate research reference for bounded task coordination; not suitable for direct adoption until GENESIS defines agent permissions, isolation, cancellation, budgets and artifact provenance. No source copied or installed.
- **Decision:** retain both as external references. The immediate M5.1.36 implementation remains native and dependency-free; do not add heavyweight agent/memory frameworks before the application/service boundary is restored.

Sources checked 2026-12-29:
- https://suin.ai/
- https://github.com/mem0ai/mem0
- https://github.com/microsoft/Agensh

## M5.1.36 — tokenizer/context diagnostic

- Added `genesis_model/tokenizer_diagnostics.py` and `experiments/run_m5_1_36_tokenizer_audit.py`.
- Both tokenizers are fitted on the M5.1.35 train split only. Validation, test and fresh evaluation are encode-only. All four source paths must be distinct; SHA-256 values are recorded.
- Character tokenizer train-only vocabulary: 22 symbols. It encodes the existing narrow arithmetic train/validation/test splits, but cannot encode any of the 120 fresh natural-language prompts (120/120 OOV examples; 6,040 unknown characters).
- Byte-BPE vocabulary: 384. It encodes all 120 fresh prompts, but the prompt length is 89–117 tokens (median 111); 0% fit the current 64-token context, while 100% fit 128 tokens.
- On the narrow arithmetic training examples, median serialized prompt+answer length is 20 character tokens vs 5 BPE tokens. This compression does not transfer to the fresh natural-language suite because BPE was trained on narrow arithmetic data.
- Parameter-matched V1 model configurations at block_size=64, one layer and four heads: Character d_model=52 (37,804 parameters), BPE d_model=40 (37,800 parameters), relative difference 0.0106%.
- This is a tokenizer/context diagnostic only. No optimizer steps, model-weight changes or checkpoints were produced. No model-quality conclusion can be drawn from tokenization statistics.


## M5.1.37-A — multilingual dataset source review (2026-12-29)

- Reviewed OpenAssistant/oasst1 (Apache-2.0; human-generated/annotated multilingual conversation data), SonexaAI/ru_eng-dataset (CC-BY-4.0; 60k synthetic bilingual short prompt-response rows), IlyaGusev/ru_turbo_alpaca (CC-BY-4.0; 18,374 Russian synthetic instructions), FineWeb-Edu (ODC-By 1.0 plus Common Crawl Terms), SmolLM-Corpus (ODC-By, ~673 GB), d0rj/ru-instruct (Apache-2.0, ~754k synthetic rows), and pinzhenchen/alpaca-cleaned-ru (CC-BY-NC-4.0).
- OASST1 is the first sample-audit candidate, but only with conservative review/deletion/spam/detoxify filters and PII/safety checks. SonexaAI is suitable only as a simple bilingual baseline. FineWeb-Edu is blocked pending underlying-source rights review; SmolLM-Corpus is impractical for current hardware; non-commercial Alpaca-cleaned is excluded from a broadly reusable corpus.
- Created `data/research/dataset_source_registry_m5_1_37.json` and `docs/M5_1_37_DATASET_SOURCE_AUDIT.md`. Metadata review only: 0 downloads, 0 imported rows, 0 training steps.
