# GENESIS AI — integration registry

| Component | Status | Dependency | How integrated | Verification | Limitation |
|---|---|---|---|---|---|
| PyTorch | Active | `torch>=2.0` | Native model/training/inference | Unit tests and CPU smoke-run | Installed build is CPU-only |
| NumPy | Active | `numpy>=1.24` | RNG state and numerical support | Seed/resume tests | No special accelerator support |
| Safetensors | Integrated | `safetensors>=0.4` | `genesis_model/safe_checkpoint.py`, training/SFT companion inference checkpoint | Round-trip, V1/V2 tied weights, tamper/symlink tests | Optimizer/RNG resume file remains `.pt` |
| EleutherAI lm-evaluation-harness | Adapter implemented; external integration pending | Optional `lm-eval` from immutable upstream commit `9da15d3c8b63e9558c30623c84eded26d27d6fb2` (optional extra) | `genesis_model/lm_eval_adapter.py`; `lm_eval.models` entry point in `pyproject.toml` | Adapter and preflight tests; package metadata test; external registry runtime not installed | Harness not installed; no external benchmark executed; no BOS/EOS, no chat templates, single-request inference |
| Semantic memory | Integrated (NumPy baseline) | NumPy; optional `faiss-cpu` extra | `genesis_model/semantic_memory.py`; provenance, exact cosine ranking, safe NPZ persistence and hash-bound manifest | 6 focused tests | Requires a separately supplied embedding encoder; FAISS path not installed/verified |
| FAISS | Optional accelerator declared | `faiss-cpu>=1.9` optional extra | `SemanticMemoryIndex(backend="faiss")` | Missing-dependency guard tested; live FAISS unavailable | PyPI access blocked in current environment |
| Claude API | Adapter only | API key via environment | Dual Teacher provider | Local contract tests only | No credential, no live request |
| OpenAI API | Adapter only | API key via environment | Dual Teacher provider | Local contract tests only | No credential, no live request |
| TRL | Evaluated, not integrated | Optional | Research reference | Compatibility review only | `transformers`/`trl` not installed; no verified adapter |
| Transformers | Evaluated, not integrated | Optional | Interop candidate | Compatibility review only | Not installed; no external weights imported |
| Tokenizers | Evaluated, not integrated | Optional | Tokenizer comparison candidate | Research review only | Preserve tokenizer IDs; benchmark before switch |
| PEFT | Evaluated, not integrated | Optional | Future LoRA/adapter bridge | Research review only | Custom GENESIS architecture is not a drop-in PEFT Transformers model |
| Haystack | Evaluated, not integrated | Optional | Future service-level RAG pipelines | Research review only | Restore canonical app service layer first |
| LangGraph | Evaluated, not integrated | Optional | Future stateful agent orchestration | Research review only | Define agent permissions and service boundaries first |
| OpenHands | Evaluated, not integrated | Separate tool/service | Coding-agent workflow reference | Research review only | Requires disposable sandbox and strict tool permissions |
| Accelerate | Evaluated, not integrated | Optional | Device/distributed wrapper around native PyTorch training | Research review only | No GPU/distributed target on current host |
| DeepSpeed | Evaluated, not integrated | Optional | Future large-scale distributed training | Research review only | Excessive for current CPU-only research model |
| LLaMA-Factory | Evaluated, not integrated | Separate external-model experiment | External HF model training workflows | Research review only | No imported external model or dataset; native trainer remains separate |
| Unsloth | Evaluated, not integrated | Separate external-model experiment | Memory-efficient tuning workflow | Research review only | Core Apache-2.0; desktop/studio UI AGPL-3.0; no supported GPU environment here |
| Axolotl | Evaluated, not integrated | Optional | Fine-tuning candidate | Version/license review | Hardware/dependency footprint not suitable for current environment |
| vLLM | Evaluated, not integrated | Optional | Serving candidate | License/capability review | No suitable GPU; no install |
| llama.cpp | Evaluated, not integrated | Optional | GGUF inference candidate | License/capability review | No GGUF artifact or server integration |

| Project / component | Current technical fit | Status after M5.1.28 | Next gate |
|---|---|---|---|
| EleutherAI lm-evaluation-harness | External evaluation via `lm_eval.models` entry point | GENESIS adapter and entry point declared; local adapter tests pass; external package/CLI not installed | Install an immutable compatible upstream commit and run fixture task |
| GENESIS native benchmark | Math, logic, language, programming syntax, instruction following and held-out next-token perplexity | Implemented; 6 new tests pass; only temporary random-checkpoint integration smoke | Run against approved retained checkpoint and independently governed held-out dataset |
| TorchAO | Quantization candidate; repository says feature development is being minimized and workflows are consolidating | Research only; no dependency or code integrated | Reassess the target APIs/hardware before implementation |
| PEFT | Parameter-efficient tuning of Transformers-compatible models | Research only; custom GENESIS architecture is not a drop-in target | Build/test an explicit native GENESIS adapter before attempting LoRA |

| TorchTitan | Evaluated, not integrated | Separate research backend | Future large-scale native pretraining/post-training adapter | Upstream architecture/license review | BSD-3-Clause; active upstream as of 2026-12-29; not suitable for current CPU-only host and no model recipe compatibility tested |

| M5.1.28-C evaluation/train firewall | Integrated | Existing dataset manifest loader | `genesis_model/independent_benchmark.py` verifies path, raw hash and normalized document hash against training manifest | 5 new tests; full suite 96 passed | Exact document reuse only; semantic contamination remains out of scope |


| M5.1.28-B external evaluator preflight | Implemented; runtime blocked | `genesis_model/lm_eval_preflight.py` checks installed distribution metadata, entry-point target, `get_model("genesis-native")`, LM subclass and abstract methods | Six preflight tests; real invocation reports blocked because `lm-eval` is not installed | Does not substitute a shim test for external runtime validation |


| GENESIS lm-eval scoring adapter M5.1.29 | Local implementation hardening complete | Per-target maximal-context causal scoring and batched gather in `genesis_model/lm_eval_adapter.py` | Per-token reference parity tests against actual GENESIS V1 and V2; full suite 104 passed | External harness plugin discovery remains blocked until pinned dependency is installed |


| TorchTitan 0.5.0 (BSD-3-Clause) | Research reference refreshed 2026-12-29; not integrated | PyPI 0.5.0 and upstream PyTorch-native pretraining/SFT/RL stack reviewed | No source copied or installed; current GENESIS host has CPU-only `torch 2.10.0+cpu`, no CUDA, and no distributed accelerator topology | Reassess after an accelerator environment and compatible PyTorch version are available; build an explicit native GENESIS trainer adapter before any adoption |
| lm-evaluation-harness immutable pin | Pin still aligned with latest visible main history | SHA `9da15d3c8b63e9558c30623c84eded26d27d6fb2`; model plugin entry points documented in current upstream | Local GENESIS wheel entry-point metadata passes; real external package remains unavailable | Install pinned source in a disposable env and validate real registry discovery |


| Component | State after M5.1.30 | Evidence |
|---|---|---|
| Native benchmark uncertainty reporting | Integrated | Wilson intervals by suite/category in `genesis_model/independent_benchmark.py` |
| Paired checkpoint comparison | Integrated | Per-case validation plus exact McNemar statistics in `compare_independent_reports` |
| LightEval v0.13.0 | Adapter implemented; external runtime blocked | MIT; stable API pinned in `pyproject.toml`; custom model adapter and preflight added |
| HELM / BIG-bench | Research references only | HELM maintenance mode; BIG-bench archived; benchmark/data provenance still required |

| LightEval adapter M5.1.31-B | Locally implemented and hardened; runtime blocked | `genesis_model/lighteval_adapter.py`, `genesis_model/lighteval_preflight.py`; 16 targeted tests, including PMI log-probabilities, explicit raw-logit rejection and dynamic loader import | Actual LightEval 0.13.0 package/CLI absent; no official task executed | Install pinned optional extra from approved package source, verify actual custom-model loader and run a tiny local fixture |

| Component | State after M5.1.34 | Verification / constraints |
|---|---|---|
| SFT context windowing | Integrated in native GENESIS SFT | Accepts short sequences, right-padded labels are masked, final long-sequence window included; `tests/test_sft_windowing.py` |
| Evaluation split firewall | Integrated | Train and validation records are protected; explicit test split is evaluation-only; exact path/raw/normalized-document hashing only, no semantic contamination detection |
| M5.1.34 compact SFT candidate | Research experiment only | 1,600 optimizer steps; 8/119 exact arithmetic outputs, all subtraction; PPL trade-off; not production-approved |
| LightEval 0.13.0 | Adapter only; real runtime blocked | Stable v0.13.0 docs checked; package/CLI unavailable locally due DNS; no external task run |
| TorchTitan 0.5.0 | Research only | BSD-3-Clause; active upstream and scale-focused, but requires recent PyTorch/nightly capabilities and accelerators; no integration |
| TRL v1.21.0 | Research only; supersedes earlier v1.20.0 review | Apache-2.0; current release reviewed 2026-12-29; AsyncGRPO tree-attention and vLLM weight-sync updates checked; no integration or package install |

| Package 0.1.9 | Built and locally install-verified | Wheel 139462 bytes, SHA-256 `80a1193421896c248a28d295ae988a545e986f4fddfec7be86a5fbf6ee686f2c`; import version and `lm_eval.models` entry point verified | External lm-eval/LightEval runtime remains blocked; metadata alone is not runtime discovery |



| M5.1.35 validation-selected SFT | Native GENESIS SFT | Implemented | Best-validation-only checkpoint selection with separate `.pt`/Safetensors artifacts, SHA-bound sidecar and resume preservation | `genesis_model/sft.py`, `tests/test_sft_best_checkpoint.py`, `artifacts/M5_1_35_CHECKPOINT_AUDIT.json` | Research-only; does not establish production promotion or broad capability gain |
| M5.1.35 decontamination integrity | Native data audit | Implemented | Exact arithmetic-expression triple scan against every available `.txt`/`.jsonl` experiment source after training data existed | `data/experiments/m5_1_35_fresh_generalization/decontamination_report_final_v2.json`, `tests/test_m5_1_35_integrity.py` | Exact overlap only; semantic/paraphrase similarity is not detected |
| TRL v1.20.0 | Research reference | Not integrated | SFT/DPO/GRPO/KTO/reward/distillation options reviewed; Apache-2.0 | `OPEN_SOURCE_RESEARCH.md` | No actual runtime validation; do not use until dependency and native model adapter compatibility are tested |
| Axolotl v0.22.0 | Research reference | Not integrated | Fine-tuning framework reviewed; Apache-2.0 | `OPEN_SOURCE_RESEARCH.md` | Larger stack; no package install or model integration |

| Package 0.1.10 | Built and install-verified locally | Wheel 141609 bytes, SHA-256 `c8417182b2370586bbc43332935ef82b4782e624c9d61580a2480cb414d5302f`; `genesis-native` metadata entry point verified | External lm-eval/LightEval packages are still absent; runtime discovery/task execution is not claimed |

| TRL v1.21.0 same-day release review | Research only | 2026-12-29 release notes and current dependency/license metadata checked | `OPEN_SOURCE_RESEARCH.md` | Not a drop-in for native GENESIS; no Transformers model wrapper, vLLM/GPU environment or external runtime validation |



## M5.1.36 research-only candidates and native diagnostic

| Candidate | Licence / status | Decision | Evidence / limitation |
|---|---|---|---|
| SUIN.AI | Proprietary; no public source licence found | Product/UX reference only | Multi-model workspace, assistant profiles, team workspaces, knowledge bases and media tools; public roadmap lists Superintellect for 2027. Public docs do not disclose model internals. |
| [Mem0](https://github.com/mem0ai/mem0) | Apache-2.0; not installed | Optional future memory adapter | SQL + vector + entity-aware memory architecture; evaluate against native SemanticMemoryIndex before adoption. |
| [Microsoft Agensh](https://github.com/microsoft/Agensh) | MIT; not installed | Multi-agent design reference | Decentralized task claiming/shared workspace/verification; GENESIS needs bounded permissions and isolated execution first. |
| GENESIS tokenizer diagnostics | Native code | Implemented | Train-only Character/BPE fitting, OOV and context coverage, SHA-256 data binding, parameter-matched V1 configuration; 3 new tests. No weights changed. |
