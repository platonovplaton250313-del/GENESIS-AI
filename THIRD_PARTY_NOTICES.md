# Third-party project and dependency notices

No third-party source code, model weights, training datasets or benchmark datasets were copied into this recovery bundle.

| Project / dependency | Repository/package licence | Use in GENESIS snapshot | Source copied? | Model weights/data copied? |
|---|---|---|---:|---:|
| PyTorch | BSD-style | Native tensor/model/training runtime dependency | No | No |
| NumPy | BSD-3-Clause | RNG and numerical support dependency | No | No |
| Safetensors | Apache-2.0 | Installed dependency used by `safe_checkpoint.py` | No | No |
| EleutherAI/lm-evaluation-harness | MIT | Optional backend API; adapter source is GENESIS code | No | No |
| Lightning-AI/LitGPT | Apache-2.0 | Architecture/training research reference only | No | No |
| huggingface/trl | Apache-2.0 | Post-training research reference only | No | No |
| huggingface/transformers | Apache-2.0 | Interoperability research reference only | No | No |
| huggingface/tokenizers | Apache-2.0 | Tokenizer research reference only | No | No |
| axolotl-ai-cloud/axolotl | Apache-2.0 | Fine-tuning research reference only | No | No |
| vLLM | Apache-2.0 | Serving research reference only | No | No |
| llama.cpp | MIT | Quantized inference research reference only | No | No |
| meta-pytorch/torchtune | BSD-3-Clause | Historical training research reference only | No | No |
| huggingface/peft | Apache-2.0 | LoRA/PEFT research reference; no code imported | No | No |
| facebookresearch/faiss | MIT | Optional vector-search backend interface; package not installed in this environment | No | No |
| deepset-ai/haystack | Apache-2.0 | RAG/orchestration research reference only | No | No |
| langchain-ai/langgraph | MIT | Agent graph orchestration research reference only | No | No |
| OpenHands/OpenHands | MIT (community repository) | Coding-agent workflow research reference only | No | No |
| huggingface/accelerate | Apache-2.0 | Native PyTorch device/distributed wrapper research reference only | No | No |
| deepspeedai/DeepSpeed | Apache-2.0 | Distributed training research reference only | No | No |
| hiyouga/LLaMA-Factory | Apache-2.0 | External HF-model fine-tuning research reference only | No | No |
| unslothai/unsloth | Apache-2.0 core; AGPL-3.0 desktop/studio UI | GPU fine-tuning research reference only; no source imported | No | No |

A repository-level code licence does not grant training rights to separately hosted model weights, datasets, benchmark sets or assets. Each asset requires its own licence and provenance review. The optional lm-evaluation-harness dependency is pinned to upstream commit `9da15d3c8b63e9558c30623c84eded26d27d6fb2` (upstream pyproject version 0.4.14.dev0, MIT). Its source was not copied. The dependency was not installed or executed in this cycle because DNS resolution to GitHub and PyPI failed. The optional `faiss-cpu` extra is also not installed; no FAISS source or binary was copied.

| pytorch/ao (TorchAO) | BSD-3-Clause | Quantization research only; not installed or integrated | No | No |

| pytorch/torchtitan | BSD-3-Clause | Large-scale training research reference only; no code imported | No | No |

| huggingface/lighteval | MIT | Optional `lighteval==0.13.0` evaluation dependency; GENESIS adapter calls its public custom-model interface | No | No |

The LightEval package was reviewed from its v0.13.0 tagged source and official version-specific documentation. It was not installed in the restricted environment; no source files were copied.
