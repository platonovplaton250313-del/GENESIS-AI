# GENESIS AI — Open-weight model selection audit

**Research date:** 2026-12-29. Candidate cards and licenses must be rechecked before a download or production deployment.

## Decision

Keep GENESIS native V1/V2 as the owned architecture/weights track. Add a separate, optional open-weight teacher/backend track for comparative evaluation and future adapter tuning. Do not mix external base weights into native GENESIS checkpoints or claim that a wrapper call is native GENESIS training.

## Candidates

| Model | Published architecture / capabilities | Model licence | Fit and caveats |
|---|---|---|---|
| Google Gemma 4 E2B | 2.3B effective parameters (5.1B including embeddings), text/image/audio, 128K context, built-in reasoning and function calling | Apache-2.0 (model card) | Best first candidate for a multimodal compact-model experiment. Model-card metrics are publisher-reported and must be reproduced locally. Actual memory and latency need a quantized run. |
| OVHaiLLM Olala-v1.0-mini-7A1B | 6.8B total, about 1B active/token, hybrid Mamba-3/attention/MoE, tool use, reasoning, 32K context, text-only | Apache-2.0 | Interesting agent/tool-use candidate. Model card reports weaker competition mathematics, less stored factual knowledge, slow long prompts on CPU and warns generic quantization can produce NaN; use only their validated GGUF/MLX route if pursuing it. |
| Qwen3 family | Multiple dense/MoE sizes, thinking/non-thinking modes, tool use | Apache-2.0 for the listed Qwen3 model family | Broad compatibility baseline; choose an exact size/checkpoint and inspect its model card before any deployment. |
| Microsoft Phi-4-mini-instruct | Lightweight instruction model; model card lists 24 languages and 128K context | MIT | Useful comparison candidate, but model card's default Flash Attention hardware path is GPU-oriented; load/latency on CPU must be measured and not assumed. |

## Benchmark evidence (publisher's own model-card values, not GENESIS measurements)

Gemma 4 model card lists E2B values of 60.0% MMLU Pro, 37.5% AIME 2026 (no tools), 44.0% LiveCodeBench v6 and 43.4% GPQA Diamond. These are useful candidate-selection signals, not independent validation and not measured by this project.

Olala's model card reports 6.8B total parameters and about 1B active per token; it explicitly notes competition math is its weakest listed benchmark category, and says long prompts on CPU can be slow.

## Environment fit

Current engineering container: Python 3.13.5, PyTorch 2.10.0+cpu, CUDA unavailable, and a memory-constrained runtime. `transformers` is not installed and package-index DNS failed during this cycle. No candidate weights were downloaded. Therefore no local load, inference, memory or latency comparison is available yet.

## Next experimental protocol

1. Restore approved package/model-host access and verify exact model card, file hashes, license files and model-specific usage terms.
2. Start with Gemma 4 E2B as the first compact multimodal candidate; keep it in a separate `external_models/` store and never overwrite native GENESIS checkpoints.
3. Run a small CPU/quantized load smoke test only after checking available RAM. Record peak resident memory, cold/warm latency, token throughput and failures.
4. Compare against native GENESIS on a fixed, independently held-out suite for Russian/English reasoning, arithmetic, coding and instruction following.
5. Only consider adapters after stable baseline measurements and license review. The base weights remain third-party; adapter weights are GENESIS artifacts with explicit base-model identity.

No external model weights or datasets were downloaded in this audit. No third-party model is currently connected to GENESIS runtime.
