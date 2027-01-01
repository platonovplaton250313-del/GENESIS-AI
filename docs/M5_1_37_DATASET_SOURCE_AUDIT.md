# M5.1.37-A — Broader-corpus source audit

**Status: research only. No dataset was downloaded, imported or approved for training.**

## Candidate ranking by current evidence

| Dataset | Declared licence | Scope | Current disposition |
|---|---|---|---|
| [OpenAssistant/oasst1](https://huggingface.co/datasets/OpenAssistant/oasst1) | Apache-2.0 | Human-generated, human-annotated conversation corpus; 35 languages incl. Russian/English | First sample-audit candidate; filter review/deletion/spam/toxicity and preserve provenance |
| [SonexaAI/ru_eng-dataset](https://huggingface.co/datasets/SonexaAI/ru_eng-dataset) | CC-BY-4.0 | 60k synthetic bilingual short prompt-response examples | Small bilingual baseline only; limited public contributor history and simple tasks |
| [IlyaGusev/ru_turbo_alpaca](https://huggingface.co/datasets/IlyaGusev/ru_turbo_alpaca) | CC-BY-4.0 | 18,374 Russian ChatGPT-generated instructions | Supplement only; attribution and factuality checks required |
| [HuggingFaceFW/fineweb-edu](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu) | ODC-By 1.0 | Large Common Crawl-derived educational text | Blocked pending source-level rights review and Common Crawl Terms review |
| [HuggingFaceTB/smollm-corpus](https://huggingface.co/datasets/HuggingFaceTB/smollm-corpus) | ODC-By | About 673 GB, English subsets | Deferred: far too large for current host; component-level provenance required |
| [d0rj/ru-instruct](https://huggingface.co/datasets/d0rj/ru-instruct) | Apache-2.0 | About 754k synthetic Russian/code-tagged rows | Deferred pending origin, quality, safety and code-source audit |
| [pinzhenchen/alpaca-cleaned-ru](https://huggingface.co/datasets/pinzhenchen/alpaca-cleaned-ru) | CC-BY-NC-4.0 | About 51.8k Russian rows | Excluded from broadly reusable training due non-commercial restriction |

## Main findings

- OASST1 is the strongest initial candidate for human-authored bilingual conversation because its dataset card describes a 35-language crowdsourced corpus with human annotations and quality ratings. The current Hub view reports about 84.4k train rows. The metadata includes review, deletion and detoxification fields; those must be used for conservative filtering. Raw unfiltered ingestion is not approved.
- SonexaAI's bilingual dataset is synthetic and declares CC-BY-4.0, with 59k train and 1k validation examples. Its short everyday-dialogue scope makes it useful for tokenizer/language-format baselines, not advanced reasoning.
- RuTurboAlpaca is Russian-only, synthetic and CC-BY-4.0; it is a possible small supplement, not a general corpus.
- FineWeb-Edu declares ODC-By 1.0, but its card also points to Common Crawl Terms of Use. A dataset-level licence label does not settle rights for every underlying web document.
- SmolLM-Corpus is too large for the current host and consists of multiple subsets whose source and terms must be reviewed separately.
- The Russian Alpaca-cleaned dataset declares CC-BY-NC-4.0 and is excluded from a broadly reusable training path unless a separate rights basis is established.

## Required gate before any download/training

1. Pin dataset repository revision and record card/LICENCE bytes and hashes.
2. Review licence obligations and any upstream/source terms per component.
3. Inspect a bounded sample without exposing unsafe content in logs.
4. Filter deleted, spam, low-quality, unsafe and PII-bearing rows; preserve source IDs and filter reasons.
5. Detect exact and near duplicates across every source and split before splitting.
6. Create immutable train/validation/test files and manifest; fit tokenizer on train only.
7. Freeze a separate evaluation suite before any optimizer step.

## Current execution status

- Dataset downloads: 0.
- Imported rows: 0.
- Training steps: 0.
- Weight changes: none.
- Registry: `data/research/dataset_source_registry_m5_1_37.json`.

## M5.1.37-B — bounded ingestion gate implementation

- Added `genesis_model/dataset_ingestion_gate.py` with an explicit source attestation, local SHA-256 verification for dataset-card and licence bytes, a conservative canonical-row filter, PII-pattern screening (email/phone), exact and near-duplicate rejection, deterministic train/validation/test assignment, provenance metadata, and machine-readable audit output.
- Added an OASST1 schema adapter for reviewed parent/assistant pairs. It requires `review_result=true`, `review_count>=2`, `deleted=false`, non-synthetic messages, `tree_state=ready_for_export`, answer `rank=0`, matching `ru`/`en` language, and zero values for the available risk labels (`spam`, `pii`, `not_appropriate`, `hate_speech`, `sexual_content`, `violence`). It is a conservative metadata filter, not a semantic safety classifier; human sample review remains mandatory.
- The public Hugging Face viewer currently exposes OASST1 fields including `message_id`, `parent_id`, `text`, `role`, `lang`, `review_count`, `review_result`, `deleted`, `rank`, `synthetic`, `detoxify`, `message_tree_id`, `tree_state`, and `labels`. The displayed train split has about 84.4k rows and validation about 4.4k rows. See the [official dataset viewer](https://huggingface.co/datasets/OpenAssistant/oasst1) and the [validation schema/sample view](https://huggingface.co/datasets/OpenAssistant/oasst1/viewer/OpenAssistant--oasst1/validation). The viewer currently labels the dataset Apache-2.0. These live viewer facts do not pin an immutable repository revision or replace local licence-file verification.
- The gate is deliberately bounded to 1,000 candidate records (2,000 raw OASST messages) per sample. It does not fetch remote data, perform semantic PII detection, authenticate reviewer identity, prove legal rights, or authorize training.
- No OASST1 bytes were downloaded or imported in this milestone. No source revision, dataset-card bytes or licence-file bytes have yet been pinned locally; therefore no actual dataset sample audit has been run.
