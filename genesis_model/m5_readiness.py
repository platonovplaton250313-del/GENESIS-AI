"""Read-only readiness gate for the first controlled GENESIS learning run.

This gate checks files, splits, provenance receipts, heuristic corpus findings,
model configuration and basic resources. It does not authenticate sources or
legally verify permissions. Human attestations are explicit CLI flags.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch

from .bpe_tokenizer import ByteBPETokenizer
from .corpus_audit import audit_corpus
from .corpus_integrity import build_corpus_integrity_report
from .corpus_quality import build_corpus_quality_report
from .dataset import load_dataset_manifest
from .independent_benchmark import _load_cases
from .tokenizer import CharacterTokenizer
from .training import TrainingConfig, _join_documents
from .training_supervisor import collect_hardware_diagnostics

_REQUIRED_MODULES = (
    "genesis_model/model.py",
    "genesis_model/tokenizer.py",
    "genesis_model/bpe_tokenizer.py",
    "genesis_model/architecture_v2.py",
    "genesis_model/training.py",
    "genesis_model/training_supervisor.py",
    "genesis_model/inference.py",
    "genesis_model/best_checkpoint.py",
    "genesis_model/experiment_runner.py",
    "genesis_model/controlled_experiment.py",
    "genesis_model/corpus_audit.py",
    "genesis_model/m5_readiness.py",
    "genesis_model/independent_benchmark.py",
    "genesis_model/replicated_comparison.py",
    "genesis_model/evaluation_dashboard.py",
)


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _atomic_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as stream:
            json.dump(payload, stream, ensure_ascii=False, indent=2, sort_keys=True)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temp_name, path)
    except Exception:
        try:
            os.unlink(temp_name)
        except OSError:
            pass
        raise


def _training_configs(shared: dict[str, Any]) -> dict[str, TrainingConfig]:
    required = {
        "seed", "block_size", "d_model", "heads", "layers", "batch_size",
        "gradient_accumulation", "steps", "learning_rate", "eval_interval",
        "checkpoint_interval", "tokenizer_type", "token_budget",
    }
    missing = sorted(required - shared.keys())
    if missing:
        raise ValueError("Missing shared config fields: " + ", ".join(missing))
    if any(type(shared[name]) is not int or shared[name] < 1 for name in (
        "seed", "block_size", "d_model", "heads", "layers", "batch_size",
        "gradient_accumulation", "steps", "eval_interval", "checkpoint_interval",
        "token_budget",
    )):
        raise ValueError("Integer training configuration fields must be positive integers")

    expected_budget = (shared["steps"] * shared["batch_size"] * shared["block_size"]
                       * shared["gradient_accumulation"])
    if shared["token_budget"] != expected_budget:
        raise ValueError(f"token_budget mismatch: expected {expected_budget}, got {shared['token_budget']}")
    learning_rate = shared["learning_rate"]
    if (isinstance(learning_rate, bool) or not isinstance(learning_rate, (int, float))
            or not math.isfinite(float(learning_rate)) or learning_rate <= 0):
        raise ValueError("learning_rate must be finite and positive")

    result: dict[str, TrainingConfig] = {}
    for architecture in ("v1", "v2"):
        config = TrainingConfig(
            block_size=shared["block_size"], d_model=shared["d_model"],
            n_heads=shared["heads"], n_layers=shared["layers"],
            dropout=shared.get("dropout", 0.1), batch_size=shared["batch_size"],
            steps=shared["steps"], learning_rate=float(shared["learning_rate"]),
            eval_interval=shared["eval_interval"], seed=shared["seed"],
            tokenizer_type=shared["tokenizer_type"],
            bpe_vocab_size=shared.get("bpe_vocab_size", 512),
            bpe_min_frequency=shared.get("bpe_min_frequency", 2),
            gradient_accumulation_steps=shared["gradient_accumulation"],
            lr_scheduler=shared.get("lr_scheduler", "constant"),
            warmup_steps=shared.get("warmup_steps", 0),
            checkpoint_interval=shared["checkpoint_interval"],
            mixed_precision=shared.get("mixed_precision", "none"),
            architecture=architecture, n_kv_heads=shared.get("n_kv_heads", 2),
            mlp_multiplier=shared.get("mlp_multiplier", 8 / 3),
        )
        config.validate()
        result[architecture] = config
    return result


def _validate_intake_receipt(manifest_path: Path, records: tuple[dict, ...]) -> dict[str, Any]:
    receipt_path = manifest_path.parent / "dataset_intake_receipt.json"
    if not receipt_path.is_file():
        return {"status": "blocked", "path": str(receipt_path),
                "detail": "Dataset intake receipt is missing"}
    try:
        receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        return {"status": "blocked", "path": str(receipt_path),
                "detail": f"Receipt is unreadable: {type(exc).__name__}: {exc}"}
    receipt_records = receipt.get("records") if isinstance(receipt, dict) else None
    if (not isinstance(receipt, dict) or type(receipt.get("schema_version")) is not int
            or receipt.get("schema_version") != 1 or not isinstance(receipt_records, list)):
        return {"status": "blocked", "path": str(receipt_path),
                "detail": "Receipt schema is invalid"}

    indexed = {}
    for item in receipt_records:
        if not isinstance(item, dict) or not isinstance(item.get("path"), str):
            return {"status": "blocked", "path": str(receipt_path),
                    "detail": "Receipt contains an invalid record"}
        if item["path"] in indexed:
            return {"status": "blocked", "path": str(receipt_path),
                    "detail": "Receipt contains duplicate paths"}
        indexed[item["path"]] = item

    if set(indexed) != {record["path"] for record in records}:
        return {"status": "blocked", "path": str(receipt_path),
                "detail": "Receipt paths do not match manifest paths"}
    for record in records:
        item = indexed[record["path"]]
        expected = {
            "source": record["source"],
            "declared_license": record["license"],
            "content_sha256": record["sha256"],
        }
        if any(item.get(key) != value for key, value in expected.items()):
            return {"status": "blocked", "path": str(receipt_path),
                    "detail": f"Receipt provenance or content hash mismatch: {record['path']}"}
        if (item.get("review_status") != "approved"
                or not isinstance(item.get("rights_evidence"), str)
                or len(item["rights_evidence"].strip()) < 12
                or not isinstance(item.get("reviewed_by"), str)
                or len(item["reviewed_by"].strip()) < 2):
            return {"status": "blocked", "path": str(receipt_path),
                    "detail": f"Human review evidence is incomplete: {record['path']}"}
    return {"status": "pass", "path": str(receipt_path),
            "sha256": _sha256_file(receipt_path), "records": len(indexed),
            "detail": "Receipt matches manifest source metadata and document hashes; legality is not independently verified"}


def _token_lengths(manifest, configs: dict[str, TrainingConfig]) -> dict[str, Any]:
    text_by_split = {
        "train": _join_documents(manifest.train_texts),
        "validation": _join_documents(manifest.validation_texts),
        "test": _join_documents(manifest.test_texts),
    }
    outputs: dict[str, Any] = {}
    for architecture, config in configs.items():
        if config.tokenizer_type == "byte_bpe":
            tokenizer = ByteBPETokenizer.train(
                manifest.train_texts, vocab_size=config.bpe_vocab_size,
                min_frequency=config.bpe_min_frequency,
            )
        else:
            tokenizer = CharacterTokenizer.from_text("\n\n".join(
                (*manifest.train_texts, *manifest.validation_texts, *manifest.test_texts)
            ))
        lengths = {split: len(tokenizer.encode(text)) for split, text in text_by_split.items()}
        outputs[architecture] = {
            "tokenizer_type": config.tokenizer_type,
            "vocab_size": tokenizer.vocab_size,
            "token_lengths": lengths,
            "block_size": config.block_size,
            "all_splits_fit_one_sequence": all(length > config.block_size for length in lengths.values()),
        }
    return outputs


def build_m5_readiness_report(
    project_root: str | Path,
    *,
    manifest_path: str | Path | None = None,
    suite_path: str | Path | None = None,
    config_path: str | Path | None = None,
    shared_config: dict[str, Any] | None = None,
    rights_review_confirmed: bool = False,
    quality_review_confirmed: bool = False,
) -> dict[str, Any]:
    root = Path(project_root).resolve()
    manifest = Path(manifest_path) if manifest_path is not None else root / "data" / "manifest.json"
    if not manifest.is_absolute():
        manifest = root / manifest
    manifest = manifest.resolve()
    suite = Path(suite_path) if suite_path is not None else root / "data" / "benchmark" / "independent_v1.jsonl"
    if not suite.is_absolute():
        suite = root / suite
    suite = suite.resolve()
    config_file = Path(config_path) if config_path is not None else root / "experiment_config.template.json"
    if not config_file.is_absolute():
        config_file = root / config_file
    config_file = config_file.resolve()

    checks: list[dict[str, str]] = []
    def add(name: str, status: str, detail: str) -> None:
        checks.append({"name": name, "status": status, "detail": detail})

    hardware = collect_hardware_diagnostics(root)
    ram_available = hardware.get("ram_available_bytes")
    disk_free = hardware.get("disk_free_bytes")
    add("runtime_cpu", "pass" if (hardware.get("cpu_logical_count") or 0) > 0 else "blocked",
        f"Logical CPUs: {hardware.get('cpu_logical_count')}")
    add("runtime_ram", "pass" if isinstance(ram_available, int) and ram_available >= 1024**3 else "blocked",
        "At least 1 GiB available RAM" if isinstance(ram_available, int) and ram_available >= 1024**3
        else "Less than 1 GiB RAM available or RAM could not be measured")
    add("runtime_disk", "pass" if isinstance(disk_free, int) and disk_free >= 1024**3 else "blocked",
        "At least 1 GiB free disk" if isinstance(disk_free, int) and disk_free >= 1024**3
        else "Less than 1 GiB free disk or disk could not be measured")

    missing_modules = [relative for relative in _REQUIRED_MODULES if not (root / relative).is_file()]
    add("neural_core_inventory", "pass" if not missing_modules else "blocked",
        "Required model/training/evaluation modules are present" if not missing_modules
        else "Missing: " + ", ".join(missing_modules))

    if shared_config is not None:
        if not isinstance(shared_config, dict):
            config = {}
            config_error = "Provided shared_config must be a JSON object"
        else:
            config = dict(shared_config)
            config_error = None
    elif not config_file.is_file():
        config = {}
        config_error = f"Configuration file not found: {config_file}"
    else:
        try:
            value = json.loads(config_file.read_text(encoding="utf-8"))
            if not isinstance(value, dict):
                raise ValueError("Configuration root must be an object")
            config = value
            config_error = None
        except (OSError, UnicodeDecodeError, json.JSONDecodeError, ValueError) as exc:
            config = {}
            config_error = f"{type(exc).__name__}: {exc}"
    training_configs = None
    try:
        if config_error:
            raise ValueError(config_error)
        training_configs = _training_configs(config)
        add("v1_v2_training_config", "pass", "Both architecture configs validate; shared token budget is consistent")
    except Exception as exc:
        add("v1_v2_training_config", "blocked", f"{type(exc).__name__}: {exc}")

    benchmark_summary: dict[str, Any] | None = None
    try:
        cases = _load_cases(suite)
        benchmark_summary = {"path": str(suite), "sha256": _sha256_file(suite),
                             "cases": len(cases),
                             "categories": sorted({case.category for case in cases})}
        add("independent_benchmark", "pass", f"Validated {len(cases)} held-out task cases")
    except Exception as exc:
        add("independent_benchmark", "blocked", f"{type(exc).__name__}: {exc}")

    dataset_summary: dict[str, Any] | None = None
    quality_report: dict[str, Any] | None = None
    integrity_report: dict[str, Any] | None = None
    corpus_audit_report: dict[str, Any] | None = None
    receipt_report: dict[str, Any] | None = None
    if not manifest.is_file():
        add("dataset_manifest", "blocked", f"Manifest not found: {manifest}")
    else:
        try:
            loaded = load_dataset_manifest(manifest)
            dataset_summary = {
                "path": str(manifest), "sha256": _sha256_file(manifest),
                "documents": len(loaded.records),
                "document_counts": {name: len(getattr(loaded, f"{name}_texts"))
                                    for name in ("train", "validation", "test")},
                "characters": {"train": sum(map(len, loaded.train_texts)),
                               "validation": sum(map(len, loaded.validation_texts)),
                               "test": sum(map(len, loaded.test_texts))},
                "declared_languages": sorted({str(record["language"]) for record in loaded.records}),
                "declared_licenses": sorted({str(record["license"]) for record in loaded.records}),
            }
            add("dataset_manifest", "pass", "Manifest schema, paths, UTF-8 files, split membership and exact duplicates validated")
            receipt_report = _validate_intake_receipt(manifest, loaded.records)
            add("dataset_intake_receipt", receipt_report["status"], receipt_report["detail"])
            quality_report = build_corpus_quality_report(manifest)
            integrity_report = build_corpus_integrity_report(manifest)
            corpus_audit_report = audit_corpus(manifest)
            warning_count = len(quality_report.get("warnings", [])) + len(integrity_report.get("warnings", []))
            if corpus_audit_report["status"] == "blocked":
                quality_status = "blocked"
                quality_detail = "; ".join(corpus_audit_report["blocking_reasons"])
            elif warning_count and not quality_review_confirmed:
                quality_status = "blocked"
                quality_detail = (f"{warning_count} heuristic warning(s); explicit human review confirmation required")
            else:
                quality_status = "pass"
                quality_detail = (f"{warning_count} heuristic warning(s); human review confirmation recorded"
                                  if warning_count else
                                  "No blocking split-integrity findings; heuristic checks completed")
            add("corpus_quality_and_integrity_review", quality_status, quality_detail)
        except Exception as exc:
            add("dataset_manifest", "blocked", f"{type(exc).__name__}: {exc}")

    if dataset_summary is not None and training_configs is not None:
        try:
            lengths = _token_lengths(loaded, training_configs)
            dataset_summary["tokenization_preflight"] = lengths
            enough = all(row["all_splits_fit_one_sequence"] for row in lengths.values())
            add("split_token_lengths", "pass" if enough else "blocked",
                "Each train/validation/test split contains more than one configured context window"
                if enough else "At least one split is too short for block_size + 1 tokens")
        except Exception as exc:
            add("split_token_lengths", "blocked", f"{type(exc).__name__}: {exc}")

    add("manual_rights_review", "pass" if rights_review_confirmed else "blocked",
        "Operator attests source terms and permissions were manually reviewed; tool does not verify legality"
        if rights_review_confirmed else
        "Manual source terms and permission review must be completed and explicitly confirmed")

    blocked = [item for item in checks if item["status"] == "blocked"]
    review = [item for item in checks if item["status"] == "review"]
    return {
        "schema_version": 1,
        "project": "GENESIS AI",
        "stage": "M5.0 Dataset Review & Baseline Readiness",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "status": "blocked" if blocked else ("review_required" if review else "ready_for_short_baseline"),
        "training_started": False,
        "training_authorized": False,
        "project_root": str(root),
        "hardware": hardware,
        "configuration": {"path": (str(config_file) if shared_config is None else None),
                          "source": ("file" if shared_config is None else "provided_shared_config"),
                          "values": config if config else None},
        "dataset": dataset_summary,
        "dataset_quality": quality_report,
        "dataset_integrity": integrity_report,
        "corpus_audit": corpus_audit_report,
        "dataset_intake_receipt": receipt_report,
        "benchmark_suite": benchmark_summary,
        "manual_attestations": {
            "rights_review_confirmed": rights_review_confirmed,
            "quality_review_confirmed": quality_review_confirmed,
            "tool_legal_verification": False,
        },
        "checks": checks,
        "blocked_checks": len(blocked),
        "review_checks": len(review),
        "limitations": [
            "Metadata and receipt checks do not independently prove license legality or source authenticity.",
            "Near-duplicate and quality checks are deterministic heuristics and require human interpretation.",
            "Passing this gate authorizes consideration of a short baseline only; it does not authorize an 11-hour run.",
            "GPU support is reported but not required; target-machine throughput and memory must be measured separately.",
        ],
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", default=str(Path(__file__).resolve().parent.parent))
    parser.add_argument("--manifest", default=None)
    parser.add_argument("--suite", default=None)
    parser.add_argument("--config", default=None)
    parser.add_argument("--output", default=None)
    parser.add_argument("--rights-review-confirmed", action="store_true",
                        help="Attest that source terms and usage permissions were manually reviewed")
    parser.add_argument("--quality-review-confirmed", action="store_true",
                        help="Attest that heuristic corpus findings were manually reviewed")
    args = parser.parse_args(argv)
    root = Path(args.root).resolve()
    output = Path(args.output) if args.output else root / "artifacts" / "m5_readiness.json"
    if not output.is_absolute():
        output = root / output
    report = build_m5_readiness_report(
        root, manifest_path=args.manifest, suite_path=args.suite,
        config_path=args.config,
        rights_review_confirmed=args.rights_review_confirmed,
        quality_review_confirmed=args.quality_review_confirmed,
    )
    _atomic_json(output.resolve(), report)
    print(json.dumps({"status": report["status"], "report": str(output.resolve()),
                      "blocked_checks": report["blocked_checks"],
                      "training_started": False}, ensure_ascii=False, indent=2))
    return 0 if report["status"] == "ready_for_short_baseline" else 2


if __name__ == "__main__":
    raise SystemExit(main())
