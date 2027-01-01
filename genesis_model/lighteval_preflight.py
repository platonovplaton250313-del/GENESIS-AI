"""Check whether the optional LightEval runtime can load the GENESIS adapter."""
from __future__ import annotations

import importlib
import importlib.metadata
import importlib.util
import inspect
import json
import re
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

REQUIRED_METHODS = ("greedy_until", "loglikelihood", "loglikelihood_rolling")
REQUIRED_PROPERTIES = ("tokenizer", "add_special_tokens", "max_length")
REQUIRED_RESPONSE_FIELDS = (
    "text", "logprobs", "input_tokens", "output_tokens",
    "argmax_logits_eq_gold", "unconditioned_logprobs",
)
REQUIRED_DOC_FIELDS = (
    "query", "choices", "generation_size", "stop_sequences",
    "unconditioned_query", "use_logits",
)
EXPECTED_MIN_VERSION = "0.13.0"
EXPECTED_MAX_VERSION = "0.13.1"


def run_preflight() -> dict[str, Any]:
    report: dict[str, Any] = {
        "schema_version": 1,
        "checked_utc": datetime.now(timezone.utc).isoformat(),
        "runtime": "lighteval",
        "status": "blocked",
        "reason": None,
        "expected_version_range": f">={EXPECTED_MIN_VERSION},<{EXPECTED_MAX_VERSION}",
        "installed_version": None,
        "cli_found": bool(shutil.which("lighteval")),
        "adapter": {
            "imported": False,
            "runtime_available": False,
            "class_concrete": False,
            "required_methods": list(REQUIRED_METHODS),
            "required_properties": list(REQUIRED_PROPERTIES),
            "issues": [],
        },
    }
    if importlib.util.find_spec("lighteval") is None:
        report["reason"] = "LightEval is not installed; custom model loading cannot be verified"
        return report

    try:
        version = importlib.metadata.version("lighteval")
        report["installed_version"] = version
        def version_tuple(value: str) -> tuple[int, int, int]:
            match = re.fullmatch(r"(\d+)\.(\d+)\.(\d+)(?:\+[A-Za-z0-9.-]+)?", value)
            if not match:
                raise ValueError("unrecognized LightEval version format")
            return tuple(int(part) for part in match.groups())

        parsed = version_tuple(version)
        if not version_tuple(EXPECTED_MIN_VERSION) <= parsed < version_tuple(EXPECTED_MAX_VERSION):
            report["status"] = "incompatible"
            report["reason"] = "Installed LightEval version is outside the tested adapter range"
            return report

        abstract = importlib.import_module("lighteval.models.abstract_model")
        output = importlib.import_module("lighteval.models.model_output")
        requests = importlib.import_module("lighteval.tasks.requests")
        base_class = getattr(abstract, "LightevalModel")
        response_class = getattr(output, "ModelResponse")
        doc_class = getattr(requests, "Doc")
        adapter_module = importlib.import_module("genesis_model.lighteval_adapter")
        adapter_class = getattr(adapter_module, "GenesisLightEvalModel")
        issues: list[str] = []
        if not issubclass(adapter_class, base_class):
            issues.append("GenesisLightEvalModel does not inherit from installed LightevalModel")
        abstract_methods = sorted(getattr(adapter_class, "__abstractmethods__", set()))
        if abstract_methods:
            issues.append("unimplemented abstract methods: " + ", ".join(abstract_methods))
        for name in REQUIRED_METHODS:
            if not callable(getattr(adapter_class, name, None)):
                issues.append(f"missing method: {name}")
        for name in REQUIRED_PROPERTIES:
            if not isinstance(inspect.getattr_static(adapter_class, name, None), property):
                issues.append(f"missing property: {name}")
        for name in REQUIRED_RESPONSE_FIELDS:
            if name not in inspect.signature(response_class).parameters:
                issues.append(f"ModelResponse missing field: {name}")
        for name in REQUIRED_DOC_FIELDS:
            if name not in getattr(doc_class, "__dataclass_fields__", {}):
                issues.append(f"Doc missing field: {name}")

        report["adapter"] = {
            "imported": True,
            "runtime_available": bool(getattr(adapter_module, "LIGHTEVAL_AVAILABLE", False)),
            "class_concrete": not bool(abstract_methods),
            "required_methods": list(REQUIRED_METHODS),
            "required_properties": list(REQUIRED_PROPERTIES),
            "issues": issues,
        }
        if issues:
            report["status"] = "incompatible"
            report["reason"] = "Installed LightEval interface is incompatible with the GENESIS adapter"
            return report
        if not report["cli_found"]:
            report["status"] = "incomplete"
            report["reason"] = "LightEval Python API is compatible but its CLI executable is not on PATH"
            return report
        report["status"] = "passed"
        report["reason"] = "Installed LightEval API, model contract, response schema, Doc schema and CLI are available"
        return report
    except Exception as exc:
        report["status"] = "failed"
        report["reason"] = f"LightEval preflight failed ({type(exc).__name__})"
        return report


def main() -> int:
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    report = run_preflight()
    rendered = json.dumps(report, ensure_ascii=False, indent=2) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered, encoding="utf-8")
    print(rendered, end="")
    return 0 if report["status"] == "passed" else 2 if report["status"] == "blocked" else 1


if __name__ == "__main__":
    raise SystemExit(main())
