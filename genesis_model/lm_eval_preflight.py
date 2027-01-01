"""Verify actual lm-evaluation-harness plugin discovery for GENESIS.

This preflight deliberately distinguishes package metadata from runtime
registration. A declared setuptools entry point is not considered integrated
until the installed harness resolves ``genesis-native`` to the expected class.
"""
from __future__ import annotations

import argparse
import importlib
import importlib.metadata
import json
import platform
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

PLUGIN_GROUP = "lm_eval.models"
PLUGIN_ALIAS = "genesis-native"
PLUGIN_TARGET = "genesis_model.lm_eval_adapter:GenesisLM"
REQUIRED_METHODS = ("loglikelihood", "loglikelihood_rolling", "generate_until")


def _find_entrypoint(entry_points: Iterable[Any]) -> Any | None:
    return next((ep for ep in entry_points if getattr(ep, "name", None) == PLUGIN_ALIAS), None)


def _contract_issues(model_class: Any, base_class: Any) -> list[str]:
    issues: list[str] = []
    if not isinstance(model_class, type):
        return ["resolved plugin is not a class"]
    try:
        if not issubclass(model_class, base_class):
            issues.append("resolved plugin is not a subclass of lm_eval.api.model.LM")
    except TypeError:
        issues.append("harness LM base class is invalid")
    for method in REQUIRED_METHODS:
        if not callable(getattr(model_class, method, None)):
            issues.append(f"missing callable method: {method}")
    abstract = sorted(getattr(model_class, "__abstractmethods__", ()))
    if abstract:
        issues.append("unimplemented abstract methods: " + ", ".join(abstract))
    actual_target = f"{getattr(model_class, '__module__', '')}:{getattr(model_class, '__name__', '')}"
    if actual_target != PLUGIN_TARGET:
        issues.append(f"resolved class target mismatch: {actual_target}")
    return issues


def run_preflight() -> dict[str, Any]:
    report: dict[str, Any] = {
        "schema_version": 1,
        "checked_utc": datetime.now(timezone.utc).isoformat(),
        "python": platform.python_version(),
        "plugin_group": PLUGIN_GROUP,
        "plugin_alias": PLUGIN_ALIAS,
        "expected_target": PLUGIN_TARGET,
        "status": "blocked",
        "reason": None,
        "harness_version": None,
        "entry_point": {"found": False, "target_matches": False},
        "runtime_discovery": {"attempted": False, "passed": False},
        "model_contract": {"passed": False, "required_methods": list(REQUIRED_METHODS)},
    }

    try:
        report["harness_version"] = importlib.metadata.version("lm-eval")
    except importlib.metadata.PackageNotFoundError:
        report["reason"] = "lm-eval is not installed; external runtime discovery cannot be tested"
        return report

    try:
        entry_points = importlib.metadata.entry_points(group=PLUGIN_GROUP)
        entry_point = _find_entrypoint(entry_points)
    except Exception as exc:  # defensive: report type, never arbitrary environment details
        report["status"] = "failed"
        report["reason"] = f"entry-point metadata query failed ({type(exc).__name__})"
        return report

    if entry_point is None:
        report["status"] = "failed"
        report["reason"] = "installed distributions do not advertise genesis-native"
        return report

    entry_target = getattr(entry_point, "value", None)
    report["entry_point"] = {
        "found": True,
        "target": entry_target,
        "target_matches": entry_target == PLUGIN_TARGET,
    }
    if entry_target != PLUGIN_TARGET:
        report["status"] = "failed"
        report["reason"] = "genesis-native entry point points to an unexpected target"
        return report

    report["runtime_discovery"]["attempted"] = True
    try:
        harness_model = importlib.import_module("lm_eval.api.model")
        registry = importlib.import_module("lm_eval.api.registry")
        get_model = getattr(registry, "get_model")
        model_class = get_model(PLUGIN_ALIAS)
    except Exception as exc:
        report["status"] = "failed"
        report["reason"] = f"lm-eval registry failed to resolve genesis-native ({type(exc).__name__})"
        return report

    report["runtime_discovery"]["passed"] = True
    issues = _contract_issues(model_class, getattr(harness_model, "LM", None))
    report["model_contract"] = {
        "passed": not issues,
        "required_methods": list(REQUIRED_METHODS),
        "issues": issues,
        "resolved_class": f"{model_class.__module__}:{model_class.__name__}" if isinstance(model_class, type) else None,
    }
    if issues:
        report["status"] = "failed"
        report["reason"] = "resolved model does not satisfy the pinned harness interface"
        return report

    report["status"] = "passed"
    report["reason"] = "installed lm-eval registry resolved the GENESIS entry point and LM contract"
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="Optional JSON report path")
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
