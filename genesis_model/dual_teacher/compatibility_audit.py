from __future__ import annotations

import inspect
from pathlib import Path
from typing import Any


REQUIRED_PROVIDER_METHODS = ("healthcheck", "answer")
REQUIRED_HEALTH_FIELDS = ("provider", "available")


def audit_provider_contract(provider: Any, *, name: str | None = None) -> dict[str, Any]:
    """Check the local adapter shape without making network requests."""
    provider_name = name or getattr(provider, "provider", provider.__class__.__name__)
    issues: list[str] = []
    methods: dict[str, bool] = {}
    for method_name in REQUIRED_PROVIDER_METHODS:
        method = getattr(provider, method_name, None)
        methods[method_name] = callable(method)
        if not callable(method):
            issues.append(f"missing callable method: {method_name}")

    answer_method = getattr(provider, "answer", None)
    if callable(answer_method):
        try:
            signature = inspect.signature(answer_method)
            if not any(
                parameter.kind == inspect.Parameter.VAR_POSITIONAL
                for parameter in signature.parameters.values()
            ) and len(signature.parameters) < 1:
                issues.append("answer() must accept a TaskRequest argument")
        except (TypeError, ValueError):
            issues.append("answer() signature cannot be inspected")

    return {
        "provider": str(provider_name),
        "contract": "genesis.teacher.v1",
        "valid": not issues,
        "methods": methods,
        "healthcheck_invoked": False,
        "network_requests_made": False,
        "issues": issues,
    }


def audit_canonical_trainer(project_root: str | Path) -> dict[str, Any]:
    """Locate canonical trainer sources; do not infer compatibility from docs.

    This is deliberately conservative: only source files in the canonical
    application package count. The isolated Dual Teacher extension is excluded.
    """
    root = Path(project_root).resolve()
    canonical_root = root / "genesis"
    expected = {
        "model_core": ("model.py", "transformer.py", "neural_core.py"),
        "trainer": ("trainer.py", "training.py", "train.py"),
        "readiness": ("readiness.py", "training_readiness.py"),
        "checkpoint": ("checkpoint.py", "checkpoint_manager.py"),
    }
    found: dict[str, list[str]] = {}
    if canonical_root.is_dir():
        for component, filenames in expected.items():
            found[component] = sorted(
                str(path.relative_to(root))
                for filename in filenames
                for path in canonical_root.rglob(filename)
                if path.is_file() and "__pycache__" not in path.parts
            )
    else:
        found = {component: [] for component in expected}

    missing = [component for component, paths in found.items() if not paths]
    return {
        "status": "blocked" if missing else "sources_located_pending_api_review",
        "project_root": str(root),
        "canonical_package": str(canonical_root),
        "canonical_package_present": canonical_root.is_dir(),
        "components": found,
        "missing_components": missing,
        "compatibility_established": False,
        "integration_performed": False,
        "training_started": False,
        "note": (
            "Source discovery is not an API compatibility proof. Inspect the located "
            "interfaces and run canonical regression tests before integration."
        ),
    }


def build_compatibility_report(project_root: str | Path, providers: dict[str, Any]) -> dict[str, Any]:
    provider_reports = {
        name: audit_provider_contract(provider, name=name)
        for name, provider in providers.items()
    }
    trainer_report = audit_canonical_trainer(project_root)
    providers_valid = all(report["valid"] for report in provider_reports.values())
    return {
        "schema_version": 1,
        "status": "blocked" if not providers_valid or trainer_report["status"] == "blocked" else "pending_manual_api_review",
        "providers": provider_reports,
        "canonical_trainer": trainer_report,
        "overall_compatibility_established": False,
        "training_authorized": False,
    }


def main(argv: list[str] | None = None) -> int:
    import argparse
    import json

    from .claude_teacher import ClaudeTeacher
    from .openai_teacher import OpenAITeacher

    parser = argparse.ArgumentParser(description="Audit GENESIS provider and canonical trainer contracts")
    parser.add_argument("--root", default=".", help="GENESIS project root")
    parser.add_argument("--output", help="Optional JSON report path")
    args = parser.parse_args(argv)
    report = build_compatibility_report(
        args.root,
        {"claude": ClaudeTeacher(), "openai": OpenAITeacher()},
    )
    rendered = json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    if args.output:
        output = Path(args.output)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(rendered, encoding="utf-8")
    print(rendered, end="")
    return 0 if report["status"] != "blocked" else 2


if __name__ == "__main__":
    raise SystemExit(main())
