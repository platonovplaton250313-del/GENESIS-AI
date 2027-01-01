"""Static readiness gate for restoring a version-matched GENESIS Neural Core.

This tool never imports model code or executes checkpoints. It inspects source
files only, and deliberately ignores bytecode caches because they cannot prove
source/API compatibility.
"""
from __future__ import annotations

import argparse
import ast
import json
import os
from pathlib import Path
from typing import Any

GATE_VERSION = 1
REQUIRED_SYMBOLS = {
    "model.py": {"GenesisTransformer": "class"},
    "tokenizer.py": {
        "CharacterTokenizer": "class",
        "load_tokenizer": "function",
    },
}
REQUIRED_MODULES = ("training.py", "inference.py", "sft.py", "runtime.py")
EXPECTED_IMPORTS = {
    "training.py": {"model": {"GenesisTransformer"},
                    "tokenizer": {"CharacterTokenizer", "load_tokenizer"}},
    "inference.py": {"model": {"GenesisTransformer"},
                     "tokenizer": {"load_tokenizer"}},
    "sft.py": {"model": {"GenesisTransformer"},
               "tokenizer": {"load_tokenizer"}},
}


def _source_symbols(path: Path) -> tuple[set[str], set[str], ast.Module | None, str | None]:
    try:
        source = path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        return set(), set(), None, str(exc)
    try:
        tree = ast.parse(source, filename=str(path))
    except SyntaxError as exc:
        return set(), set(), None, f"syntax error at line {exc.lineno}: {exc.msg}"
    classes = {node.name for node in tree.body if isinstance(node, ast.ClassDef)}
    functions = {node.name for node in tree.body
                 if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))}
    return classes, functions, tree, None


def _imports_for(tree: ast.Module | None) -> dict[str, set[str]]:
    found: dict[str, set[str]] = {}
    if tree is None:
        return found
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.level == 1 and node.module:
            found.setdefault(node.module, set()).update(
                alias.name for alias in node.names if alias.name != "*"
            )
    return found


def build_neural_core_readiness_report(root: str | Path) -> dict[str, Any]:
    root_path = Path(root).resolve()
    package = root_path / "genesis_model"
    checks: list[dict[str, Any]] = []
    source_cache: dict[str, tuple[set[str], set[str], ast.Module | None, str | None]] = {}

    def inspect_file(filename: str):
        if filename not in source_cache:
            source_cache[filename] = _source_symbols(package / filename)
        return source_cache[filename]

    for filename, expected in REQUIRED_SYMBOLS.items():
        classes, functions, _tree, error = inspect_file(filename)
        if error:
            checks.append({"id": f"source:{filename}", "status": "blocked",
                           "detail": f"Source file unavailable or invalid: {error}"})
            continue
        missing = [name for name, kind in expected.items()
                   if name not in (classes if kind == "class" else functions)]
        checks.append({
            "id": f"symbols:{filename}",
            "status": "blocked" if missing else "pass",
            "detail": ("Missing required source symbols: " + ", ".join(missing))
                      if missing else "Required source symbols are present.",
        })

    for filename in REQUIRED_MODULES:
        path = package / filename
        if not path.is_file():
            checks.append({"id": f"module:{filename}", "status": "blocked",
                           "detail": "Required compatibility module is missing."})
            continue
        _classes, _functions, tree, error = inspect_file(filename)
        checks.append({"id": f"module:{filename}",
                       "status": "blocked" if error else "pass",
                       "detail": error or "Compatibility module source is readable and parses."})
        if error:
            continue
        for imported_module, names in EXPECTED_IMPORTS.get(filename, {}).items():
            actual = _imports_for(tree).get(imported_module, set())
            missing = sorted(names - actual)
            checks.append({
                "id": f"imports:{filename}:{imported_module}",
                "status": "blocked" if missing else "pass",
                "detail": ("Expected imports not found: " + ", ".join(missing))
                          if missing else "Expected model/tokenizer imports are present.",
            })

    # A .pyc file is informational only; it cannot satisfy a missing source check.
    cache_dir = package / "__pycache__"
    legacy_cache = sorted(p.name for p in cache_dir.glob("*.pyc")) if cache_dir.is_dir() else []
    blocked = sum(item["status"] == "blocked" for item in checks)
    passed = sum(item["status"] == "pass" for item in checks)
    return {
        "gate_version": GATE_VERSION,
        "project": "GENESIS AI",
        "root": str(root_path),
        "status": "blocked" if blocked else "source_contract_present_dynamic_tests_required",
        "summary": {"passed_checks": passed, "blocked_checks": blocked,
                    "total_checks": len(checks)},
        "checks": checks,
        "bytecode_cache": {
            "files_seen": legacy_cache,
            "counts_as_source": False,
            "note": "Cached bytecode is not accepted as proof of matching source compatibility.",
        },
        "training_authorized_by_this_gate": False,
        "limitations": [
            "Static source/API inspection only; no module imports or model execution.",
            "A passing report would permit dynamic compatibility tests, not authorize training.",
            "Checkpoint tensor compatibility, tokenizer round-trip, forward/loss, causal masking, generation and SFT require runtime tests.",
        ],
    }


def write_report(report: dict[str, Any], destination: str | Path) -> None:
    path = Path(destination)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n",
                         encoding="utf-8")
    os.replace(temporary, path)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", default=".", help="GENESIS project root")
    parser.add_argument("--output", help="Optional JSON report path")
    args = parser.parse_args(argv)
    report = build_neural_core_readiness_report(args.root)
    rendered = json.dumps(report, ensure_ascii=False, indent=2)
    if args.output:
        write_report(report, args.output)
    print(rendered)
    return 0 if report["status"] != "blocked" else 2


if __name__ == "__main__":
    raise SystemExit(main())
