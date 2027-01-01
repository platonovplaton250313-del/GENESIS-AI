"""Freeze and run a fresh arithmetic generalization study for M5.1.35.

Evaluation-only: this script does not train or modify model weights.
Cases use operand values 20..99, disjoint from the previous 0..19 experiment,
and use alternate Russian phrasings. The evaluation suite is written before
model scoring and checked against the train/validation manifest.
"""
from __future__ import annotations

import hashlib
import json
import random
import re
from pathlib import Path

from genesis_model.independent_benchmark import run_independent_benchmark, compare_independent_reports

ROOT = Path(__file__).resolve().parents[1]
EXP = ROOT / "data/experiments/m5_1_35_fresh_generalization"
ART = ROOT / "artifacts/experiments/m5_1_35_fresh_generalization"
MANIFEST = ROOT / "data/experiments/m5_1_34_compact_arithmetic_sft/dataset_manifest.json"
TOKENIZER = ROOT / "artifacts/experiments/m5_1_34_compact_arithmetic_sft/tokenizer.json"
BASE = ROOT / "artifacts/experiments/m5_1_32_arithmetic/baseline/genesis_initial.safetensors"
CANDIDATE = ROOT / "artifacts/experiments/m5_1_34_compact_arithmetic_sft/genesis_sft.safetensors"


def _canonical_expression(a: int, operation: str, b: int) -> tuple[int, str, int]:
    if operation in {"+", "*"} and a > b:
        a, b = b, a
    return a, operation, b


def _collect_seen_expressions() -> tuple[set[tuple[int, str, int]], list[dict]]:
    """Collect expression triples from every earlier research dataset/suite.

    This is stricter than byte-level manifest checking: it rejects exact
    arithmetic-expression reuse even when prompts or document formats differ.
    """
    sources = []
    seen: set[tuple[int, str, int]] = set()
    patterns = (
        re.compile(r"сколько будет\s+(\d+)\s*([+*\-])\s*(\d+)", re.IGNORECASE),
        re.compile(r"вычисли:\s*(\d+)\s*([+*\-])\s*(\d+)", re.IGNORECASE),
        re.compile(r"вычисли\s+(\d+)\s*([+*\-])\s*(\d+)", re.IGNORECASE),
    )
    for path in sorted((ROOT / "data/experiments").rglob("*")):
        if not path.is_file() or path.suffix.lower() not in {".txt", ".jsonl"}:
            continue
        raw = path.read_text(encoding="utf-8")
        before = len(seen)
        for pattern in patterns:
            for match in pattern.finditer(raw):
                a, operation, b = int(match.group(1)), match.group(2), int(match.group(3))
                seen.add(_canonical_expression(a, operation, b))
        sources.append({
            "path": str(path.relative_to(ROOT)),
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "new_expressions_detected": len(seen) - before,
        })
    return seen, sources


def _build_cases(excluded: set[tuple[int, str, int]]) -> list[dict]:
    rng = random.Random(35135)
    specifications = [
        ("add", "+", "Найди сумму чисел {a} и {b}. Запиши только число.", lambda a, b: a + b),
        ("subtract", "-", "Сколько останется, если из {a} вычесть {b}? Ответь числом.", lambda a, b: a - b),
        ("multiply", "*", "Определи произведение {a} на {b}. Укажи только результат.", lambda a, b: a * b),
    ]
    cases = []
    case_number = 0
    for operation, symbol, template, solver in specifications:
        pairs = set()
        while len(pairs) < 40:
            a = rng.randint(20, 99)
            b = rng.randint(20, 99)
            if operation == "subtract" and a <= b:
                a, b = max(a, b), min(a, b)
            if operation == "add" and a == b:
                continue
            normalized = _canonical_expression(a, symbol, b)
            if normalized in excluded:
                continue
            pairs.add((a, b))
            excluded.add(normalized)
        for a, b in sorted(pairs):
            case_number += 1
            prompt = "<|user|>\n" + template.format(a=a, b=b) + "\n\n<|assistant|>\n"
            cases.append({
                "case_id": f"m5-1-35-{operation}-{case_number:03d}",
                "category": "math",
                "prompt": prompt,
                "scorer": "exact",
                "expected": str(solver(a, b)),
                "max_new_tokens": 12,
                "stop_sequences": ["\n"],
            })
    return cases


def _write_heldout_text(path: Path) -> None:
    rng = random.Random(35136)
    lines = []
    for i in range(90):
        a = rng.randint(100, 199)
        b = rng.randint(100, 199)
        lines.append(f"В независимом примере {i + 1} числа {a} и {b} рассматриваются отдельно.")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    EXP.mkdir(parents=True, exist_ok=True)
    ART.mkdir(parents=True, exist_ok=True)
    suite_path = EXP / "fresh_arithmetic_generalization_v2.jsonl"
    heldout_text = EXP / "fresh_heldout_text_v2.txt"
    decontamination_path = EXP / "decontamination_report_v2.json"
    if suite_path.exists() or heldout_text.exists() or decontamination_path.exists():
        raise FileExistsError("M5.1.35 v2 evaluation inputs are frozen; refusing to overwrite")

    excluded, source_records = _collect_seen_expressions()
    excluded_count = len(excluded)
    cases = _build_cases(set(excluded))
    suite_path.write_text(
        "".join(json.dumps(case, ensure_ascii=False) + "\n" for case in cases),
        encoding="utf-8",
    )
    _write_heldout_text(heldout_text)

    # Verify the generated suite is outside the previous operand domain.
    parsed = [json.loads(line) for line in suite_path.read_text(encoding="utf-8").splitlines()]
    numbers = []
    for case in parsed:
        import re
        user_text = case["prompt"]
        numbers.extend(int(value) for value in re.findall(r"\d+", user_text))
    if len(parsed) != 120 or len(numbers) != 240 or min(numbers) < 20:
        raise RuntimeError("Fresh suite generation invariant failed")
    generated_expressions = set()
    for case in parsed:
        match = re.search(r"(\d+)\D+(\d+)", case["prompt"].split("\n")[1])
        if not match:
            raise RuntimeError("Unable to parse generated arithmetic prompt")
        values = [int(value) for value in re.findall(r"\d+", case["prompt"].split("\n")[1])]
        operation = "subtract" if "вычесть" in case["prompt"].lower() else (
            "multiply" if "произведение" in case["prompt"].lower() else "add"
        )
        symbol = {"subtract": "-", "multiply": "*", "add": "+"}[operation]
        expression = _canonical_expression(values[0], symbol, values[1])
        if expression in excluded:
            raise RuntimeError("Fresh evaluation contains an expression seen in earlier data")
        generated_expressions.add(expression)
    decontamination = {
        "status": "passed",
        "scope": "exact numeric expression triples parsed from every earlier .txt and .jsonl under data/experiments; addition and multiplication are order-normalized",
        "previous_unique_expressions": excluded_count,
        "new_suite_unique_expressions": len(generated_expressions),
        "overlap_count": 0,
        "sources": source_records,
    }
    decontamination_path.write_text(
        json.dumps(decontamination, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    reports = {}
    for label, checkpoint in (("baseline", BASE), ("candidate_sft_final", CANDIDATE)):
        if not checkpoint.is_file():
            raise FileNotFoundError(checkpoint)
        report_path = ART / f"{label}_benchmark.json"
        reports[label] = run_independent_benchmark(
            checkpoint,
            TOKENIZER,
            suite_path,
            device_name="cpu",
            perplexity_text_path=heldout_text,
            training_manifest_path=MANIFEST,
            report_path=report_path,
        )

    comparison = compare_independent_reports([
        ART / "baseline_benchmark.json",
        ART / "candidate_sft_final_benchmark.json",
    ])
    (ART / "paired_comparison.json").write_text(
        json.dumps(comparison, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    summary = {
        "stage": "M5.1.35",
        "status": "completed_evaluation_only",
        "suite_file": str(suite_path.relative_to(ROOT)),
        "suite_sha256": _sha256(suite_path),
        "heldout_text_file": str(heldout_text.relative_to(ROOT)),
        "heldout_text_sha256": _sha256(heldout_text),
        "case_count": len(cases),
        "operands": {"minimum": min(numbers), "maximum": max(numbers), "overlaps_previous_range": False},
        "decontamination_report": str(decontamination_path.relative_to(ROOT)),
        "decontamination": {
            "status": decontamination["status"],
            "previous_unique_expressions": excluded_count,
            "new_suite_unique_expressions": len(generated_expressions),
            "overlap_count": 0,
        },
        "phrase_families": ["addition_sum", "subtraction_difference", "multiplication_product"],
        "evaluation_manifest_sha256": reports["baseline"]["training_manifest_sha256"],
        "reports": {
            label: {
                "checkpoint_sha256": report["checkpoint_sha256"],
                "passed_cases": report["passed_cases"],
                "case_count": report["case_count"],
                "pass_rate": report["pass_rate"],
                "perplexity": report["perplexity"]["perplexity"],
                "training_separation": report["training_separation"]["status"],
            }
            for label, report in reports.items()
        },
        "paired_comparison": comparison["paired_comparisons_vs_first_report"][0],
        "training_performed": False,
        "weights_changed": False,
        "limitations": [
            "Synthetic GENESIS-authored exact-answer arithmetic cases only.",
            "Exact expression triples were removed against all earlier TXT/JSONL experiment corpora; semantic or paraphrase overlap is not detected.",
            "Alternate Russian prompt phrasing is used; only exact arithmetic expression decontamination is claimed.",
            "The candidate is the final M5.1.34 SFT checkpoint, not a validation-selected best checkpoint.",
            "No general reasoning or intelligence claim follows from this fixed suite.",
        ],
    }
    (ART / "experiment_report.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
