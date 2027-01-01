"""Independent task-level benchmark for native GENESIS checkpoints.

Benchmark cases are stored separately from the training manifest. Scores are
narrow deterministic probes, not a general intelligence or safety certificate.
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
import math
import re
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from torch.nn import functional as F

from .inference import load_model
from .dataset import load_dataset_manifest
from .preprocessing import preprocess_text

BENCHMARK_VERSION = "1.2.0"
ALLOWED_CATEGORIES = {"math", "logic", "language", "programming", "instruction"}
ALLOWED_SCORERS = {"exact", "contains", "python_syntax"}
REQUIRED_FIELDS = {"case_id", "category", "prompt", "scorer", "expected", "max_new_tokens"}
OPTIONAL_FIELDS = {"stop_sequences"}


@dataclass(frozen=True)
class TaskCase:
    case_id: str
    category: str
    prompt: str
    scorer: str
    expected: str
    max_new_tokens: int
    stop_sequences: tuple[str, ...] = ()


def _sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _canonical(value: str) -> str:
    return " ".join(value.casefold().strip().split())


def _wilson_interval(successes: int, trials: int, z: float = 1.959963984540054) -> dict[str, float | str]:
    """Return a two-sided 95% Wilson score interval for a binomial rate.

    This quantifies finite-sample uncertainty only under an approximate
    independent Bernoulli-sampling interpretation. Fixed hand-authored suite
    cases are not a random sample of all possible tasks, so the interval must
    not be presented as a general capability guarantee.
    """
    if type(successes) is not int or type(trials) is not int:
        raise TypeError("successes and trials must be integers")
    if trials < 1 or successes < 0 or successes > trials:
        raise ValueError("require trials >= 1 and 0 <= successes <= trials")
    if isinstance(z, bool) or not isinstance(z, (int, float)) or not math.isfinite(z) or z <= 0:
        raise ValueError("z must be finite and positive")

    n = float(trials)
    rate = successes / n
    z2 = float(z) ** 2
    denominator = 1.0 + z2 / n
    center = (rate + z2 / (2.0 * n)) / denominator
    margin = (float(z) * math.sqrt(rate * (1.0 - rate) / n + z2 / (4.0 * n * n))) / denominator
    lower = max(0.0, center - margin)
    upper = min(1.0, center + margin)
    # Avoid a floating-point value just below the exact boundary for 0/n or n/n.
    if successes == 0:
        lower = 0.0
    if successes == trials:
        upper = 1.0
    return {"lower": lower, "upper": upper, "method": "wilson_score_95"}


def _validate_report_results(report: dict[str, Any], index: int) -> dict[str, bool]:
    results = report.get("results")
    case_count = report.get("case_count")
    if type(case_count) is not int or case_count < 1 or not isinstance(results, list):
        raise ValueError(f"Report {index} has invalid case_count/results")
    if len(results) != case_count:
        raise ValueError(f"Report {index} result count does not match case_count")

    outcomes: dict[str, bool] = {}
    for result in results:
        if not isinstance(result, dict):
            raise ValueError(f"Report {index} contains a malformed result")
        case_id, passed = result.get("case_id"), result.get("passed")
        if not isinstance(case_id, str) or not case_id.strip() or type(passed) is not bool:
            raise ValueError(f"Report {index} contains an invalid case_id/passed field")
        if case_id in outcomes:
            raise ValueError(f"Report {index} contains duplicate result case_id: {case_id}")
        outcomes[case_id] = passed

    passed_count = sum(outcomes.values())
    if type(report.get("passed_cases")) is not int or report["passed_cases"] != passed_count:
        raise ValueError(f"Report {index} passed_cases does not match its case results")
    pass_rate = report.get("pass_rate")
    if not isinstance(pass_rate, (int, float)) or isinstance(pass_rate, bool):
        raise ValueError(f"Report {index} pass_rate does not match its case results")
    try:
        numeric_rate = float(pass_rate)
    except (OverflowError, TypeError, ValueError) as exc:
        raise ValueError(f"Report {index} pass_rate does not match its case results") from exc
    if not math.isfinite(numeric_rate) or abs(numeric_rate - passed_count / case_count) > 1e-12:
        raise ValueError(f"Report {index} pass_rate does not match its case results")
    return outcomes


def _exact_mcnemar_p_value(candidate_wins: int, candidate_losses: int) -> float:
    """Two-sided exact McNemar/binomial p-value for paired binary outcomes."""
    if type(candidate_wins) is not int or type(candidate_losses) is not int:
        raise TypeError("candidate_wins and candidate_losses must be integers")
    if candidate_wins < 0 or candidate_losses < 0:
        raise ValueError("candidate_wins and candidate_losses must be non-negative")
    discordant = candidate_wins + candidate_losses
    if discordant == 0:
        return 1.0
    tail = sum(math.comb(discordant, k) for k in range(min(candidate_wins, candidate_losses) + 1))
    return min(1.0, 2.0 * tail / (2 ** discordant))


def _load_cases(path: str | Path) -> tuple[TaskCase, ...]:
    cases: list[TaskCase] = []
    seen: set[str] = set()
    with Path(path).open("r", encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                item = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON on line {line_number}: {exc.msg}") from exc
            if (not isinstance(item, dict) or not REQUIRED_FIELDS.issubset(item)
                    or set(item) - REQUIRED_FIELDS - OPTIONAL_FIELDS):
                allowed = sorted(REQUIRED_FIELDS | OPTIONAL_FIELDS)
                raise ValueError(f"Line {line_number}: required fields are {sorted(REQUIRED_FIELDS)}; allowed fields are {allowed}")
            if (not all(isinstance(item[key], str) and item[key].strip()
                        for key in ("case_id", "category", "prompt", "scorer", "expected"))):
                raise ValueError(f"Line {line_number}: string fields must be non-empty")
            if item["case_id"] in seen:
                raise ValueError(f"Duplicate benchmark case_id: {item['case_id']}")
            if item["category"] not in ALLOWED_CATEGORIES:
                raise ValueError(f"Unsupported category: {item['category']}")
            if item["scorer"] not in ALLOWED_SCORERS:
                raise ValueError(f"Unsupported scorer: {item['scorer']}")
            if item["scorer"] == "python_syntax" and item["expected"] != "valid-python":
                raise ValueError("python_syntax cases must declare expected='valid-python'")
            budget = item["max_new_tokens"]
            if type(budget) is not int or not 1 <= budget <= 128:
                raise ValueError(f"Line {line_number}: max_new_tokens must be an integer in [1, 128]")
            stop_sequences = item.get("stop_sequences", [])
            if (not isinstance(stop_sequences, list) or len(stop_sequences) > 8
                    or any(not isinstance(value, str) or not value or len(value) > 128
                           for value in stop_sequences)
                    or len(set(stop_sequences)) != len(stop_sequences)):
                raise ValueError(f"Line {line_number}: stop_sequences must be a list of up to 8 unique non-empty strings")
            seen.add(item["case_id"])
            cases.append(TaskCase(
                case_id=item["case_id"], category=item["category"], prompt=item["prompt"],
                scorer=item["scorer"], expected=item["expected"], max_new_tokens=budget,
                stop_sequences=tuple(stop_sequences),
            ))
    if not cases:
        raise ValueError("Benchmark suite is empty")
    return tuple(cases)


def _generate(
    model, tokenizer, prompt: str, max_new_tokens: int, device: torch.device,
    stop_sequences: tuple[str, ...] = (),
) -> str:
    ids = tokenizer.encode(prompt)
    if not ids:
        raise ValueError("Benchmark prompt tokenized to an empty sequence")
    tokens = torch.tensor([ids[-model.block_size:]], dtype=torch.long, device=device)
    generated: list[int] = []
    model.eval()
    with torch.inference_mode():
        for _ in range(max_new_tokens):
            logits, _ = model(tokens)
            next_id = int(torch.argmax(logits[:, -1, :], dim=-1).item())
            generated.append(next_id)
            next_token = torch.tensor([[next_id]], dtype=torch.long, device=device)
            tokens = torch.cat((tokens, next_token), dim=1)
            if tokens.shape[1] > model.block_size:
                tokens = tokens[:, -model.block_size:]
            if stop_sequences:
                decoded = tokenizer.decode(generated)
                matches = [decoded.find(stop) for stop in stop_sequences if decoded.find(stop) >= 0]
                if matches:
                    return decoded[:min(matches)]
    return tokenizer.decode(generated)


def _score(case: TaskCase, output: str) -> tuple[bool, str]:
    actual = _canonical(output)
    expected = _canonical(case.expected)
    if case.scorer == "exact":
        return actual == expected, "normalized exact match"
    if case.scorer == "contains":
        return expected in actual, "expected phrase contained in completion"
    # Parse only; never execute model-generated code.
    code = output.strip()
    code = re.sub(r"\A```(?:python)?\s*", "", code, flags=re.IGNORECASE)
    code = re.sub(r"\s*```\Z", "", code)
    try:
        ast.parse(code)
        return True, "Python AST syntax parse; code was not executed"
    except SyntaxError:
        return False, "Python AST syntax parse failed; code was not executed"
    raise AssertionError("Unreachable scorer")


def _perplexity(
    model: torch.nn.Module,
    tokenizer: Any,
    text_path: str | Path,
    device: torch.device,
) -> dict[str, Any]:
    """Score each held-out next token exactly once with bounded causal context."""
    text_file = Path(text_path)
    if text_file.is_symlink() or not text_file.is_file():
        raise ValueError("Perplexity input must be a regular, non-symlink file")
    if text_file.stat().st_size > 64 * 1024 * 1024:
        raise ValueError("Perplexity input exceeds the 64 MiB safety limit")
    raw = text_file.read_bytes()
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise ValueError("Perplexity input must be valid UTF-8") from exc
    token_ids = tokenizer.encode(text)
    if len(token_ids) < 2:
        raise ValueError("Perplexity input must encode to at least two tokens")

    model.eval()
    total_nll = 0.0
    token_count = 0
    block_size = int(model.block_size)
    stride = max(1, block_size // 2)
    with torch.inference_mode():
        target_start = 1
        while target_start < len(token_ids):
            target_end = min(len(token_ids), target_start + stride)
            input_start = max(0, target_end - 1 - block_size)
            input_ids = token_ids[input_start:target_end - 1]
            targets = token_ids[target_start:target_end]
            if not input_ids or len(input_ids) > block_size:
                raise RuntimeError("Invalid perplexity context window")
            inputs = torch.tensor([input_ids], dtype=torch.long, device=device)
            logits, _ = model(inputs)
            first_logit = target_start - 1 - input_start
            last_logit = target_end - 1 - input_start
            selected = logits[0, first_logit:last_logit].float()
            target_tensor = torch.tensor(targets, dtype=torch.long, device=device)
            total_nll += float(F.cross_entropy(selected, target_tensor, reduction="sum").item())
            token_count += len(targets)
            target_start = target_end

    mean_nll = total_nll / token_count
    if not math.isfinite(mean_nll):
        raise ValueError("Perplexity calculation produced a non-finite loss")
    overflow = mean_nll >= math.log(sys.float_info.max)
    perplexity = None if overflow else math.exp(mean_nll)
    return {
        "text_sha256": hashlib.sha256(raw).hexdigest(),
        "token_count": token_count,
        "mean_negative_log_likelihood": mean_nll,
        "perplexity": perplexity,
        "perplexity_overflow": overflow,
        "context_window": block_size,
        "scoring": "causal next-token; every target token scored once",
    }



def _verify_eval_data_separation(
    suite_path: str | Path,
    perplexity_text_path: str | Path | None,
    training_manifest_path: str | Path,
) -> dict[str, Any]:
    """Reject evaluation files that are present in the training manifest.

    This is an exact-document provenance guard, not semantic decontamination: it
    detects path, byte-identical and preprocessing-normalized document reuse.
    """
    manifest_file = Path(training_manifest_path).expanduser()
    if manifest_file.is_symlink() or not manifest_file.is_file():
        raise ValueError("Training manifest must be a regular, non-symlink file")
    manifest = load_dataset_manifest(manifest_file)
    root = manifest_file.resolve().parent

    # Training and validation documents influence optimization or model
    # selection and are therefore protected. The explicit test split is
    # evaluation-only and may legitimately be the source of benchmark cases.
    protected_records = [
        record for record in manifest.records
        if record["split"] in {"train", "validation"}
    ]
    training_paths = {(root / record["path"]).resolve() for record in protected_records}
    training_hashes = {record["sha256"] for record in protected_records}
    training_normalized_hashes = {
        record["normalized_sha256"] for record in protected_records
    }
    evaluation_test_paths = {
        (root / record["path"]).resolve()
        for record in manifest.records if record["split"] == "test"
    }

    evaluation_files = [Path(suite_path).expanduser()]
    if perplexity_text_path is not None:
        evaluation_files.append(Path(perplexity_text_path).expanduser())

    checked: list[dict[str, str]] = []
    for eval_file in evaluation_files:
        if eval_file.is_symlink() or not eval_file.is_file():
            raise ValueError("Evaluation inputs must be regular, non-symlink files")
        raw = eval_file.read_bytes()
        if len(raw) > 64 * 1024 * 1024:
            raise ValueError("Evaluation input exceeds the 64 MiB separation-check limit")
        try:
            normalized = preprocess_text(raw.decode("utf-8"))
        except UnicodeDecodeError as exc:
            raise ValueError("Evaluation inputs must be valid UTF-8 for separation checks") from exc
        digest = hashlib.sha256(raw).hexdigest()
        normalized_digest = hashlib.sha256(normalized.encode("utf-8")).hexdigest()
        resolved = eval_file.resolve()
        if resolved in training_paths or digest in training_hashes or normalized_digest in training_normalized_hashes:
            raise ValueError(f"Evaluation file overlaps a training-manifest document: {eval_file.name}")
        checked.append({"name": eval_file.name, "sha256": digest, "normalized_sha256": normalized_digest})

    return {
        "status": "passed",
        "training_manifest_sha256": _sha256(manifest_file),
        "protected_splits": ["train", "validation"],
        "evaluation_only_split": "test",
        "evaluation_test_documents": len(evaluation_test_paths),
        "checked_files": checked,
        "scope": "exact path, byte hash and normalized-document hash against train/validation documents; semantic overlap is not checked",
    }

def run_independent_benchmark(
    checkpoint_path: str | Path,
    tokenizer_path: str | Path,
    suite_path: str | Path,
    *,
    device_name: str = "cpu",
    perplexity_text_path: str | Path | None = None,
    training_manifest_path: str | Path | None = None,
    report_path: str | Path | None = None,
) -> dict[str, Any]:
    device = torch.device(device_name)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA was requested but is not available")
    cases = _load_cases(suite_path)
    separation_report = (
        _verify_eval_data_separation(suite_path, perplexity_text_path, training_manifest_path)
        if training_manifest_path is not None
        else {"status": "not_checked", "reason": "no training manifest supplied"}
    )
    model, tokenizer = load_model(checkpoint_path, tokenizer_path, str(device))
    started = time.perf_counter()
    results = []
    for case in cases:
        try:
            output = _generate(
                model, tokenizer, case.prompt, case.max_new_tokens, device,
                case.stop_sequences,
            )
            passed, scoring_note = _score(case, output)
            error = None
        except (ValueError, RuntimeError) as exc:
            output, passed, scoring_note, error = "", False, "generation failed", str(exc)
        results.append({"case_id": case.case_id, "category": case.category,
                        "scorer": case.scorer, "stop_sequences": list(case.stop_sequences),
                        "passed": passed, "output": output,
                        "scoring_note": scoring_note, "error": error})
    generation_elapsed = time.perf_counter() - started
    category_stats: dict[str, dict[str, Any]] = {}
    for result in results:
        stats = category_stats.setdefault(
            result["category"], {"passed": 0, "total": 0, "sample_size": 0, "pass_rate": 0.0}
        )
        stats["total"] += 1
        stats["passed"] += int(result["passed"])
    for stats in category_stats.values():
        stats["sample_size"] = stats["total"]
        stats["pass_rate"] = stats["passed"] / stats["total"]
        stats["confidence_interval_95"] = _wilson_interval(stats["passed"], stats["total"])
    passed_count = sum(int(item["passed"]) for item in results)
    overall_interval = _wilson_interval(passed_count, len(results))
    perplexity_report = (
        _perplexity(model, tokenizer, perplexity_text_path, device)
        if perplexity_text_path is not None else None
    )
    elapsed = time.perf_counter() - started
    report: dict[str, Any] = {
        "benchmark_version": BENCHMARK_VERSION,
        "suite_name": Path(suite_path).name,
        "suite_sha256": _sha256(suite_path),
        "checkpoint_sha256": _sha256(checkpoint_path),
        "tokenizer_sha256": _sha256(tokenizer_path),
        "device": str(device), "decoding": "greedy", "case_count": len(results),
        "passed_cases": passed_count, "pass_rate": passed_count / len(results),
        "sample_size": len(results), "confidence_interval_95": overall_interval,
        "categories": category_stats, "generation_elapsed_seconds": generation_elapsed,
        "elapsed_seconds": elapsed,
        "perplexity": perplexity_report,
        "perplexity_input_sha256": (perplexity_report["text_sha256"] if perplexity_report else None),
        "training_separation": separation_report,
        "training_manifest_sha256": separation_report.get("training_manifest_sha256"),
        "results": results,
        "limitations": [
            "Small GENESIS-authored benchmark; not a broad capability evaluation or certification.",
            "Exact-answer and contains checks do not assess explanation quality.",
            "Python scoring checks syntax only; generated code is parsed and never executed.",
            "Perplexity uses a separate held-out UTF-8 text file and the current tokenizer.",
            "A benchmark comparison requires the same suite, tokenizer, runtime, training manifest and held-out text hashes.",
            "Wilson intervals are approximate binomial uncertainty summaries; the fixed small suite is not a random sample of all tasks.",
        ],
    }
    if report_path is not None:
        destination = Path(report_path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        temporary = destination.with_suffix(destination.suffix + ".tmp")
        temporary.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        temporary.replace(destination)
        report["report_path"] = str(destination)
    return report


def compare_independent_reports(report_paths: list[str | Path]) -> dict[str, Any]:
    if len(report_paths) < 2:
        raise ValueError("At least two reports are required")
    reports = [json.loads(Path(path).read_text(encoding="utf-8")) for path in report_paths]
    for index, report in enumerate(reports):
        for field in ("suite_sha256", "tokenizer_sha256", "device", "decoding", "case_count",
                      "perplexity_input_sha256", "training_manifest_sha256", "training_separation"):
            if field not in report:
                raise ValueError(f"Report {index} is missing {field}")
        if not isinstance(report["training_separation"], dict) or report["training_separation"].get("status") != "passed":
            raise ValueError(f"Report {index} has no verified train/evaluation separation")

    reference = reports[0]
    for index, report in enumerate(reports[1:], 1):
        for field in ("suite_sha256", "tokenizer_sha256", "device", "decoding", "case_count",
                      "perplexity_input_sha256", "training_manifest_sha256"):
            if report[field] != reference[field]:
                raise ValueError(f"Reports are not comparable: {field} differs in report {index}")

    outcomes = [_validate_report_results(report, index) for index, report in enumerate(reports)]
    reference_ids = set(outcomes[0])
    for index, candidate in enumerate(outcomes[1:], 1):
        if set(candidate) != reference_ids:
            raise ValueError(f"Reports are not comparable: case IDs differ in report {index}")

    ranked = []
    for report in reports:
        passed_cases = report["passed_cases"]
        case_count = report["case_count"]
        ranked.append({
            "checkpoint_sha256": report.get("checkpoint_sha256"),
            "pass_rate": passed_cases / case_count,
            "passed_cases": passed_cases,
            "case_count": case_count,
            "confidence_interval_95": _wilson_interval(passed_cases, case_count),
        })
    ranked.sort(key=lambda item: item["pass_rate"], reverse=True)

    paired_comparisons = []
    for report, candidate in zip(reports[1:], outcomes[1:]):
        candidate_wins = sum(not outcomes[0][case_id] and candidate[case_id] for case_id in reference_ids)
        candidate_losses = sum(outcomes[0][case_id] and not candidate[case_id] for case_id in reference_ids)
        both_pass = sum(outcomes[0][case_id] and candidate[case_id] for case_id in reference_ids)
        both_fail = sum(not outcomes[0][case_id] and not candidate[case_id] for case_id in reference_ids)
        paired_comparisons.append({
            "baseline_checkpoint_sha256": reference.get("checkpoint_sha256"),
            "candidate_checkpoint_sha256": report.get("checkpoint_sha256"),
            "paired_cases": len(reference_ids),
            "both_pass": both_pass,
            "both_fail": both_fail,
            "candidate_wins": candidate_wins,
            "candidate_losses": candidate_losses,
            "discordant_cases": candidate_wins + candidate_losses,
            "mcnemar_exact_two_sided_p": _exact_mcnemar_p_value(candidate_wins, candidate_losses),
        })

    return {
        "suite_sha256": reference["suite_sha256"],
        "tokenizer_sha256": reference["tokenizer_sha256"],
        "ranking": ranked,
        "paired_comparisons_vs_first_report": paired_comparisons,
        "statistical_notes": [
            "Wilson score intervals summarize approximate binomial uncertainty for each fixed-suite pass rate.",
            "Exact McNemar tests use paired per-case binary outcomes; small discordant counts have low power.",
            "These fixed GENESIS-authored cases are not a random representative sample of all user tasks.",
            "A statistically significant result on this suite does not establish general intelligence improvement.",
        ],
        "warning": "Ranking applies only to this fixed synthetic suite; it is not a general intelligence score.",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run GENESIS independent task benchmark")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--tokenizer", required=True)
    parser.add_argument("--suite", default="data/benchmark/independent_v1.jsonl")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--perplexity-text", default=None,
                        help="Separate held-out UTF-8 text file for next-token perplexity")
    parser.add_argument("--training-manifest", required=True,
                        help="Training manifest used to verify exact evaluation-data separation")
    parser.add_argument("--output", default="artifacts/independent_benchmark/report.json")
    args = parser.parse_args()
    report = run_independent_benchmark(args.checkpoint, args.tokenizer, args.suite,
                                       device_name=args.device,
                                       perplexity_text_path=args.perplexity_text,
                                       training_manifest_path=args.training_manifest,
                                       report_path=args.output)
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
