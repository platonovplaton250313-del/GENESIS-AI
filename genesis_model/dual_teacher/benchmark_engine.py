from __future__ import annotations

import hashlib
import json
import time
from collections import defaultdict
from collections.abc import Callable
from typing import Any


class BenchmarkEngine:
    """Deterministic exact-match harness; it does not claim semantic evaluation."""

    def evaluate(self, cases: list[dict[str, Any]], infer: Callable[[str], str], *, suite_id: str) -> dict[str, Any]:
        if not isinstance(suite_id, str) or not suite_id.strip():
            raise ValueError("suite_id must be a non-empty string")
        if not isinstance(cases, list) or not cases:
            raise ValueError("benchmark cases must be a non-empty list")
        if not callable(infer):
            raise ValueError("infer must be callable")

        seen_ids: set[str] = set()
        for case in cases:
            if not isinstance(case, dict) or not {"id", "input", "expected"}.issubset(case):
                raise ValueError("each benchmark case needs id/input/expected")
            if not isinstance(case["id"], str) or not case["id"].strip():
                raise ValueError("benchmark case id must be a non-empty string")
            if case["id"] in seen_ids:
                raise ValueError(f"duplicate benchmark case id: {case['id']}")
            seen_ids.add(case["id"])
            if not isinstance(case["input"], str) or not case["input"].strip():
                raise ValueError(f"benchmark input must be non-empty text: {case['id']}")
            if not isinstance(case["expected"], str):
                raise ValueError(f"benchmark expected value must be text: {case['id']}")
            category = case.get("category", "uncategorized")
            if not isinstance(category, str) or not category.strip():
                raise ValueError(f"benchmark category must be non-empty text: {case['id']}")

        try:
            canonical = json.dumps(cases, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
        except (TypeError, ValueError) as exc:
            raise ValueError("benchmark cases must contain JSON-compatible values") from exc
        digest = hashlib.sha256(canonical.encode("utf-8")).hexdigest()

        results: list[dict[str, Any]] = []
        grouped: dict[str, list[bool]] = defaultdict(list)
        for case in cases:
            category = case.get("category", "uncategorized")
            started = time.perf_counter()
            result: dict[str, Any] = {"id": case["id"], "category": category}
            try:
                output = infer(case["input"])
                elapsed_ms = round((time.perf_counter() - started) * 1000, 3)
                result["latency_ms"] = elapsed_ms
                if not isinstance(output, str):
                    result.update({"passed": False, "failure": "non_text_output", "output_type": type(output).__name__})
                else:
                    result["passed"] = output.strip() == case["expected"].strip()
                    result["output_sha256"] = hashlib.sha256(output.encode("utf-8")).hexdigest()
            except Exception as exc:
                result.update({
                    "latency_ms": round((time.perf_counter() - started) * 1000, 3),
                    "passed": False,
                    "failure": "inference_error",
                    "error_type": type(exc).__name__,
                })
            grouped[category].append(bool(result["passed"]))
            results.append(result)

        pass_count = sum(bool(item["passed"]) for item in results)
        category_metrics = {
            category: {
                "case_count": len(values),
                "pass_count": sum(values),
                "pass_rate": sum(values) / len(values),
            }
            for category, values in sorted(grouped.items())
        }
        return {
            "suite_id": suite_id.strip(),
            "suite_sha256": digest,
            "case_count": len(results),
            "pass_count": pass_count,
            "pass_rate": pass_count / len(results),
            "category_metrics": category_metrics,
            "results": results,
            "metric": "exact_match_after_outer_whitespace_trim",
            "semantic_correctness": "not_established_by_exact_match_alone",
            "training_data_separation": "caller_must_enforce",
        }
