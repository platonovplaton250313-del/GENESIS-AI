import json
import tempfile
import unittest
from pathlib import Path

from genesis_model.independent_benchmark import (
    _load_cases,
    _perplexity,
    _score,
    _verify_eval_data_separation,
    _wilson_interval,
    _exact_mcnemar_p_value,
    compare_independent_reports,
    run_independent_benchmark,
)
from genesis_model.model import GenesisTransformer
from genesis_model.safe_checkpoint import save_safe_checkpoint
from genesis_model.tokenizer import CharacterTokenizer

ROOT = Path(__file__).resolve().parents[1]
SUITE = ROOT / "data" / "benchmark" / "independent_v1.jsonl"
LM_TEXT = ROOT / "data" / "benchmark" / "heldout_lm_v1.txt"


class IndependentBenchmarkTests(unittest.TestCase):
    @staticmethod
    def _write_training_manifest(root: Path, *, train_text: str = "independent training text") -> Path:
        records = []
        for split, name, content in (
            ("train", "train.txt", train_text),
            ("validation", "validation.txt", "validation-only source text"),
            ("test", "test.txt", "test-only training manifest text"),
        ):
            (root / name).write_text(content, encoding="utf-8")
            records.append({
                "path": name, "source": "synthetic unit-test fixture",
                "license": "fixture-only", "language": "en", "split": split,
                "collected_on": "2026-12-29", "preprocessing": "fixture-v1",
            })
        manifest = root / "manifest.json"
        manifest.write_text(json.dumps({"version": 1, "datasets": records}), encoding="utf-8")
        return manifest

    def test_training_manifest_separation_accepts_unrelated_eval_inputs(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            suite = root / "suite.jsonl"
            suite.write_text('{"fixture":"benchmark"}\n', encoding="utf-8")
            heldout = root / "heldout.txt"
            heldout.write_text("separate evaluation text", encoding="utf-8")
            manifest = self._write_training_manifest(root)
            result = _verify_eval_data_separation(suite, heldout, manifest)
            self.assertEqual(result["status"], "passed")
            self.assertEqual(len(result["checked_files"]), 2)
            self.assertEqual(len(result["training_manifest_sha256"]), 64)

    def test_training_manifest_separation_rejects_copied_eval_content(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            suite = root / "suite.jsonl"
            suite.write_text('{"fixture":"benchmark"}\n', encoding="utf-8")
            heldout = root / "heldout.txt"
            heldout.write_text("separate evaluation text", encoding="utf-8")
            manifest = self._write_training_manifest(root, train_text=suite.read_text(encoding="utf-8"))
            with self.assertRaisesRegex(ValueError, "overlaps"):
                _verify_eval_data_separation(suite, heldout, manifest)

    def test_training_manifest_separation_rejects_normalized_duplicate(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            suite = root / "suite.jsonl"
            suite.write_text('{"fixture":"benchmark"}\n', encoding="utf-8")
            heldout = root / "heldout.txt"
            heldout.write_text("separate evaluation text", encoding="utf-8")
            normalized_variant = '{"fixture":"benchmark"}\r\n\n'
            manifest = self._write_training_manifest(root, train_text=normalized_variant)
            with self.assertRaisesRegex(ValueError, "overlaps"):
                _verify_eval_data_separation(suite, heldout, manifest)

    def test_training_manifest_separation_allows_evaluation_only_test_split(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            suite = root / "suite.jsonl"
            suite.write_text('"test-only evaluation content"\n', encoding="utf-8")
            heldout = root / "heldout.txt"
            heldout.write_text("separate evaluation text", encoding="utf-8")
            manifest = self._write_training_manifest(root)
            # Reuse the exact test-split document as an evaluator input: it is
            # explicitly held out, not an optimization or model-selection file.
            (root / "suite.jsonl").write_text((root / "test.txt").read_text(encoding="utf-8"), encoding="utf-8")
            result = _verify_eval_data_separation(suite, heldout, manifest)
            self.assertEqual(result["status"], "passed")
            self.assertEqual(result["protected_splits"], ["train", "validation"])
            self.assertEqual(result["evaluation_only_split"], "test")

    def test_training_manifest_separation_rejects_validation_overlap(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            suite = root / "suite.jsonl"
            suite.write_text("validation-only source text", encoding="utf-8")
            heldout = root / "heldout.txt"
            heldout.write_text("separate evaluation text", encoding="utf-8")
            manifest = self._write_training_manifest(root)
            with self.assertRaisesRegex(ValueError, "overlaps"):
                _verify_eval_data_separation(suite, heldout, manifest)

    def test_fixed_suite_has_all_required_categories_and_unique_ids(self):
        cases = _load_cases(SUITE)
        self.assertEqual(len(cases), 12)
        self.assertEqual(
            {case.category for case in cases},
            {"math", "logic", "language", "programming", "instruction"},
        )
        self.assertEqual(len({case.case_id for case in cases}), len(cases))

    def test_suite_rejects_duplicate_case_ids(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "duplicate.jsonl"
            row = {
                "case_id": "same", "category": "math", "prompt": "1+1?",
                "scorer": "exact", "expected": "2", "max_new_tokens": 2,
            }
            path.write_text(json.dumps(row) + "\n" + json.dumps(row) + "\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Duplicate"):
                _load_cases(path)

    def test_scorers_are_deterministic_and_generated_code_is_not_executed(self):
        from genesis_model.independent_benchmark import TaskCase
        exact = TaskCase("i", "instruction", "p", "exact", "READY", 8)
        self.assertTrue(_score(exact, " ready \n")[0])
        code = TaskCase("c", "programming", "p", "python_syntax", "valid-python", 20)
        self.assertTrue(_score(code, "def add(a, b):\n    return a + b")[0])
        # Syntactically valid but side-effecting code is parsed, never executed.
        self.assertTrue(_score(code, "__import__('pathlib').Path('/tmp/genesis-must-not-exist').touch()")[0])
        self.assertFalse(Path("/tmp/genesis-must-not-exist").exists())


    def test_generation_honors_stop_sequences_and_excludes_delimiter(self):
        import torch
        from genesis_model.independent_benchmark import _generate

        class ScriptedModel:
            block_size = 8
            def __init__(self):
                self.sequence = [ord("4"), ord("\n"), ord("X")]
                self.index = 0
            def eval(self):
                return self
            def __call__(self, tokens):
                logits = torch.full((1, tokens.shape[1], 256), -100.0)
                logits[0, -1, self.sequence[self.index]] = 100.0
                self.index += 1
                return logits, None

        class CharacterTokenizer:
            def encode(self, text):
                return [ord(value) for value in text]
            def decode(self, token_ids):
                return "".join(chr(value) for value in token_ids)

        output = _generate(
            ScriptedModel(), CharacterTokenizer(), "P", 8,
            __import__("torch").device("cpu"), ("\n",),
        )
        self.assertEqual(output, "4")

    def test_generation_without_stop_sequences_preserves_legacy_behavior(self):
        import torch
        from genesis_model.independent_benchmark import _generate

        class ScriptedModel:
            block_size = 8
            def __init__(self):
                self.sequence = [ord("4"), ord("\n"), ord("X")]
                self.index = 0
            def eval(self):
                return self
            def __call__(self, tokens):
                logits = torch.full((1, tokens.shape[1], 256), -100.0)
                logits[0, -1, self.sequence[self.index]] = 100.0
                self.index += 1
                return logits, None

        class CharacterTokenizer:
            def encode(self, text):
                return [ord(value) for value in text]
            def decode(self, token_ids):
                return "".join(chr(value) for value in token_ids)

        output = _generate(
            ScriptedModel(), CharacterTokenizer(), "P", 3,
            torch.device("cpu"),
        )
        self.assertEqual(output, "4\nX")

    def test_suite_accepts_optional_stop_sequences(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "suite.jsonl"
            row = {
                "case_id": "stop-1", "category": "math", "prompt": "1+1=",
                "scorer": "exact", "expected": "2", "max_new_tokens": 4,
                "stop_sequences": ["\n"],
            }
            path.write_text(json.dumps(row) + "\n", encoding="utf-8")
            cases = _load_cases(path)
            self.assertEqual(cases[0].stop_sequences, ("\n",))

    def test_suite_rejects_invalid_stop_sequences(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "suite.jsonl"
            row = {
                "case_id": "stop-1", "category": "math", "prompt": "1+1=",
                "scorer": "exact", "expected": "2", "max_new_tokens": 4,
                "stop_sequences": ["", ""],
            }
            path.write_text(json.dumps(row) + "\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "stop_sequences"):
                _load_cases(path)

    def test_perplexity_scores_each_target_token_once(self):
        import torch

        class TinyModel(torch.nn.Module):
            block_size = 8
            def forward(self, input_ids):
                batch, seq = input_ids.shape
                logits = torch.zeros(batch, seq, 16, device=input_ids.device)
                logits[..., 0] = 1.0
                return logits, None

        class TinyTokenizer:
            def encode(self, text):
                return [ord(c) % 16 for c in text]

        with tempfile.TemporaryDirectory() as tmp:
            text_path = Path(tmp) / "lm.txt"
            text_path.write_text("abcdefghijklmno", encoding="utf-8")
            result = _perplexity(TinyModel(), TinyTokenizer(), text_path, torch.device("cpu"))
            self.assertEqual(result["token_count"], 14)
            self.assertGreater(result["perplexity"], 1.0)
            self.assertEqual(len(result["text_sha256"]), 64)

    def test_full_benchmark_pipeline_with_temporary_random_checkpoint(self):
        import tomllib

        with tempfile.TemporaryDirectory() as tmp:
            temp = Path(tmp)
            suite = temp / "suite.jsonl"
            rows = [
                {"case_id": "i1", "category": "instruction", "prompt": "Say OK: ",
                 "scorer": "exact", "expected": "OK", "max_new_tokens": 2},
                {"case_id": "p1", "category": "programming", "prompt": "Write code: ",
                 "scorer": "python_syntax", "expected": "valid-python", "max_new_tokens": 2},
            ]
            suite.write_text("\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8")
            lm_text = temp / "heldout.txt"
            lm_text.write_text("This is held out text for next token scoring.\n", encoding="utf-8")
            training_manifest = self._write_training_manifest(temp)
            tokenizer_text = suite.read_text(encoding="utf-8") + lm_text.read_text(encoding="utf-8")
            tokenizer = CharacterTokenizer.from_text(tokenizer_text)
            tokenizer_path = temp / "tokenizer.json"
            tokenizer.save(tokenizer_path)

            config = {
                "vocab_size": tokenizer.vocab_size,
                "block_size": 32,
                "d_model": 16,
                "n_heads": 2,
                "n_layers": 1,
                "dropout": 0.0,
            }
            model = GenesisTransformer(**config)
            checkpoint = temp / "random-fixture.safetensors"
            save_safe_checkpoint(model, config, checkpoint)

            report_path = temp / "report.json"
            report = run_independent_benchmark(
                checkpoint, tokenizer_path, suite,
                perplexity_text_path=lm_text, training_manifest_path=training_manifest,
                report_path=report_path,
            )
            self.assertEqual(report["case_count"], 2)
            self.assertGreaterEqual(report["elapsed_seconds"], report["generation_elapsed_seconds"])
            self.assertIn("instruction", report["categories"])
            self.assertIn("programming", report["categories"])
            self.assertEqual(report["training_separation"]["status"], "passed")
            self.assertEqual(report["perplexity"]["token_count"], len(tokenizer.encode(lm_text.read_text())) - 1)
            self.assertEqual(report["sample_size"], 2)
            self.assertEqual(report["confidence_interval_95"]["method"], "wilson_score_95")
            self.assertEqual(report["categories"]["instruction"]["sample_size"], 1)
            self.assertEqual(report["categories"]["programming"]["confidence_interval_95"]["method"], "wilson_score_95")
            loaded = json.loads(report_path.read_text(encoding="utf-8"))
            self.assertEqual(loaded["checkpoint_sha256"], report["checkpoint_sha256"])
            self.assertEqual(loaded["perplexity_input_sha256"], report["perplexity_input_sha256"])

    def test_wilson_interval_handles_zero_and_all_successes(self):
        zero = _wilson_interval(0, 10)
        all_success = _wilson_interval(10, 10)
        self.assertEqual(zero["lower"], 0.0)
        self.assertGreater(zero["upper"], 0.0)
        self.assertLess(zero["upper"], 0.5)
        self.assertLess(all_success["lower"], 1.0)
        self.assertEqual(all_success["upper"], 1.0)

    def test_wilson_interval_rejects_invalid_counts(self):
        with self.assertRaises(TypeError):
            _wilson_interval(True, 10)
        with self.assertRaises(ValueError):
            _wilson_interval(11, 10)
        with self.assertRaises(ValueError):
            _wilson_interval(0, 0)
        with self.assertRaises(ValueError):
            _wilson_interval(2, 5, True)

    def test_exact_mcnemar_rejects_invalid_counts(self):
        with self.assertRaises(TypeError):
            _exact_mcnemar_p_value(True, 0)
        with self.assertRaises(ValueError):
            _exact_mcnemar_p_value(-1, 0)

    def test_exact_mcnemar_probability_known_cases(self):
        self.assertEqual(_exact_mcnemar_p_value(0, 0), 1.0)
        self.assertEqual(_exact_mcnemar_p_value(3, 0), 0.25)
        self.assertEqual(_exact_mcnemar_p_value(1, 1), 1.0)

    def test_report_comparison_computes_paired_statistics(self):
        base_outcomes = [True, False, True, False, False]
        candidate_outcomes = [True, True, False, True, False]
        def make_report(checkpoint: str, outcomes: list[bool]) -> dict:
            return {
                "suite_sha256": "suite", "tokenizer_sha256": "tokenizer", "device": "cpu",
                "decoding": "greedy", "case_count": len(outcomes),
                "perplexity_input_sha256": "heldout", "training_manifest_sha256": "manifest",
                "training_separation": {"status": "passed"}, "checkpoint_sha256": checkpoint,
                "passed_cases": sum(outcomes), "pass_rate": sum(outcomes) / len(outcomes),
                "results": [
                    {"case_id": f"case-{index}", "passed": value}
                    for index, value in enumerate(outcomes)
                ],
            }

        with tempfile.TemporaryDirectory() as tmp:
            first = Path(tmp) / "baseline.json"
            second = Path(tmp) / "candidate.json"
            first.write_text(json.dumps(make_report("base", base_outcomes)), encoding="utf-8")
            second.write_text(json.dumps(make_report("candidate", candidate_outcomes)), encoding="utf-8")
            comparison = compare_independent_reports([first, second])

        paired = comparison["paired_comparisons_vs_first_report"][0]
        self.assertEqual(paired["candidate_wins"], 2)
        self.assertEqual(paired["candidate_losses"], 1)
        self.assertEqual(paired["both_pass"], 1)
        self.assertEqual(paired["both_fail"], 1)
        self.assertAlmostEqual(paired["mcnemar_exact_two_sided_p"], 1.0)
        self.assertEqual(comparison["ranking"][0]["confidence_interval_95"]["method"], "wilson_score_95")

    def test_report_comparison_rejects_outcome_aggregate_mismatch(self):
        report = {
            "suite_sha256": "suite", "tokenizer_sha256": "tokenizer", "device": "cpu",
            "decoding": "greedy", "case_count": 1, "perplexity_input_sha256": None,
            "training_manifest_sha256": "manifest", "training_separation": {"status": "passed"},
            "checkpoint_sha256": "x", "passed_cases": 0, "pass_rate": 10**500,
            "results": [{"case_id": "case-1", "passed": False}],
        }
        with tempfile.TemporaryDirectory() as tmp:
            first = Path(tmp) / "a.json"
            second = Path(tmp) / "b.json"
            first.write_text(json.dumps(report), encoding="utf-8")
            second.write_text(json.dumps(report), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "pass_rate does not match"):
                compare_independent_reports([first, second])

    def test_report_comparison_rejects_unverified_training_separation(self):
        report = {
            "suite_sha256": "a", "tokenizer_sha256": "b", "device": "cpu",
            "decoding": "greedy", "case_count": 1, "perplexity_input_sha256": None,
            "training_manifest_sha256": None, "training_separation": {"status": "not_checked"},
            "checkpoint_sha256": "1", "pass_rate": 0.0, "passed_cases": 0,
        }
        with tempfile.TemporaryDirectory() as tmp:
            first = Path(tmp) / "a.json"
            second = Path(tmp) / "b.json"
            first.write_text(json.dumps(report), encoding="utf-8")
            second.write_text(json.dumps(report), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "no verified train/evaluation separation"):
                compare_independent_reports([first, second])

    def test_report_comparison_rejects_different_training_manifest(self):
        base = {
            "suite_sha256": "a", "tokenizer_sha256": "b", "device": "cpu",
            "decoding": "greedy", "case_count": 1, "perplexity_input_sha256": None,
            "training_manifest_sha256": "manifest-a",
            "training_separation": {"status": "passed"},
            "checkpoint_sha256": "1", "pass_rate": 0.0, "passed_cases": 0,
            "results": [{"case_id": "case-1", "passed": False}],
        }
        other = dict(base, checkpoint_sha256="2", training_manifest_sha256="manifest-b")
        with tempfile.TemporaryDirectory() as tmp:
            first = Path(tmp) / "a.json"
            second = Path(tmp) / "b.json"
            first.write_text(json.dumps(base), encoding="utf-8")
            second.write_text(json.dumps(other), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "training_manifest_sha256"):
                compare_independent_reports([first, second])

    def test_report_comparison_requires_same_perplexity_input(self):
        base = {
            "suite_sha256": "a", "tokenizer_sha256": "b", "device": "cpu",
            "decoding": "greedy", "case_count": 1, "perplexity_input_sha256": "c",
            "checkpoint_sha256": "1", "pass_rate": 0.0, "passed_cases": 0,
            "training_manifest_sha256": "training-manifest-hash",
            "training_separation": {"status": "passed"},
            "results": [{"case_id": "case-1", "passed": False}],
        }
        other = dict(base, checkpoint_sha256="2", perplexity_input_sha256="different")
        with tempfile.TemporaryDirectory() as tmp:
            first = Path(tmp) / "a.json"
            second = Path(tmp) / "b.json"
            first.write_text(json.dumps(base), encoding="utf-8")
            second.write_text(json.dumps(other), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "perplexity_input_sha256"):
                compare_independent_reports([first, second])


if __name__ == "__main__":
    unittest.main()
