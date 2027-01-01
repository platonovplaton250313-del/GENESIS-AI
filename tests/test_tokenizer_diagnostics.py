from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from genesis_model.tokenizer_diagnostics import (
    load_instruction_jsonl,
    run_tokenizer_diagnostics,
)


class TokenizerDiagnosticsTests(unittest.TestCase):
    def _write_split(self, path: Path, prefix: str, count: int) -> None:
        rows = []
        for index in range(count):
            rows.append({
                "id": f"{prefix}-{index}",
                "messages": [
                    {"role": "user", "content": f"Вычисли: {index}+{index + 2}"},
                    {"role": "assistant", "content": str(2 * index + 2)},
                ],
            })
        path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
                        encoding="utf-8")

    def test_load_instruction_jsonl_rejects_malformed_records(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "bad.jsonl"
            path.write_text('{"messages": []}\n', encoding="utf-8")
            with self.assertRaises(ValueError):
                load_instruction_jsonl(path)

    def test_train_only_tokenizers_report_oov_and_parameter_match(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            train, validation, test, fresh = [root / f"{name}.jsonl"
                                               for name in ("train", "validation", "test", "fresh")]
            self._write_split(train, "train", 20)
            self._write_split(validation, "validation", 5)
            self._write_split(test, "test", 5)
            self._write_split(fresh, "fresh", 5)
            # This symbol appears only in evaluation, never in the tokenizer fit corpus.
            payload = fresh.read_text(encoding="utf-8").replace("Вычисли", "Вычисли🧪")
            fresh.write_text(payload, encoding="utf-8")
            report = run_tokenizer_diagnostics(train, validation, test, fresh,
                                               root / "out", bpe_vocab_size=280)
            self.assertGreater(report["tokenizers"]["character"]["fresh_eval"][
                "unknown_character_count_per_pass"], 0)
            self.assertEqual(report["tokenizers"]["byte_bpe"]["fresh_eval"][
                "unknown_character_count_per_pass"], 0)
            self.assertEqual(report["tokenizers"]["character"]["fresh_eval"]["context_coverage"]["64"], 0.0)
            self.assertGreater(report["tokenizers"]["byte_bpe"]["fresh_eval"]["context_coverage"]["64"], 0.0)
            self.assertGreater(report["parameter_matched_models"]["character_parameters"], 0)
            self.assertGreater(report["parameter_matched_models"]["byte_bpe_parameters"], 0)
            self.assertTrue(report["parameter_matched_models"]["within_5_percent"])
            self.assertFalse(report["training_performed"])
            self.assertTrue((root / "out" / "tokenizer_context_comparison.json").is_file())

    def test_train_validation_test_paths_must_be_distinct(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            train = root / "same.jsonl"
            self._write_split(train, "train", 20)
            fresh = root / "fresh.jsonl"
            self._write_split(fresh, "fresh", 5)
            with self.assertRaisesRegex(ValueError, "separate files"):
                run_tokenizer_diagnostics(train, train, fresh, fresh, root / "out")
            validation = root / "validation.jsonl"
            test = root / "test.jsonl"
            self._write_split(validation, "validation", 5)
            self._write_split(test, "test", 5)
            with self.assertRaisesRegex(ValueError, "separate files"):
                run_tokenizer_diagnostics(train, validation, test, train, root / "out")


if __name__ == "__main__":
    unittest.main()
