import json
import tempfile
import unittest
from pathlib import Path

from genesis_model.neural_core_readiness import (
    build_neural_core_readiness_report,
    write_report,
)


class NeuralCoreReadinessTests(unittest.TestCase):
    def _fixture(self, root: Path) -> Path:
        package = root / "genesis_model"
        package.mkdir()
        (package / "model.py").write_text(
            "class GenesisTransformer:\n    pass\n", encoding="utf-8")
        (package / "tokenizer.py").write_text(
            "class CharacterTokenizer:\n    pass\n\ndef load_tokenizer(path):\n    return None\n",
            encoding="utf-8")
        imports = {
            "training.py": "from .model import GenesisTransformer\nfrom .tokenizer import CharacterTokenizer, load_tokenizer\n",
            "inference.py": "from .model import GenesisTransformer\nfrom .tokenizer import load_tokenizer\n",
            "sft.py": "from .model import GenesisTransformer\nfrom .tokenizer import load_tokenizer\n",
            "runtime.py": "from .inference import load_model\n",
        }
        for name, source in imports.items():
            (package / name).write_text(source, encoding="utf-8")
        return root

    def test_current_checkout_is_blocked_by_missing_source(self):
        root = Path(__file__).resolve().parent
        report = build_neural_core_readiness_report(root)
        self.assertEqual(report["status"], "blocked")
        self.assertGreater(report["summary"]["blocked_checks"], 0)
        self.assertFalse(report["training_authorized_by_this_gate"])

    def test_complete_static_contract_passes_to_dynamic_test_stage(self):
        with tempfile.TemporaryDirectory() as tmp:
            report = build_neural_core_readiness_report(self._fixture(Path(tmp)))
        self.assertEqual(report["status"], "source_contract_present_dynamic_tests_required")
        self.assertEqual(report["summary"]["blocked_checks"], 0)
        self.assertFalse(report["training_authorized_by_this_gate"])

    def test_missing_symbol_is_blocked(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = self._fixture(Path(tmp))
            (root / "genesis_model" / "model.py").write_text("class TinyGPT: pass\n", encoding="utf-8")
            report = build_neural_core_readiness_report(root)
        self.assertTrue(any(x["id"] == "symbols:model.py" and x["status"] == "blocked"
                            for x in report["checks"]))

    def test_missing_expected_import_is_blocked(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = self._fixture(Path(tmp))
            (root / "genesis_model" / "training.py").write_text(
                "from .model import TinyGPT\nfrom .tokenizer import load_tokenizer\n",
                encoding="utf-8")
            report = build_neural_core_readiness_report(root)
        self.assertTrue(any(x["id"] == "imports:training.py:model" and x["status"] == "blocked"
                            for x in report["checks"]))

    def test_bytecode_does_not_satisfy_missing_source(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cache = root / "genesis_model" / "__pycache__"
            cache.mkdir(parents=True)
            (cache / "model.cpython-313.pyc").write_bytes(b"not source")
            report = build_neural_core_readiness_report(root)
        self.assertEqual(report["status"], "blocked")
        self.assertFalse(report["bytecode_cache"]["counts_as_source"])

    def test_syntax_error_is_reported(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = self._fixture(Path(tmp))
            (root / "genesis_model" / "model.py").write_text("class GenesisTransformer(\n", encoding="utf-8")
            report = build_neural_core_readiness_report(root)
        self.assertTrue(any(x["id"] == "source:model.py" and x["status"] == "blocked"
                            for x in report["checks"]))

    def test_report_writes_valid_json_atomically(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            report = build_neural_core_readiness_report(root)
            output = root / "reports" / "readiness.json"
            write_report(report, output)
            self.assertEqual(json.loads(output.read_text(encoding="utf-8")), report)
            self.assertFalse(output.with_suffix(".json.tmp").exists())


if __name__ == "__main__":
    unittest.main()
