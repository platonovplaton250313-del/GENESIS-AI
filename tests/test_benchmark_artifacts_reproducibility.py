import json
import tempfile
import unittest
from pathlib import Path

from genesis_model.dual_teacher.benchmark_artifacts import build_run_manifest, verify_run_manifest
from genesis_model.dual_teacher.reproducibility_audit import build_reproducibility_evidence
from genesis_model.dual_teacher.runtime_fingerprint import build_runtime_fingerprint


class BenchmarkArtifactsReproducibilityTests(unittest.TestCase):
    def setUp(self):
        self.runtime = build_runtime_fingerprint()
        self.evidence = build_reproducibility_evidence(
            seed_config={"python": 7, "numpy": 7, "torch": 7, "cuda": 7},
            training_config={"steps": 3, "seed": 7, "architecture": "v1"},
            source_revision="unit-test-revision",
        )
        self.report = {
            "suite_sha256": "a" * 64,
            "case_count": 2,
            "pass_count": 1,
            "pass_rate": 0.5,
        }

    def build(self, path, evidence=None):
        return build_run_manifest(
            run_id="run-1", model_id="genesis-v1",
            checkpoint_sha256="b" * 64, config_sha256="c" * 64,
            runtime=self.runtime, benchmark_report=self.report,
            reproducibility_evidence=self.evidence if evidence is None else evidence,
            output_path=path,
        )

    def test_manifest_binds_and_verifies_evidence(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "run.json"
            manifest = self.build(path)
            self.assertEqual(manifest["schema_version"], 2)
            result = verify_run_manifest(path)
            self.assertTrue(result["valid"])
            self.assertTrue(result["reproducible_comparison_allowed"])

    def test_missing_evidence_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(TypeError):
                build_run_manifest(
                    run_id="run-1", model_id="genesis-v1",
                    checkpoint_sha256="b" * 64, config_sha256="c" * 64,
                    runtime=self.runtime, benchmark_report=self.report,
                    output_path=Path(tmp) / "run.json",
                )

    def test_tampered_evidence_invalidates_manifest(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "run.json"
            self.build(path)
            payload = json.loads(path.read_text(encoding="utf-8"))
            payload["reproducibility_evidence"]["seed_config"]["torch"] = 9
            path.write_text(json.dumps(payload), encoding="utf-8")
            self.assertFalse(verify_run_manifest(path)["valid"])


if __name__ == "__main__":
    unittest.main()
