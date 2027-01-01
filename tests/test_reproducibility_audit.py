import copy
import hashlib
import json
import unittest

from genesis_model.dual_teacher.reproducibility_audit import (
    build_reproducibility_evidence,
    compare_run_reproducibility,
    verify_reproducibility_evidence,
)
from genesis_model.dual_teacher.runtime_fingerprint import build_runtime_fingerprint


def reseal_runtime(runtime):
    payload = {key: value for key, value in runtime.items() if key != "fingerprint_sha256"}
    canonical = json.dumps(payload, sort_keys=True, ensure_ascii=False,
                           separators=(",", ":"), allow_nan=False)
    runtime["fingerprint_sha256"] = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
    return runtime


class ReproducibilityAuditTests(unittest.TestCase):
    def setUp(self):
        self.runtime = build_runtime_fingerprint()
        self.seeds = {"python": 41, "numpy": 41, "torch": 41, "cuda": 41}
        self.config = {"steps": 4, "batch_size": 2, "learning_rate": 0.0003}
        self.evidence = build_reproducibility_evidence(
            seed_config=self.seeds, training_config=self.config, source_revision="test-rev-1"
        )
        self.suite = "a" * 64

    def compare(self, **overrides):
        args = {
            "reference_runtime": self.runtime,
            "candidate_runtime": self.runtime,
            "reference_evidence": self.evidence,
            "candidate_evidence": self.evidence,
            "reference_suite_sha256": self.suite,
            "candidate_suite_sha256": self.suite,
        }
        args.update(overrides)
        return compare_run_reproducibility(**args)

    def test_valid_evidence_round_trips(self):
        self.assertTrue(verify_reproducibility_evidence(self.evidence)["valid"])

    def test_evidence_tampering_is_detected(self):
        changed = copy.deepcopy(self.evidence)
        changed["seed_config"]["torch"] += 1
        self.assertFalse(verify_reproducibility_evidence(changed)["valid"])

    def test_missing_or_extra_seed_keys_are_rejected(self):
        with self.assertRaises(ValueError):
            build_reproducibility_evidence(seed_config={"torch": 1}, training_config=self.config,
                                           source_revision="rev")
        with self.assertRaises(ValueError):
            build_reproducibility_evidence(seed_config={**self.seeds, "extra": 1},
                                           training_config=self.config, source_revision="rev")

    def test_non_integer_seed_is_rejected(self):
        with self.assertRaises(ValueError):
            build_reproducibility_evidence(seed_config={**self.seeds, "cuda": True},
                                           training_config=self.config, source_revision="rev")

    def test_non_json_training_configuration_is_rejected(self):
        with self.assertRaises(ValueError):
            build_reproducibility_evidence(seed_config=self.seeds,
                                           training_config={"bad": float("nan")},
                                           source_revision="rev")

    def test_identical_runs_are_comparable(self):
        result = self.compare()
        self.assertEqual(result["status"], "comparable")
        self.assertTrue(result["comparable"])

    def test_different_seed_blocks_comparison(self):
        candidate = build_reproducibility_evidence(
            seed_config={**self.seeds, "torch": 42}, training_config=self.config,
            source_revision="test-rev-1"
        )
        result = self.compare(candidate_evidence=candidate)
        self.assertFalse(result["comparable"])
        self.assertEqual(result["severity"], "critical")

    def test_different_training_config_blocks_comparison(self):
        candidate = build_reproducibility_evidence(
            seed_config=self.seeds, training_config={**self.config, "steps": 5},
            source_revision="test-rev-1"
        )
        result = self.compare(candidate_evidence=candidate)
        self.assertFalse(result["comparable"])
        self.assertIn("training_config_sha256", [item["field"] for item in result["differences"]])

    def test_different_source_revision_blocks_comparison(self):
        candidate = build_reproducibility_evidence(
            seed_config=self.seeds, training_config=self.config, source_revision="test-rev-2"
        )
        self.assertFalse(self.compare(candidate_evidence=candidate)["comparable"])

    def test_different_suite_blocks_comparison(self):
        result = self.compare(candidate_suite_sha256="b" * 64)
        self.assertEqual(result["severity"], "critical")
        self.assertFalse(result["comparable"])

    def test_runtime_drift_is_classified_and_blocks_comparison(self):
        changed = copy.deepcopy(self.runtime)
        changed["torch_num_threads"] = changed.get("torch_num_threads", 1) + 1
        reseal_runtime(changed)
        result = self.compare(candidate_runtime=changed)
        self.assertFalse(result["comparable"])
        self.assertEqual(result["severity"], "major")

    def test_invalid_runtime_fingerprint_blocks_comparison(self):
        changed = copy.deepcopy(self.runtime)
        changed["fingerprint_sha256"] = "0" * 64
        result = self.compare(candidate_runtime=changed)
        self.assertEqual(result["status"], "blocked")


if __name__ == "__main__":
    unittest.main()
