import unittest
from unittest.mock import patch

from genesis_model.lighteval_preflight import (
    EXPECTED_MAX_VERSION,
    EXPECTED_MIN_VERSION,
    REQUIRED_METHODS,
    REQUIRED_PROPERTIES,
    run_preflight,
)


class LightEvalPreflightTests(unittest.TestCase):
    def test_missing_optional_runtime_is_blocked(self):
        with patch("genesis_model.lighteval_preflight.importlib.util.find_spec", return_value=None):
            report = run_preflight()
        self.assertEqual(report["status"], "blocked")
        self.assertIn("not installed", report["reason"])
        self.assertEqual(report["installed_version"], None)

    def test_out_of_range_runtime_is_rejected_before_import(self):
        with (
            patch("genesis_model.lighteval_preflight.importlib.util.find_spec", return_value=object()),
            patch("genesis_model.lighteval_preflight.importlib.metadata.version", return_value="0.14.0"),
        ):
            report = run_preflight()
        self.assertEqual(report["status"], "incompatible")
        self.assertEqual(report["installed_version"], "0.14.0")
        self.assertIn("outside the tested adapter range", report["reason"])
        with (
            patch("genesis_model.lighteval_preflight.importlib.util.find_spec", return_value=object()),
            patch("genesis_model.lighteval_preflight.importlib.metadata.version", return_value="0.13.1"),
        ):
            patch_report = run_preflight()
        self.assertEqual(patch_report["status"], "incompatible")

    def test_preflight_contract_is_explicitly_pinned(self):
        self.assertEqual(EXPECTED_MIN_VERSION, "0.13.0")
        self.assertEqual(EXPECTED_MAX_VERSION, "0.13.1")
        self.assertEqual(
            REQUIRED_METHODS,
            ("greedy_until", "loglikelihood", "loglikelihood_rolling"),
        )
        self.assertEqual(REQUIRED_PROPERTIES, ("tokenizer", "add_special_tokens", "max_length"))
        # These fields are part of the v0.13.0 Doc/ModelResponse contracts used by
        # PMI normalization and explicit rejection of unsupported raw-logit mode.
        from genesis_model.lighteval_preflight import REQUIRED_RESPONSE_FIELDS, REQUIRED_DOC_FIELDS
        self.assertIn("unconditioned_logprobs", REQUIRED_RESPONSE_FIELDS)
        self.assertIn("unconditioned_query", REQUIRED_DOC_FIELDS)
        self.assertIn("use_logits", REQUIRED_DOC_FIELDS)


if __name__ == "__main__":
    unittest.main()
