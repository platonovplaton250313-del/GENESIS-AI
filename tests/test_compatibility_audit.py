import io
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from genesis_model.dual_teacher.claude_teacher import ClaudeTeacher
from genesis_model.dual_teacher.compatibility_audit import (
    audit_canonical_trainer,
    audit_provider_contract,
    build_compatibility_report,
)
from genesis_model.dual_teacher.http_client import JSONHTTPClient, ProviderError
from genesis_model.dual_teacher.openai_teacher import OpenAITeacher


class CompatibilityAuditTests(unittest.TestCase):
    def test_both_real_adapters_satisfy_local_contract_without_network(self):
        for name, provider in (("claude", ClaudeTeacher()), ("openai", OpenAITeacher())):
            report = audit_provider_contract(provider, name=name)
            self.assertTrue(report["valid"], report["issues"])
            self.assertFalse(report["healthcheck_invoked"])
            self.assertFalse(report["network_requests_made"])

    def test_invalid_provider_is_reported(self):
        class Broken:
            def answer(self):
                return None
        report = audit_provider_contract(Broken())
        self.assertFalse(report["valid"])
        self.assertIn("missing callable method: healthcheck", report["issues"])

    def test_canonical_trainer_missing_is_explicitly_blocked(self):
        with tempfile.TemporaryDirectory() as directory:
            report = audit_canonical_trainer(directory)
        self.assertEqual(report["status"], "blocked")
        self.assertFalse(report["compatibility_established"])
        self.assertIn("trainer", report["missing_components"])

    def test_trainer_source_discovery_does_not_claim_compatibility(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "genesis"
            root.mkdir()
            (root / "trainer.py").write_text("class Trainer: pass\n", encoding="utf-8")
            (root / "transformer.py").write_text("class Transformer: pass\n", encoding="utf-8")
            (root / "readiness.py").write_text("READY = True\n", encoding="utf-8")
            (root / "checkpoint.py").write_text("class Checkpoint: pass\n", encoding="utf-8")
            report = audit_canonical_trainer(directory)
        self.assertEqual(report["status"], "sources_located_pending_api_review")
        self.assertFalse(report["compatibility_established"])

    def test_combined_report_is_blocked_without_canonical_package(self):
        with tempfile.TemporaryDirectory() as directory:
            report = build_compatibility_report(directory, {
                "claude": ClaudeTeacher(), "openai": OpenAITeacher()
            })
        self.assertEqual(report["status"], "blocked")
        self.assertFalse(report["training_authorized"])

    def test_http_client_requires_positive_timeout(self):
        with self.assertRaises(ValueError):
            JSONHTTPClient("test", "https://example.invalid", "TEST_KEY", {}, timeout=0)

    def test_http_client_rejects_unsafe_path(self):
        client = JSONHTTPClient("test", "https://example.invalid", "TEST_KEY", {})
        with patch.dict(os.environ, {"TEST_KEY": "secret"}):
            with self.assertRaises(ValueError):
                client.request("GET", "models")

    def test_http_client_requires_api_key_before_request(self):
        client = JSONHTTPClient("test", "https://example.invalid", "GENESIS_MISSING_TEST_KEY", {})
        with patch.dict(os.environ, {}, clear=True):
            with self.assertRaises(ProviderError):
                client.request("GET", "/models")

    def test_http_error_redacts_api_key(self):
        import urllib.error
        client = JSONHTTPClient("test", "https://example.invalid", "TEST_KEY", {})
        error = urllib.error.HTTPError(
            "https://example.invalid/models", 403, "Forbidden", {},
            io.BytesIO(b"invalid credential secret-token"),
        )
        with patch.dict(os.environ, {"TEST_KEY": "secret-token"}):
            with patch("genesis_model.dual_teacher.http_client.urllib.request.urlopen", side_effect=error):
                with self.assertRaises(ProviderError) as caught:
                    client.request("GET", "/models")
        self.assertNotIn("secret-token", str(caught.exception))
        self.assertIn("[REDACTED]", str(caught.exception))


if __name__ == "__main__":
    unittest.main()
