import hashlib
import tempfile
import unittest
from pathlib import Path

from genesis_model.dataset_ingestion_gate import (
    SourceAttestation, audit_records, oasst1_to_candidate_rows,
    verify_source_evidence, write_audit,
)

H = "a" * 64
REV = "b" * 40


def source(**changes):
    values = dict(repo_id="example/dataset", revision=REV, license_id="Apache-2.0",
                  dataset_card_sha256=H, license_file_sha256=H, attribution="Example dataset",
                  rights_review_confirmed=True, terms_review_confirmed=True, reviewer="reviewer")
    values.update(changes)
    return SourceAttestation(**values)


def row(i, prompt=None, answer=None, **changes):
    value = dict(source_id=str(i), language="en", prompt=prompt or f"Question {i} unique?",
                 answer=answer or f"Answer {i} unique.", review_status="approved",
                 deleted=False, is_spam=False, unsafe=False)
    value.update(changes)
    return value


class DatasetIngestionGateTests(unittest.TestCase):
    def test_requires_pinned_source_and_explicit_rights(self):
        with self.assertRaises(ValueError):
            audit_records([row(1)], source(rights_review_confirmed=False))
        with self.assertRaises(ValueError):
            audit_records([row(1)], source(revision="main"))

    def test_source_evidence_hashes_are_verified_against_local_bytes(self):
        with tempfile.TemporaryDirectory() as directory:
            card = Path(directory) / "README.md"
            license_file = Path(directory) / "LICENSE"
            card.write_text("dataset card", encoding="utf-8")
            license_file.write_text("license text", encoding="utf-8")
            attestation = source(
                dataset_card_sha256=hashlib.sha256(card.read_bytes()).hexdigest(),
                license_file_sha256=hashlib.sha256(license_file.read_bytes()).hexdigest(),
            )
            verified = verify_source_evidence(attestation, card, license_file)
            self.assertEqual(verified["dataset_card_sha256"], attestation.dataset_card_sha256)
            card.write_text("changed", encoding="utf-8")
            with self.assertRaises(ValueError):
                verify_source_evidence(attestation, card, license_file)

    def test_filters_metadata_pii_and_preserves_provenance(self):
        result = audit_records([
            row(1), row(2, deleted=True), row(3, is_spam=True),
            row(4, unsafe=True), row(5, prompt="Email me at user@example.com"),
        ], source())
        self.assertEqual(result["sample"]["rows_accepted"], 1)
        self.assertEqual(result["sample"]["rejection_reasons"]["deleted"], 1)
        self.assertEqual(result["sample"]["rejection_reasons"]["possible_pii_pattern"], 1)
        item = result["accepted_records"][0]
        self.assertEqual(item["source"]["revision"], REV)
        self.assertEqual(len(item["source"]["raw_record_sha256"]), 64)
        self.assertFalse(result["training_authorized"])

    def test_exact_and_near_duplicates_are_removed(self):
        first = row(1, prompt="What is the capital of France?", answer="Paris.")
        duplicate = row(2, prompt="What is the capital of France?", answer="Paris.")
        near = row(3, prompt="What is the capital of France", answer="Paris.")
        result = audit_records([first, duplicate, near], source(), near_duplicate_threshold=0.90)
        self.assertEqual(result["sample"]["rows_accepted"], 1)
        self.assertEqual(result["sample"]["rejection_reasons"]["exact_duplicate"], 1)
        self.assertEqual(result["sample"]["rejection_reasons"]["near_duplicate"], 1)

    def test_split_is_deterministic_and_output_is_written(self):
        rows = [row(i) for i in range(80)]
        first = audit_records(rows, source())
        second = audit_records(rows, source())
        self.assertEqual(first["splits"], second["splits"])
        self.assertEqual(first["accepted_records"], second["accepted_records"])
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "audit.json"
            write_audit(first, path)
            self.assertTrue(path.is_file())
            self.assertIn('"training_authorized": false', path.read_text())

    def test_oasst_adapter_pairs_reviewed_messages_and_rejects_risky_metadata(self):
        def message(mid, role, text, parent=None, rank=None, **changes):
            value = {
                "message_id": mid, "parent_id": parent, "role": role, "text": text,
                "lang": "ru", "review_count": 3, "review_result": True,
                "deleted": False, "synthetic": False, "rank": rank,
                "tree_state": "ready_for_export", "message_tree_id": "tree-1",
                "labels": {"name": ["spam", "pii", "not_appropriate", "hate_speech",
                                     "sexual_content", "violence", "toxicity"],
                           "value": [0, 0, 0, 0, 0, 0, 0]},
            }
            value.update(changes)
            return value
        prompt = message("p1", "prompter", "Привет")
        answer = message("a1", "assistant", "Здравствуйте", parent="p1", rank=0)
        risky = message("a2", "assistant", "ignored", parent="p1", rank=0,
                        labels={"name": ["spam"], "value": [1]})
        candidates = oasst1_to_candidate_rows([prompt, answer, risky])
        self.assertEqual(len(candidates), 1)
        self.assertEqual(candidates[0]["source_id"], "a1")
        self.assertEqual(candidates[0]["language"], "ru")
        with self.assertRaises(ValueError):
            oasst1_to_candidate_rows([prompt, answer], max_messages=1)

    def test_rejects_oversized_sample_and_bad_language(self):
        with self.assertRaises(ValueError):
            audit_records([row(1), row(2)], source(), max_rows=1)
        result = audit_records([row(1, language="xx")], source())
        self.assertEqual(result["sample"]["rows_accepted"], 0)
        self.assertIn("unsupported_or_missing_language", result["sample"]["rejection_reasons"])


if __name__ == "__main__":
    unittest.main()
