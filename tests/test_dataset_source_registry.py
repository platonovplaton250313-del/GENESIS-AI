from __future__ import annotations

import json
import unittest
from pathlib import Path


class DatasetSourceRegistryTests(unittest.TestCase):
    def test_registry_is_explicitly_research_only_and_not_ingested(self):
        path = Path(__file__).resolve().parents[1] / "data/research/dataset_source_registry_m5_1_37.json"
        registry = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual(registry["schema_version"], 1)
        self.assertEqual(registry["milestone"], "M5.1.37-A")
        self.assertFalse(registry["ingestion_status"]["training_authorized"])
        self.assertEqual(registry["ingestion_status"]["datasets_downloaded"], 0)
        self.assertEqual(registry["ingestion_status"]["rows_imported"], 0)
        self.assertGreaterEqual(len(registry["candidates"]), 5)
        for candidate in registry["candidates"]:
            self.assertTrue(candidate["id"])
            self.assertTrue(candidate["url"].startswith("https://"))
            self.assertTrue(candidate["declared_license"])
            self.assertTrue(candidate["status"])
            self.assertTrue(candidate["risk_controls"])

    def test_noncommercial_dataset_is_not_approved(self):
        path = Path(__file__).resolve().parents[1] / "data/research/dataset_source_registry_m5_1_37.json"
        registry = json.loads(path.read_text(encoding="utf-8"))
        candidate = next(item for item in registry["candidates"]
                         if item["id"] == "pinzhenchen/alpaca-cleaned-ru")
        self.assertEqual(candidate["declared_license"], "CC-BY-NC-4.0")
        self.assertEqual(candidate["status"], "excluded_noncommercial_license")


if __name__ == "__main__":
    unittest.main()
