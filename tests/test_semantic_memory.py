import tempfile
import unittest
from pathlib import Path

import numpy as np

from genesis_model.semantic_memory import SemanticMemoryIndex


class SemanticMemoryTests(unittest.TestCase):
    def test_exact_cosine_ranking_and_stable_ties(self):
        index = SemanticMemoryIndex(3)
        index.add("z", "orthogonal note", [0, 1, 0], source="fixture")
        index.add("b", "first matching note", [1, 0, 0], source="fixture")
        index.add("a", "second matching note", [2, 0, 0], source="fixture")
        result = index.search([1, 0, 0], top_k=3)
        self.assertEqual([x["id"] for x in result], ["a", "b", "z"])
        self.assertAlmostEqual(result[0]["score"], 1.0, places=6)

    def test_save_load_round_trip(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp) / "memory"
            index = SemanticMemoryIndex(2)
            index.add("math", "algebra note", [1, 0], source="self-authored", tags=["math"])
            index.add("code", "python note", [0, 1], source="self-authored")
            report = index.save(base)
            loaded = SemanticMemoryIndex.load(base)
            self.assertEqual(report["count"], 2)
            self.assertEqual([x["id"] for x in loaded.search([0.9, 0.1])], ["math", "code"])

    def test_hash_tampering_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp) / "memory"
            index = SemanticMemoryIndex(2)
            index.add("x", "memory", [1, 0], source="fixture")
            index.save(base)
            with base.with_suffix(".metadata.json").open("ab") as stream:
                stream.write(b" ")
            with self.assertRaisesRegex(ValueError, "artifact hash"):
                SemanticMemoryIndex.load(base)

    def test_rejects_bad_vectors_and_duplicate_ids(self):
        index = SemanticMemoryIndex(2)
        with self.assertRaises(ValueError):
            index.add("x", "text", [0, 0], source="fixture")
        with self.assertRaises(ValueError):
            index.add("x", "text", [float("nan"), 1], source="fixture")
        index.add("x", "text", [1, 0], source="fixture")
        with self.assertRaisesRegex(ValueError, "duplicate"):
            index.add("x", "another", [0, 1], source="fixture")

    def test_rejects_dimension_mismatch_and_invalid_search_limit(self):
        index = SemanticMemoryIndex(2)
        index.add("x", "text", [1, 0], source="fixture")
        with self.assertRaisesRegex(ValueError, "dimension"):
            index.search([1, 0, 0])
        with self.assertRaises(ValueError):
            index.search([1, 0], top_k=0)

    def test_faiss_is_optional_and_fails_actionably_when_absent(self):
        try:
            import faiss  # noqa: F401
        except ImportError:
            with self.assertRaisesRegex(RuntimeError, "not installed"):
                SemanticMemoryIndex(2, backend="faiss")
        else:
            index = SemanticMemoryIndex(2, backend="faiss")
            index.add("x", "text", [1, 0], source="fixture")
            self.assertEqual(index.search([1, 0])[0]["id"], "x")


if __name__ == "__main__":
    unittest.main()
