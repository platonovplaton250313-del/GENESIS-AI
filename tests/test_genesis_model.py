import json
import tempfile
import unittest
from pathlib import Path

import torch

from genesis_model.model import GenesisTransformer
from genesis_model.inference import generate_text, load_model
from genesis_model.tokenizer import CharacterTokenizer
from genesis_model.training import TrainingConfig, train_from_corpus


class TokenizerTests(unittest.TestCase):
    def test_round_trip_unicode(self):
        tokenizer = CharacterTokenizer.from_text("Привет, GENESIS! 🌍")
        self.assertEqual(tokenizer.decode(tokenizer.encode("Привет, GENESIS! 🌍")),
                         "Привет, GENESIS! 🌍")

    def test_unknown_character_rejected(self):
        tokenizer = CharacterTokenizer.from_text("abc")
        with self.assertRaises(ValueError):
            tokenizer.encode("d")

    def test_save_load(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "tokenizer.json"
            tokenizer = CharacterTokenizer.from_text("abcабв")
            tokenizer.save(path)
            self.assertEqual(CharacterTokenizer.load(path).decode([0]),
                             tokenizer.decode([0]))


class ModelTests(unittest.TestCase):
    def test_forward_and_loss(self):
        model = GenesisTransformer(20, block_size=16, d_model=32, n_heads=4, n_layers=1)
        x = torch.randint(0, 20, (2, 12))
        logits, loss = model(x, x)
        self.assertEqual(tuple(logits.shape), (2, 12, 20))
        self.assertTrue(torch.isfinite(loss))

    def test_context_limit(self):
        model = GenesisTransformer(10, block_size=8, d_model=16, n_heads=4, n_layers=1)
        with self.assertRaises(ValueError):
            model(torch.zeros((1, 9), dtype=torch.long))

    def test_future_tokens_do_not_change_previous_logits(self):
        torch.manual_seed(7)
        model = GenesisTransformer(12, block_size=8, d_model=16, n_heads=4,
                                   n_layers=1, dropout=0.0).eval()
        first = torch.tensor([[1, 2, 3, 4]])
        changed_future = torch.tensor([[1, 2, 9, 8]])
        with torch.no_grad():
            logits_a, _ = model(first)
            logits_b, _ = model(changed_future)
        self.assertTrue(torch.allclose(logits_a[:, :2], logits_b[:, :2], atol=1e-6))

    def test_generation_length(self):
        model = GenesisTransformer(10, block_size=8, d_model=16, n_heads=4, n_layers=1)
        result = model.generate(torch.zeros((1, 3), dtype=torch.long), 2)
        self.assertEqual(tuple(result.shape), (1, 5))


class TrainingTests(unittest.TestCase):
    def test_smoke_training_saves_artifacts(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            corpus = ("GENESIS AI изучает язык. Это тестовый корпус для проверки обучения модели. "
                      "Мы проверяем токены, последовательности и сохранение весов. " * 20)
            corpus_path = root / "corpus.txt"
            corpus_path.write_text(corpus, encoding="utf-8")
            config = TrainingConfig(block_size=16, d_model=16, n_heads=4, n_layers=1,
                                    dropout=0.0, batch_size=4, steps=2, eval_interval=1,
                                    tokenizer_type="byte_bpe", bpe_vocab_size=256)
            result = train_from_corpus(corpus_path, root / "run", config, "cpu")
            for key in ("checkpoint", "tokenizer", "metadata"):
                self.assertTrue(Path(result[key]).is_file())
            metadata = json.loads(Path(result["metadata"]).read_text(encoding="utf-8"))
            self.assertFalse(metadata["pretrained"])
            self.assertEqual(len(metadata["metrics"]), 2)
            model, tokenizer = load_model(result["checkpoint"], result["tokenizer"])
            self.assertEqual(model.vocab_size, tokenizer.vocab_size)
            generated = generate_text(result["checkpoint"], result["tokenizer"], "G", 3)
            self.assertTrue(generated.startswith("G"))


if __name__ == "__main__":
    unittest.main()


class ByteBPETokenizerTests(unittest.TestCase):
    def test_round_trip_unicode_and_unseen_characters(self):
        from genesis_model.bpe_tokenizer import ByteBPETokenizer
        tokenizer = ByteBPETokenizer.train("привет GENESIS привет GENESIS", vocab_size=280)
        sample = "привет 🌍 — новый символ"
        self.assertEqual(tokenizer.decode(tokenizer.encode(sample)), sample)

    def test_training_is_deterministic(self):
        from genesis_model.bpe_tokenizer import ByteBPETokenizer
        first = ByteBPETokenizer.train("абв абв абв abc abc", vocab_size=280)
        second = ByteBPETokenizer.train("абв абв абв abc abc", vocab_size=280)
        self.assertEqual(first.merges, second.merges)

    def test_save_load_preserves_encoding(self):
        from genesis_model.bpe_tokenizer import ByteBPETokenizer
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "tokenizer.json"
            tokenizer = ByteBPETokenizer.train("GENESIS AI GENESIS AI", vocab_size=280)
            tokenizer.save(path)
            restored = ByteBPETokenizer.load(path)
            self.assertEqual(restored.encode("GENESIS AI"), tokenizer.encode("GENESIS AI"))
            self.assertEqual(restored.decode(restored.encode("Привет")), "Привет")

    def test_invalid_merge_reference_rejected(self):
        from genesis_model.bpe_tokenizer import ByteBPETokenizer
        with self.assertRaises(ValueError):
            ByteBPETokenizer([(256, 1)])


class ByteBPETrainingIntegrationTests(unittest.TestCase):
    def test_bpe_training_metadata_and_generation(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            corpus = ("GENESIS AI обучает собственную языковую модель. "
                      "Проверка токенизации и обучения Transformer. " * 30)
            corpus_path = root / "corpus.txt"
            corpus_path.write_text(corpus, encoding="utf-8")
            config = TrainingConfig(block_size=16, d_model=16, n_heads=4, n_layers=1,
                                    dropout=0.0, batch_size=4, steps=2, eval_interval=1,
                                    tokenizer_type="byte_bpe", bpe_vocab_size=280)
            result = train_from_corpus(corpus_path, root / "run", config, "cpu")
            metadata = json.loads(Path(result["metadata"]).read_text(encoding="utf-8"))
            self.assertEqual(metadata["tokenizer_type"], "byte_bpe")
            self.assertEqual(metadata["model_version"], "0.3.0")
            self.assertEqual(metadata["vocabulary_size"], 280)
            model, tokenizer = load_model(result["checkpoint"], result["tokenizer"])
            self.assertEqual(model.vocab_size, tokenizer.vocab_size)
            self.assertTrue(generate_text(result["checkpoint"], result["tokenizer"],
                                          "GENESIS", 2).startswith("GENESIS"))

    def test_character_tokenizer_remains_supported(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            corpus_path = root / "corpus.txt"
            corpus_path.write_text("GENESIS legacy character compatibility. " * 20,
                                   encoding="utf-8")
            config = TrainingConfig(block_size=8, d_model=16, n_heads=4, n_layers=1,
                                    dropout=0.0, batch_size=2, steps=1, eval_interval=1,
                                    tokenizer_type="character")
            result = train_from_corpus(corpus_path, root / "run", config, "cpu")
            model, tokenizer = load_model(result["checkpoint"], result["tokenizer"])
            self.assertEqual(model.vocab_size, tokenizer.vocab_size)


class DatasetManifestTests(unittest.TestCase):
    def _write_manifest(self, root: Path, docs: dict, entries: list[dict] | None = None):
        for name, content in docs.items():
            path = root / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(content, encoding="utf-8")
        if entries is None:
            entries = [
                {"path": "train.txt", "source": "author-created", "license": "CC0-1.0",
                 "language": "ru", "collected_on": "2026-12-26", "preprocessing": "none", "split": "train"},
                {"path": "validation.txt", "source": "author-created", "license": "CC0-1.0",
                 "language": "ru", "collected_on": "2026-12-26", "preprocessing": "none", "split": "validation"},
                {"path": "test.txt", "source": "author-created", "license": "CC0-1.0",
                 "language": "ru", "collected_on": "2026-12-26", "preprocessing": "none", "split": "test"},
            ]
        manifest = root / "dataset_manifest.json"
        manifest.write_text(json.dumps({"version": 1, "datasets": entries}, ensure_ascii=False),
                            encoding="utf-8")
        return manifest

    def test_valid_manifest_loads_document_splits_and_hashes(self):
        from genesis_model.dataset import load_dataset_manifest
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            manifest = self._write_manifest(root, {
                "train.txt": "train text " * 20,
                "validation.txt": "validation text " * 20,
                "test.txt": "test text " * 20,
            })
            dataset = load_dataset_manifest(manifest)
            self.assertEqual(len(dataset.train_texts), 1)
            self.assertEqual(len(dataset.validation_texts), 1)
            self.assertEqual(len(dataset.test_texts), 1)
            self.assertEqual(len(dataset.records), 3)
            self.assertEqual(len(dataset.records[0]["sha256"]), 64)

    def test_path_traversal_is_rejected(self):
        from genesis_model.dataset import load_dataset_manifest
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            docs = {"validation.txt": "valid " * 20, "test.txt": "test " * 20}
            entries = [
                {"path": "../outside.txt", "source": "x", "license": "CC0-1.0",
                 "language": "en", "collected_on": "2026-12-26", "preprocessing": "none", "split": "train"},
                {"path": "validation.txt", "source": "x", "license": "CC0-1.0",
                 "language": "en", "collected_on": "2026-12-26", "preprocessing": "none", "split": "validation"},
                {"path": "test.txt", "source": "x", "license": "CC0-1.0",
                 "language": "en", "collected_on": "2026-12-26", "preprocessing": "none", "split": "test"},
            ]
            manifest = self._write_manifest(root, docs, entries)
            with self.assertRaises(ValueError):
                load_dataset_manifest(manifest)

    def test_duplicate_document_content_is_rejected(self):
        from genesis_model.dataset import load_dataset_manifest
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            same = "identical document " * 20
            manifest = self._write_manifest(root, {
                "train.txt": same, "validation.txt": same, "test.txt": "different test " * 20,
            })
            with self.assertRaisesRegex(ValueError, "Identical normalized document"):
                load_dataset_manifest(manifest)


    def test_invalid_collection_date_is_rejected(self):
        from genesis_model.dataset import load_dataset_manifest
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            entries = [
                {"path": "train.txt", "source": "x", "license": "CC0-1.0",
                 "language": "ru", "split": "train", "collected_on": "26-12-2026",
                 "preprocessing": "none"},
            ]
            manifest = self._write_manifest(root, {"train.txt": "train text " * 20}, entries)
            with self.assertRaisesRegex(ValueError, "YYYY-MM-DD"):
                load_dataset_manifest(manifest)

    def test_boolean_manifest_version_is_rejected(self):
        from genesis_model.dataset import load_dataset_manifest
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            manifest = root / "dataset_manifest.json"
            manifest.write_text(json.dumps({"version": True, "datasets": []}), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "version=1"):
                load_dataset_manifest(manifest)

    def test_missing_split_is_rejected(self):
        from genesis_model.dataset import load_dataset_manifest
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            entries = [
                {"path": "train.txt", "source": "x", "license": "CC0-1.0",
                 "language": "ru", "collected_on": "2026-12-26", "preprocessing": "none", "split": "train"},
                {"path": "validation.txt", "source": "x", "license": "CC0-1.0",
                 "language": "ru", "collected_on": "2026-12-26", "preprocessing": "none", "split": "validation"},
            ]
            manifest = self._write_manifest(root, {
                "train.txt": "train content " * 20,
                "validation.txt": "validation content " * 20,
            }, entries)
            with self.assertRaisesRegex(ValueError, "every split"):
                load_dataset_manifest(manifest)


class ManifestTrainingTests(unittest.TestCase):
    def test_manifest_training_reports_single_held_out_test_score(self):
        from genesis_model.training import train_from_manifest
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            docs = {
                "train.txt": "GENESIS training document with Russian and English text. " * 20,
                "validation.txt": "Validation document evaluates generalisation separately. " * 20,
                "test.txt": "Held out test document remains untouched during training. " * 20,
            }
            for name, text in docs.items():
                (root / name).write_text(text, encoding="utf-8")
            entries = [
                {"path": name, "source": "author-created", "license": "CC0-1.0",
                 "language": "en", "collected_on": "2026-12-26", "preprocessing": "none", "split": split}
                for name, split in (("train.txt", "train"),
                                    ("validation.txt", "validation"),
                                    ("test.txt", "test"))
            ]
            manifest = root / "dataset_manifest.json"
            manifest.write_text(json.dumps({"version": 1, "datasets": entries}), encoding="utf-8")
            config = TrainingConfig(block_size=8, d_model=16, n_heads=4, n_layers=1,
                                    dropout=0.0, batch_size=2, steps=1, eval_interval=1,
                                    tokenizer_type="byte_bpe", bpe_vocab_size=256)
            result = train_from_manifest(manifest, root / "run", config, "cpu")
            metadata = json.loads(Path(result["metadata"]).read_text(encoding="utf-8"))
            self.assertEqual(metadata["split_strategy"],
                             "manifest_document_level_train_validation_test")
            self.assertIsInstance(metadata["held_out_test_loss"], float)
            self.assertEqual(len(metadata["dataset_manifest"]), 3)


class PreprocessingTests(unittest.TestCase):
    def test_unicode_and_line_endings_are_normalized_idempotently(self):
        from genesis_model.preprocessing import preprocess_text
        raw = "Cafe\u0301  \r\n\r\n\r\nNext line\t \r"
        normalized = preprocess_text(raw)
        self.assertEqual(normalized, "Café\n\nNext line")
        self.assertEqual(preprocess_text(normalized), normalized)

    def test_duplicate_documents_after_normalization_are_rejected(self):
        from genesis_model.dataset import load_dataset_manifest
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            docs = {
                "train.txt": "Café  \r\n\r\n",
                "validation.txt": "Cafe\u0301\n",
                "test.txt": "A separate test document\n",
            }
            entries = [
                {"path": name, "source": "author-created", "license": "CC0-1.0",
                 "language": "fr", "split": split, "collected_on": "2026-12-26",
                 "preprocessing": "normalization test"}
                for name, split in (("train.txt", "train"),
                                    ("validation.txt", "validation"),
                                    ("test.txt", "test"))
            ]
            manifest = root / "dataset_manifest.json"
            for name, content in docs.items():
                (root / name).write_text(content, encoding="utf-8")
            manifest.write_text(json.dumps({"version": 1, "datasets": entries}), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "normalized document"):
                load_dataset_manifest(manifest)

    def test_manifest_training_records_preprocessing_and_perplexity(self):
        from genesis_model.training import train_from_manifest
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name, text in {
                "train.txt": "GENESIS training text. " * 30,
                "validation.txt": "Validation text is held out. " * 30,
                "test.txt": "Test text remains held out. " * 30,
            }.items():
                (root / name).write_text(text, encoding="utf-8")
            entries = [
                {"path": name, "source": "author-created", "license": "CC0-1.0",
                 "language": "en", "split": split, "collected_on": "2026-12-26",
                 "preprocessing": "none"}
                for name, split in (("train.txt", "train"),
                                    ("validation.txt", "validation"),
                                    ("test.txt", "test"))
            ]
            manifest = root / "dataset_manifest.json"
            manifest.write_text(json.dumps({"version": 1, "datasets": entries}), encoding="utf-8")
            config = TrainingConfig(block_size=8, d_model=16, n_heads=4, n_layers=1,
                                    dropout=0.0, batch_size=2, steps=1, eval_interval=1,
                                    tokenizer_type="byte_bpe", bpe_vocab_size=256)
            result = train_from_manifest(manifest, root / "run", config, "cpu")
            metadata = json.loads(Path(result["metadata"]).read_text(encoding="utf-8"))
            self.assertEqual(metadata["preprocessing_version"],
                             "nfc_lf_trim_trailing_blank_lines_v1")
            self.assertIsInstance(metadata["held_out_test_perplexity"], float)
            self.assertIsInstance(metadata["metrics"][0]["validation_perplexity"], float)
