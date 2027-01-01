import tempfile
import unittest
from pathlib import Path

import torch
from safetensors.torch import save_file

from genesis_model.architecture_v2 import GenesisTransformerV2
from genesis_model.inference import load_model
from genesis_model.model import GenesisTransformer
from genesis_model.safe_checkpoint import (
    FORMAT,
    MODEL_ID,
    load_safe_checkpoint,
    save_safe_checkpoint,
)
from genesis_model.tokenizer import CharacterTokenizer


class SafeCheckpointTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(7)

    def _v1(self):
        config = {
            "vocab_size": 16,
            "block_size": 8,
            "d_model": 16,
            "n_heads": 4,
            "n_layers": 1,
            "dropout": 0.0,
        }
        return GenesisTransformer(**config), config

    def _v2(self):
        config = {
            "architecture": "genesis_v2",
            "vocab_size": 16,
            "block_size": 8,
            "d_model": 16,
            "n_heads": 4,
            "n_kv_heads": 2,
            "n_layers": 1,
            "dropout": 0.0,
            "mlp_multiplier": 8 / 3,
        }
        model = GenesisTransformerV2(
            vocab_size=config["vocab_size"],
            block_size=config["block_size"],
            d_model=config["d_model"],
            n_heads=config["n_heads"],
            n_kv_heads=config["n_kv_heads"],
            n_layers=config["n_layers"],
            dropout=config["dropout"],
            mlp_multiplier=config["mlp_multiplier"],
        )
        return model, config

    def test_v1_safe_checkpoint_round_trip_preserves_logits(self):
        model, config = self._v1()
        model.eval()
        tokens = torch.tensor([[1, 2, 3]], dtype=torch.long)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "genesis.safetensors"
            saved = save_safe_checkpoint(model, config, path)
            restored, restored_config, evidence = load_safe_checkpoint(path)
            self.assertEqual(restored_config, config)
            self.assertEqual(saved["sha256"], evidence["sha256"])
            with torch.inference_mode():
                expected = model(tokens)[0]
                actual = restored(tokens)[0]
            self.assertTrue(torch.equal(expected, actual))

    def test_v2_tied_embedding_checkpoint_round_trip_preserves_logits(self):
        model, config = self._v2()
        model.eval()
        self.assertEqual(model.token_embedding.weight.data_ptr(), model.lm_head.weight.data_ptr())
        tokens = torch.tensor([[1, 2, 3]], dtype=torch.long)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "genesis-v2.safetensors"
            save_safe_checkpoint(model, config, path)
            restored, restored_config, evidence = load_safe_checkpoint(path)
            self.assertEqual(restored_config, config)
            self.assertEqual(evidence["architecture"], "genesis_v2")
            self.assertEqual(restored.token_embedding.weight.data_ptr(), restored.lm_head.weight.data_ptr())
            with torch.inference_mode():
                expected = model(tokens)[0]
                actual = restored(tokens)[0]
            self.assertTrue(torch.equal(expected, actual))

    def test_save_rejects_mismatched_model_config_without_consuming_rng(self):
        model, config = self._v1()
        config["d_model"] = 32
        torch.manual_seed(99)
        expected = torch.rand(4)
        torch.manual_seed(99)
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaisesRegex(ValueError, "model instance"):
                save_safe_checkpoint(model, config, Path(tmp) / "bad.safetensors")
        self.assertTrue(torch.equal(expected, torch.rand(4)))

    def test_load_rejects_unknown_safetensors_format(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "unknown.safetensors"
            save_file({"weight": torch.zeros(2)}, str(path), metadata={
                "format": "unknown.v1", "model_id": MODEL_ID, "model_config": "{}"
            })
            with self.assertRaisesRegex(ValueError, "Unsupported GENESIS"):
                load_safe_checkpoint(path)

    def test_load_rejects_malformed_model_config(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "malformed.safetensors"
            save_file({"weight": torch.zeros(2)}, str(path), metadata={
                "format": FORMAT, "model_id": MODEL_ID, "model_config": "{bad json"
            })
            with self.assertRaisesRegex(ValueError, "malformed"):
                load_safe_checkpoint(path)

    def test_inference_loader_accepts_safetensors_checkpoint(self):
        model, config = self._v1()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            checkpoint = root / "model.safetensors"
            tokenizer_path = root / "tokenizer.json"
            save_safe_checkpoint(model, config, checkpoint)
            tokenizer = CharacterTokenizer.from_text("abcdef0123456789")
            # Keep the vocabulary identical to the model's declared vocabulary.
            tokenizer = CharacterTokenizer.from_text("0123456789abcdef")
            tokenizer.save(tokenizer_path)
            self.assertEqual(tokenizer.vocab_size, config["vocab_size"])
            loaded, loaded_tokenizer = load_model(checkpoint, tokenizer_path, "cpu")
            self.assertEqual(loaded.vocab_size, config["vocab_size"])
            self.assertEqual(loaded_tokenizer.vocab_size, tokenizer.vocab_size)

    def test_load_rejects_symlink_checkpoint(self):
        model, config = self._v1()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            original = root / "model.safetensors"
            link = root / "alias.safetensors"
            save_safe_checkpoint(model, config, original)
            try:
                link.symlink_to(original)
            except (OSError, NotImplementedError):
                self.skipTest("symlinks are unavailable on this platform")
            with self.assertRaises(FileNotFoundError):
                load_safe_checkpoint(link)


if __name__ == "__main__":
    unittest.main()
