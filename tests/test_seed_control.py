import json
import random
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from genesis_model.architecture_v2 import GenesisTransformerV2
from genesis_model.bpe_tokenizer import ByteBPETokenizer
from genesis_model.model import GenesisTransformer
from genesis_model.seed_control import (
    apply_seed_configuration,
    build_training_reproducibility_record,
    capture_numpy_rng_state,
    restore_numpy_rng_state,
    validate_resume_reproducibility_record,
    verify_training_reproducibility_record,
    source_revision,
)
from genesis_model.inference import load_model
from genesis_model.sft import SFTConfig, fine_tune_from_jsonl
from genesis_model.training import TrainingConfig, train_from_corpus


class SeedControlUnitTests(unittest.TestCase):
    def setUp(self):
        self.previous_deterministic = torch.are_deterministic_algorithms_enabled()
        self.previous_cudnn_deterministic = torch.backends.cudnn.deterministic
        self.previous_cudnn_benchmark = torch.backends.cudnn.benchmark
        self.previous_cudnn_tf32 = torch.backends.cudnn.allow_tf32
        self.previous_matmul_tf32 = torch.backends.cuda.matmul.allow_tf32

    def tearDown(self):
        torch.use_deterministic_algorithms(self.previous_deterministic, warn_only=False)
        torch.backends.cudnn.deterministic = self.previous_cudnn_deterministic
        torch.backends.cudnn.benchmark = self.previous_cudnn_benchmark
        torch.backends.cudnn.allow_tf32 = self.previous_cudnn_tf32
        torch.backends.cuda.matmul.allow_tf32 = self.previous_matmul_tf32

    def test_all_available_rng_streams_are_seeded(self):
        first = apply_seed_configuration(1234, False)
        values_a = (random.random(), float(np.random.random()), torch.rand(3))
        second = apply_seed_configuration(1234, False)
        values_b = (random.random(), float(np.random.random()), torch.rand(3))
        self.assertEqual(first, second)
        self.assertEqual(values_a[:2], values_b[:2])
        self.assertTrue(torch.equal(values_a[2], values_b[2]))
        self.assertTrue(first["applied"]["python"])
        self.assertTrue(first["applied"]["numpy"])
        self.assertTrue(first["applied"]["torch"])
        self.assertEqual(first["applied"]["cuda"], bool(torch.cuda.is_available()))

    def test_deterministic_algorithm_policy_is_applied_and_observable(self):
        applied = apply_seed_configuration(7, True)
        self.assertTrue(applied["deterministic_algorithms_requested"])
        self.assertTrue(torch.are_deterministic_algorithms_enabled())
        self.assertTrue(torch.backends.cudnn.deterministic)
        self.assertFalse(torch.backends.cudnn.benchmark)
        self.assertFalse(torch.backends.cuda.matmul.allow_tf32)

    def test_numpy_rng_state_round_trip(self):
        apply_seed_configuration(81, False)
        saved = capture_numpy_rng_state()
        expected = np.random.random(5)
        self.assertTrue(restore_numpy_rng_state(saved))
        actual = np.random.random(5)
        np.testing.assert_array_equal(expected, actual)

    def test_source_revision_rejects_symlinked_source(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            original = root / "trusted.py"
            original.write_text("x = 1\n", encoding="utf-8")
            link = root / "linked.py"
            try:
                link.symlink_to(original)
            except (OSError, NotImplementedError):
                self.skipTest("symlinks are unavailable on this platform")
            with self.assertRaisesRegex(ValueError, "symlink"):
                source_revision([link])

    def test_source_revision_rejects_duplicate_basenames(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            left, right = root / "left", root / "right"
            left.mkdir()
            right.mkdir()
            (left / "module.py").write_text("x = 1\n", encoding="utf-8")
            (right / "module.py").write_text("x = 2\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "unique basenames"):
                source_revision([left / "module.py", right / "module.py"])

    def test_reproducibility_record_is_hash_bound_and_step_extendable(self):
        source = Path(__file__).parents[1] / "genesis_model" / "seed_control.py"
        application = apply_seed_configuration(17, False)
        config = {"steps": 4, "batch_size": 2, "learning_rate": 0.0003}
        record = build_training_reproducibility_record(
            seed_application=application, training_config=config, source_files=[source]
        )
        self.assertTrue(verify_training_reproducibility_record(record)["valid"])
        result = validate_resume_reproducibility_record(
            record, seed_application=application,
            training_config={**config, "steps": 8}, source_files=[source],
        )
        self.assertEqual(result["status"], "verified")
        changed = dict(record)
        changed["resume_policy"] = "anything"
        self.assertFalse(verify_training_reproducibility_record(changed)["valid"])


class NativePretrainingSeedIntegrationTests(unittest.TestCase):
    def _write_corpus(self, path: Path) -> None:
        text = (
            "GENESIS AI is an experimental language model. "
            "This reproducible corpus contains original test sentences for training. "
            "The model predicts the next byte token and saves its training state. "
        ) * 16
        path.write_text(text, encoding="utf-8")

    def test_checkpoint_metadata_contains_seed_and_rng_evidence(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            corpus = root / "corpus.txt"
            self._write_corpus(corpus)
            config = TrainingConfig(
                block_size=8, d_model=16, n_heads=4, n_layers=1, dropout=0.0,
                batch_size=2, steps=1, eval_interval=1, checkpoint_interval=1,
                tokenizer_type="byte_bpe", bpe_vocab_size=256, seed=29,
            )
            result = train_from_corpus(corpus, root / "run", config, "cpu")
            self.assertTrue(Path(result["safe_checkpoint"]).is_file())
            safe_model, safe_tokenizer = load_model(result["safe_checkpoint"], result["tokenizer"], "cpu")
            self.assertEqual(safe_model.vocab_size, safe_tokenizer.vocab_size)
            metadata = json.loads(Path(result["metadata"]).read_text(encoding="utf-8"))
            state = torch.load(result["training_state"], map_location="cpu", weights_only=True)
            self.assertEqual(metadata["seed_application"]["seed_config"]["numpy"], 29)
            self.assertTrue(metadata["seed_application"]["applied"]["numpy"])
            self.assertTrue(verify_training_reproducibility_record(
                metadata["reproducibility_record"]
            )["valid"])
            self.assertIn("numpy_rng_state", state)
            self.assertIn("reproducibility_record", state)
            self.assertEqual(metadata["resume_reproducibility_status"], "new_run")

    def test_resume_matches_uninterrupted_run_and_rejects_determinism_drift(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            corpus = root / "corpus.txt"
            self._write_corpus(corpus)
            common = dict(
                block_size=8, d_model=16, n_heads=4, n_layers=1, dropout=0.0,
                batch_size=2, eval_interval=1, checkpoint_interval=1,
                tokenizer_type="byte_bpe", bpe_vocab_size=256, seed=53,
            )
            uninterrupted = train_from_corpus(
                corpus, root / "full", TrainingConfig(steps=2, **common), "cpu"
            )
            partial = train_from_corpus(
                corpus, root / "partial", TrainingConfig(steps=1, **common), "cpu"
            )
            resumed = train_from_corpus(
                corpus, root / "partial", TrainingConfig(steps=2, **common), "cpu",
                resume_from=partial["training_state"],
            )
            full_state = torch.load(uninterrupted["checkpoint"], map_location="cpu", weights_only=True)
            resumed_state = torch.load(resumed["checkpoint"], map_location="cpu", weights_only=True)
            for name, tensor in full_state["model_state_dict"].items():
                self.assertTrue(torch.equal(tensor, resumed_state["model_state_dict"][name]), name)
            metadata = json.loads(Path(resumed["metadata"]).read_text(encoding="utf-8"))
            self.assertEqual(metadata["resume_reproducibility_status"], "verified")
            with self.assertRaisesRegex(ValueError, "training settings changed"):
                train_from_corpus(
                    corpus, root / "partial",
                    TrainingConfig(steps=3, deterministic_algorithms=True, **common),
                    "cpu", resume_from=resumed["training_state"],
                )


class NativeSFTSeedIntegrationTests(unittest.TestCase):
    @staticmethod
    def _write_jsonl(path: Path, example_id: str, user: str, assistant: str) -> None:
        record = {
            "id": example_id,
            "messages": [
                {"role": "user", "content": user},
                {"role": "assistant", "content": assistant},
            ],
        }
        path.write_text(json.dumps(record, ensure_ascii=False) + "\n", encoding="utf-8")

    def _base_model(self, root: Path):
        tokenizer = ByteBPETokenizer()
        tokenizer_path = root / "base_tokenizer.json"
        tokenizer.save(tokenizer_path)
        config = {"vocab_size": 256, "block_size": 16, "d_model": 16,
                  "n_heads": 4, "n_layers": 1, "dropout": 0.0}
        torch.manual_seed(12)
        model = GenesisTransformer(**config)
        checkpoint = root / "base_model.pt"
        torch.save({"model_state_dict": model.state_dict(), "model_config": config}, checkpoint)
        return checkpoint, tokenizer_path

    def test_sft_records_and_restores_python_numpy_rng_evidence(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            checkpoint, tokenizer = self._base_model(root)
            train = root / "train.jsonl"
            validation = root / "validation.jsonl"
            self._write_jsonl(train, "train-1",
                              "What is the answer to this arithmetic question?",
                              "The answer is four because two plus two equals four.")
            self._write_jsonl(validation, "validation-1",
                              "Describe a simple sequence of steps to organize a desk.",
                              "First sort the papers, then group supplies and clear the surface.")
            config = SFTConfig(steps=1, batch_size=1, learning_rate=1e-4,
                               eval_interval=1, checkpoint_interval=1, seed=71)
            first = fine_tune_from_jsonl(checkpoint, tokenizer, train, validation,
                                         root / "sft", config=config, device_name="cpu")
            self.assertTrue(Path(first["safe_checkpoint"]).is_file())
            sft_model, sft_tokenizer = load_model(first["safe_checkpoint"], first["tokenizer"], "cpu")
            self.assertEqual(sft_model.vocab_size, sft_tokenizer.vocab_size)
            metadata = json.loads(Path(first["metadata"]).read_text(encoding="utf-8"))
            state = torch.load(first["training_state"], map_location="cpu", weights_only=True)
            self.assertTrue(verify_training_reproducibility_record(
                metadata["reproducibility_record"]
            )["valid"])
            self.assertIn("python_rng_state", state)
            self.assertIn("numpy_rng_state", state)
            self.assertIn("reproducibility_record", state)
            resumed = fine_tune_from_jsonl(
                checkpoint, tokenizer, train, validation, root / "sft",
                config=SFTConfig(steps=2, batch_size=1, learning_rate=1e-4,
                                 eval_interval=1, checkpoint_interval=1, seed=71),
                device_name="cpu", resume_from=first["training_state"],
            )
            resumed_metadata = json.loads(Path(resumed["metadata"]).read_text(encoding="utf-8"))
            self.assertEqual(resumed_metadata["resume_reproducibility_status"], "verified")


if __name__ == "__main__":
    unittest.main()
