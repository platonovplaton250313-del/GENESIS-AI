import json
import tempfile
import unittest
from pathlib import Path

import torch

from genesis_model.model import GenesisTransformer
from genesis_model.safe_checkpoint import load_safe_checkpoint
from genesis_model.sft import SFTConfig, _validate_best_validation_record, fine_tune_from_jsonl
from genesis_model.tokenizer import CharacterTokenizer


class SFTBestValidationCheckpointTests(unittest.TestCase):
    def _write_jsonl(self, path: Path, rows):
        path.write_text(
            "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
            encoding="utf-8",
        )

    def _example(self, example_id: str, prompt: str, answer: str):
        return {
            "id": example_id,
            "messages": [
                {"role": "user", "content": prompt},
                {"role": "assistant", "content": answer},
            ],
        }

    def _make_shared_inputs(self, root: Path):
        train = [
            self._example("train-1", "What is 2+2?", "4"),
            self._example("train-2", "What is 5-3?", "2"),
        ]
        validation = [self._example("valid-1", "What is 3+4?", "7")]
        tests = [
            [self._example("test-a", "What is 1+1?", "2")],
            [self._example("test-b", "What is 8-3?", "5")],
        ]
        train_path = root / "train.jsonl"
        validation_path = root / "validation.jsonl"
        test_a_path = root / "test_a.jsonl"
        test_b_path = root / "test_b.jsonl"
        self._write_jsonl(train_path, train)
        self._write_jsonl(validation_path, validation)
        self._write_jsonl(test_a_path, tests[0])
        self._write_jsonl(test_b_path, tests[1])

        all_text = "<|user|>\n<|assistant|>\n\n0123456789?+-=What is ."
        tokenizer = CharacterTokenizer.from_text(all_text)
        tokenizer_path = root / "tokenizer.json"
        tokenizer.save(tokenizer_path)
        config = {
            "vocab_size": tokenizer.vocab_size,
            "block_size": 64,
            "d_model": 16,
            "n_heads": 2,
            "n_layers": 1,
            "dropout": 0.0,
        }
        torch.manual_seed(7)
        model = GenesisTransformer(**config)
        checkpoint_path = root / "base.pt"
        torch.save(
            {"model_state_dict": model.state_dict(), "model_config": config},
            checkpoint_path,
        )
        return checkpoint_path, tokenizer_path, train_path, validation_path, test_a_path, test_b_path

    def _run(self, root: Path, shared, test_path: Path, output_name: str, *, steps: int = 3, resume_from=None):
        checkpoint, tokenizer, train, validation, _, _ = shared
        return fine_tune_from_jsonl(
            checkpoint,
            tokenizer,
            train,
            validation,
            root / output_name,
            config=SFTConfig(
                steps=steps,
                batch_size=1,
                learning_rate=1e-3,
                eval_interval=1,
                checkpoint_interval=3,
                lr_scheduler="constant",
                seed=2026,
                deterministic_algorithms=True,
            ),
            device_name="cpu",
            test_path=test_path,
            resume_from=resume_from,
        )

    def test_best_checkpoint_is_validation_minimum_and_round_trips(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            shared = self._make_shared_inputs(root)
            result = self._run(root, shared, shared[4], "run")
            metadata = json.loads(Path(result["metadata"]).read_text(encoding="utf-8"))
            validation = metadata["validation_metrics"]
            best = min(validation, key=lambda row: row["loss"])
            record = metadata["best_validation_checkpoint"]

            self.assertEqual(record["metric"], "validation_loss")
            self.assertEqual(record["direction"], "minimize")
            self.assertEqual(record["step"], best["step"])
            self.assertAlmostEqual(record["value"], best["loss"], places=9)
            self.assertEqual(record["validation_dataset_sha256"], metadata["validation_dataset_sha256"])
            self.assertTrue(Path(result["best_validation_checkpoint"]).is_file())
            self.assertTrue(Path(result["best_validation_safetensors"]).is_file())
            self.assertEqual(result["best_validation_record"], record)

            safe_model, safe_config, _ = load_safe_checkpoint(result["best_validation_safetensors"])
            self.assertEqual(safe_config["block_size"], 64)
            self.assertEqual(sum(p.numel() for p in safe_model.parameters()), result["parameters"])
            self.assertFalse(metadata["checkpoint_selection"]["test_split_used_for_selection"])

    def test_best_checkpoint_does_not_depend_on_test_split(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            shared = self._make_shared_inputs(root)
            result_a = self._run(root, shared, shared[4], "run_a")
            result_b = self._run(root, shared, shared[5], "run_b")
            metadata_a = json.loads(Path(result_a["metadata"]).read_text(encoding="utf-8"))
            metadata_b = json.loads(Path(result_b["metadata"]).read_text(encoding="utf-8"))

            self.assertNotEqual(metadata_a["test_dataset_sha256"], metadata_b["test_dataset_sha256"])
            best_a = metadata_a["best_validation_checkpoint"]
            best_b = metadata_b["best_validation_checkpoint"]
            self.assertEqual(best_a["step"], best_b["step"])
            self.assertEqual(best_a["value"], best_b["value"])
            self.assertEqual(best_a["checkpoint_sha256"], best_b["checkpoint_sha256"])
            model_a, _, _ = load_safe_checkpoint(result_a["best_validation_safetensors"])
            model_b, _, _ = load_safe_checkpoint(result_b["best_validation_safetensors"])
            state_a = model_a.state_dict()
            state_b = model_b.state_dict()
            self.assertEqual(set(state_a), set(state_b))
            self.assertTrue(all(torch.equal(state_a[key], state_b[key]) for key in state_a))
            self.assertNotEqual(metadata_a["test_metrics"], metadata_b["test_metrics"])


    def test_resume_preserves_and_verifies_best_checkpoint(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            shared = self._make_shared_inputs(root)
            first = self._run(root, shared, shared[4], "first", steps=2)
            first_metadata = json.loads(Path(first["metadata"]).read_text(encoding="utf-8"))
            first_best = first_metadata["best_validation_checkpoint"]
            resumed = self._run(
                root, shared, shared[4], "resumed", steps=3, resume_from=Path(first["training_state"])
            )
            resumed_metadata = json.loads(Path(resumed["metadata"]).read_text(encoding="utf-8"))
            resumed_best = resumed_metadata["best_validation_checkpoint"]
            self.assertEqual(resumed["resumed_from_step"], 2)
            self.assertTrue(Path(resumed["best_validation_checkpoint"]).is_file())
            self.assertTrue(Path(resumed["best_validation_safetensors"]).is_file())
            self.assertEqual(resumed_best["validation_dataset_sha256"], first_best["validation_dataset_sha256"])
            self.assertEqual(resumed_best["metric"], "validation_loss")
            self.assertEqual(resumed_metadata["resume_reproducibility_status"], "verified")

    def test_resume_rejects_tampered_best_checkpoint(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            shared = self._make_shared_inputs(root)
            first = self._run(root, shared, shared[4], "first", steps=2)
            best_path = Path(first["best_validation_checkpoint"])
            best_path.write_bytes(best_path.read_bytes() + b"tamper")
            with self.assertRaisesRegex(ValueError, "hash mismatch"):
                self._run(
                    root, shared, shared[4], "resumed", steps=3, resume_from=Path(first["training_state"])
                )

    def test_best_validation_record_rejects_test_hash_and_path_traversal(self):
        record = {
            "schema_version": 1,
            "metric": "validation_loss",
            "direction": "minimize",
            "step": 2,
            "value": 0.5,
            "validation_dataset_sha256": "a" * 64,
            "checkpoint_file": "best.pt",
            "checkpoint_sha256": "b" * 64,
            "safetensors_file": "best.safetensors",
            "safetensors_sha256": "c" * 64,
        }
        self.assertEqual(_validate_best_validation_record(record, "a" * 64), record)
        with self.assertRaises(ValueError):
            _validate_best_validation_record(record, "d" * 64)
        traversal = dict(record, checkpoint_file="../best.pt")
        with self.assertRaises(ValueError):
            _validate_best_validation_record(traversal, "a" * 64)


if __name__ == "__main__":
    unittest.main()
