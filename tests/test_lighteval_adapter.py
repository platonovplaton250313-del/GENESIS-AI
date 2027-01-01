import json
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch

import genesis_model.lighteval_adapter as adapter_module
from genesis_model.lighteval_adapter import GenesisLightEvalModel, LIGHTEVAL_AVAILABLE
from genesis_model.model import GenesisTransformer
from genesis_model.safe_checkpoint import save_safe_checkpoint
from genesis_model.tokenizer import CharacterTokenizer


class LightEvalAdapterTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.checkpoint = self.root / "genesis.safetensors"
        self.tokenizer_path = self.root / "tokenizer.json"
        all_text = "Q: question instruction answer abcdefghijklmnopqrstuvwxyz 0123456789.,!?\n"
        tokenizer = CharacterTokenizer.from_text(all_text)
        tokenizer.save(self.tokenizer_path)
        config = {
            "vocab_size": tokenizer.vocab_size,
            "block_size": 24,
            "d_model": 8,
            "n_heads": 2,
            "n_layers": 1,
            "dropout": 0.0,
        }
        model = GenesisTransformer(**config).eval()
        save_safe_checkpoint(model, config, self.checkpoint)
        self.env = patch.dict(os.environ, {
            "GENESIS_CHECKPOINT": str(self.checkpoint),
            "GENESIS_TOKENIZER": str(self.tokenizer_path),
            "GENESIS_DEVICE": "cpu",
            "GENESIS_MAX_GEN_TOKS": "4",
        })
        self.env.start()
        self.runtime = patch.object(adapter_module, "LIGHTEVAL_AVAILABLE", True)
        self.runtime.start()
        self.model = GenesisLightEvalModel(config=SimpleNamespace(model_name="genesis-test"))

    def tearDown(self):
        self.runtime.stop()
        self.env.stop()
        self.temp.cleanup()

    def test_module_can_be_loaded_by_light_eval_file_loader(self):
        import importlib.util
        import sys

        module_name = "genesis_lighteval_dynamic_test"
        spec = importlib.util.spec_from_file_location(
            module_name, Path(adapter_module.__file__).resolve()
        )
        self.assertIsNotNone(spec)
        self.assertIsNotNone(spec.loader)
        loaded = importlib.util.module_from_spec(spec)
        sys.modules[module_name] = loaded
        try:
            spec.loader.exec_module(loaded)
            self.assertTrue(hasattr(loaded, "GenesisLightEvalModel"))
        finally:
            sys.modules.pop(module_name, None)

    def test_adapter_uses_local_checkpoint_and_exposes_tokenizer_contract(self):
        self.assertEqual(self.model.max_length, 24)
        self.assertFalse(self.model.add_special_tokens)
        self.assertEqual(self.model.tokenizer.encode("Q:"), self.model._backend.tok_encode("Q:"))
        self.assertEqual(self.model.tokenizer.decode(self.model.tokenizer.encode("Q:")), "Q:")
        self.assertEqual(self.model.tokenizer.batch_decode([[self.model.tokenizer.encode("Q:")[0]]]), ["Q"])
        self.assertEqual(
            self.model.tokenizer.encode("Q:", add_special_tokens=True),
            self.model._backend.tok_encode("Q:"),
        )
        self.assertEqual(
            self.model.tokenizer.batch_decode([[self.model._backend.tok_encode("Q:")[0]]], skip_special_tokens=True),
            ["Q"],
        )

    def test_configured_system_prompt_is_prepended_once(self):
        configured = GenesisLightEvalModel(
            config=SimpleNamespace(model_name="genesis-test", system_prompt="System prompt")
        )
        try:
            doc = SimpleNamespace(query="Q:", instruction="Task instruction", images=None)
            self.assertEqual(configured._query(doc), "System prompt\nTask instruction\nQ:")
        finally:
            configured._backend.model.to("cpu")

    def test_loglikelihood_returns_one_score_per_choice(self):
        doc = SimpleNamespace(query="Q:", instruction="instruction", choices=[" a", " b"], images=None)
        response = self.model.loglikelihood([doc])[0]
        self.assertEqual(len(response.logprobs), 2)
        self.assertEqual(len(response.argmax_logits_eq_gold), 2)
        self.assertEqual(len(response.output_tokens), 2)
        self.assertTrue(all(torch.isfinite(torch.tensor(value)) for value in response.logprobs))
        self.assertTrue(all(isinstance(value, bool) for value in response.argmax_logits_eq_gold))

    def test_loglikelihood_supports_unconditioned_pmi_scores(self):
        doc = SimpleNamespace(
            query="Q:", instruction="instruction", choices=[" a", " b"],
            images=None, unconditioned_query="", use_logits=False,
        )
        response = self.model.loglikelihood([doc])[0]
        self.assertEqual(len(response.logprobs), 2)
        self.assertEqual(len(response.unconditioned_logprobs), 2)
        self.assertTrue(all(torch.isfinite(torch.tensor(value)) for value in response.unconditioned_logprobs))

    def test_loglikelihood_rejects_full_logits_request_explicitly(self):
        doc = SimpleNamespace(
            query="Q:", instruction=None, choices=[" a"], images=None,
            unconditioned_query=None, use_logits=True,
        )
        with self.assertRaisesRegex(NotImplementedError, "full vocabulary logits"):
            self.model.loglikelihood([doc])

    def test_use_logits_is_rejected_for_rolling_and_generation(self):
        rolling = SimpleNamespace(query="Q: abc", instruction=None, images=None, use_logits=True)
        with self.assertRaisesRegex(NotImplementedError, "full vocabulary logits"):
            self.model.loglikelihood_rolling([rolling])
        generation = SimpleNamespace(
            query="Q:", instruction=None, images=None, generation_size=1,
            stop_sequences=[], num_samples=1, generation_grammar=None, use_logits=True,
        )
        with self.assertRaisesRegex(NotImplementedError, "full vocabulary logits"):
            self.model.greedy_until([generation])

    def test_loglikelihood_rolling_returns_token_level_scores(self):
        text = "Q: abcdef"
        doc = SimpleNamespace(query=text, instruction=None, images=None)
        response = self.model.loglikelihood_rolling([doc])[0]
        expected = len(self.model._backend.tok_encode(text)) - 1
        self.assertEqual(len(response.logprobs), expected)
        self.assertEqual(len(response.output_tokens[0]), expected)
        self.assertTrue(all(torch.isfinite(torch.tensor(value)) for value in response.logprobs))

    def test_greedy_until_respects_generation_budget_and_returns_tokens(self):
        doc = SimpleNamespace(query="Q:", instruction=None, images=None,
                              generation_size=3, stop_sequences=[], num_samples=1,
                              generation_grammar=None)
        response = self.model.greedy_until([doc])[0]
        self.assertEqual(len(response.output_tokens[0]), 3)
        self.assertIsInstance(response.text[0], str)

    def test_greedy_until_stops_when_stop_sequence_is_generated(self):
        class FixedNextTokenModel(torch.nn.Module):
            def __init__(self, vocab_size, token_id):
                super().__init__()
                self.vocab_size = vocab_size
                self.token_id = token_id

            def forward(self, input_ids):
                logits = torch.full(
                    (*input_ids.shape, self.vocab_size), -100.0, device=input_ids.device
                )
                logits[..., self.token_id] = 100.0
                return logits, None

        stop_id = self.model._backend.tokenizer.stoi["n"]
        self.model._backend.model = FixedNextTokenModel(
            self.model._backend.tokenizer.vocab_size, stop_id
        ).eval()
        doc = SimpleNamespace(query="Q:", instruction=None, images=None,
                              generation_size=4, stop_sequences=["n"],
                              num_samples=1, generation_grammar=None)
        response = self.model.greedy_until([doc])[0]
        self.assertEqual(response.text, [""])
        self.assertEqual(response.output_tokens, [[stop_id]])

    def test_rejects_empty_prompt_and_multimodal_input(self):
        empty = SimpleNamespace(query="", instruction=None, images=None,
                                generation_size=1, stop_sequences=[], num_samples=1,
                                generation_grammar=None)
        with self.assertRaisesRegex(ValueError, "non-empty prompt"):
            self.model.greedy_until([empty])
        multimodal = SimpleNamespace(query="Q:", instruction=None, images=[object()])
        with self.assertRaisesRegex(NotImplementedError, "text-only"):
            self.model.loglikelihood_rolling([multimodal])

    def test_rejects_unsupported_sampling_and_grammar(self):
        multiple = SimpleNamespace(query="Q:", instruction=None, images=None,
                                   generation_size=2, stop_sequences=[], num_samples=2,
                                   generation_grammar=None)
        with self.assertRaisesRegex(NotImplementedError, "one greedy sample"):
            self.model.greedy_until([multiple])
        grammar = SimpleNamespace(query="Q:", instruction=None, images=None,
                                  generation_size=2, stop_sequences=[], num_samples=1,
                                  generation_grammar={"type": "json"})
        with self.assertRaisesRegex(NotImplementedError, "grammar constraints"):
            self.model.greedy_until([grammar])

    def test_requires_explicit_local_paths(self):
        with patch.dict(os.environ, {}, clear=True), patch.object(adapter_module, "LIGHTEVAL_AVAILABLE", True):
            with self.assertRaisesRegex(RuntimeError, "GENESIS_CHECKPOINT"):
                GenesisLightEvalModel(config=SimpleNamespace())


if __name__ == "__main__":
    unittest.main()
