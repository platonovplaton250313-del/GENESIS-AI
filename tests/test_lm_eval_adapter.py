import json
import tomllib
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch

from genesis_model.lm_eval_adapter import GenesisLM, HARNESS_AVAILABLE
from genesis_model.model import GenesisTransformer
from genesis_model.architecture_v2 import GenesisTransformerV2


class TinyTokenizer:
    def encode(self, text):
        return [ord(c) % 8 for c in text]

    def decode(self, ids):
        return "".join(chr(97 + (int(i) % 8)) for i in ids)


class TinyModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.block_size = 4
        self.vocab_size = 8
        self.anchor = torch.nn.Parameter(torch.zeros(()))
        self.forward_calls = 0

    def forward(self, input_ids):
        self.forward_calls += 1
        batch, seq = input_ids.shape
        logits = torch.zeros(batch, seq, self.vocab_size, device=input_ids.device)
        # Deterministic next-token prediction: (input + 1) modulo vocabulary.
        preferred = (input_ids + 1) % self.vocab_size
        logits.scatter_(2, preferred.unsqueeze(-1), 2.0)
        return logits, None


class LMEvalAdapterTests(unittest.TestCase):
    def make_adapter(self, tempdir):
        checkpoint = Path(tempdir) / "model.safetensors"
        tokenizer = Path(tempdir) / "tokenizer.json"
        checkpoint.write_bytes(b"mock checkpoint")
        tokenizer.write_text(json.dumps({"type": "fixture"}), encoding="utf-8")
        with patch("genesis_model.lm_eval_adapter.load_model", return_value=(TinyModel(), TinyTokenizer())):
            return GenesisLM(str(checkpoint), str(tokenizer), max_length=4, max_gen_toks=6)

    def test_scoring_returns_logprob_and_greedy_flag(self):
        with tempfile.TemporaryDirectory() as tmp:
            lm = self.make_adapter(tmp)
            req = SimpleNamespace(args=("ab", "cd"))
            score, greedy = lm.loglikelihood([req])[0]
            self.assertTrue(torch.isfinite(torch.tensor(score)))
            self.assertIsInstance(greedy, bool)
            self.assertTrue(greedy)
            self.assertLess(score, 0)

    def test_empty_context_skips_unconditioned_first_token(self):
        with tempfile.TemporaryDirectory() as tmp:
            lm = self.make_adapter(tmp)
            req = SimpleNamespace(args=("", "abc"))
            score, greedy = lm.loglikelihood([req])[0]
            self.assertTrue(torch.isfinite(torch.tensor(score)))
            self.assertIsInstance(greedy, bool)
            self.assertTrue(greedy)

    def test_rolling_likelihood_is_finite_for_long_text(self):
        with tempfile.TemporaryDirectory() as tmp:
            lm = self.make_adapter(tmp)
            req = SimpleNamespace(args=("abcdefghijk",))
            score = lm.loglikelihood_rolling([req])[0]
            self.assertTrue(torch.isfinite(torch.tensor(score)))
            self.assertLess(score, 0)

    def test_scoring_matches_scalar_reference_and_batches_target_gather(self):
        with tempfile.TemporaryDirectory() as tmp:
            lm = self.make_adapter(tmp)
            token_ids = lm.tok_encode("abcdefghijk")
            score, greedy, scored = lm._score_token_range(token_ids, 1, len(token_ids))

            reference = 0.0
            for position in range(1, len(token_ids)):
                context = token_ids[max(0, position - lm.max_length):position]
                inputs = torch.tensor([context], dtype=torch.long)
                logits, _ = lm.model(inputs)
                row = torch.log_softmax(logits[0, -1].float(), dim=-1)
                reference += float(row[token_ids[position]].item())
            self.assertAlmostEqual(score, reference, places=6)
            self.assertEqual(scored, len(token_ids) - 1)
            self.assertTrue(greedy)
            # One forward per half-window target block, not one per token.
            expected_calls = (scored + max(1, lm.max_length // 2) - 1) // max(1, lm.max_length // 2)
            self.assertEqual(lm.model.forward_calls, expected_calls + scored)

    def test_batched_scoring_matches_per_token_context_for_v1_and_v2(self):
        model_factories = (
            lambda: GenesisTransformer(vocab_size=8, block_size=8, d_model=8,
                                       n_heads=2, n_layers=1, dropout=0.0),
            lambda: GenesisTransformerV2(vocab_size=8, block_size=8, d_model=8,
                                         n_heads=2, n_kv_heads=1, n_layers=1,
                                         dropout=0.0),
        )
        with tempfile.TemporaryDirectory() as tmp:
            for factory in model_factories:
                lm = self.make_adapter(tmp)
                lm.model = factory().eval()
                lm._max_length = 4
                token_ids = [0, 3, 5, 2, 7, 1, 4, 6, 2, 5, 1]
                score, greedy, scored = lm._score_token_range(token_ids, 1, len(token_ids))
                reference = 0.0
                reference_greedy = True
                for position in range(1, len(token_ids)):
                    context = token_ids[max(0, position - lm.max_length):position]
                    inputs = torch.tensor([context], dtype=torch.long)
                    logits, _ = lm.model(inputs)
                    row = torch.log_softmax(logits[0, -1].float(), dim=-1)
                    target = token_ids[position]
                    reference += float(row[target].item())
                    reference_greedy = reference_greedy and int(row.argmax().item()) == target
                self.assertAlmostEqual(score, reference, places=5)
                self.assertEqual(greedy, reference_greedy)
                self.assertEqual(scored, len(token_ids) - 1)

    def test_greedy_generation_obeys_stop_string(self):
        with tempfile.TemporaryDirectory() as tmp:
            lm = self.make_adapter(tmp)
            # TinyModel increments token ids, so prompt 'a' produces b, c, d...
            req = SimpleNamespace(args=("a", {"max_gen_toks": 6, "until": ["d"]}))
            self.assertEqual(lm.generate_until([req]), ["c"])

    def test_rejects_unsupported_generation_options(self):
        with tempfile.TemporaryDirectory() as tmp:
            lm = self.make_adapter(tmp)
            req = SimpleNamespace(args=("a", {"num_beams": 2}))
            with self.assertRaisesRegex(ValueError, "Unsupported generation"):
                lm.generate_until([req])

    def test_empty_prompt_is_rejected_without_fabricating_bos(self):
        with tempfile.TemporaryDirectory() as tmp:
            lm = self.make_adapter(tmp)
            req = SimpleNamespace(args=("", {"max_gen_toks": 2}))
            with self.assertRaisesRegex(ValueError, "empty prompt"):
                lm.generate_until([req])

    def test_package_declares_optional_harness_plugin_entrypoint(self):
        project = Path(__file__).resolve().parents[1] / "pyproject.toml"
        data = tomllib.loads(project.read_text(encoding="utf-8"))
        entries = data["project"]["entry-points"]["lm_eval.models"]
        self.assertEqual(entries["genesis-native"], "genesis_model.lm_eval_adapter:GenesisLM")

    def test_core_import_does_not_require_lm_eval(self):
        self.assertIsInstance(HARNESS_AVAILABLE, bool)
        self.assertTrue(issubclass(GenesisLM, object))


if __name__ == "__main__":
    unittest.main()
