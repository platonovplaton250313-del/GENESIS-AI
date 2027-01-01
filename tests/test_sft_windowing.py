import unittest

import torch

from genesis_model.instruction_data import (
    EncodedInstructionExample,
    InstructionExample,
    InstructionMessage,
    encode_instruction_example,
)
from genesis_model.sft import SFTConfig, _make_batch, _prepare_examples, _windows
from genesis_model.tokenizer import CharacterTokenizer


class SFTWindowingTests(unittest.TestCase):
    def test_short_example_uses_one_window(self):
        example = EncodedInstructionExample(
            input_ids=tuple(range(20)),
            labels=tuple([-100] * 15 + [15, 16, 17, 18, 19]),
            supervised_tokens=5,
        )
        self.assertEqual(_windows(example, 64), [0])

    def test_exact_context_example_uses_one_window(self):
        example = EncodedInstructionExample(
            input_ids=tuple(range(64)),
            labels=tuple([-100] * 60 + [60, 61, 62, 63]),
            supervised_tokens=4,
        )
        self.assertEqual(_windows(example, 64), [0])

    def test_long_example_includes_final_context_window(self):
        labels = [-100] * 74 + [74, 75, 76, 77, 78, 79]
        example = EncodedInstructionExample(
            input_ids=tuple(range(80)), labels=tuple(labels), supervised_tokens=6
        )
        self.assertEqual(_windows(example, 64), [10, 11, 12, 13, 14, 15, 16])

    def test_short_instruction_is_prepared_and_right_padded(self):
        tokenizer = CharacterTokenizer.from_text("<|user|>\n2+2\n\n<|assistant|>\n4")
        example = InstructionExample(
            example_id="short-arithmetic",
            messages=(
                InstructionMessage(role="user", content="2+2"),
                InstructionMessage(role="assistant", content="4"),
            ),
        )
        encoded, windows, supervised = _prepare_examples(
            [example], tokenizer, block_size=64, split_name="train"
        )
        self.assertEqual(windows, [(0, 0)])
        self.assertEqual(supervised, encoded[0].supervised_tokens)
        x, y = _make_batch(
            encoded, windows, SFTConfig(steps=1, batch_size=1), 64, torch.device("cpu")
        )
        self.assertEqual(tuple(x.shape), (1, 64))
        self.assertEqual(tuple(y.shape), (1, 64))
        self.assertEqual(x[0, :len(encoded[0].input_ids)].tolist(), list(encoded[0].input_ids))
        self.assertEqual(y[0, :len(encoded[0].labels) - 1].tolist(), list(encoded[0].labels[1:]))
        self.assertTrue(torch.all(y[0, len(encoded[0].labels) - 1:] == -100).item())

    def test_invalid_block_size_rejected(self):
        example = EncodedInstructionExample((1, 2), (-100, 2), 1)
        for block_size in (1, 0, True, 2.5):
            with self.subTest(block_size=block_size):
                with self.assertRaises(ValueError):
                    _windows(example, block_size)


if __name__ == "__main__":
    unittest.main()
