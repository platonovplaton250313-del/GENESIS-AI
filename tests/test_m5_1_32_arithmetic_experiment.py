import unittest

from experiments.m5_1_32_arithmetic_experiment import arithmetic_rows, render_row


class SyntheticArithmeticDataTests(unittest.TestCase):
    def test_generator_is_deterministic_for_fixed_seed(self):
        first = arithmetic_rows(731, 20, set())
        second = arithmetic_rows(731, 20, set())
        self.assertEqual(first, second)

    def test_split_generation_is_disjoint(self):
        excluded = set()
        train = arithmetic_rows(1, 100, excluded)
        validation = arithmetic_rows(2, 30, excluded)
        test = arithmetic_rows(3, 30, excluded)
        self.assertEqual(len(set(train + validation + test)), 160)
        self.assertEqual(len(excluded), 160)

    def test_generated_answers_match_integer_arithmetic(self):
        rows = arithmetic_rows(77, 120, set())
        for a, operation, b, answer in rows:
            expected = a + b if operation == "+" else a - b if operation == "-" else a * b
            self.assertEqual(answer, expected)

    def test_rendered_examples_are_prompt_answer_pairs(self):
        row = (17, "+", 25, 42)
        self.assertEqual(
            render_row(row),
            "Задача: сколько будет 17 + 25? Ответ: 42\n",
        )


if __name__ == "__main__":
    unittest.main()
