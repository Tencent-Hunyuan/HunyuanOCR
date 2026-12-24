"""Regression tests for numeric text and paragraph boundaries."""

import runpy
import unittest
from pathlib import Path


path = Path(__file__).resolve().parents[1] / "train_verl/reward/task_scorers/parsing.py"
score = runpy.run_path(str(path))["process_parsing_task"]


class ParsingScoreTest(unittest.TestCase):
    def test_missing_digit_changes_the_reward(self):
        for prediction, reference in (("024", "2024"), ("1", "12"), ("AB", "A2B")):
            with self.subTest(reference=reference):
                result = score(prediction, reference)
                self.assertTrue(result["is_valid"])
                self.assertAlmostEqual(result["reward"], 1 - 1 / len(reference))

    def test_paragraph_break_is_not_a_digit(self):
        self.assertLess(score("A2B", "A\n\nB")["reward"], 1)

    def test_keep_the_existing_newline_rules(self):
        self.assertEqual(score("\n\n2022\n\n", "2022")["reward"], 1)
        self.assertEqual(score("a\nb", "ab")["reward"], 1)
        self.assertAlmostEqual(score("ab", "a\n\nb")["reward"], 2 / 3)
