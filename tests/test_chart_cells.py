"""Regression checks for column alignment in deplot scoring."""

import runpy
import unittest
from pathlib import Path

_MODULE = Path(__file__).resolve().parents[1] / "train_verl/reward/task_scorers/chart_deplot/eval.py"
chart = runpy.run_path(str(_MODULE))
normalize = chart["normalize_to_csv"]


class ChartCellTest(unittest.TestCase):
    def test_edge_blanks_have_the_same_meaning_with_or_without_spaces(self):
        for divider in ("|---|---|---|\n", ""):
            header = "|Group|A|B|\n" + divider
            with self.subTest(divider=divider):
                compact = normalize(header + "||10|20|\n|Feb|30||")
                spaced = normalize(header + "| |10|20|\n|Feb|30| |")
                self.assertEqual(compact, spaced)
                self.assertEqual(chart["_csv2triples"](compact), chart["_csv2triples"](spaced))

    def test_moving_a_blank_cell_changes_the_scored_columns(self):
        header = "|Group|A|B|\n|---|---|---|\n"
        left = normalize(header + "||10|20|\n|Feb|30|40|")
        right = normalize(header + "|10|20||\n|Feb|30|40|")
        self.assertNotEqual(chart["_csv2triples"](left), chart["_csv2triples"](right))
        self.assertIn(("", "A", "10"), chart["_csv2triples"](left))

    def test_an_empty_header_keeps_its_column(self):
        compact = "||A|B|\n|Jan|10|20|\n|Feb|30|40|"
        self.assertTrue(chart["is_pipe_table"](compact))
        self.assertEqual(normalize(compact), normalize(compact.replace("||", "| |")))
