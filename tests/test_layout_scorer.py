"""Layout tests independent of the model and other reward backends."""

import importlib
import json
import sys
import types
import unittest
from pathlib import Path


# Load just the layout scorer and its relative text_metrics dependency.
package = types.ModuleType("_layout_scorers")
package.__path__ = [str(Path(__file__).resolve().parents[1] / "train_verl/reward/task_scorers")]
sys.modules[package.__name__] = package
layout = importlib.import_module(".layout", package.__name__)


class LayoutTest(unittest.TestCase):
    def test_mixed_coordinate_tags_match_json_in_both_orders(self):
        left = "(0,0),(10,0),(10,10),(0,10)"
        right = "(20,0),(30,0),(30,10),(20,10)"
        reference = [
            {"layout_type": "paragraph", "bbox": left, "text": "A"},
            {"layout_type": "table", "bbox": right, "text": "B"},
        ]
        for first, second in (("quad", "poly"), ("poly", "quad")):
            with self.subTest(first=first):
                answer = (
                    f"A<hy-meta><layout>paragraph</layout><{first}>{left}</{first}></hy-meta>"
                    f"B<hy-meta><layout>table</layout><{second}>{right}</{second}></hy-meta>"
                )
                entries = layout._parse_layout_hymeta(answer)
                self.assertEqual([item["text"] for item in entries], ["A", "B"])
                self.assertEqual(layout.process_layout_task(answer, json.dumps(reference))["reward"], 1)
                boxes = [dict(item, text="") for item in reference]
                self.assertEqual(layout.process_layout_task(answer, json.dumps(boxes))["reward"], 1)

    def test_mismatched_closing_tag_does_not_create_a_box(self):
        answer = "A<hy-meta><layout>table</layout><quad>(0,0),(1,0),(1,1),(0,1)</poly></hy-meta>"
        self.assertEqual(layout._parse_layout_hymeta(answer), [])
