"""Offline regression tests for the information-extraction reward."""

import json
import runpy
import unittest
from pathlib import Path

# Avoid loading unrelated table and document scorers.
_SCORER = Path(__file__).resolve().parents[1] / "train_verl/reward/task_scorers/ie/eval.py"
process_ie_task = runpy.run_path(str(_SCORER))["process_ie_task"]


class TestFieldPresence(unittest.TestCase):
    def test_invalid_prediction_cannot_match_blank_reference_fields(self):
        ref = json.dumps({"name": "", "alias": None})
        for response in ("invalid", "[]", "{}"):
            with self.subTest(response=response):
                result = process_ie_task(response, ref)
                self.assertEqual(result["reward"], 0.0)
                analysis = json.loads(result["analysis"])
                self.assertEqual(analysis["n_fields"], 2)
                self.assertEqual(analysis["n_exact"], 0)

    def test_only_present_fields_get_credit(self):
        compact = json.dumps({"name": "Alice"})
        expanded = json.dumps({"name": "Alice", "alias": ""})
        for prediction, ref in ((compact, expanded), (expanded, compact)):
            with self.subTest(prediction=prediction):
                result = process_ie_task(prediction, ref)
                self.assertEqual(result["reward"], 0.5)
                analysis = json.loads(result["analysis"])
                self.assertEqual(analysis["n_exact"], 1)
                alias = next(f for f in analysis["fields"] if f["field"] == "alias")
                self.assertEqual(alias["similarity"], 0.0)
                self.assertEqual(alias["exact_match"], 0)

    def test_explicit_blank_values_keep_existing_normalization(self):
        result = process_ie_task('{"alias": "  "}', '{"alias": null}')
        self.assertEqual(result["reward"], 1.0)
