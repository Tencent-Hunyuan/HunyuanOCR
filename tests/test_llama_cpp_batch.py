"""Regression tests for the llama.cpp chat CLI without a running backend."""

import io
import json
import runpy
import sys
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock, patch

_CHAT_SCRIPT = Path(__file__).resolve().parents[1] / "llama_cpp" / "chat.py"
_OCR_ROW = '{"type": "ocr", "prompt": "Read the text"}\n'
_BAD_ROW = "not-json\n"


class TestRequestCap(unittest.TestCase):
    def setUp(self):
        self.client = Mock()
        self.client.models.list.return_value.data = [SimpleNamespace(id="test-model")]
        self.completions = self.client.chat.completions.create
        self.completions.return_value.choices = [
            SimpleNamespace(message=SimpleNamespace(content="OCR result"))
        ]

    def run_batch(self, text, cap, *options):
        with TemporaryDirectory() as directory:
            input_path = Path(directory) / "input.jsonl"
            input_path.write_text(text, encoding="utf-8")
            argv = [
                str(_CHAT_SCRIPT),
                "--input",
                str(input_path),
                "--max-requests",
                str(cap),
                "--no-log",
                *options,
            ]
            stdout = io.StringIO()
            with (
                patch.dict(
                    sys.modules,
                    {"openai": SimpleNamespace(OpenAI=lambda **_: self.client)},
                ),
                patch.object(sys, "path", sys.path.copy()),
                patch.object(sys, "argv", argv),
                redirect_stdout(stdout),
            ):
                runpy.run_path(str(_CHAT_SCRIPT), run_name="__main__")
            return stdout.getvalue()

    def test_cap_skips_malformed_tail_after_first_eligible_row(self):
        filtered = '{"type": "layout", "prompt": "Skip this row"}\n'
        stdout = self.run_batch(
            filtered + _OCR_ROW + _BAD_ROW, 1, "--type-limits", "ocr=1"
        )

        self.completions.assert_called_once()
        self.assertEqual(
            self.completions.call_args.kwargs["messages"],
            [{"role": "user", "content": "Read the text"}],
        )
        self.assertIn("OCR result", stdout)
        self.assertIn("[total] 1 items (ocr=1),", stdout)

    def test_nonpositive_cap_does_not_decode_input(self):
        for cap in (0, -1):
            with self.subTest(cap=cap):
                self.assertIn("[total] 0 items (none),", self.run_batch(_BAD_ROW, cap))
                self.completions.assert_not_called()

    def test_malformed_row_within_budget_still_raises(self):
        with self.assertRaises(json.JSONDecodeError):
            self.run_batch(_OCR_ROW + _BAD_ROW, 2)
        self.completions.assert_called_once()
