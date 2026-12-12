import unittest

from inference.utils.output_utils import normalize_doc_parse_markdown


class TestDocParseArithmetic(unittest.TestCase):
    def test_preserves_multiline_display_math_and_wraps_standalone_drills(self):
        for opening, closing in (("$$", "$$"), (r"\[", r"\]")):
            with self.subTest(delimiter=opening):
                existing = f"Formula: {opening}\n2+2=4\n{closing}"
                source = f"1+1=2\n{existing}\n2×3=6"
                normalized, stats = normalize_doc_parse_markdown(source)

                self.assertEqual(
                    normalized, f"$$ 1+1=2 $$\n{existing}\n$$ 2\\times 3=6 $$"
                )
                self.assertEqual(stats["W_lines"], 2)

    def test_code_span_delimiters_do_not_hide_standalone_drills(self):
        for code, opening, closing in (("`$$`", "$$", "$$"), ("``\\[``", r"\[", r"\]")):
            with self.subTest(code=code):
                formula = f"{opening}\n2+2=4\n{closing}"
                normalized, stats = normalize_doc_parse_markdown(
                    f"Use {code}\n1+1=2\n{formula}"
                )

                self.assertEqual(normalized, f"Use {code}\n$$ 1+1=2 $$\n{formula}")
                self.assertEqual(stats["W_lines"], 1)
