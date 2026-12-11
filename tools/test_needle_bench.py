"""needle_bench: the haystack, the needle's place and its code word, and one run against the mock engine."""
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import needle_bench as nb  # noqa: E402
from test_abba import mock_server  # noqa: E402


class Haystack(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        d = Path(self.tmp.name)
        (d / "a.md").write_text("alpha line\n" * 50, encoding="utf-8")
        (d / "b.txt").write_text("ベータの行\n" * 50, encoding="utf-8")
        (d / "skip.bin").write_bytes(b"\x00\x01")
        (d / "__pycache__").mkdir()
        (d / "__pycache__" / "c.txt").write_text("cached\n", encoding="utf-8")
        self.files = nb.source_files(d)

    def tearDown(self):
        self.tmp.cleanup()

    def test_text_files_in_order_without_skipped_dirs(self):
        self.assertEqual([p.name for p in self.files], ["a.md", "b.txt"])

    def test_length_repeats_and_ends_at_a_line(self):
        text = nb.haystack(self.files, 5000)
        self.assertLessEqual(len(text), 5000)
        self.assertGreater(len(text), 4500)
        self.assertTrue(text.endswith("\n"))
        self.assertIn("ベータの行", text)

    def test_same_files_same_text(self):
        self.assertEqual(nb.haystack(self.files, 3000), nb.haystack(self.files, 3000))

    def test_checkout_sources_exist(self):
        self.assertGreater(len(nb.source_files(None)), 50)


class Needle(unittest.TestCase):
    def test_code_word_absent_from_text(self):
        word = nb.code_word(3, "AMBER-1234 " * 10)
        self.assertNotIn(word, "AMBER-1234 " * 10)
        self.assertEqual(word, nb.code_word(3, "AMBER-1234 " * 10))

    def test_inserted_at_depth_on_a_line_start(self):
        text = "".join(f"line {i}\n" for i in range(100))
        for depth in (0, 10, 50, 90, 100):
            out = nb.insert_needle(text, "NEEDLE\n", depth)
            pos = out.index("NEEDLE")
            self.assertTrue(pos == 0 or out[pos - 1] == "\n")
            self.assertAlmostEqual(pos / len(text), depth / 100, delta=0.02)
            self.assertEqual(out.replace("NEEDLE\n", ""), text)

    def test_fit_lands_just_under_the_budget(self):
        def tokens_of(chars):   # denser text further in, as code follows prose in the haystack
            return int(chars / 4 if chars < 100_000 else 25_000 + (chars - 100_000) / 3)
        for budget in (8_000, 120_000, 250_000):
            chars = nb.fit(tokens_of, budget, 4.0)
            self.assertLessEqual(tokens_of(chars), budget)
            self.assertGreaterEqual(tokens_of(chars), budget * 0.97)

    def test_lengths(self):
        self.assertEqual([nb.parse_length(x) for x in ("32k", "1m", "4096")], [32768, 1048576, 4096])


class MockRun(unittest.TestCase):
    def test_reports_miss_and_skip(self):
        with mock_server(["--script", "no idea"]) as url, tempfile.TemporaryDirectory() as d:
            out = Path(d) / "n.json"
            r = subprocess.run([sys.executable, str(Path(nb.__file__)), "--url", url, "--lengths", "2k,64k",
                                "--depths", "50", "--out", str(out)], capture_output=True, text=True, timeout=120)
            self.assertEqual(r.returncode, 1, r.stdout + r.stderr)
            rows = json.loads(out.read_text(encoding="utf-8"))["results"]
            self.assertFalse(rows[0]["found"])
            self.assertLessEqual(rows[0]["prompt_tokens"], 2048)
            self.assertGreater(rows[0]["prompt_tokens"], 1900)
            self.assertIn("skipped", rows[1])


if __name__ == "__main__":
    unittest.main()
