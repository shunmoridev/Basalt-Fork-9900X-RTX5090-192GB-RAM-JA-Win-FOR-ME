"""abba: arm specs, the round order, the summary's figures, the workloads, and one run against the mock engine."""
import contextlib
import json
import socket
import statistics
import subprocess
import sys
import tempfile
import time
import unittest
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import abba  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@contextlib.contextmanager
def mock_server(args: list[str]):
    port = free_port()
    proc = subprocess.Popen([sys.executable, "-m", "serve.server", "--mock-engine", "--port", str(port), *args],
                            cwd=ROOT, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    url = f"http://127.0.0.1:{port}"
    try:
        for _ in range(120):
            try:
                with urllib.request.urlopen(url + "/health", timeout=2) as r:
                    if json.loads(r.read()).get("loaded"):
                        break
            except OSError:
                time.sleep(0.25)
        yield url
    finally:
        proc.kill()
        proc.wait(timeout=30)


class Arms(unittest.TestCase):
    def test_keys(self):
        arm = abba.parse_arm("cand:exe=/x/basalt,args=--exp;mtp_rule=1,rev=abc,CUDA_VISIBLE_DEVICES=0")
        self.assertEqual((arm.name, arm.exe, arm.args, arm.rev, arm.env),
                         ("cand", "/x/basalt", ["--exp", "mtp_rule=1"], "abc", {"CUDA_VISIBLE_DEVICES": "0"}))

    def test_bare_name_is_the_config_alone(self):
        arm = abba.parse_arm("base:")
        self.assertEqual((arm.exe, arm.args, arm.env), (None, [], {}))

    def test_malformed(self):
        for spec in ("nocolon", ":exe=x", "a:flag"):
            with self.assertRaises(ValueError):
                abba.parse_arm(spec)

    def test_rounds_alternate(self):
        self.assertEqual(abba.round_order(["A", "B"], 4), [["A", "B"], ["B", "A"], ["A", "B"], ["B", "A"]])
        self.assertEqual(abba.round_order(["A", "B", "C"], 2), [["A", "B", "C"], ["C", "B", "A"]])


class Summary(unittest.TestCase):
    def test_ratios_of_round_medians(self):
        def run(*tg):
            return [{"name": f"r{i}", "tg": x} for i, x in enumerate(tg)]
        runs = {"A": [run(100, 200, 50), run(110, 190, 50)], "B": [run(120, 190, 25), run(110, 210, None)]}
        s = abba.summarize(["A", "B"], runs)
        self.assertEqual(s["medians"]["A"], {"r0": 105, "r1": 195, "r2": 50})
        self.assertEqual(s["medians"]["B"], {"r0": 115, "r1": 200, "r2": 25})
        v = s["versus"]["B"]
        ratios = [115 / 105, 200 / 195, 25 / 50]
        self.assertAlmostEqual(v["geomean"], (ratios[0] * ratios[1] * ratios[2]) ** (1 / 3))
        self.assertEqual(v["peak"][0], "r0")
        self.assertEqual(v["worst"], ("r2", 0.5))
        self.assertEqual((v["won"], v["n"]), (2, 3))
        self.assertAlmostEqual(s["spread"]["A"], statistics.median([10 / 105, 10 / 195, 0]))
        self.assertIn("Geomean", abba.report([abba.Arm("A", rev="a"), abba.Arm("B", rev="b")], s))


class Workloads(unittest.TestCase):
    def test_agent_turns_extend_each_other(self):
        reqs = abba.agent_requests()
        self.assertEqual(len(reqs), sum(len(files) for _, files in abba.AGENT_SESSIONS))
        for a, b in zip(reqs, reqs[1:]):
            ma, mb = a["body"]["messages"], b["body"]["messages"]
            if a["name"].split(".")[0] == b["name"].split(".")[0]:
                self.assertEqual(mb[:len(ma)], ma)
                self.assertEqual(len(mb), len(ma) + 2)
        self.assertEqual(reqs, abba.agent_requests())

    def test_builtins_greedy_unless_sampled(self):
        for r in abba.workload("chat,long,agent", 64):
            self.assertEqual(r["body"]["temperature"], 0)
        for r in abba.workload("chat,long,agent", 64, abba.SAMPLED):
            self.assertEqual(r["body"]["temperature"], 1.0)

    def test_file_lines_and_unknown(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "p.jsonl"
            p.write_text('{"messages": [{"role": "user", "content": "x"}], "temperature": 0.6}\n\n'
                         '{"messages": [{"role": "user", "content": "y"}], "max_tokens": 9}\n', encoding="utf-8")
            reqs = abba.workload(f"chat,file:{p}", 100)
        files = [r for r in reqs if r["name"].startswith("file")]
        self.assertEqual([r["body"]["max_tokens"] for r in files], [100, 9])
        self.assertEqual(files[0]["body"]["temperature"], 0.6)
        with self.assertRaises(ValueError):
            abba.workload("nope", 1)


class MockRun(unittest.TestCase):
    def test_two_mock_arms(self):
        with tempfile.TemporaryDirectory() as d:
            out, log = Path(d) / "r.json", Path(d) / "s.log"
            r = subprocess.run([sys.executable, str(Path(abba.__file__)), "a:args=--mock-engine",
                                "b:args=--mock-engine;--script;a longer scripted answer for the second arm",
                                "--rounds", "2", "--port", str(free_port()), "--log", str(log), "--out", str(out)],
                               capture_output=True, text=True, timeout=300, cwd=d)
            self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
            res = json.loads(out.read_text(encoding="utf-8"))
            self.assertEqual([len(res["runs"][x]) for x in "ab"], [2, 2])
            self.assertEqual(len(res["runs"]["a"][0]), len(abba.CHAT_PROMPTS))
            self.assertIn("b", res["summary"]["tg"]["versus"])
            self.assertIn("b vs a: Geomean", r.stdout)


if __name__ == "__main__":
    unittest.main()
