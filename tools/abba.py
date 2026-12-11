#!/usr/bin/env python3
"""ABBA between engine builds or server settings: a fresh server per arm and round, the arms' order alternating.

    python tools/abba.py --config CONFIG.json base:exe=OLD/basalt.exe cand:exe=NEW/basalt.exe --rounds 4
    python tools/abba.py --config CONFIG.json base: rule:args=--exp;mtp_rule=1 --workload chat,agent
    python tools/abba.py --config CONFIG.json base: cand:exe=NEW/basalt.exe --workload file:PROMPTS.jsonl

An arm is NAME:key=value,... with `exe` the engine (--engine-bin), `args` server arguments separated by `;`, `rev`
a label for the revision (default: the engine's `--version`), and any other key an environment variable of that
arm's server. The first arm is the baseline. Round r runs the arms in order on even r and reversed on odd r
(A B, B A, A B, ...); each run starts the server (`python -m serve.server`) on --port, waits for it to load, sends
one short warmup and then the workload, and stops the server. The port must be free: the tool never stops a
server it did not start.

Workloads (comma-separated):
  chat   fixed prompts in English and Japanese, one request each
  long   one prompt of about 8,000 tokens built from this checkout's docs, for the prompt read
  agent  coding-agent sessions over this checkout's files: a system prompt, a read_file tool and a task, then one
         request after each tool result, each turn extending the previous one (about 2K to 60K tokens)
  file:PATH  JSON lines {"messages": [...], "max_tokens"?, "temperature"?, ...}: each line one request, the
         fields after "messages" sent as they are

chat, long and agent are greedy with a fixed seed unless --sampled; a file's lines keep their own sampling.

Each request's decode rate is the server's `timings.predicted_per_second` (the engine's clock), or the client's
tokens per second after the first token where the server gives none. Per request, the median over rounds; per arm
against the baseline, the ratios' geometric mean (Geomean), the best (Peak) and the worst (Worst) request, the
requests won, and the run-to-run spread.

Adapted from Strata's terminal/tools/ab_engine.py and agent_turns_bench.py (MIT, Copyright (c) 2026 Niko1221 and
the Strata contributors).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import socket
import statistics
import subprocess
import sys
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

CHAT_PROMPTS = (
    "Write a Python function that merges two sorted lists into one sorted list, with a docstring and two tests.",
    "Explain in two paragraphs how a refrigerator moves heat from inside to outside.",
    "日本の四季それぞれの特徴と、季節ごとの代表的な行事を説明してください。",
    "次の要件を満たす TypeScript の関数を書いてください: 文字列の配列を受け取り、出現回数の多い順に並べた配列を返す。",
    "江戸時代の町人文化について、学生向けに800字程度で説明してください。",
)
AGENT_SYSTEM = ("You are a coding agent working in a local checkout. Read files with the read_file tool before "
                "answering. Be concise.")
AGENT_TOOLS = [{"type": "function", "function": {
    "name": "read_file", "description": "Read a text file of the checkout.",
    "parameters": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]}}}]
AGENT_SESSIONS = (
    ("How does the server decide when a request's prompt can reuse the conversation cache? Point to the code.",
     ("README.md", "docs/running.md", "serve/parking.py", "serve/service.py")),
    ("Summarize how the drafting settings for Qwen4 are documented and where the server reads them.",
     ("docs/models/qwen4-35b-a3b.md", "docs/configuration/hybrid-windows.md", "serve/config.py")),
    ("サーバーの起動から最初のリクエストを受け付けるまでの流れを、コードを読んで説明してください。",
     ("serve/server.py", "serve/startup.py", "serve/router.py", "serve/handler.py")),
)
AGENT_READ_LINES = 2000
# Greedy by default: sampled drafts change the accepted lengths from run to run, which swamps a small A/B difference.
GREEDY = {"temperature": 0, "seed": 1234}
SAMPLED = {"temperature": 1.0, "top_p": 0.95, "top_k": 20, "seed": 1234}


@dataclass
class Arm:
    name: str
    exe: str | None = None
    args: list[str] = field(default_factory=list)
    env: dict[str, str] = field(default_factory=dict)
    rev: str | None = None


def parse_arm(spec: str) -> Arm:
    name, sep, rest = spec.partition(":")
    if not sep or not name:
        raise ValueError(f"an arm is NAME:key=value,... (got {spec!r})")
    arm = Arm(name)
    for item in filter(None, rest.split(",")):
        key, eq, value = item.partition("=")
        if not eq:
            raise ValueError(f"arm {name}: {item!r} is not key=value")
        if key == "exe":
            arm.exe = value
        elif key == "args":
            arm.args += [x for x in value.split(";") if x]
        elif key == "rev":
            arm.rev = value
        else:
            arm.env[key] = value
    return arm


def round_order(arms: list, rounds: int) -> list[list]:
    return [list(arms) if r % 2 == 0 else list(reversed(arms)) for r in range(rounds)]


def geomean(xs: list[float]) -> float:
    return math.exp(sum(math.log(x) for x in xs) / len(xs))


def read_file_result(path: str) -> str:
    lines = (ROOT / path).read_text(encoding="utf-8").splitlines()
    return "\n".join(f"{i + 1}\t{line}" for i, line in enumerate(lines[:AGENT_READ_LINES]))


def agent_requests(sampling: dict = GREEDY) -> list[dict]:
    """One request after each tool result; a session's turns share their prefix as a real agent's do."""
    out = []
    for s, (task, files) in enumerate(AGENT_SESSIONS):
        messages = [{"role": "system", "content": AGENT_SYSTEM}, {"role": "user", "content": task}]
        for t, path in enumerate(files):
            call_id = f"call_{s}_{t}"
            messages = messages + [
                {"role": "assistant", "content": "", "tool_calls": [{"id": call_id, "type": "function", "function": {
                    "name": "read_file", "arguments": json.dumps({"path": path})}}]},
                {"role": "tool", "tool_call_id": call_id, "content": read_file_result(path)}]
            out.append({"name": f"agent{s}.{t}", "body": {"messages": messages, "tools": AGENT_TOOLS,
                                                          "max_tokens": 256, **sampling}})
    return out


def long_request(sampling: dict = GREEDY) -> dict:
    docs = sorted((ROOT / "docs").rglob("*.md"), key=lambda p: p.as_posix())
    text, size = [], 0
    for p in docs:
        t = p.read_text(encoding="utf-8")
        text.append(t)
        size += len(t)
        if size >= 28_000:
            break
    prompt = "".join(text)[:28_000] + "\n\nSummarize the documents above in five sentences."
    return {"name": "long", "body": {"messages": [{"role": "user", "content": prompt}], "max_tokens": 256, **sampling}}


def workload(spec: str, max_tokens: int, sampling: dict = GREEDY) -> list[dict]:
    out = []
    for w in filter(None, spec.split(",")):
        if w == "chat":
            out += [{"name": f"chat{i}", "body": {"messages": [{"role": "user", "content": p}],
                                                  "max_tokens": max_tokens, **sampling}}
                    for i, p in enumerate(CHAT_PROMPTS)]
        elif w == "long":
            out.append(long_request(sampling))
        elif w == "agent":
            out += agent_requests(sampling)
        elif w.startswith("file:"):
            for i, line in enumerate(Path(w[5:]).read_text(encoding="utf-8").splitlines()):
                if line.strip():
                    body = json.loads(line)
                    body.setdefault("max_tokens", max_tokens)
                    out.append({"name": f"file{i}", "body": body})
        else:
            raise ValueError(f"unknown workload {w!r}")
    return out


def http(url: str, path: str, body: dict | None = None, key: str = "", timeout: float = 30):
    headers = {"Content-Type": "application/json"}
    if key:
        headers["Authorization"] = f"Bearer {key}"
    req = urllib.request.Request(url + path, data=None if body is None else json.dumps(body).encode(),
                                 headers=headers, method="GET" if body is None else "POST")
    return urllib.request.urlopen(req, timeout=timeout)


def stream_request(url: str, model: str, body: dict, key: str, timeout: float) -> dict:
    """One streamed Chat Completions request: the server's timings, and the client's clock as the fallback."""
    body = dict(body, model=model, stream=True, stream_options={"include_usage": True})
    t0 = time.perf_counter()
    first, last, n_chunks, timings, usage = None, None, 0, None, None
    with http(url, "/v1/chat/completions", body, key, timeout) as r:
        for raw in r:
            line = raw.decode("utf-8", errors="replace").strip()
            if not line.startswith("data:") or line == "data: [DONE]":
                continue
            ev = json.loads(line[5:])
            if ev.get("timings"):
                timings = ev["timings"]
            if ev.get("usage"):
                usage = ev["usage"]
            for c in ev.get("choices") or []:
                d = c.get("delta") or {}
                if d.get("content") or d.get("reasoning_content") or d.get("tool_calls"):
                    now = time.perf_counter()
                    first = first or now
                    last = now
                    n_chunks += 1
    total = time.perf_counter() - t0
    completion = int((usage or {}).get("completion_tokens") or n_chunks)
    tg = (timings or {}).get("predicted_per_second")
    if not tg and first and last and last > first and completion > 1:
        tg = (completion - 1) / (last - first)
    out = {"tg": tg, "pp": (timings or {}).get("prompt_per_second"), "completion_tokens": completion,
           "prompt_tokens": int((usage or {}).get("prompt_tokens") or 0), "ttft": (first - t0) if first else None,
           "seconds": total}
    if timings and timings.get("draft_n"):
        out["acc"] = timings["draft_n_accepted"] / timings["draft_n"]
    return out


def port_free(port: int) -> bool:
    with socket.socket() as s:
        return s.connect_ex(("127.0.0.1", port)) != 0


def engine_version(exe: str | None) -> str:
    if not exe:
        return "config"
    try:
        r = subprocess.run([exe, "--version"], capture_output=True, text=True, timeout=60)
        return (r.stdout or r.stderr).strip().splitlines()[0] if (r.stdout or r.stderr).strip() else "unknown"
    except (OSError, subprocess.TimeoutExpired) as e:
        return f"unknown ({e.__class__.__name__})"


def power_limit() -> str:
    try:
        r = subprocess.run(["nvidia-smi", "--query-gpu=power.limit", "--format=csv,noheader"],
                           capture_output=True, text=True, timeout=30)
        return ", ".join(x.strip() for x in r.stdout.splitlines() if x.strip()) or "unknown"
    except (OSError, subprocess.TimeoutExpired):
        return "unknown"


def stop(proc: subprocess.Popen) -> None:
    if proc.poll() is not None:
        return
    # The server starts the engine as a child; stopping only the Python process would leave it holding the GPU.
    if os.name == "nt":
        subprocess.run(["taskkill", "/F", "/T", "/PID", str(proc.pid)], capture_output=True)
    else:
        os.killpg(proc.pid, 15)
    try:
        proc.wait(timeout=60)
    except subprocess.TimeoutExpired:
        if os.name != "nt":
            os.killpg(proc.pid, 9)
        proc.wait(timeout=30)


def run_arm(a, arm: Arm, reqs: list[dict], log_path: Path) -> list[dict]:
    if not port_free(a.port):
        raise SystemExit(f"abba: port {a.port} is in use; stop that server or pass another --port")
    cmd = [a.python, "-m", "serve.server", "--port", str(a.port)]
    if arm.exe:
        cmd += ["--engine-bin", arm.exe]
    if a.config:
        cmd += ["--config", str(a.config)]
    cmd += a.server_args + arm.args
    env = dict(os.environ, **arm.env)
    url = f"http://127.0.0.1:{a.port}"
    with open(log_path, "ab") as log:
        log.write(f"\n=== {' '.join(cmd)}\n".encode())
        log.flush()
        proc = subprocess.Popen(cmd, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT,
                                start_new_session=os.name != "nt")
        try:
            deadline = time.monotonic() + a.load_timeout
            while True:
                if proc.poll() is not None:
                    raise SystemExit(f"abba: arm {arm.name}'s server exited with {proc.returncode}; see {log_path}")
                try:
                    with http(url, "/health", key=a.api_key, timeout=5) as r:
                        h = json.loads(r.read())
                    if h.get("status") == "ok" and h.get("loaded"):
                        break
                except (urllib.error.URLError, OSError, ValueError):
                    pass
                if time.monotonic() > deadline:
                    raise SystemExit(f"abba: arm {arm.name} did not load in {a.load_timeout} s; see {log_path}")
                time.sleep(1)
            with http(url, "/v1/models", key=a.api_key) as r:
                model = json.loads(r.read())["data"][0]["id"]
            stream_request(url, model, {"messages": [{"role": "user", "content": "Say hello."}], "max_tokens": 16},
                           a.api_key, a.timeout)
            out = []
            for q in reqs:
                try:
                    res = stream_request(url, model, q["body"], a.api_key, a.timeout)
                except urllib.error.HTTPError as e:
                    why = f"HTTP {e.code}: {e.read().decode(errors='replace')[:200]}"
                    print(f"  {arm.name:>10} {q['name']:>10}  {why}", flush=True)
                    out.append({"name": q["name"], "error": why, "tg": None, "pp": None})
                    continue
                out.append(dict(res, name=q["name"]))
                print(f"  {arm.name:>10} {q['name']:>10}  tg {fmt(res['tg'])} t/s  pp {fmt(res['pp'])} t/s  "
                      f"{res['completion_tokens']:>5} tok" + (f"  acc {res['acc']:.2f}" if "acc" in res else ""),
                      flush=True)
            return out
        finally:
            stop(proc)


def fmt(x) -> str:
    return f"{x:8.1f}" if isinstance(x, (int, float)) else f"{'-':>8}"


def summarize(arms: list[str], runs: dict[str, list[list[dict]]], metric: str = "tg") -> dict:
    """Per request the median over rounds; per arm against the first, the ratios' Geomean, Peak and Worst."""
    base = arms[0]
    names = [r["name"] for r in runs[base][0]]

    def med(arm, name):
        xs = [r[metric] for rnd in runs[arm] for r in rnd if r["name"] == name and r.get(metric)]
        return statistics.median(xs) if xs else None

    def spread(arm):
        rel = []
        for name in names:
            xs = [r[metric] for rnd in runs[arm] for r in rnd if r["name"] == name and r.get(metric)]
            if len(xs) > 1:
                rel.append((max(xs) - min(xs)) / statistics.median(xs))
        return statistics.median(rel) if rel else None

    medians = {arm: {n: med(arm, n) for n in names} for arm in arms}
    out = {"metric": metric, "requests": names, "medians": medians,
           "spread": {arm: spread(arm) for arm in arms}, "versus": {}}
    for arm in arms[1:]:
        pairs = [(n, medians[arm][n] / medians[base][n]) for n in names if medians[arm][n] and medians[base][n]]
        if not pairs:
            continue
        ratios = [r for _, r in pairs]
        out["versus"][arm] = {"geomean": geomean(ratios), "peak": max(pairs, key=lambda p: p[1]),
                              "worst": min(pairs, key=lambda p: p[1]), "won": sum(r > 1 for r in ratios),
                              "n": len(ratios)}
    return out


def report(arms: list[Arm], s: dict) -> str:
    base = arms[0].name
    lines = [f"{s['metric']} per request, median over rounds:",
             f"{'request':>12} " + " ".join(f"{a.name:>10}" for a in arms)]
    for n in s["requests"]:
        lines.append(f"{n:>12} " + " ".join(fmt(s["medians"][a.name][n]).rjust(10) for a in arms))
    for a in arms:
        sp = s["spread"][a.name]
        lines.append(f"{a.name}: {a.rev}" + (f", run-to-run spread {sp * 100:.1f}% (median of max-min over median)"
                                             if sp is not None else ""))
    for name, v in s["versus"].items():
        lines.append(f"{name} vs {base}: Geomean {(v['geomean'] - 1) * 100:+.2f}%  "
                     f"Peak {(v['peak'][1] - 1) * 100:+.2f}% ({v['peak'][0]})  "
                     f"Worst {(v['worst'][1] - 1) * 100:+.2f}% ({v['worst'][0]})  won {v['won']}/{v['n']}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__.split("\n\n", 1)[1])
    ap.add_argument("arms", nargs="+", help="NAME:key=value,...; the first is the baseline")
    ap.add_argument("--config", type=Path, help="the server config (--config) every arm starts with")
    ap.add_argument("--server-args", default="", help="server arguments for every arm, separated by ';'; write --server-args=--flag;value when the first starts with --")
    ap.add_argument("--rounds", type=int, default=2, help="rounds; even counts give every arm each position equally")
    ap.add_argument("--workload", default="chat", help="chat, long, agent, file:PATH; comma-separated")
    ap.add_argument("--sampled", action="store_true",
                    help="chat, long and agent requests sample (temperature 1, top-p 0.95, top-k 20, fixed seed) "
                         "instead of greedy")
    ap.add_argument("--max-tokens", type=int, default=512, help="max_tokens for chat and file requests without one")
    ap.add_argument("--port", type=int, default=18090)
    ap.add_argument("--python", default=sys.executable, help="the interpreter that runs serve.server")
    ap.add_argument("--api-key", default="")
    ap.add_argument("--load-timeout", type=float, default=1800)
    ap.add_argument("--timeout", type=float, default=3600, help="seconds per request")
    ap.add_argument("--log", type=Path, default=Path("abba-server.log"), help="the servers' output, appended")
    ap.add_argument("--power-label", help="the GPU power limit to report (default: read from nvidia-smi)")
    ap.add_argument("--out", type=Path, help="also write every request's result and the summary as JSON")
    a = ap.parse_args(argv)
    a.server_args = [x for x in a.server_args.split(";") if x]

    arms = [parse_arm(x) for x in a.arms]
    if len({x.name for x in arms}) != len(arms):
        raise SystemExit("abba: arm names must differ")
    if len(arms) < 2:
        raise SystemExit("abba: give at least two arms")
    for arm in arms:
        arm.rev = arm.rev or engine_version(arm.exe)
    reqs = workload(a.workload, a.max_tokens, SAMPLED if a.sampled else GREEDY)
    power = a.power_label or power_limit()
    runs: dict[str, list[list[dict]]] = {arm.name: [] for arm in arms}
    sequence = []
    for r, order in enumerate(round_order(arms, a.rounds)):
        print(f"round {r + 1}/{a.rounds}: {' '.join(x.name for x in order)}", flush=True)
        for arm in order:
            runs[arm.name].append(run_arm(a, arm, reqs, a.log))
            tgs = [x["tg"] for x in runs[arm.name][-1] if x.get("tg")]
            sequence.append({"round": r + 1, "arm": arm.name, "tg_geomean": geomean(tgs) if tgs else None})

    names = [x.name for x in arms]
    summary = {m: summarize(names, runs, m) for m in ("tg", "pp")}
    print(f"power limit: {power}")
    print("run order: " + "  ".join(f"{x['arm']} {fmt(x['tg_geomean']).strip()}" for x in sequence))
    print(report(arms, summary["tg"]))
    if any(summary["pp"]["medians"][names[0]].values()):
        print(report(arms, summary["pp"]))
    if a.out:
        a.out.write_text(json.dumps({"arms": [vars(x) for x in arms], "config": str(a.config) if a.config else None,
                                     "workload": a.workload, "rounds": a.rounds, "power_limit": power,
                                     "sequence": sequence, "runs": runs, "summary": summary},
                                    ensure_ascii=False, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
