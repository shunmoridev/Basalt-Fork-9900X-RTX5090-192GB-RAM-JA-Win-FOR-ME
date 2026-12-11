#!/usr/bin/env python3
"""Needle in a haystack through a running basalt server: a code word hidden at a depth of a long text, asked for back.

    python tools/needle_bench.py                                          # 32k at depths 10/50/90, http://127.0.0.1:8080
    python tools/needle_bench.py --lengths 32k,128k,262k --depths 10,50,90 --url http://127.0.0.1:18090
    python tools/needle_bench.py --haystack-dir DIR --lang ja --out needles.json --label candidate

The haystack is this checkout's docs and sources (or the text files under --haystack-dir, for example Japanese
prose), concatenated in a fixed order, so the same checkout sends the same requests. The question goes through
Chat Completions with thinking off and temperature 0. One line per test: target length, depth, found or not, the
prompt's real token count, time. A length the server's context cannot hold is skipped.

Adapted from Strata's terminal/tools/needle_bench.py (MIT, Copyright (c) 2026 Niko1221 and the Strata contributors).
"""
from __future__ import annotations

import argparse
import json
import random
import re
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCES = (("docs", ("*.md",)), ("serve", ("*.py",)), ("src", ("*.cpp", "*.hpp", "*.cu", "*.cuh")))
TEXT_SUFFIXES = {".md", ".txt", ".rst", ".py", ".cpp", ".hpp", ".cu", ".cuh", ".h", ".c", ".json", ".html"}
SKIP_DIRS = {"__pycache__", "node_modules", "build", "third_party", ".git"}
# Below the target so a "128k" test fits a 131,072 context after the question and the template.
HEADROOM = 0.98
CALIBRATION_CHARS = 48_000

QUESTIONS = {
    "en": ("{text}\n\nSomewhere in the text above, a line gives the secret code word. "
           "What is the secret code word? Answer with the code word only."),
    "ja": ("{text}\n\n上の文章のどこかに、秘密の合言葉を書いた行があります。"
           "秘密の合言葉は何ですか。合言葉だけを答えてください。"),
}
NEEDLES = {
    "en": "\nThe secret code word is {word}. Remember it.\n",
    "ja": "\n秘密の合言葉は {word} です。覚えておいてください。\n",
}
WORDS = ("AMBER", "BASALT", "CINDER", "DELTA", "EMBER", "FALCON", "GARNET", "HARBOR", "INDIGO", "JUNIPER",
         "KESTREL", "LANTERN", "MAGNET", "NEBULA", "OBSIDIAN", "PEBBLE", "QUARTZ", "RAVEN", "SAFFRON", "TUNDRA")


def parse_length(s: str) -> int:
    s = s.strip().lower()
    if s.endswith("k"):
        return int(float(s[:-1]) * 1024)
    if s.endswith("m"):
        return int(float(s[:-1]) * 1024 * 1024)
    return int(s)


def source_files(haystack_dir: Path | None) -> list[Path]:
    if haystack_dir is not None:
        files = [p for p in haystack_dir.rglob("*") if p.is_file() and p.suffix.lower() in TEXT_SUFFIXES
                 and not SKIP_DIRS.intersection(p.relative_to(haystack_dir).parts)]
    else:
        files = [p for top, patterns in SOURCES for pattern in patterns for p in (ROOT / top).rglob(pattern)
                 if not SKIP_DIRS.intersection(p.relative_to(ROOT).parts)]
    return sorted(set(files), key=lambda p: p.as_posix())


def haystack(files: list[Path], n_chars: int) -> str:
    """The files' text in order, repeated if it runs short, cut to n_chars at a line end where one is near."""
    if n_chars <= 0:
        return ""
    texts = []
    for p in files:
        try:
            t = p.read_text(encoding="utf-8")
        except (UnicodeDecodeError, OSError):
            continue
        if t.strip():
            texts.append(t if t.endswith("\n") else t + "\n")
    if not texts:
        raise SystemExit("needle_bench: no readable text files for the haystack")
    out, size, i = [], 0, 0
    while size < n_chars:
        out.append(texts[i % len(texts)])
        size += len(out[-1])
        i += 1
    text = "".join(out)[:n_chars]
    cut = text.rfind("\n", max(0, n_chars - 400))
    return text[:cut + 1] if cut > 0 else text


def code_word(seed: int, text: str) -> str:
    """A word the haystack does not contain, so finding it means reading the needle."""
    rng = random.Random(seed)
    for _ in range(1000):
        word = f"{rng.choice(WORDS)}-{rng.randrange(1000, 10000)}"
        if word.lower() not in text.lower():
            return word
    raise SystemExit("needle_bench: could not draw a code word absent from the haystack")


def insert_needle(text: str, needle: str, depth_pct: float) -> str:
    """The needle at depth_pct of the text, moved to the next line start so it does not split a line."""
    pos = int(len(text) * depth_pct / 100)
    nl = text.find("\n", pos)
    pos = len(text) if nl < 0 else nl + 1
    return text[:pos] + needle + text[pos:]


def request(url: str, key: str, path: str, body: dict | None, timeout: float) -> dict:
    headers = {"Content-Type": "application/json"}
    if key:
        headers["Authorization"] = f"Bearer {key}"
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(url.rstrip("/") + path, data=data, headers=headers,
                                 method="POST" if body is not None else "GET")
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode())


def ask(url: str, key: str, model: str, prompt: str, max_tokens: int, timeout: float) -> tuple[str, int, float]:
    body = {"model": model, "messages": [{"role": "user", "content": prompt}], "max_tokens": max_tokens,
            "temperature": 0, "chat_template_kwargs": {"enable_thinking": False}}
    t0 = time.perf_counter()
    out = request(url, key, "/v1/chat/completions", body, timeout)
    dt = time.perf_counter() - t0
    return out["choices"][0]["message"].get("content") or "", int(out["usage"]["prompt_tokens"]), dt


def prompt_tokens(a, model: str, chars: int, files: list[Path]) -> int:
    """The prompt's token count for a haystack of `chars`, read from the 400 when it is over the context."""
    try:
        return ask(a.url, a.api_key, model, QUESTIONS[a.lang].format(text=haystack(files, chars)), 1, a.timeout)[1]
    except urllib.error.HTTPError as e:
        m = re.search(r"prompt \((\d+) tokens\)", e.read().decode(errors="replace"))
        if not m:
            raise
        return int(m.group(1))


def fit(tokens_of, budget: int, ratio: float, tries: int = 4) -> int:
    """Characters whose text is at most `budget` tokens and within 3% of it: the haystack's mix of prose and code
    changes the characters per token with its length, so one calibration does not carry to every length."""
    chars = int(budget * ratio)
    for _ in range(tries):
        n = tokens_of(chars)
        if budget * 0.97 <= n <= budget:
            return chars
        chars = int(chars * budget * (0.985 if n > budget else 1.0) / max(1, n))
    return chars if tokens_of(chars) <= budget else int(chars * 0.95)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--url", default="http://127.0.0.1:8080")
    ap.add_argument("--api-key", default="")
    ap.add_argument("--lengths", default="32k", help="comma-separated prompt lengths in tokens, e.g. 32k,128k,262k")
    ap.add_argument("--depths", default="10,50,90", help="where the code word sits, percent of the text")
    ap.add_argument("--lang", choices=sorted(QUESTIONS), default="en", help="language of the needle and the question")
    ap.add_argument("--haystack-dir", type=Path, help="text files to build the haystack from (default: this checkout)")
    ap.add_argument("--chars-per-token", type=float,
                    help="skip the calibration request and use this ratio of haystack characters to tokens")
    ap.add_argument("--seed", type=int, default=0, help="the code words' seed")
    ap.add_argument("--timeout", type=float, default=3600)
    ap.add_argument("--label", default="", help="a name for this run in --out, such as the revision under test")
    ap.add_argument("--out", type=Path, help="also write the results as JSON")
    a = ap.parse_args(argv)

    lengths = [parse_length(x) for x in a.lengths.split(",") if x.strip()]
    depths = [float(x) for x in a.depths.split(",") if x.strip()]
    health = request(a.url, a.api_key, "/health", None, 30)
    max_context = int(health.get("max_context") or 0)
    model = request(a.url, a.api_key, "/v1/models", None, 30)["data"][0]["id"]
    files = source_files(a.haystack_dir)

    _, overhead, _ = ask(a.url, a.api_key, model, QUESTIONS[a.lang].format(text=""), 1, a.timeout)
    ratio = a.chars_per_token
    if ratio is None:
        # Half the context in characters fits even a tokenizer that gives one token per character.
        sample = haystack(files, min(CALIBRATION_CHARS, max_context // 2) if max_context else CALIBRATION_CHARS)
        _, n, _ = ask(a.url, a.api_key, model, QUESTIONS[a.lang].format(text=sample), 1, a.timeout)
        ratio = len(sample) / max(1, n - overhead)
    print(f"needle: {model} at {a.url}, context {max_context}, {ratio:.2f} chars per token, {len(files)} files",
          flush=True)

    results, fitted = [], {}
    for length in lengths:
        for depth in depths:
            row = {"length": length, "depth": depth, "lang": a.lang}
            if max_context and length > max_context:
                row["skipped"] = f"over the server's context ({max_context})"
                print(f"{length:>8}  {depth:>5.1f}%  skipped: {row['skipped']}", flush=True)
                results.append(row)
                continue
            if length not in fitted:
                fitted[length] = fit(lambda chars: prompt_tokens(a, model, chars, files) - overhead,
                                     int(length * HEADROOM) - overhead - 32, ratio)
            seed = a.seed * 1_000_003 + length * 101 + int(depth * 10)
            text = haystack(files, fitted[length])
            word = code_word(seed, text)
            prompt = QUESTIONS[a.lang].format(text=insert_needle(text, NEEDLES[a.lang].format(word=word), depth))
            try:
                answer, n, dt = ask(a.url, a.api_key, model, prompt, 64, a.timeout)
            except urllib.error.HTTPError as e:
                row["error"] = f"HTTP {e.code}: {e.read().decode(errors='replace')[:200]}"
                print(f"{length:>8}  {depth:>5.1f}%  error: {row['error']}", flush=True)
                results.append(row)
                continue
            found = word.lower() in answer.lower()
            row.update(word=word, found=found, prompt_tokens=n, seconds=round(dt, 2), answer=answer.strip()[:200])
            print(f"{length:>8}  {depth:>5.1f}%  {'found' if found else 'MISSED':6}  prompt {n:>8} tok  {dt:8.1f} s"
                  + ("" if found else f"  answer: {answer.strip()[:80]!r}"), flush=True)
            results.append(row)

    done = [r for r in results if "found" in r]
    print(f"needle: {sum(r['found'] for r in done)}/{len(done)} found"
          + (f", {len(results) - len(done)} skipped or failed" if len(done) < len(results) else ""), flush=True)
    if a.out:
        a.out.write_text(json.dumps({"label": a.label, "url": a.url, "model": model, "max_context": max_context,
                                     "chars_per_token": round(ratio, 3), "results": results},
                                    ensure_ascii=False, indent=1), encoding="utf-8")
    return 0 if done and all(r["found"] for r in done) else 1


if __name__ == "__main__":
    sys.exit(main())
