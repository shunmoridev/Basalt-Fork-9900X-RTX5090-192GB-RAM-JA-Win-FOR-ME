"""The backbone side of a Haru conversation: the EngineSlot contract, a deterministic dummy for tests, and the slot
backed by a basalt-haru process (src/models/qwen35/haru_engine.cpp holds the protocol)."""
import struct
import subprocess
from collections.abc import Iterable
from typing import Protocol

import numpy as np
import torch

Row = tuple[int, torch.Tensor | None]


class EngineSlot(Protocol):
    def prefill(self, rows: Iterable[Row]) -> torch.Tensor:
        """Consume ordered prompt positions and return the last normalized hidden [3072]."""
        ...

    def step(self, token_id: int, extra_embedding: torch.Tensor | None) -> torch.Tensor:
        """Add the optional [3072] audio row to the token embedding and advance one position."""
        ...

    def logits(self, hidden: torch.Tensor) -> torch.Tensor:
        """Owned writable float32 [vocab] of the last position, including fully FP32-computed PAD and EOP entries."""
        ...

    def close(self) -> None: ...


class DummySlot:
    """Bounded deterministic state. Audible feedback depends on the input audio row."""

    def __init__(self, config, tokenizer):
        self.config = config
        self.words = tokenizer.encode(" Hello from Haru.", add_special_tokens=False).ids
        self.position = 0

    def prefill(self, rows):
        hidden = None
        for token_id, extra in rows:
            hidden = self.step(token_id, extra)
        if hidden is None:
            raise ValueError("prefill requires at least one position")
        return hidden

    def step(self, token_id, extra_embedding):
        self.position += 1
        level = ((token_id % 31) + self.position % 17) / 48
        hidden = torch.full((self.config.hidden_size,), level, dtype=torch.float32)
        if extra_embedding is not None:
            hidden += extra_embedding.tanh()
        return hidden

    def logits(self, hidden):
        values = torch.full((self.config.lm["vocab_size"],), -100.0)
        cycle = [*self.words, self.config.pad_token_id, self.config.eop_token_id]
        values[cycle[self.position % len(cycle)]] = 100.0
        values[self.words[0]] = max(0.0, float(values[self.words[0]]))
        return values

    def close(self):
        pass


class EngineError(RuntimeError):
    pass


class BasaltEngine:
    """One basalt-haru process: the backbone of one conversation at a time (each new slot starts it again)."""

    def __init__(self, binary, pack, max_context=8192, vram_reserve_mib=None):
        command = [str(binary), "--model", str(pack), "--max-context", str(max_context)]
        if vram_reserve_mib is not None:
            command += ["--vram-reserve-mib", str(vram_reserve_mib)]
        self.proc = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, bufsize=0)
        if self._read(4) != b"HARU":
            raise EngineError("basalt-haru: unexpected greeting")
        self.hidden_size, self.vocab, self.pad, self.eop = struct.unpack("<4i", self._read(16))

    def _read(self, n):
        out = bytearray()
        while len(out) < n:
            part = self.proc.stdout.read(n - len(out))
            if not part:
                raise EngineError(f"basalt-haru exited (code {self.proc.poll()})")
            out += part
        return bytes(out)

    def _status(self):
        if self._read(1) != b"\x00":
            (length,) = struct.unpack("<i", self._read(4))
            raise EngineError(self._read(length).decode("utf-8", "replace"))

    def reset(self):
        self.proc.stdin.write(b"R")
        self._status()

    def frame(self, tokens, extra=None, want_logits=True):
        """Append the rows `tokens` (with `extra` [n][hidden] float32 added to their embeddings) and return the last
        row's hidden [hidden], its exact (PAD, EOP) logits and, with want_logits, its logits [vocab]."""
        tokens = np.ascontiguousarray(tokens, "<i4")
        n = len(tokens)
        parts = [b"F", struct.pack("<i", n), tokens.tobytes()]
        if extra is None:
            parts.append(b"\x00")
        else:
            extra = np.ascontiguousarray(extra, "<f4")
            if extra.shape != (n, self.hidden_size):
                raise ValueError(f"expected extra rows [{n}, {self.hidden_size}]")
            parts += [b"\x01", extra.tobytes()]
        parts.append(b"\x01" if want_logits else b"\x00")
        self.proc.stdin.write(b"".join(parts))
        self._status()
        hidden = np.frombuffer(self._read(4 * self.hidden_size), "<f4").copy()
        control = np.frombuffer(self._read(8), "<f4").copy()
        logits = np.frombuffer(self._read(4 * self.vocab), "<f4").copy() if want_logits else None
        return hidden, control, logits

    def close(self):
        if self.proc.poll() is None:
            try:
                self.proc.stdin.write(b"Q")
                self.proc.stdin.close()
                self.proc.wait(timeout=30)
            except (OSError, subprocess.TimeoutExpired):
                self.proc.kill()


class BasaltSlot:
    """An EngineSlot on a BasaltEngine; the slot's conversation starts at position 0."""

    def __init__(self, engine: BasaltEngine):
        self.engine = engine
        self.last_logits = None
        engine.reset()

    def _run(self, tokens, extra):
        hidden, _, self.last_logits = self.engine.frame(tokens, extra)
        return torch.from_numpy(hidden)

    def prefill(self, rows):
        tokens, extras, any_extra = [], [], False
        for token_id, extra in rows:
            tokens.append(int(token_id))
            extras.append(extra)
            any_extra = any_extra or extra is not None
        if not tokens:
            raise ValueError("prefill requires at least one position")
        rows_extra = None
        if any_extra:
            rows_extra = np.zeros((len(tokens), self.engine.hidden_size), "<f4")
            for i, extra in enumerate(extras):
                if extra is not None:
                    rows_extra[i] = torch.as_tensor(extra, dtype=torch.float32).cpu().numpy()
        return self._run(tokens, rows_extra)

    def step(self, token_id, extra_embedding):
        extra = None
        if extra_embedding is not None:
            extra = torch.as_tensor(extra_embedding, dtype=torch.float32).cpu().numpy()[None]
        return self._run([int(token_id)], extra)

    def logits(self, hidden):
        if self.last_logits is None:
            raise RuntimeError("no position has been computed")
        return torch.from_numpy(self.last_logits.copy())

    def close(self):
        self.last_logits = None
