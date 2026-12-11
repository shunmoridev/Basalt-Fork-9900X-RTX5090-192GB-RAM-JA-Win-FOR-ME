import subprocess
import sys
import unittest
from unittest.mock import patch

from serve.engine import lifeline
from serve.haru.engine import BasaltEngine, ContextFull, EngineError


CHILD = r"""
import struct
import sys
import time

read = sys.stdin.buffer.read
out = sys.stdout.buffer
mode = sys.argv[1]
def send(data):
    out.write(data)
    out.flush()

def stall():
    time.sleep(5)
    sys.exit(0)

if mode == "greeting":
    stall()
send(struct.pack("<4s5i", b"HARU", 2, 4, 1, 2, 3))
while True:
    op = read(1)
    if op == b"Q":
        break
    if op == b"R":
        if mode == "reset":
            stall()
        send(b"\x00")
        continue
    assert op == b"F"
    n, = struct.unpack("<i", read(4))
    tokens = struct.unpack(f"<{n}i", read(4 * n))
    extra = read(1)
    if extra == b"\x01":
        assert n == 2 and tokens == (2, 1)
        assert struct.unpack("<4f", read(16)) == (0.5, -1, 2, 3)
    else:
        assert extra == b"\x00"
    logits = read(1)
    assert logits in (b"\x00", b"\x01")
    if mode == "exit":
        break
    if mode == "frame":
        send(b"\x00")
        stall()
    if any(t < 0 for t in tokens):
        send(struct.pack("<Bi", 1, 7) + b"refused")
        continue
    send(struct.pack("<B4f", 0, 1, 2, 3, 4))
    if logits == b"\x01":
        send(struct.pack("<4f", 2, 3, 4, 5))
"""


class HaruPipeTest(unittest.TestCase):
    def start_child(self, mode="normal"):
        popen = lifeline.popen

        def spawn(command, **kwargs):
            return popen([sys.executable, "-c", CHILD, mode], stderr=subprocess.DEVNULL, **kwargs)

        with patch.object(lifeline, "popen", spawn):
            engine = BasaltEngine("fake", "unused")
        self.addCleanup(engine.close)
        return engine

    def test_frame(self):
        engine = self.start_child()
        hidden, control, logits = engine.frame([2, 1], [[0.5, -1], [2, 3]])
        self.assertEqual((hidden.tolist(), control.tolist(), logits.tolist()), ([1, 2], [3, 4], [2, 3, 4, 5]))
        self.assertEqual(engine.position, 2)
        with patch.object(engine, "_write") as write, self.assertRaises(ContextFull):
            engine.frame([0, 0])
        write.assert_not_called()
        self.assertEqual(engine.position, 2)
        self.assertIsNone(engine.frame([1], want_logits=False)[2])
        engine.reset()
        self.assertEqual(engine.position, 0)
        engine.close()
        self.assertEqual(engine.proc.returncode, 0)
        self.assertTrue(engine.proc.stdin.closed and engine.proc.stdout.closed)

    def test_kill_closes_pipes(self):
        engine = self.start_child()
        engine.kill()
        self.assertTrue(engine.proc.stdin.closed and engine.proc.stdout.closed)

    def test_invalid_token_rank(self):
        engine = self.start_child()
        for tokens in (2, [[1, 2]], [[1], [2]]):
            with self.subTest(tokens=tokens), patch.object(engine, "_write") as write:
                with self.assertRaisesRegex(ValueError, "one-dimensional"):
                    engine.frame(tokens)
                write.assert_not_called()
        self.assertEqual(engine.position, 0)
        engine.frame([1])

    def test_refusal(self):
        engine = self.start_child()
        engine.frame([1])
        with self.assertRaisesRegex(EngineError, "refused"):
            engine.frame([-1])
        self.assertTrue(engine.alive)
        self.assertEqual(engine.position, 0)
        engine.frame([1, 2, 3])

    def test_lost_child(self):
        engine = self.start_child("exit")
        with self.assertRaises(EngineError):
            engine.frame([1])
        self.assertFalse(engine.alive)

    def test_stalled_greeting(self):
        with patch.object(BasaltEngine, "LOAD_TIMEOUT", 0.2), self.assertRaisesRegex(EngineError, "deadline"):
            self.start_child("greeting")

    def test_stalled_operations(self):
        for mode, tokens in (("reset", []), ("frame", [1]), ("frame", [1, 2])):
            with self.subTest(mode=mode, tokens=tokens):
                engine = self.start_child(mode)
                engine.FRAME_TIMEOUT = engine.LOAD_TIMEOUT = 0.2
                with self.assertRaisesRegex(EngineError, "deadline"):
                    if tokens:
                        engine.frame(tokens)
                    else:
                        engine.reset()
                self.assertFalse(engine.alive)
                self.assertIsNotNone(engine.proc.poll())
