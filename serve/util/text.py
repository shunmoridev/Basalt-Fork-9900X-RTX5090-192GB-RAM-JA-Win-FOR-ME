"""Tokenizer helpers: the byte tokenizer used without a model, streaming detokenizing and stop strings."""
from __future__ import annotations

import codecs


IM_END = "<|im_end|>"


class ByteTokenizer:
    """Tiny stand-in tokenizer for tests without the pack: one id per UTF-8 byte, specials as ids >= 256."""
    SPECIALS = ["<|im_start|>", "<|im_end|>", "<|endoftext|>", "<|vision_start|>", "<|image_pad|>", "<|vision_end|>",
                "<|video_pad|>"]

    ALWAYS = ()                                     # specials matched without parse_special

    @property
    def control_tokens(self):
        return [s for s in self.SPECIALS if s not in self.ALWAYS]

    def encode(self, text, parse_special=False, plain=(), cuts=()):
        # one id per byte: a cut changes nothing
        out, i = [], 0
        while i < len(text):
            for k, s in enumerate(self.SPECIALS):
                if (parse_special or s in self.ALWAYS) and text.startswith(s, i) and not any(
                        a <= i < b for a, b in plain):
                    out.append(256 + k)
                    i += len(s)
                    break
            else:
                out.extend(text[i].encode("utf-8"))
                i += 1
        return out

    def decode(self, ids, errors="replace"):
        raw = bytearray()
        for t in ids:
            raw += self.SPECIALS[t - 256].encode() if t >= 256 else bytes([t])
        return raw.decode("utf-8", errors=errors)


def control_literals(tok) -> list[str]:
    """The tokenizer's control tokens: the special literals it reads as tokens only when asked to parse them."""
    named = getattr(tok, "control_tokens", None)
    if named is not None:
        return list(named)
    return [s for s in getattr(tok, "special_tokens", ()) if s and
            tok.encode(s, parse_special=False) != tok.encode(s, parse_special=True)]


class Detokenizer:
    """Constant-time incremental decode: token bytes go through an incremental UTF-8 decoder that holds a split
    multi-byte character. A tokenizer without `token_bytes` re-decodes instead. `marks` ({id: text}): control tokens
    written as a mark of their own, so a parser tells the token from ordinary text that spells it."""

    def __init__(self, tok, marks=None):
        self.tok, self.ids, self.sent = tok, [], 0
        self.marks = marks or {}
        self.inc = codecs.getincrementaldecoder("utf-8")(errors="replace") if hasattr(tok, "token_bytes") else None

    def pending(self) -> bool:
        """A character is split across the tokens so far: its first bytes are held."""
        if self.inc is not None:
            return bool(self.inc.getstate()[0])
        return self.tok.decode(self.ids).endswith("\ufffd")

    def push(self, t: int) -> str:
        mark = self.marks.get(t)
        if mark is not None:                # a split character before it is cut there
            if self.inc is not None:
                return self.inc.decode(b"", final=True) + mark
            held = self.tok.decode(self.ids)[self.sent:]
            self.ids, self.sent = [], 0
            return held + mark
        if self.inc is not None:
            return self.inc.decode(self.tok.token_bytes(t))
        self.ids.append(t)
        text = self.tok.decode(self.ids)
        if text.endswith("�"):
            return ""
        delta, self.sent = text[self.sent:], len(text)
        return delta


OPENAI_MAX_STOP = 4                                  # OpenAI's `stop` limit


def stop_strings(req: dict) -> list[str]:
    """The request's stop strings (OpenAI `stop` or Anthropic `stop_sequences`), empties dropped; ValueError if bad."""
    req = req or {}
    if req.get("stop") is not None:
        stop = req["stop"]
        stop = [stop] if isinstance(stop, str) else stop
        if not isinstance(stop, list) or not all(isinstance(x, str) for x in stop):
            raise ValueError("stop must be a string or a list of strings")
        if len(stop) > OPENAI_MAX_STOP:
            raise ValueError(f"stop takes at most {OPENAI_MAX_STOP} strings")
    elif req.get("stop_sequences") is not None:
        stop = req["stop_sequences"]
        if not isinstance(stop, list) or not all(isinstance(x, str) for x in stop):
            raise ValueError("stop_sequences must be a list of strings")
    else:
        return []
    return [x for x in stop if x]


def latest_user_text(messages) -> str:
    for message in reversed(messages or []):
        if message.get("role") == "user":
            content = message.get("content")
            if isinstance(content, str):
                return content
            return "".join(part["text"] for part in content or [] if isinstance(part, dict)
                           and part.get("type") in ("text", "input_text") and isinstance(part.get("text"), str))
    return ""


def repeated_tail(tail: str, requested: str) -> bool:
    if len(tail) < 24:
        return False
    char = tail[-1]
    if not char.isspace() and tail.endswith(char * 200) and char * 20 not in requested:
        return True
    limit = min(2000, len(tail) // 3)
    if tail.find(tail[-8:], len(tail) - limit - 8, len(tail) - 8) < 0:
        return False
    reverse = tail[::-1]
    first = None
    for distinct, char in enumerate(reverse[:limit], 1):
        if not char.isspace():
            if first is not None and first != char:
                break
            first = char
    else:
        return False

    # Z[p] on the reversed tail covers two periods exactly when the suffix contains three copies.
    z = [0] * (limit + 1)
    left = right = 0
    period = 0
    for p in range(1, limit + 1):
        match = min(right - p, z[p - left]) if p < right else 0
        while p + match < len(reverse) and reverse[match] == reverse[p + match]:
            match += 1
        z[p] = match
        if p + match > right:
            left, right = p, p + match
        if p >= max(8, distinct) and match >= 2 * p:
            period = p
    if not period:
        return False
    if not requested:
        return True
    unit = tail[-period:]
    # Multiples of a requested unit describe the same loop.
    size = (unit + unit).find(unit, 1)
    word = unit[:size]
    if size >= 8:
        return word.strip() not in requested
    # A short requested word qualifies through a multiple, possibly mid-word at this check.
    return all((word[i:] + word[:i]).strip() not in requested for i in range(size))


class LoopMatcher:
    def __init__(self, requested: str):
        self.requested = requested
        self.tail = ""
        self.pending = []
        self.count = 0
        self.interval = 24

    def push(self, text: str) -> bool:
        if not text:
            return False
        self.pending.append(text[-8000:])
        self.count += len(text)
        if self.count < self.interval:
            return False
        self.tail = (self.tail + "".join(self.pending))[-8000:]
        self.pending.clear()
        self.count = 0
        self.interval = 64
        return repeated_tail(self.tail, self.requested)


class StopMatcher:
    """Cuts text at the first stop string, holding back only a tail that could start one."""

    def __init__(self, stops: list[str], loop: LoopMatcher | None = None):
        self.stops, self.held, self.hit = stops, "", None
        self.loop = loop
        self.finish = None

    def observe(self, text: str):
        if self.loop and self.loop.push(text):
            self.finish = "loop"

    def push(self, text: str) -> str:
        """Return the text safe to send; after a match self.hit is the stop string and nothing more comes."""
        if self.finish is not None:
            return ""
        buf = self.held + text
        first = None
        for s in self.stops:
            i = buf.find(s)
            if i >= 0 and (first is None or i < first[0]):
                first = (i, s)
        if first is not None:
            self.held, self.hit = "", first[1]
            self.finish = "stop"
            return buf[:first[0]]
        self.observe(text)
        if not self.stops or self.finish:
            self.held = ""
            return buf
        keep = 0                                      # longest end of buf that starts a stop string
        for s in self.stops:
            for k in range(min(len(s) - 1, len(buf)), keep, -1):
                if buf.endswith(s[:k]):
                    keep = k
                    break
        self.held = buf[len(buf) - keep:] if keep else ""
        return buf[:len(buf) - keep]

    def flush(self) -> str:
        held, self.held = self.held, ""
        return held
