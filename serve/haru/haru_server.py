"""Haru-122B-A10B's full-duplex speech server: the official web client and protocol (haru.server.DemoServer) with the
backbone in a basalt-haru process and the codec, projectors and MeanFlow head in this process (on the GPU by default).

    python serve/haru/haru_server.py --pack Haru-NVFP4.basalt --audio-weights RELEASE --release-dir RELEASE

--release-dir is the release's directory (config.json, tokenizer.json). HARU_SRC names the official Haru package
directory (github.com/higurashi-ai/Haru, haru/) when it is not installed. See docs/models/haru.md.

Derived from Haru (Apache-2.0, see THIRD_PARTY_LICENSES): Conversation is haru/session.py's session loop changed to
step the backbone in basalt-haru.
"""
import os
import sys

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(HERE)))
sys.path.insert(0, HERE)
if os.environ.get("HARU_SRC"):
    sys.path.insert(0, os.environ["HARU_SRC"])

import argparse
import asyncio
import io
import logging
import math
import statistics
import subprocess
import uuid
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Lock
from time import perf_counter

import aiohttp
import numpy as np
import sphn
import torch
from aiohttp import web
from tokenizers import Tokenizer
from haru.audio import trim_silence
from haru.backends import SessionSettings
from haru.config import HaruConfig
from haru.sampling import DryConfig, DryState, StreamDetokenizer, sample_token
from haru.server import (CLIENT_SILENCE_SECONDS, FRAME_SAMPLES, KIND_AUDIO, KIND_HANDSHAKE, KIND_PING, KIND_TEXT,
                         MAX_STORED, PING_SECONDS, REFERENCE_MAX_SECONDS, REFERENCE_MIN_SECONDS, SAMPLE_RATE,
                         DemoServer, FrameBuffer, ServerOptions, _error, decode_message, encode_message)
from haru.session import Frame

from serve.haru.engine import BasaltEngine, BasaltSlot, DummySlot, EngineSlot
from fake_audio import FakeAudio


class Conversation:
    def __init__(self, backend, slot: EngineSlot, audio, settings: SessionSettings):
        self.backend, self.slot, self.audio, self.settings = backend, slot, audio, settings
        cfg = backend.config
        silent = {cfg.pad_token_id, cfg.eop_token_id}
        self.banned = sorted(silent | {cfg.eos_token_id})
        self.dry = DryState(DryConfig(), set(self.banned))
        self.text = StreamDetokenizer(backend.tokenizer, silent)
        if isinstance(audio, FakeAudio):
            self.generator = torch.Generator(device="cpu")
            if settings.seed is None:
                self.generator.seed()
            else:
                self.generator.manual_seed(settings.seed)
        else:
            self.generator = audio.generator  # official sampling order shares audio and text RNG
        self.index = 0
        self.times = []
        self.closed = False

    async def start(self):
        try:
            return await self.backend.run(self._start)
        except BaseException:
            await self.close()
            raise

    @torch.inference_mode()
    def _start(self):
        started = perf_counter()
        s = self.settings
        prompt = self.audio.build_prompt(self.backend.tokenizer, s.system_prompt, s.reference, s.speak_first)

        tokens = prompt.tokens.tolist()
        model_mask, user_mask = torch.stack((prompt.model_mask, prompt.user_mask)).cpu()
        if isinstance(self.audio, FakeAudio):
            extras = [self.audio.audio_embedding(m if hm else None, u if hu else None) if hm or hu else None
                      for m, u, hm, hu in zip(prompt.model_latents, prompt.user_latents, model_mask, user_mask)]
        else:
            audio_rows = iter(self.audio.prompt_embeddings(prompt, model_mask, user_mask))
            extras = [next(audio_rows) if active else None for active in (model_mask | user_mask).tolist()]
        del prompt
        if torch.cuda.is_available():   # Release cached voice-encoding blocks for the backbone.
            torch.cuda.empty_cache()
        hidden = self.slot.prefill(zip(tokens, extras))
        return self._emit(hidden, started)

    async def step(self, user_audio):
        return await self.backend.run(self._step, user_audio)

    @torch.inference_mode()
    def _step(self, pcm):
        started = perf_counter()
        if pcm.shape != (self.backend.config.frame_samples,):
            raise ValueError("expected one mono PCM frame")
        user = self.audio.encode_user(pcm)
        extra = self.audio.audio_embedding(self.latent, user)
        return self._emit(self.slot.step(self.token, extra), started)

    def _emit(self, hidden, started):
        settings = self.settings
        logits = self.slot.logits(hidden).to(self.generator.device)
        self.dry.apply(logits)  # PAD/EOP are exempt and already contain the FP32 results
        if self.index == 0 and settings.speak_first:
            logits[self.banned] = -torch.inf
        self.token = int(sample_token(logits[None], settings.temperature, settings.top_k, settings.top_p, self.generator))
        self.dry.update(self.token)
        text = self.text.push(self.token)
        self.latent = self.audio.head_sample(hidden, settings.guidance_scale)
        pcm = self.audio.decode(self.latent).numpy()
        frame = Frame(pcm, self.token, text, self.index, perf_counter() - started)
        self.index += 1
        if frame.index == 0:
            logging.getLogger("haru.basalt").info("frame 0: prompt and first output %.1f ms", frame.seconds * 1000)
        else:
            self.times.append(frame.seconds * 1000)
            if len(self.times) == 75:   # 75 frames span 10 s at 133 ms per frame.
                self._log_times()
        # Each subsequent frame needs one backbone position.
        remaining = getattr(self.slot, "remaining", None)
        frame.done = self.index >= settings.max_frames or (remaining is not None and remaining < 1)
        return frame

    def _log_times(self):
        if self.times:
            times = sorted(self.times)
            logging.getLogger("haru.basalt").info(
                "frames %d-%d: step ms median %.1f p95 %.1f max %.1f",
                self.index - len(times), self.index - 1, statistics.median(times),
                times[math.ceil(0.95 * len(times)) - 1], times[-1])
            self.times.clear()

    async def close(self):
        if not self.closed:
            self.closed = True
            await self.backend.run(self.slot.close)
            self._log_times()


class Backend:
    """release_dir requires config.json and tokenizer.json. Omitting audio_weights selects FakeAudio, omitting pack selects DummySlot."""

    DEFAULT_VRAM_RESERVE_MIB = 6144

    def __init__(self, release_dir, audio_weights=None, pack=None, engine_bin=None, device="cuda", max_context=8192,
                 vram_reserve_mib=DEFAULT_VRAM_RESERVE_MIB, slot_factory=None):
        self.release_dir = Path(release_dir)
        self.audio_weights, self.pack, self.engine_bin = audio_weights, pack, engine_bin
        self.fake_audio = audio_weights is None
        self.device, self.max_context, self.vram_reserve_mib = device, max_context, vram_reserve_mib
        self.slot_factory = slot_factory
        self.engine = None
        self.spawned = None
        self.stopping = False
        self.spawn_lock = Lock()
        self.real_audio = None
        self.tokenizer = None
        self.worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="haru")

    async def run(self, fn, *args):
        return await asyncio.get_running_loop().run_in_executor(self.worker, fn, *args)

    def _register(self, engine):
        with self.spawn_lock:
            if not self.stopping:
                self.spawned = engine
                return
        engine.kill()
        raise RuntimeError("Haru server is stopping")

    def _load(self):
        self.config = HaruConfig.from_file(self.release_dir / "config.json")
        tokenizer = Tokenizer.from_file(str(self.release_dir / "tokenizer.json"))
        vocab = self.config.lm["vocab_size"]
        if (self.config.hidden_size <= 0 or tokenizer.get_vocab_size() > vocab
                or any(i is None or not 0 <= i < vocab for i in
                       (self.config.pad_token_id, self.config.eop_token_id, self.config.eos_token_id))):
            raise ValueError("invalid Haru vocabulary or hidden size")
        engine = None
        audio = None
        try:
            if self.pack is not None:   # Before the audio side: the backbone sizes its VRAM tier from what is free then.
                engine = BasaltEngine(self.engine_bin, self.pack, self.max_context, self.vram_reserve_mib,
                                      on_spawn=self._register)
                if (engine.hidden_size, engine.vocab, engine.pad, engine.eop) != (
                        self.config.hidden_size, vocab, self.config.pad_token_id, self.config.eop_token_id):
                    raise RuntimeError("the pack does not match the release's config.json")
            if not self.fake_audio:
                import haru_audio
                audio = haru_audio.load(self.audio_weights, self.release_dir / "config.json", device=self.device)
        except BaseException:
            if engine is not None:
                engine.close(timeout=5)
            raise
        if engine is not None:
            self.engine = engine
            self.slot_factory = lambda config, tokenizer: BasaltSlot(engine)
        elif self.slot_factory is None:
            self.slot_factory = DummySlot
        self.real_audio = audio
        self.tokenizer = tokenizer

    async def load(self):
        await self.run(self._load)

    def ready(self):
        """A lost backbone stays unavailable."""
        return not self.stopping and self.tokenizer is not None and (self.engine is None or self.engine.alive)

    def _open(self, settings):
        audio = FakeAudio(self.config) if self.fake_audio else self.real_audio.new_session(settings.seed)
        return Conversation(self, self.slot_factory(self.config, self.tokenizer), audio, settings)

    async def open(self, settings):
        return await self.run(self._open, settings)

    def stop(self):
        with self.spawn_lock:
            self.stopping = True
            engine = self.spawned
        if engine is not None:
            engine.kill()

    def shutdown(self):
        self.stop()
        self.worker.shutdown(wait=True, cancel_futures=True)
        if self.spawned is not None:
            self.spawned.close()
        self.real_audio = None


# One second absorbs short network bursts while keeping replies within a conversational pause.
MAX_MIC_AGE_SECONDS = 1.0

# Allow a reference-length margin for silence trimming before applying the stored voice limit.
MAX_REFERENCE_SAMPLES = int(2 * REFERENCE_MAX_SECONDS * SAMPLE_RATE)


class ReferenceTooLong(ValueError):
    pass


def decode_reference(body):
    import soundfile as sf
    from scipy.signal import resample_poly

    try:
        source = sf.SoundFile(io.BytesIO(body))
    except sf.LibsndfileError:
        source = None
    if source is not None:
        with source:
            rate = source.samplerate
            if source.frames * SAMPLE_RATE > MAX_REFERENCE_SAMPLES * rate:
                raise ReferenceTooLong
            if (source.frames + 1) * source.channels <= MAX_REFERENCE_SAMPLES + 1:
                pcm = source.read(source.frames + 1, dtype="float32", always_2d=True).mean(axis=1)
                if len(pcm) * SAMPLE_RATE > MAX_REFERENCE_SAMPLES * rate:
                    raise ReferenceTooLong
                if rate != SAMPLE_RATE and pcm.size:
                    divisor = math.gcd(rate, SAMPLE_RATE)
                    pcm = resample_poly(pcm, SAMPLE_RATE // divisor, rate // divisor)
                return pcm

    # Bound the normalized decoder output even for containers without a reliable duration.
    result = subprocess.run(
        ["ffmpeg", "-nostdin", "-loglevel", "error", "-protocol_whitelist", "cache,pipe",
         "-read_ahead_limit", "-1", "-i", "cache:pipe:0",
         "-map", "0:a:0", "-af", f"aresample={SAMPLE_RATE},atrim=end_sample={MAX_REFERENCE_SAMPLES + 1}",
         "-ac", "1", "-f", "s16le", "pipe:1"],
        input=body, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, check=True, timeout=60)
    pcm = np.frombuffer(result.stdout, dtype="<i2")
    if pcm.size > MAX_REFERENCE_SAMPLES:
        raise ReferenceTooLong
    return pcm.astype(np.float32) / 32768.0


class HaruServer(DemoServer):
    async def handle_reference_upload(self, request):
        body = await request.read()
        if not body:
            return _error(400, "empty_upload", "The upload is empty.")
        try:
            audio = await asyncio.to_thread(decode_reference, body)
        except ReferenceTooLong:
            return _error(413, "audio_too_long", "The decoded reference audio exceeds the sample limit.")
        except (ValueError, OSError, RuntimeError, subprocess.SubprocessError):
            return _error(400, "unreadable_audio", "The audio file could not be read.")
        audio = trim_silence(audio)
        seconds = len(audio) / SAMPLE_RATE
        if seconds < REFERENCE_MIN_SECONDS:
            return _error(400, "audio_too_short",
                          f"The audio has only {seconds:.1f} s of speech; at least {REFERENCE_MIN_SECONDS:g} s is needed.",
                          seconds=round(seconds, 1), min_seconds=REFERENCE_MIN_SECONDS)
        limit = int(REFERENCE_MAX_SECONDS * SAMPLE_RATE)
        trimmed = len(audio) > limit
        audio = audio[-limit:]  # of a longer clip, the end is used
        reference_id = uuid.uuid4().hex
        self.references[reference_id] = audio
        while len(self.references) > MAX_STORED:
            self.references.popitem(last=False)
        return web.json_response({"id": reference_id, "seconds": round(len(audio) / SAMPLE_RATE, 2), "trimmed": trimmed})

    async def _converse(self, ws, conversation, first):
        writer = sphn.OpusStreamWriter(SAMPLE_RATE)

        async def send(frame):
            pages = writer.append_pcm(frame.audio)
            if pages:
                await ws.send_bytes(encode_message(KIND_AUDIO, pages))
            if frame.text:
                await ws.send_bytes(encode_message(KIND_TEXT, frame.text.encode()))

        await ws.send_bytes(encode_message(KIND_HANDSHAKE))
        await send(first)
        if first.done:
            return 0

        loop = asyncio.get_running_loop()
        microphone = deque()
        available = asyncio.Event()

        async def receive():
            reader = sphn.OpusStreamReader(SAMPLE_RATE)
            buffer = FrameBuffer()
            partial = 0
            oldest = 0.0
            try:
                async for message in ws:
                    received = loop.time()
                    if message.type != aiohttp.WSMsgType.BINARY:
                        continue
                    kind, payload = decode_message(message.data)
                    if kind != KIND_AUDIO or not payload:
                        continue
                    pcm = reader.append_bytes(payload)
                    if pcm is None or not pcm.size:
                        continue
                    if partial and received - oldest > MAX_MIC_AGE_SECONDS:
                        buffer = FrameBuffer()
                        partial = 0
                    if not partial:
                        oldest = received
                    while microphone and received - microphone[0][0] > MAX_MIC_AGE_SECONDS:
                        microphone.popleft()
                    for user_frame in buffer.push(pcm):
                        microphone.append((oldest, user_frame))
                        available.set()
                        oldest = received
                    partial = (partial + pcm.size) % FRAME_SAMPLES
            finally:
                available.set()

        async def ping():
            while not ws.closed:
                await asyncio.sleep(PING_SECONDS)
                await ws.send_bytes(encode_message(KIND_PING))

        receiver = asyncio.create_task(receive())
        pinger = asyncio.create_task(ping())
        frames = 0
        try:
            while not ws.closed:
                async with asyncio.timeout(CLIENT_SILENCE_SECONDS):
                    while True:
                        if not microphone:
                            if receiver.done():
                                await receiver
                                return frames
                            available.clear()
                            await available.wait()
                            continue
                        received, pcm = microphone.popleft()
                        if loop.time() - received <= MAX_MIC_AGE_SECONDS:
                            break
                frame = await conversation.step(pcm)
                frames += 1
                await send(frame)
                if frame.done:
                    break
        finally:
            receiver.cancel()
            pinger.cancel()
            await asyncio.gather(receiver, pinger, return_exceptions=True)
        return frames


def application(backend, **options):
    if backend.pack is not None and options.get("max_sessions", 1) != 1:
        raise ValueError("a basalt-haru backbone holds one conversation: max_sessions must be 1")
    app = HaruServer(backend, ServerOptions(webrtc="off", **options)).build_app()

    async def stop_child(_app):
        await asyncio.to_thread(backend.stop)

    async def stop_worker(_app):
        await asyncio.get_running_loop().run_in_executor(None, backend.shutdown)

    app.on_shutdown.append(stop_child)
    app.on_cleanup.append(stop_worker)
    return app


if __name__ == "__main__":
    here = Path(HERE)
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--release-dir", required=True, help="the release's config.json and tokenizer.json")
    parser.add_argument("--pack", help="the Haru .basalt pack (omit for a dummy backbone)")
    parser.add_argument("--audio-weights", help="indexed release directory or audio-only safetensors file (omit for fake audio)")
    parser.add_argument("--engine-bin", default=str(here.parent.parent / "bin" / ("basalt-haru.exe" if os.name == "nt" else "basalt-haru")))
    parser.add_argument("--device", default="cuda", help="the audio side's device (cuda or cpu)")
    parser.add_argument("--max-context", type=int, default=8192, help="positions of one conversation (7.5 a second)")
    parser.add_argument("--vram-reserve-mib", type=int, default=Backend.DEFAULT_VRAM_RESERVE_MIB, help="VRAM the backbone leaves for the audio side")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8998)
    parser.add_argument("--seed", type=int)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)
    torch.set_num_threads(4)
    backend = Backend(args.release_dir, args.audio_weights, args.pack, args.engine_bin, args.device, args.max_context,
                      args.vram_reserve_mib)
    web.run_app(application(backend, seed=args.seed), host=args.host, port=args.port)
