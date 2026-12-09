"""Haru-122B-A10B's full-duplex speech server: the official web client and protocol (haru.server.DemoServer) with the
backbone in a basalt-haru process and the codec, projectors and MeanFlow head in this process (on the GPU by default).

    python serve/haru/haru_server.py --pack Haru-NVFP4.basalt --audio-weights haru-audio-parts.safetensors         --release-dir Haru-122B-A10B-Preview-NVFP4 [--engine-bin bin/basalt-haru] [--port 8998]

--release-dir is the release's directory (config.json, tokenizer.json). HARU_SRC names the official Haru package
directory (github.com/higurashi-ai/Haru, haru/) when it is not installed. See docs/models/haru.md.
"""
import os
import sys

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
if os.environ.get("HARU_SRC"):
    sys.path.insert(0, os.environ["HARU_SRC"])

import argparse
import asyncio
import logging
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import perf_counter

import torch
from aiohttp import web
from tokenizers import Tokenizer
from haru.backends import SessionSettings
from haru.config import HaruConfig
from haru.sampling import DryConfig, DryState, StreamDetokenizer, sample_token
from haru.server import DemoServer, ServerOptions
from haru.session import Frame

from engine import BasaltEngine, BasaltSlot, DummySlot, EngineSlot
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

        def rows():
            for token, model, user, has_model, has_user in zip(
                prompt.tokens, prompt.model_latents, prompt.user_latents, prompt.model_mask, prompt.user_mask
            ):
                extra = None
                if has_model or has_user:
                    extra = self.audio.audio_embedding(model if has_model else None, user if has_user else None)
                yield int(token), extra

        hidden = self.slot.prefill(rows())
        if torch.cuda.is_available():   # the voice reference's encode leaves large cached blocks; the backbone shares the card
            torch.cuda.empty_cache()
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
        logits = self.slot.logits(hidden).to(self.generator.device)   # sampled with the audio side's generator
        self.dry.apply(logits)  # PAD/EOP are exempt and already contain the FP32 results
        if self.index == 0 and settings.speak_first:
            logits[self.banned] = -torch.inf
        self.token = int(sample_token(logits[None], settings.temperature, settings.top_k, settings.top_p, self.generator))
        self.dry.update(self.token)
        text = self.text.push(self.token)
        self.latent = self.audio.head_sample(hidden, settings.guidance_scale)
        pcm = self.audio.decode(self.latent).numpy()
        frame = Frame(pcm, self.token, text, self.index, perf_counter() - started)
        self.times.append(frame.seconds * 1000)
        if len(self.times) == 75:   # every 10 s of conversation: the frames' own time against the 133 ms they have
            t = sorted(self.times)
            logging.getLogger("haru.basalt").info("frames %d-%d: step ms median %.1f p95 %.1f max %.1f", self.index - 74,
                                                  self.index, t[37], t[71], t[-1])
            self.times.clear()
        self.index += 1
        # each later frame takes one backbone position: stop while the context still holds the last one
        remaining = getattr(self.slot, "remaining", None)
        frame.done = self.index >= settings.max_frames or (remaining is not None and remaining < 1)
        return frame

    async def close(self):
        if not self.closed:
            self.closed = True
            await self.backend.run(self.slot.close)


class Backend:
    """`release_dir`: config.json and tokenizer.json. Without `audio_weights` the audio is FakeAudio's; without `pack`
    the backbone is DummySlot's (both for tests)."""

    def __init__(self, release_dir, audio_weights=None, pack=None, engine_bin=None, device="cuda", max_context=8192,
                 vram_reserve_mib=None, slot_factory=None):
        self.release_dir = Path(release_dir)
        self.audio_weights, self.pack, self.engine_bin = audio_weights, pack, engine_bin
        self.fake_audio = audio_weights is None
        self.device, self.max_context, self.vram_reserve_mib = device, max_context, vram_reserve_mib
        self.slot_factory = slot_factory
        self.engine = None
        self.spawned = None   # the engine from its process start, also while it loads (shutdown kills it from there)
        self.tokenizer = None
        self.worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="haru")

    async def run(self, fn, *args):
        return await asyncio.get_running_loop().run_in_executor(self.worker, fn, *args)

    def _load(self):
        self.config = HaruConfig.from_file(self.release_dir / "config.json")
        engine = None
        try:
            if self.pack is not None:   # the backbone first: it sizes its VRAM tier around what the audio side leaves
                engine = BasaltEngine(self.engine_bin, self.pack, self.max_context, self.vram_reserve_mib,
                                      on_spawn=lambda e: setattr(self, "spawned", e))
                if (engine.hidden_size, engine.vocab) != (self.config.hidden_size, self.config.lm["vocab_size"]) or                         (engine.pad, engine.eop) != (self.config.pad_token_id, self.config.eop_token_id):
                    raise RuntimeError("the pack does not match the release's config.json")
            if not self.fake_audio:
                import haru_audio
                self.real_audio = haru_audio.load(self.audio_weights, self.release_dir / "config.json", device=self.device)
            tokenizer = Tokenizer.from_file(str(self.release_dir / "tokenizer.json"))
        except BaseException:
            if engine is not None or self.spawned is not None:   # a failed load gives the card and the pinned RAM back
                (engine or self.spawned).close(timeout=5)
            raise
        if engine is not None:
            self.engine = engine
            self.slot_factory = lambda config, tokenizer: BasaltSlot(engine)
        elif self.slot_factory is None:
            self.slot_factory = DummySlot
        self.tokenizer = tokenizer

    async def load(self):
        await self.run(self._load)

    def ready(self):
        """Loaded, and the backbone process (when there is one) still serving: a lost one does not come back."""
        return self.tokenizer is not None and (self.engine is None or self.engine.alive)

    def _open(self, settings):
        audio = FakeAudio(self.config) if self.fake_audio else self.real_audio.new_session(settings.seed)
        return Conversation(self, self.slot_factory(self.config, self.tokenizer), audio, settings)

    async def open(self, settings):
        return await self.run(self._open, settings)

    def shutdown(self):
        """Ends the backbone process first, so a worker blocked on its reply (a frame or the load) returns, then joins
        the worker."""
        engine = self.engine or self.spawned
        if engine is not None:
            engine.kill()
        self.worker.shutdown(wait=True, cancel_futures=True)


def application(backend, **options):
    if backend.pack is not None and options.get("max_sessions", 1) != 1:
        raise ValueError("a basalt-haru backbone holds one conversation: max_sessions must be 1")
    app = DemoServer(backend, ServerOptions(webrtc="off", **options)).build_app()

    async def stop_worker(_app):
        await asyncio.get_running_loop().run_in_executor(None, backend.shutdown)

    app.on_cleanup.append(stop_worker)
    return app


if __name__ == "__main__":
    here = Path(HERE)
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--release-dir", required=True, help="the release's config.json and tokenizer.json")
    parser.add_argument("--pack", help="the Haru .basalt pack (omit for a dummy backbone)")
    parser.add_argument("--audio-weights", help="safetensors with codec.*, head.*, *_audio_proj.*, latent_* (omit for fake audio)")
    parser.add_argument("--engine-bin", default=str(here.parent.parent / "bin" / ("basalt-haru.exe" if os.name == "nt" else "basalt-haru")))
    parser.add_argument("--device", default="cuda", help="the audio side's device (cuda or cpu)")
    parser.add_argument("--max-context", type=int, default=8192, help="positions of one conversation (7.5 a second)")
    parser.add_argument("--vram-reserve-mib", type=int, default=6144, help="VRAM the backbone leaves for the audio side")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8998)
    parser.add_argument("--seed", type=int)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)
    torch.set_num_threads(4)
    backend = Backend(args.release_dir, args.audio_weights, args.pack, args.engine_bin, args.device, args.max_context,
                      args.vram_reserve_mib)
    web.run_app(application(backend, seed=args.seed), host=args.host, port=args.port)
