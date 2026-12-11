"""Set HARU_RELEASE_DIR to the directory containing config.json and tokenizer.json to enable protocol tests.
Real frames also require HARU_PACK, HARU_AUDIO_WEIGHTS and basalt-haru (HARU_ENGINE_BIN or bin/)."""
import asyncio
import io
import json
import os
import shutil
import sys
import wave
from collections import defaultdict
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
if os.environ.get("HARU_SRC"):
    sys.path.insert(0, os.environ["HARU_SRC"])
pytest.importorskip("haru")
sphn = pytest.importorskip("sphn")
RELEASE = os.environ.get("HARU_RELEASE_DIR")
if not RELEASE:
    pytest.skip("HARU_RELEASE_DIR is not set", allow_module_level=True)

import aiohttp
import numpy as np
from aiohttp.test_utils import TestServer

from haru_server import Backend, Conversation, DummySlot, FakeAudio, SessionSettings, application, torch

RATE = 24000
FRAME = 3200
PERIOD = FRAME / RATE


def tone(samples):
    return (0.2 * np.sin(2 * np.pi * 330 * np.arange(samples) / RATE)).astype(np.float32)


def voice():
    out = io.BytesIO()
    with wave.open(out, "wb") as wav:
        wav.setparams((1, 2, RATE, 0, "NONE", ""))
        wav.writeframes((tone(4 * RATE) * 32767).astype("<i2").tobytes())
    return out.getvalue()


def test_websocket(monkeypatch, caplog):
    caplog.set_level("INFO", logger="haru.basalt")
    torch.set_num_threads(1)
    samples = defaultdict(list)
    closed = []

    def record(cls, name):
        fn = getattr(cls, name)

        def timed(obj, *args):
            start = perf_counter()
            result = fn(obj, *args)
            samples[name].append((perf_counter() - start) * 1000)
            return result

        monkeypatch.setattr(cls, name, timed)

    for cls, names in [(FakeAudio, ["encode_user", "audio_embedding", "head_sample", "decode"]),
                       (DummySlot, ["step", "logits"]), (Conversation, ["_step"])]:
        for name in names:
            record(cls, name)
    monkeypatch.setattr(DummySlot, "close", lambda slot: closed.append(slot.position))
    asyncio.run(exercise(samples))
    assert len(closed) == 1
    assert "frame 0: prompt and first output" in caplog.text
    assert f"frames 1-{len(samples['_step'])}: step ms" in caplog.text


async def exercise(samples):
    backend = Backend(RELEASE, device="cpu")
    async with TestServer(application(backend, seed=7), host="127.0.0.1", port=0) as server:
        assert server.port != 8080
        async with aiohttp.ClientSession(server.make_url("/"), raise_for_status=True) as client:
            async with asyncio.timeout(30):
                while True:
                    async with client.get("/api/ready") as reply:
                        if (await reply.json())["ready"]:
                            break
                    await asyncio.sleep(0.05)
            async with client.post("/api/reference_audio", data=voice()) as reply:
                ref = (await reply.json())["id"]
            with patch("haru_server.MAX_REFERENCE_SAMPLES", 4 * RATE - 1):
                async with client.post("/api/reference_audio", data=voice(), raise_for_status=False) as reply:
                    assert reply.status == 413
                    assert (await reply.json())["code"] == "audio_too_long"
            async with client.post("/api/session", json={"system_prompt": "Say hello.", "reference_audio_id": ref}) as reply:
                session = (await reply.json())["id"]
            async with client.ws_connect("/api/chat", params={"session_id": session}) as ws:
                started = perf_counter()
                assert await ws.receive_bytes(timeout=3) == b"\x00"
                first = await ws.receive_bytes(timeout=3)
                assert first.startswith(b"\x01OggS")
                reader = sphn.OpusStreamReader(RATE)
                pcms = [reader.append_bytes(first[1:])]
                arrivals, triggers, words, pings = [], [], [], []
                samples.clear()  # frame zero and prompt have separate timing
                sent_pcm = tone(5 * RATE)
                writer = sphn.OpusStreamWriter(RATE)
                mirror = sphn.OpusStreamReader(RATE)
                input_samples = 0
                clock = perf_counter()

                async def send():
                    nonlocal input_samples
                    for offset in range(0, len(sent_pcm), 480):
                        await asyncio.sleep(max(0, clock + (offset + 480) / RATE - perf_counter()))
                        pages = writer.append_pcm(sent_pcm[offset:offset + 480])
                        if pages:
                            decoded = mirror.append_bytes(pages)
                            if decoded is not None:
                                before = input_samples // FRAME
                                input_samples += decoded.size
                                triggers.extend([perf_counter()] * (input_samples // FRAME - before))
                            await ws.send_bytes(b"\x01" + pages)

                async def receive():
                    while True:
                        msg = await ws.receive(timeout=2)
                        if msg.type in (aiohttp.WSMsgType.CLOSING, aiohttp.WSMsgType.CLOSED, aiohttp.WSMsgType.CLOSE):
                            return
                        assert msg.type == aiohttp.WSMsgType.BINARY
                        kind, data = msg.data[0], msg.data[1:]
                        now = perf_counter()
                        if kind == 1:
                            arrivals.append(now)
                            pcms.append(reader.append_bytes(data))
                        elif kind == 2:
                            words.append(data.decode("utf-8"))
                        else:
                            assert kind == 6 and data == b""
                            pings.append(now - started)

                async with asyncio.TaskGroup() as group:
                    group.create_task(receive())
                    await send()
                    expected = input_samples // FRAME
                    async with asyncio.timeout(2):
                        while len(arrivals) < expected:
                            await asyncio.sleep(0.01)
                    await ws.close()
                assert ws.close_code == 1000
                assert 36 <= expected <= 37 and len(arrivals) == expected
                assert len(samples["_step"]) == expected
                assert "Haru" in "".join(words) and "[error]" not in "".join(words)
                assert len(pings) == 1 and 2.7 < pings[0] < 3.5
                pcm = np.concatenate([part for part in pcms if part is not None])
                assert 0 <= (1 + expected) * FRAME - pcm.size < FRAME
                assert np.isfinite(pcm).all() and np.sqrt(np.mean(pcm**2)) > 0.01
                intervals = np.diff(arrivals)
                hz = 1 / np.mean(intervals)
                jitter = np.abs(intervals - PERIOD) * 1000
                print(f"steps={expected} decoded={pcm.size} rate={hz:.3f} Hz ping={pings[0]:.3f}s")
                print("interval ms min/p50/p95/max", np.percentile(1000 * intervals, [0, 50, 95, 100]))
                print("absolute jitter ms p50/p95/max", np.percentile(jitter, [50, 95, 100]))
                turnaround = (np.array(arrivals) - triggers) * 1000
                print("frame-completing uplink to downlink ms mean/p95", turnaround.mean(), np.percentile(turnaround, 95))
                for name, times in samples.items():
                    print(name, "ms mean/p95", np.mean(times), np.percentile(times, 95))
                assert 7.1 < hz < 7.9
                assert np.percentile(jitter, 95) < 85


def test_prompt_fills_context(monkeypatch):
    monkeypatch.setattr(DummySlot, "remaining", 0, raising=False)

    async def run():
        backend = Backend(RELEASE, device="cpu")
        async with TestServer(application(backend, seed=7)) as server:
            async with aiohttp.ClientSession(server.make_url("/"), raise_for_status=True) as client:
                async with asyncio.timeout(15):
                    while not backend.ready():
                        await asyncio.sleep(0.02)
                    async with client.post("/api/reference_audio", data=voice()) as reply:
                        ref = (await reply.json())["id"]
                    async with client.post("/api/session", json={"reference_audio_id": ref, "system_prompt": "Hello"}) as reply:
                        session = (await reply.json())["id"]
                    async with client.ws_connect("/api/chat", params={"session_id": session}) as ws:
                        assert await ws.receive_bytes() == b"\x00"
                        assert (await ws.receive_bytes()).startswith(b"\x01OggS")
                        async for message in ws:
                            assert message.type == aiohttp.WSMsgType.BINARY
                            assert message.data.startswith(b"\x02") and b"[error]" not in message.data
                        assert ws.close_code == 1000

    asyncio.run(run())


def test_stale_microphone_frames(monkeypatch):
    import haru_server

    async def run():
        incoming = asyncio.Queue()
        entered = asyncio.Event()
        release = asyncio.Event()
        decoded = asyncio.Event()
        seen = []

        class Socket:
            closed = False
            send_bytes = AsyncMock()

            def __aiter__(self):
                return self

            async def __anext__(self):
                return await incoming.get()

        def decode(payload):
            value = payload[0]
            if value == 2:
                decoded.set()
            return np.full(FRAME, value, dtype=np.float32)

        async def step(pcm):
            seen.append(int(pcm[0]))
            if len(seen) == 1:
                entered.set()
                await release.wait()
            return SimpleNamespace(audio=tone(FRAME), text="", done=len(seen) == 2)

        def put(value):
            incoming.put_nowait(SimpleNamespace(type=aiohttp.WSMsgType.BINARY, data=bytes([1, value])))

        monkeypatch.setattr(haru_server, "MAX_MIC_AGE_SECONDS", 0.2)
        monkeypatch.setattr(sphn, "OpusStreamReader", lambda rate: SimpleNamespace(append_bytes=decode))
        first = SimpleNamespace(audio=tone(FRAME), text="", done=False)
        async with asyncio.timeout(3):
            task = asyncio.create_task(haru_server.HaruServer._converse(None, Socket(), SimpleNamespace(step=step), first))
            put(1)
            await entered.wait()
            put(2)
            await decoded.wait()
            await asyncio.sleep(0.25)
            put(3)
            release.set()
            assert await task == 2
        assert seen == [1, 3]

    asyncio.run(run())


@pytest.mark.parametrize("fallback", [False, True])
def test_decoded_reference_limit(monkeypatch, fallback):
    import haru_server
    import soundfile as sf

    samples = np.zeros(8193, dtype=np.float32)
    monkeypatch.setattr(haru_server, "MAX_REFERENCE_SAMPLES", samples.size - 1)
    if fallback and not shutil.which("ffmpeg"):
        pytest.skip("ffmpeg unavailable")
    for count in (samples.size - 1, samples.size):
        stream = io.BytesIO()
        sf.write(stream, samples[:count], RATE, format="FLAC")
        data = stream.getvalue()
        assert len(data) < count
        with monkeypatch.context() as context:
            if fallback:
                context.setattr(sf, "SoundFile", Mock(side_effect=sf.LibsndfileError(1)))
            if count == samples.size:
                with pytest.raises(haru_server.ReferenceTooLong):
                    haru_server.decode_reference(data)
            else:
                assert haru_server.decode_reference(data).size == count


def test_incomplete_microphone_frames_release_slot(monkeypatch):
    import haru_server

    torch.set_num_threads(1)
    monkeypatch.setattr(haru_server, "CLIENT_SILENCE_SECONDS", 0.25)

    async def run():
        backend = Backend(RELEASE, device="cpu")
        async with TestServer(application(backend, seed=7)) as server:
            async with aiohttp.ClientSession(server.make_url("/"), raise_for_status=True) as client:
                async with asyncio.timeout(15):
                    while not backend.ready():
                        await asyncio.sleep(0.02)
                    async with client.post("/api/reference_audio", data=voice()) as reply:
                        ref = (await reply.json())["id"]
                    async with client.post("/api/session", json={"system_prompt": "Hello", "reference_audio_id": ref}) as reply:
                        session = (await reply.json())["id"]
                    async with client.ws_connect("/api/chat", params={"session_id": session}) as first:
                        assert await first.receive_bytes() == b"\x00"
                        async with client.ws_connect("/api/chat", params={"session_id": session}) as second:
                            async def trickle():
                                while not first.closed:
                                    await first.send_bytes(b"\x01")
                                    await asyncio.sleep(0.02)

                            sender = asyncio.create_task(trickle())
                            try:
                                assert await second.receive_bytes(timeout=3) == b"\x00"
                            finally:
                                sender.cancel()
                                await asyncio.gather(sender, return_exceptions=True)

    asyncio.run(run())


def test_shutdown_before_child_registration():
    backend = Backend(RELEASE)
    assert backend.vram_reserve_mib == 6144
    child = Mock()
    try:
        backend.stop()
        with pytest.raises(RuntimeError, match="stopping"):
            backend._register(child)
        child.kill.assert_called_once_with()
    finally:
        backend.shutdown()


def test_invalid_tokenizer_before_models(tmp_path, monkeypatch):
    import haru_server

    (tmp_path / "config.json").write_bytes((Path(RELEASE) / "config.json").read_bytes())
    (tmp_path / "tokenizer.json").write_text("{")
    engine = Mock()
    monkeypatch.setattr(haru_server, "BasaltEngine", engine)
    backend = Backend(tmp_path, audio_weights="unused", pack="unused")
    try:
        with pytest.raises(Exception, match="EOF"):
            backend._load()
        engine.assert_not_called()
        assert backend.real_audio is None
        assert not backend.ready()
    finally:
        backend.shutdown()


def test_indexed_audio_weights(tmp_path, monkeypatch):
    import haru_audio
    from safetensors.torch import save_file

    class Parts(torch.nn.Module):
        def __init__(self, config):
            super().__init__()
            self.embed = haru_audio.ScalarEmbed(4)
            self.register_buffer("latent_scale", torch.zeros(()))
            self.register_buffer("latent_bias", torch.zeros(()))

    monkeypatch.setattr(haru_audio, "AudioWeights", Parts)
    monkeypatch.setattr(haru_audio, "AudioSession", lambda parts, seed: parts)
    index = {"latent_scale": "scale.safetensors", "latent_bias": "bias.safetensors",
             "lm.unused": "unopened.safetensors"}
    embed = haru_audio.ScalarEmbed(4)
    embed_state = {"embed." + name: value for name, value in embed.state_dict().items()}
    index.update(dict.fromkeys(embed_state, "embed.safetensors"))
    save_file(embed_state, tmp_path / "embed.safetensors")
    (tmp_path / "model.safetensors.index.json").write_text(json.dumps({"weight_map": index}))
    save_file({"latent_scale": torch.tensor(2.0), "lm.extra": torch.ones(1)}, tmp_path / index["latent_scale"])
    save_file({"latent_bias": torch.tensor(0.5)}, tmp_path / index["latent_bias"])
    parts = haru_audio.load(tmp_path, Path(RELEASE) / "config.json")
    torch.testing.assert_close(parts.embed.freqs, embed.freqs, rtol=0, atol=0)
    assert parts.embed.fc1.weight.dtype == torch.bfloat16
    assert parts.latent_scale.item() == 2.0 and parts.latent_bias.item() == 0.5


def test_real_prompt_embeddings():
    weights = os.environ.get("HARU_AUDIO_WEIGHTS")
    if not weights:
        pytest.skip("HARU_AUDIO_WEIGHTS is not set")
    import haru_audio

    audio = haru_audio.load(weights, Path(RELEASE) / "config.json", device="cuda" if torch.cuda.is_available() else "cpu")
    generator = torch.Generator().manual_seed(13)
    model, user = torch.randn(2, 8, 64, generator=generator).to(audio.device)
    model_mask = torch.tensor([False, True, True, False, True, False, True, True])
    user_mask = torch.tensor([False, False, True, True, False, True, True, False])
    prompt = SimpleNamespace(model_latents=model, user_latents=user)
    # The official model projects the whole prompt at once; one row at a time picks other GEMM kernels and differs
    # by a BF16 ulp.
    parts = audio.parts
    with torch.no_grad():
        streams = [proj(parts.scale_latents(raw).to(audio.dtype)).float() * mask[:, None].to(audio.device)
                   for raw, mask, proj in ((model, model_mask, parts.model_audio_proj), (user, user_mask, parts.user_audio_proj))]
    expected = (streams[0] + streams[1])[(model_mask | user_mask).to(audio.device)].cpu()
    torch.testing.assert_close(audio.prompt_embeddings(prompt, model_mask, user_mask), expected, rtol=0, atol=0)


def test_real_frames():
    pack, weights = os.environ.get("HARU_PACK"), os.environ.get("HARU_AUDIO_WEIGHTS")
    if not pack or not weights:
        pytest.skip("HARU_PACK and HARU_AUDIO_WEIGHTS are not set")
    exe = "basalt-haru.exe" if os.name == "nt" else "basalt-haru"
    engine_bin = os.environ.get("HARU_ENGINE_BIN", str(Path(__file__).resolve().parents[2] / "bin" / exe))
    device = "cuda" if torch.cuda.is_available() else "cpu"
    frames = int(os.environ.get("HARU_FRAMES", "40"))

    async def run():
        backend = Backend(RELEASE, weights, pack, engine_bin, device, vram_reserve_mib=3072)
        session = None
        try:
            await backend.load()
            settings = SessionSettings(system_prompt="You are a friendly assistant. Greet the user.", reference=tone(4 * RATE),
                                       speak_first=True, max_frames=frames + 1, seed=13)
            session = await backend.open(settings)
            first = await session.start()
            steps = [await session.step(tone(FRAME)) for _ in range(frames)]
            for frame in (first, *steps):
                assert frame.audio.shape == (FRAME,) and frame.audio.dtype == np.float32
                assert np.isfinite(frame.audio).all() and np.max(np.abs(frame.audio)) <= 1
            ms = np.array([f.seconds * 1000 for f in steps])
            text = "".join(f.text for f in (first, *steps))
            print(f"prompt {first.seconds:.2f}s; frame ms median {np.median(ms):.1f} p95 {np.percentile(ms, 95):.1f} "
                  f"max {ms.max():.1f}; text {text!r}")
            assert steps[-1].done
        finally:
            if session is not None:
                await session.close()
            backend.shutdown()

    asyncio.run(run())
