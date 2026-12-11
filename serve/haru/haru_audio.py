"""Haru's audio side for serve/haru: the streaming codec, the audio projectors and the MeanFlow head, on the CPU or a
GPU. One AudioSession per conversation; vectors go in and come out as CPU float32 tensors.

Derived from Haru (Apache-2.0, see THIRD_PARTY_LICENSES): AudioWeights is haru.models.haru.HaruModel's audio
declarations split out so the audio side loads without the backbone."""
import json
import os
import sys
from collections import defaultdict
from pathlib import Path

if os.environ.get("HARU_SRC"):   # the official Haru package (github.com/higurashi-ai/Haru, haru/) when not installed
    sys.path.insert(0, os.environ["HARU_SRC"])

import torch
from safetensors import safe_open
from safetensors.torch import load_file
from transformers.initialization import no_init_weights

from haru import prompt
from haru.config import HaruConfig
from haru.models.haru import AudioProjector, HaruModel
from haru.models.meanflow_head import MeanFlowHead, ScalarEmbed
from haru.models.vibevoice_codec import CodecStream, VibeVoiceCodec


class AudioWeights(torch.nn.Module):
    scale_latents = HaruModel.scale_latents
    unscale_latents = HaruModel.unscale_latents

    def __init__(self, config):
        super().__init__()
        self.config = config
        self.codec = VibeVoiceCodec(config.codec)
        self.head = MeanFlowHead(config.head)
        self.model_audio_proj = AudioProjector(config.latent_dim, config.hidden_size)
        self.user_audio_proj = AudioProjector(config.latent_dim, config.hidden_size)
        self.register_buffer("latent_scale", torch.ones(()))
        self.register_buffer("latent_bias", torch.zeros(()))


def load(weights, config, dtype=torch.bfloat16, device="cpu", seed=None):
    """Load an audio-only safetensors file or the indexed shards in a Haru release directory."""
    if dtype not in (torch.float32, torch.bfloat16):
        raise ValueError("expected float32 or bfloat16")
    with torch.device("cpu"), no_init_weights():
        parts = AudioWeights(HaruConfig.from_file(config))
    weights = Path(weights)
    if weights.is_dir():
        with (weights / "model.safetensors.index.json").open(encoding="utf-8") as index:
            weight_map = json.load(index)["weight_map"]
        shards = defaultdict(list)
        for name in parts.state_dict():
            shards[weight_map[name]].append(name)
        state = {}
        for shard, names in shards.items():
            with safe_open(weights / shard, framework="pt", device="cpu") as tensors:
                state.update((name, tensors.get_tensor(name)) for name in names)
    else:
        state = load_file(str(weights), device="cpu")
    parts.load_state_dict(state, strict=True, assign=True)
    # Keep the original sinusoidal frequencies: widening a rounded BF16 table loses phase precision.
    frequencies = [(m, m.freqs) for m in parts.modules() if isinstance(m, ScalarEmbed)]
    parts.to(device=device, dtype=dtype).eval().requires_grad_(False)
    for module, freqs in frequencies:
        module.freqs = freqs.to(device=device)
    return AudioSession(parts, seed)


class AudioSession:
    def __init__(self, parts, seed=None):
        self.parts = parts
        self.device = parts.latent_scale.device
        self.dtype = parts.latent_scale.dtype
        self.stream = CodecStream(parts.codec)
        self.generator = torch.Generator(device=self.device)
        if seed is None:
            self.generator.seed()
        else:
            self.generator.manual_seed(seed)

    def vector(self, value, length=None):
        value = torch.as_tensor(value)
        if value.ndim != 1 or (length is not None and len(value) != length):
            raise ValueError(f"expected a vector of length {length}")
        return value.to(self.device, torch.float32)

    def new_session(self, seed=None):
        return AudioSession(self.parts, seed)

    def reset(self):
        self.stream.reset()

    @torch.no_grad()
    def encode_user(self, pcm):
        mean = self.stream.encode(self.vector(pcm, 3200)[None])
        return self.parts.codec.sample(mean, self.generator)[0, 0].float().cpu()

    @torch.no_grad()
    def audio_embedding(self, model_latent_raw=None, user_latent_raw=None):
        parts = self.parts
        row = torch.zeros(parts.config.hidden_size, dtype=torch.float32, device=self.device)
        for raw, proj in ((model_latent_raw, parts.model_audio_proj), (user_latent_raw, parts.user_audio_proj)):
            if raw is not None:
                normalized = parts.scale_latents(self.vector(raw, 64)).to(self.dtype)
                row += proj(normalized[None])[0].float()
        return row.cpu()

    @torch.no_grad()
    def prompt_embeddings(self, prompt, model_mask, user_mask):
        parts = self.parts
        active = model_mask | user_mask
        rows = torch.zeros((int(active.sum()), parts.config.hidden_size), device=self.device, dtype=torch.float32)
        for latents, mask, proj in ((prompt.model_latents, model_mask, parts.model_audio_proj),
                                    (prompt.user_latents, user_mask, parts.user_audio_proj)):
            indices = mask.nonzero().flatten()
            if len(indices):
                raw = latents.index_select(0, indices.to(self.device))
                projected = proj(parts.scale_latents(raw).to(self.dtype)).float()
                dest = mask[active].nonzero().flatten().to(self.device)
                rows[dest] += projected
        return rows.cpu()

    @torch.no_grad()
    def head_sample(self, hidden, guidance=1.5, noise=None):
        hidden = self.vector(hidden, self.parts.config.hidden_size)[None]
        if noise is None:
            noise = torch.randn(64, dtype=self.dtype, device=self.device, generator=self.generator)
        z = self.parts.head.sample(hidden, self.vector(noise, 64).to(self.dtype)[None], guidance, steps=1)
        return self.parts.unscale_latents(z[0]).float().cpu()

    @torch.no_grad()
    def decode(self, raw):
        pcm = self.stream.decode(self.vector(raw, 64)[None, None])
        return pcm[0].float().clamp(-1, 1).cpu()

    @torch.no_grad()
    def voice_reference(self, pcm):
        pcm = self.vector(pcm)
        if not len(pcm):
            return torch.empty(0, 64)
        codec = self.parts.codec
        return codec.sample(codec.encode(pcm), self.generator)[0].float().cpu()

    def silence_latent(self):
        return prompt.silence_latent(self.parts.codec).float().cpu().clone()

    def room_tone(self, reference, ref_latents):
        pcm = None if reference is None else self.vector(reference)
        return prompt._room_tone(self.parts.codec, pcm, ref_latents).float().cpu().clone()

    @torch.no_grad()
    def build_prompt(self, tokenizer, system_prompt="", reference=None, speak_first=False):
        pcm = None if reference is None else self.vector(reference)
        return prompt.build_prompt(self.parts.config, self.parts.codec, tokenizer, system_prompt, pcm, speak_first,
                                   self.generator)

