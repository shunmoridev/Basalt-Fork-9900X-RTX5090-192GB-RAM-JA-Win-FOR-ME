"""Haru's audio side for serve/haru: the streaming codec, the audio projectors and the MeanFlow head, on the CPU or a
GPU. One AudioSession per conversation; vectors go in and come out as CPU float32 tensors."""
import os
import sys

if os.environ.get("HARU_SRC"):   # the official Haru package (github.com/higurashi-ai/Haru, haru/) when not installed
    sys.path.insert(0, os.environ["HARU_SRC"])

import torch
from safetensors.torch import load_file
from transformers.initialization import no_init_weights

from haru import prompt
from haru.config import HaruConfig
from haru.models.haru import AudioProjector, HaruModel
from haru.models.meanflow_head import MeanFlowHead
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
    """`weights`: a safetensors file with the codec.*, head.*, *_audio_proj.* and latent_* tensors (the release's own
    names); `config`: the release's config.json."""
    if dtype not in (torch.float32, torch.bfloat16):
        raise ValueError("expected float32 or bfloat16")
    with torch.device("cpu"), no_init_weights():
        parts = AudioWeights(HaruConfig.from_file(config))
    parts.load_state_dict(load_file(str(weights), device="cpu"), strict=True, assign=True)
    parts.to(device=device, dtype=dtype).eval().requires_grad_(False)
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

