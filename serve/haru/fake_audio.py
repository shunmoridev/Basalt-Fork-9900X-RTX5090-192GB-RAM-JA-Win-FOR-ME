"""Cheap deterministic substitute for lane C's per-conversation audio API."""
import math

import torch
import torch.nn.functional as F
from haru.prompt import build_prompt


class FakeAudio:
    device = torch.device("cpu")

    def __init__(self, config):
        self.config = config
        self.tone = torch.sin(torch.arange(config.frame_samples) * (2 * math.pi * 240 / config.sample_rate))

    def encode(self, pcm):
        pcm = F.pad(pcm, (0, -pcm.numel() % self.config.frame_samples))
        return pcm.reshape(1, -1, self.config.latent_dim, self.config.frame_samples // self.config.latent_dim).mean(-1)

    def sample(self, mean, generator):
        return mean

    def build_prompt(self, tokenizer, system_prompt, reference, speak_first):
        pcm = None if reference is None else torch.as_tensor(reference)
        return build_prompt(self.config, self, tokenizer, system_prompt, pcm, speak_first)

    def encode_user(self, pcm):
        return self.encode(torch.as_tensor(pcm))[0, 0]

    def audio_embedding(self, model_latent_raw=None, user_latent_raw=None):
        latent = torch.zeros(self.config.latent_dim)
        if model_latent_raw is not None:
            latent += model_latent_raw
        if user_latent_raw is not None:
            latent += 2 * user_latent_raw
        return latent.repeat(self.config.hidden_size // self.config.latent_dim)

    def head_sample(self, hidden, guidance):
        return hidden[:self.config.latent_dim].tanh()

    def decode(self, raw):
        return self.tone * (0.05 + 0.1 * raw.mean())
