# Haru-122B-A10B-Preview (speech to speech)

Higurashi's full-duplex speech model ([higurashi-ai/Haru-122B-A10B-Preview-NVFP4](https://huggingface.co/higurashi-ai/Haru-122B-A10B-Preview-NVFP4)):
a Qwen3.5-122B-A10B backbone (`qwen35moe`, 48 layers, 256 experts of which 8 run, hidden 3072) that reads one text token
and one audio embedding per 133 ms frame (7.5 Hz) and answers with a text token and a 64-wide audio latent. The audio side
(the streaming VibeVoice codec, the two audio projectors and the MeanFlow head) runs in PyTorch beside the engine.

## Pack

Built from the official NVFP4 release (the experts after quantization-aware training) with `convert.py --checkpoint`:
[model file](../model-file/haru.md). The experts' 60.75 GiB go to RAM and VRAM tiers; the pack is 67.57 GiB. The pack keeps
each expert's input scale, and the engine quantizes the experts' inputs with them as training did; against inputs left
unquantized this lowers the mean next-token NLL by 0.049 +- 0.016 nats on Japanese and 0.019 +- 0.016 on English text.

## Running

`basalt-haru` (built with `qwen35moe` in `BASALT_MODELS`) holds the backbone of one conversation behind a pipe;
[serve/haru/haru_server.py](../../serve/haru/haru_server.py) runs the official web client and protocol (`haru.server`, from
[higurashi-ai/Haru](https://github.com/higurashi-ai/Haru), installed or named by `HARU_SRC`) with the audio side on the GPU:

```sh
python serve/haru/haru_server.py --pack Haru-122B-A10B-Preview-NVFP4.basalt \
    --audio-weights haru-audio-parts.safetensors --release-dir Haru-122B-A10B-Preview-NVFP4 --port 8998
```

`--audio-weights` is a safetensors file with the release's `codec.*`, `head.*`, `model_audio_proj.*`, `user_audio_proj.*`,
`latent_scale` and `latent_bias` tensors; `--release-dir` holds its `config.json` and `tokenizer.json`. The backbone leaves
`--vram-reserve-mib` (default 6144) of VRAM to the audio side, which takes about 2.4 GiB once it has encoded the voice
reference, and to the rest of the desktop on the same card; with less, a full card pages and the frames take seconds.

The server holds one conversation at a time (the backbone has one slot). A conversation ends when the backbone's context
(`--max-context`, default 8192 positions, 7.5 a second after the prompt) is full. When `basalt-haru` exits, the server stops
reporting ready, and a restart loads the model again.

## Measured (RTX 5090, Ryzen 9 9900X, 192 GB RAM)

| | |
| --- | --- |
| Load | about 50 s: 41-44 experts a layer in VRAM, the rest (about 51 GiB) in pinned RAM |
| Backbone, one frame | 75-79 ms median |
| Audio side (bf16, GPU), one frame | 17 ms median alone, 22 ms beside the backbone |
| One live frame through the server (60 frames) | 110 ms median, 124.5 ms p95, 129 ms max (budget 133 ms) |

Against the official model on the CPU (`haru` with the same checkpoint), the final hidden rows agree to cosine 0.997 on
average with the inputs unquantized, and every frame makes the same PAD/EOP choice. Design notes: [backbone](haru-backbone-design.md).
