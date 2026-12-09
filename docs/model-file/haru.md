# Haru-122B-A10B-Preview pack

Convert the official Haru NVFP4 checkpoint using its ModelOpt expert weights. A directory containing the BF16 release also works. Both produce a v2 pack with architecture `qwen35moe`. The BF16 release uses the existing Qwen MoE rounding path. Its weights differ from the quantization-aware trained NVFP4 release.

```sh
python tools/convert/convert.py --checkpoint Haru-122B-A10B-Preview-NVFP4 --out Haru.basalt
python tools/convert/convert.py --checkpoint meta/haru-nvfp4 --dry-run --headers meta/headers-nvfp4.json
```

The dry run takes a directory with the release's config.json and a JSON object keyed by tensor name. Each value has the safetensors header fields and a `shard` filename. It prints the destination tensor dimensions and byte counts, expert layout and estimated pack size. Conversion also needs the actual shards and tokenizer files. Haru inference requires engine support for the extra tensors, 122B geometry and host expert placement.

## Tensor directory

The `gguf` section of the Basalt pack holds these entries in addition to the normal Qwen MoE tensors. Shapes below use the pack's contiguous dimension first. All names starting with `haru.` are literal.

| Pack name | Type and dimensions | Consumer |
| --- | --- | --- |
| `blk.N.exp_probs_b.bias` | F32 [256] | Rank the router logits plus bias. Softmax the original logits of the eight selected experts. |
| `blk.N.exp_act_gu.scale`, `blk.N.exp_act_down.scale` | F32 [256] each (NVFP4 release only) | Each expert's `input_scale` for gate/up (shared) and down. The engine quantizes the experts' inputs to NVFP4 with them, as quantization-aware training did. |
| `haru.model_audio_proj.*`, `haru.user_audio_proj.*` | BF16 as stored. Each has fc1.weight [64,3072], fc2.weight [3072,3072], fc1.bias, fc2.bias and norm.weight [3072]. | Input audio projections. RMSNorm uses the stored weight directly. |
| `haru.latent_scale`, `haru.latent_bias` | BF16 [1] each | Codec latent normalization. |
| `haru.output_control.weight` | BF16 [3072,2] | Original untied output rows in speech PAD, EOP order for the two FP32 dot products. |

The ordinary output head uses the Qwen converter's FP8 row scales by default. Metadata keys `haru.pad_token_id`, `haru.eop_token_id` and `haru.eos_token_id` come from the model config. Speech PAD/EOP are 248076/248071 and LM EOS is 248044. The tokenizer labels `<|endoftext|>` and `<|im_end|>` map to 248044 and 248046 respectively. Speech callers should use the model IDs.

The Python audio sidecar reads the codec, MeanFlow head, both projectors and latent buffers. Pass the release directory
(containing `model.safetensors.index.json` and its shards) to `--audio-weights`, or pass a safetensors file containing
exactly those weights under their release names. The converter omits `head.*` and `codec.*` (2,419,976,706 bytes)
from the pack. The converter produces only the Basalt pack. The preview has no vision or MTP weights.

## NVFP4 expert bytes

Matrices retain output rows and contiguous input columns. ModelOpt byte i contains input 2i in its low nibble and 2i+1 in its high nibble. Each Basalt block covers 64 inputs, with four E4M3 scale bytes followed by four 8-byte subblocks. Byte j of a subblock holds input j in its low nibble and input j+8 in its high nibble, relative to that 16-input group. The converter copies the nonnegative finite E4M3 scale codes unchanged. Both encodings use bias 7 and the same subnormals. It refuses signed scale bytes and NaN. Each blob contains gate, up and down blocks followed by the three original little-endian F32 `weight_scale_2` values, a zero F32 and 128 zero bytes. The duplicated gate/up scale is intentional. The 5,308,560-byte stride is divisible by 144. Routed experts use the existing v6 layout and type 40. Type 45, `NVFP4_PLANES`, instead keeps the source paired code bytes and tiles the scale plane for dense projections.

The checkpoint's per-expert `input_scale` goes to the `exp_act_*` tensors above. Training quantized the experts' inputs, so with these tensors the engine quantizes each expert's gate/up input row and its SwiGLU row to NVFP4: blocks of 16 scaled by `e4m3(min(amax / (6 s), 448)) * s`, values rounded to the nearest-even E2M1 value. The products themselves stay W4A16 tensor-core products of the quantized values, and prompt chunks take the same products as decode. Packs without the tensors (the BF16 release, other Qwen MoE packs) keep W4A16 decode and the FP4 prompt products unchanged.

With the default head, all 12,288 expert blobs occupy 60.752 GiB. Dense tensors and their alignment occupy 6.793 GiB, including both audio projectors. The whole pack is approximately 67.57 GiB. A host-backed engine can place the 60.752 GiB expert tier in RAM and transfer or cache selected weights on the GPU. The figures describe stored weights. Actual VRAM also depends on the cache, runtime copies, scratch, context and audio sidecar.
