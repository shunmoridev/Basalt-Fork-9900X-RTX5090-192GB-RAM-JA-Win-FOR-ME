# Lane A · Haru checkpoint converter

Branch `haru/a-converter`, based on `d82ce46cd`. The official ModelOpt checkpoint and the fused BF16 fallback both use the Basalt v2 qwen35moe writer. The real-sample CPU check found zero differing float32 bit patterns across 28,311,552 decoded weights. A full release pack has not been built.

## Deliverables and integration

- `tools/convert/convert.py` detects Haru at the normal checkpoint entry point and supports a header-only dry run. `tools/convert/checkpoint_qwen35moe.py` owns the Haru tensor plan, expert layout and head-row extraction. It reuses `checkpoint._expert_job` / `nvfp4_rows` for ModelOpt and the existing MoE rounding path for BF16. `tools/convert/checkpoint_qwen35.py` shares the GDN permutations, dense conversion, tokenizer and pack writer across the two families.
- `docs/model-file/haru.md` specifies the pack API. The model-file index and changelog link it. `tools/convert/test_checkpoint_haru.py` covers both release inventories, real expert bytes and two synthetic end-to-end conversions.
- Engine handoff: read `blk.N.exp_probs_b.bias` (F32 [256], one per layer) only when choosing the eight experts. Apply softmax to the original selected logits. Metadata records the actual zero draft layers. There are 64 GDN value heads. Routing, GDN kernels and expert tiering are engine work.
- Sidecar handoff: the pack carries both `haru.{model,user}_audio_proj.*` sets and both `haru.latent_*` buffers in the dense tensor directory. Original `head.*`/MeanFlow and `codec.*` stay in the sidecar safetensors because the Python sidecar executes them. The supplied audio artifact already has all these weights, so no extra sidecar file is written.
- The default head is FP8 with per-row F32 scales. For the two precision-sensitive logits, `haru.output_control.weight` contains the original BF16 PAD then EOP rows, contiguous in that order. Model config gives speech PAD 248076, EOP 248071, EOS 248044. Reading the supplied tokenizer and running the existing tokenizer extraction confirmed that its named pad token is 248044 and its named EOS is 248046. The pack preserves the tokenizer metadata and stores the three model IDs separately.

## Weight parity and activation scales

Source sample SHA-256: `cead6cfdd36c1eced5d40a7c1d3d2496a8e4f309679e97394759b6212ee61b83`. Sampled layer 0, experts 0, 1 and 255, gate/up/down in each. The test feeds those tensors through the production expert writer and independently decodes the checkpoint planes and the resulting blob using NumPy. It multiplies by the matrix scales read separately from each representation, then compares the float32 arrays as uint32. Maximum absolute difference was zero, including the matrices with exceptionally small down input scales.

ModelOpt pairs consecutive input columns low then high. Basalt groups the same row into 64 inputs, with four scale bytes and four subblocks whose eight bytes pair inputs j and j+8. Neither rows nor matrices transpose. All sampled block scales are finite nonnegative E4M3, so the raw bytes also encode Basalt UE4M3. The tail is the original gate, up and down `weight_scale_2` and F32 zero, followed by 128 zero bytes. Gate and up have equal scale bits in each sampled expert. All nine matrix scales and the padding matched. The type-45 dense planes layout is unnecessary for the routed blobs.

The bit comparison models signed E2M1 zero on both sides. The blob preserves that sign bit. Basalt's separate plain-C ggml dot/dequant reference uses a doubled integer codebook and half scale, which canonicalizes the negative-zero code to positive zero. A third NumPy decode mirrors the native artifact/dequant.hpp integer LUT and half scale. It differs from ModelOpt on exactly 3,387,867 float32 sign bits, all zeros. Every numeric value agrees. No native CUDA output is implied by the file-level comparison.

| Layer 0 expert | gate/up weight_scale_2 | down weight_scale_2 | gate/up input_scale | down input_scale |
| ---: | ---: | ---: | ---: | ---: |
| 0 | 0.00111607148 | 0.000174386165 | 0.0180431549 | 5.22250218e-7 |
| 1 | 0.000581287197 | 0.000342959451 | 0.0180431549 | 8.37303347e-8 |
| 255 | 0.000531877798 | 0.000161307195 | 0.0179501493 | 4.17232513e-7 |

The converter validates the presence, shape and dtype of the ModelOpt input scales and omits their payload. The shipped Qwen decode path uses FP16 expert operands and FP32 accumulation (`src/kernels/cuda/moe_tile.cu`). Chunked prefill DOES quantize activations to NVFP4. It computes fresh per-row scales and per-16 block scales both before gate/up and after SwiGLU (`src/dense/forward.cpp`, `src/prefill/moe_fp4.cu`). Neither consumes the learned per-expert scale. Official CUTLASS serving retains it. The observed down scales imply calibrated maxima of approximately 0.000225–0.00140 if the documented divisor 2688 applies directly. Possible explanations include calibration of a scaled intermediate or very small training activations. The stored scalars alone cannot establish the cause or the inference effect.

## Capacity from headers

| Default pack or sidecar component | Bytes | GiB |
| --- | ---: | ---: |
| Routed experts, including scales and padding | 65,231,585,280 | 60.752 |
| Dense section including internal alignment, audio projectors and two exact rows | 7,294,398,464 | 6.793 |
| Whole pack estimate, including tokenizer, metadata and outer alignment | ~72.56 billion | 67.57 |
| External head.* and codec.* tensor payload alone | 2,419,976,706 | 2.254 |

5,308,560 bytes per expert × 256 × 48. The header inventory sums to 65,230,110,720 input expert bytes, or 60.750 GiB. The contract's 62.2 GiB rough figure is higher. The discrepancy is already present before conversion. Category grouping or an earlier estimate is a possible cause. There was no compression of the expert codes. The two audio projectors and latent buffers occupy 38,572,036 bytes inside the dense section. The ~28 MiB pack overhead estimate is based on extracting the actual release tokenizer and accounting for section alignment and vocabulary metadata.

An all-host expert tier requires about 60.75 GiB of weight storage. About 6.79 GiB of packed dense weights would be candidates for GPU residency if the projectors share that device. This excludes runtime expansion/copies, expert cache, scratch, KV/GDN state, and sidecar allocations. The current `src/models/qwen35/adapter.cpp::plan_experts` requests one device allocation for all routed blobs. It cannot achieve this placement on a 32 GiB card at the base revision.

## CPU validation

From the lane root, using the supplied venv. Python bytecode writes were disabled, and test temporary files were directed under the lane. Windows PowerShell initially removed an environment variable assigned the empty string. Subsequent runs used Win32 SetEnvironmentVariableW to propagate an actual empty CUDA_VISIBLE_DEVICES, verified inside Python. All executed numerical checks used CPU NumPy. No CUDA kernel, torch GPU call, fp4q_cuda call in tests, server operation or model download was performed.

```powershell
& ..\venv\Scripts\python.exe -B -m unittest discover -s tools/convert -p test_checkpoint_haru.py -v
& ..\venv\Scripts\python.exe -B -m unittest discover -s tools/convert -p test_checkpoint_qwen35.py -v
& ..\venv\Scripts\python.exe -B tools/convert/convert.py --checkpoint ../meta/haru-nvfp4 --dry-run --headers ../meta/headers-nvfp4.json
& ..\venv\Scripts\python.exe -B tools/convert/convert.py --checkpoint ../meta/haru-bf16 --dry-run --headers ../meta/headers-bf16.json
git diff --check
```

Results: 3 Haru tests passed with both optional fixtures present. They include synthetic CLI conversion, pack readback and fused BF16 rounding on CPU, the nine real-matrix comparisons and both release header plans. All 29 existing Qwen3.5 regression tests passed. Both dry runs produced the sizes above. Whitespace check passed.

## Pending work and ordered GPU validation

The full shards were unavailable by design. Header coverage establishes tensor shapes and byte counts. It cannot validate weight values, complete-file checksums, loadability, quality or latency. The full checkpoint also needs its own tokenizer.json for conversion (the local metadata-only BF16 directory lacks it). No packages were installed.

1. Before GPU work, convert the full NVFP4 release, verify section digests and actual sizes, and stream-compare every packed expert against its source. Check the two extracted control rows and a representative set of GDN permutations. Repeat the BF16 conversion if this release will be served.
2. After the Haru geometry, biased router and host-tier loader land, load the pack with explicit RAM/GPU placement. Record actual host and device allocations and check that the configured GPU cache and the audio sidecar fit simultaneously.
3. Compare gate/up/down GPU products and SwiGLU outputs for the sampled experts against CPU dequantized weights and the official per-expert CUTLASS activation path. Measure actual down-input ranges, saturations and relative/absolute errors. Test both single-frame decode and chunked prefill.
4. Replay identical speech prompt/frame embeddings through the reference and Basalt. Verify selected experts, unbiased routing probabilities, hidden states and FP32 PAD/EOP logits using the saved rows. Quantify quality differences from the learned activation scales, dense Q8 projections and rounded ordinary head before deciding whether a calibrated activation path is needed.
5. With cache placement and power fixed, compare end-to-end speech behavior and frame latency. Preserve the native NVFP4 build and BF16 fallback as distinct baselines. No KLD, performance, real-time or end-to-end speech claim is made here.

## Commit status

The work remains in the lane working tree. The sandbox marks this lane's .git directory read-only. The escalation service rejected both attempts to obtain approval to stage the files, returning `approval request failed`. The requested local commit is pending. Intended title: `convert: pack Haru ModelOpt and BF16 checkpoints`. Intended final trailer: `Co-Authored-By: Codex <noreply@openai.com>`.
