# Haru backbone in qwen35moe (design)

The pack remains a qwen35moe model. Geometry comes from the existing metadata. Haru adds a tensor per routing layer, 64 GDN value heads, 3072-wide inputs and 1024-wide routed experts. No MTP weights are present.

## Placement

Keep the current contiguous GPU fast path when it fits. For a split expert placement, the qwen35 loader owns core::ExpertTier for the lifetime of the sessions. Give it the existing experts section range, uniform layer offsets and NVFP4 blob sizes, the requested cards and placement limits. Size placement after the dense weights and session working memory are accounted for. Use immutable homes while a graph can reference them. Decode and prompt must execute the same respective products as the contiguous path. Stage off-card blobs on the main GPU with separate workspace for simultaneous decode and prefill. Both moe_plan and prefill::fp4::Product already accept device pointer tables. Reuse them. A peer used for experts takes no dense layers.

## Routing

Load optional F32 [E] blk.N.exp_probs_b.bias (also valid on the drafter). Canonicalize an all-zero tensor at load to the absent case. A nonzero vector selects on float32 scores plus bias, then applies a stable softmax to the original selected scores. The last shared-expert gate row is separate. dense::moe_apply is common to one-row decode, batched windows, speculative verification and prompt chunks. Preserve the original top-k kernel for unbiased legacy packs. The biased router uses FP32 accumulation in both paths.

## Per-position call

Expose a synchronous ModelSession call for ordered token ids, optional contiguous FP32 additive embedding rows, and final-position outputs. The session owns cache and recurrent state. Use ordinary text positions for all three rotary coordinates. Reuse the dense row-input path and force the final FFN for requested hidden outputs. One row serves a frame and multiple rows serve a prompt. No speculative state is needed. Read the exact output_norm result and use original BF16 head rows for floating-point PAD/EOP reductions. The quantized output head alone cannot reproduce those reductions. The caller needs ordinary vocabulary logits for sampling as well.

`BasaltSlot.prefill(rows)` sends ordered (token ID, optional embedding) pairs in one frame. `step(token_id, extra_embedding)` sends one position. Both return the final normalized hidden vector and cache the vocabulary logits with exact PAD and EOP entries for `logits(hidden)`. Each optional embedding row contains 3072 FP32 values. One worker serializes calls to the single-slot subprocess. Opening a slot resets its position. Local validation leaves the position unchanged, while a frame refused by the subprocess resets it to zero.

## Evidence

Use a compile-only Windows build with the qwen35moe architecture selected and CMake's run-time CUDA architecture probe disabled. Compare tier placement, biased routing, geometry, additive inputs and chosen logits on hardware in a separate validation session. Compare prefill and decode independently because their activation arithmetic differs.
