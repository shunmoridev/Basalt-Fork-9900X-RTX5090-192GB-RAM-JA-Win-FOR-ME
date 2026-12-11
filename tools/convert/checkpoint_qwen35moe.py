"""A whole qwen35moe pack (Qwen3.5-family hybrid: GDN and gated attention layers, a routed-expert SwiGLU FFN with a gated
shared expert) from a BF16 or Haru ModelOpt checkpoint, for tools/convert/convert.py. The layers, norms, head and embedding follow
checkpoint_qwen35.py; what is added:

  experts / experts.layout       the routed experts rounded once to NVFP4 (ggml type 40), the 27B pack's rounding: per
                                 matrix the tensor scale amax / (6 x 448), per 16 values the UE4M3 scale of least
                                 squared error near amax / 6; blobs [gate | up | down] plus the FP32 tail
                                 {s_gate, s_up, s_down, 0}, zero-padded to a multiple of 144 bytes, layers in order
  mtp/experts / mtp/experts.layout   the same for the next-token block's experts (layout layer id = block_count)
  gguf                           also ffn_gate_inp (the router, BF16), ffn_{gate,up,down}_shexp (Q8_0) and
                                 ffn_gate_inp_shexp (the shared expert's gate, BF16)

The checkpoint stores a layer's experts fused: `mlp.experts.gate_up_proj` [experts, 2 ff, hidden] with the gate rows first,
`mlp.experts.down_proj` [experts, hidden, ff]; or, for the next-token block of some checkpoints, one by one:
`mlp.experts.{e}.gate_proj.weight`, `.up_proj.weight` [ff, hidden] and `.down_proj.weight` [hidden, ff], read the same way.
Needs numpy.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np

import checkpoint as C
import checkpoint_qwen35 as Q
import fp4q_cuda
import model_sections as S

ARCH = "qwen35moe"
EXPERTS_PER_JOB = 4
BLOB_ALIGN = 144   # lcm(36, 16): MMQ strides experts in whole 36-byte blocks, and reads them 16-byte aligned
MTP_PREFIX = "mtp.layers.0."

# the dense plan's rules without its FFN, plus the MoE FFN's tensors (the routed experts are not a plan tensor: see Plan.experts)
MOE_RULES = {k: v for k, v in Q.LAYER.items() if not k.startswith("mlp.")}
MOE_RULES.update({
    "mlp.gate.weight": ("ffn_gate_inp.weight", "BF16", "id"),
    "mlp.shared_expert.gate_proj.weight": ("ffn_gate_shexp.weight", "Q8", "id"),
    "mlp.shared_expert.up_proj.weight": ("ffn_up_shexp.weight", "Q8", "id"),
    "mlp.shared_expert.down_proj.weight": ("ffn_down_shexp.weight", "Q8", "id"),
    "mlp.shared_expert_gate.weight": ("ffn_gate_inp_shexp.weight", "BF16", "id"),
})
EXPERT_KEYS = ("mlp.experts.gate_up_proj", "mlp.experts.down_proj")


def _expert_job(args):
    """Blobs of a run of experts of one layer: each [gate | up | down] NVFP4 blocks and the FP32 scale tail. `experts`
    holds each expert's (path, offset) of its gate, up and down matrices."""
    experts, ff, hidden, pad = args
    out = []
    for e, ((gp, go), (up, uo), (dp, do)) in experts:
        mats = ((gp, go, ff, hidden), (up, uo, ff, hidden), (dp, do, hidden, ff))
        tail = []
        for path, off, rows, cols in mats:
            u = np.fromfile(path, dtype="<u2", count=rows * cols, offset=off)
            x = S._bf16_to_f32(u).reshape(rows, cols)
            if not np.isfinite(x).all():
                return f"expert {e}: a non-finite value"
            gs = Q.fp4q_global(float(np.abs(x).max()))
            done = None
            if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
                done = fp4q_cuda.rows_bf16(u, rows, cols, gs)
            codes, sc = done if done is not None else Q.fp4q_rows(x, gs)
            out.append(C.nvfp4_rows(codes, sc).tobytes())
            tail.append(gs)
        out.append(np.array(tail + [0.0], dtype="<f4").tobytes())
        out.append(bytes(pad))
    return b"".join(out)


class MoePlan(Q.Plan):
    ARCH = ARCH
    TEXT_TYPE = "qwen3_5_moe_text"
    RULES = MOE_RULES
    V_HEADS = 32
    DENSE = False
    NVFP4_ACTIVATION_SCALES = "Checkpoint input_scale unused"

    def keys(self, ck):
        """Every language-model tensor but the fused experts, the next-token block's (in its own file) after the layers."""
        mtp = [k for k in ck.t if k.startswith("mtp.")]
        return [k for k in [k for k in ck.order if not k.startswith("mtp.")] + mtp if not k.rpartition(".mlp.")[2].startswith("experts")]

    def __init__(self, ck, head=None, *, headers_only=False):
        tc = ck.text
        self.experts = {}      # layer id (block_count for the next-token block) -> (gate_up_proj, down_proj) tensor
                               # names, or the layer's prefix when its experts are stored one by one
        self.n_expert, self.ff, self.hidden = int(tc["num_experts"]), int(tc["moe_intermediate_size"]), int(tc["hidden_size"])
        if int(tc["num_experts_per_tok"]) > self.n_expert or int(tc.get("shared_expert_intermediate_size", 0)) != self.ff:
            raise S.ConvertError("config.json: the routed and shared experts differ in width, which the pack does not hold")
        n_layers = int(tc["num_hidden_layers"])
        self.nvfp4_layers = set()
        for layer, prefix in [(l, f"{self.LAYER_PREFIX}{l}.") for l in range(n_layers)] + \
                ([(n_layers, MTP_PREFIX)] if int(tc.get("mtp_num_hidden_layers", 0)) == 1 else []):
            names = tuple(prefix + k for k in EXPERT_KEYS)
            if names[0] not in ck.t and prefix + "mlp.experts.0.gate_proj.weight" in ck.t:   # the experts one by one
                packed = ck.t[prefix + "mlp.experts.0.gate_proj.weight"][2] == "U8"
                if packed:
                    self.nvfp4_layers.add(layer)
                for e in range(self.n_expert):
                    for k, shape in (("gate_proj", (self.ff, self.hidden)), ("up_proj", (self.ff, self.hidden)),
                                     ("down_proj", (self.hidden, self.ff))):
                        base = f"{prefix}mlp.experts.{e}.{k}."
                        rows, cols = shape
                        if packed:
                            ck.need(base + "weight", "U8", (rows, cols // 2))
                            ck.need(base + "weight_scale", "F8_E4M3", (rows, cols // 16))
                            ck.need(base + "weight_scale_2", "F32", ())
                            ck.need(base + "input_scale", "F32", ())
                        else:
                            ck.need(base + "weight", "BF16", shape)
                self.experts[layer] = prefix
                continue
            ck.need(names[0], "BF16", (self.n_expert, 2 * self.ff, self.hidden))
            ck.need(names[1], "BF16", (self.n_expert, self.hidden, self.ff))
            self.experts[layer] = names
        super().__init__(ck, head, headers_only=headers_only)
        if self.ff % 64 or self.hidden % 64:
            raise S.ConvertError("NVFP4 expert rows must be whole 64-value blocks")
        mats = (self.ff, self.hidden), (self.ff, self.hidden), (self.hidden, self.ff)
        raw = sum(r * S.nvfp4_row_bytes(c) for r, c in mats) + S.NVFP4_TAIL
        self.blob = -(-raw // BLOB_ALIGN) * BLOB_ALIGN
        self.pad = self.blob - raw
        self.n_layers = n_layers

    def make_kv(self, name):
        tc = self.ck.text
        kv = Q.model_kv(self.ck, name, ARCH, vision=self.VISION)
        A = ARCH + "."
        kv.pop(A + "feed_forward_length", None)
        kv.update({
            A + "expert_count": self.n_expert,
            A + "expert_used_count": int(tc["num_experts_per_tok"]),
            A + "expert_feed_forward_length": self.ff,
            A + "expert_shared_feed_forward_length": int(tc["shared_expert_intermediate_size"]),
        })
        return kv

    def _expert_mats(self, layer, e):
        """Expert e's gate, up and down matrices of a layer as (path, offset)."""
        src, ff, hidden = self.experts[layer], self.ff, self.hidden
        if isinstance(src, str):
            return tuple((str(p), off) for p, off in (self.ck.t[f"{src}mlp.experts.{e}.{k}.weight"][:2]
                                                      for k in ("gate_proj", "up_proj", "down_proj")))
        gp, goff = self.ck.t[src[0]][:2]
        dp, doff = self.ck.t[src[1]][:2]
        return ((str(gp), goff + (2 * e) * ff * hidden * 2), (str(gp), goff + (2 * e + 1) * ff * hidden * 2),
                (str(dp), doff + e * hidden * ff * 2))

    def _packed_mats(self, layer, e):
        mats = []
        for proj in ("gate_proj", "up_proj", "down_proj"):
            base = f"{self.experts[layer]}mlp.experts.{e}.{proj}."
            w, s, g = (self.ck.t[base + k] for k in ("weight", "weight_scale", "weight_scale_2"))
            mats.append(((w[0], w[1], w[3]), (s[0], s[1], s[3]), g[:2]))
        return mats

    def _chunks(self, pool, layers):
        def bf16_jobs(l):
            for e0 in range(0, self.n_expert, EXPERTS_PER_JOB):
                run = [(e, self._expert_mats(l, e)) for e in range(e0, min(e0 + EXPERTS_PER_JOB, self.n_expert))]
                yield (run, self.ff, self.hidden, self.pad)
        for l in layers:
            packed = l in self.nvfp4_layers
            if packed:
                tasks = (([self._packed_mats(l, e)], 1) for e in range(self.n_expert))
            else:
                tasks = bf16_jobs(l)
            for b in S.bounded_imap(pool, C._expert_job if packed else _expert_job, tasks, 4 * 24):
                if isinstance(b, str):
                    raise S.ConvertError(b)
                yield b
                if packed:
                    yield bytes(self.pad)

    def _layout(self, layers):
        total = len(layers) * self.n_expert * self.blob
        rows = [(l, S.NVFP4, S.NVFP4, i * self.n_expert * self.blob, self.blob) for i, l in enumerate(layers)]
        return total, S.nvfp4_layout_text(self.n_expert, total, rows)

    def write_sections(self, job, w, pool):
        main, mtp = list(range(self.n_layers)), [l for l in self.experts if l >= self.n_layers]
        for name, layers in (("experts", main), ("mtp/experts", mtp)):
            if not layers:
                continue
            total, layout = self._layout(layers)
            job.chunks(name, self._chunks(pool, layers), total)
            if w.entries[-1][2] != total:
                raise S.ConvertError(f"{name}: {w.entries[-1][2]} bytes written, {total} planned")
            job.bytes(name + ".layout", layout)
        source = []
        if self.nvfp4_layers:
            source.append("ModelOpt NVFP4 weights repacked without rounding")
        if len(self.nvfp4_layers) < len(self.experts):
            source.append("BF16 gate/up/down rounded once: per matrix the tensor scale amax / (6 x 448), "
                          "per 16 values the UE4M3 scale of least squared error among half to four times "
                          "amax / 6, E2M1 to nearest")
        experts = {
            "format": "nvfp4", "count": self.n_expert, "used": int(self.ck.text["num_experts_per_tok"]), "ff": self.ff,
            "blob_bytes": self.blob, "layers": len(main), "mtp_layers": len(mtp), "source": "; ".join(source)}
        if self.nvfp4_layers:
            experts["activation_scales"] = self.NVFP4_ACTIVATION_SCALES
        return {"experts": experts}


class HaruPlan(MoePlan):
    NVFP4_ACTIVATION_SCALES = "Per-expert input_scale for gate/up and down activation quantization"
    LAYER_PREFIX = "lm.layers."
    V_HEADS = 64
    VISION = False
    GLOBALS = {
        k.replace("model.language_model.", "lm."): v for k, v in Q.GLOBAL.items() if not k.startswith("mtp.")
    }
    CONTROL_ROWS = "haru.output_control.weight"

    def keys(self, ck):
        return (k for k in super().keys(ck) if k not in self.extra and not k.startswith(("head.", "codec.")))

    def __init__(self, ck, head=None, *, headers_only=False):
        # The preview config declares a draft block, but neither release ships draft weights.
        if any(k.startswith("mtp.") for k in ck.t):
            raise S.ConvertError("Haru preview: unexpected MTP weights")
        ck.text = dict(ck.config["lm"], mtp_num_hidden_layers=0)
        hidden, latent = int(ck.text["hidden_size"]), int(ck.config["latent_dim"])
        vocab = int(ck.text["vocab_size"])
        ck.need("lm_head.weight", "BF16", (vocab, hidden))
        ck.need("lm.embed_tokens.weight", "BF16", (vocab, hidden))
        self.control_ids = [int(ck.config[k]) for k in ("pad_token_id", "eop_token_id")]
        if any(i < 0 or i >= vocab for i in self.control_ids):
            raise S.ConvertError("Haru control token outside vocabulary")
        self.extra = {}

        def add(src, name, dtype, shape):
            ck.need(src, dtype, shape)
            self.extra[src] = Q.Tensor(name, dtype, src, "id", list(reversed(shape)) or [1])

        for i in range(int(ck.text["num_hidden_layers"])):
            add(f"lm.layers.{i}.mlp.expert_bias", f"blk.{i}.exp_probs_b.bias", "F32", (ck.text["num_experts"],))
        for stream in ("model_audio_proj", "user_audio_proj"):
            for suffix, shape in (("fc1.weight", (hidden, latent)), ("fc2.weight", (hidden, hidden)),
                                  ("fc1.bias", (hidden,)), ("fc2.bias", (hidden,)), ("norm.weight", (hidden,))):
                name = stream + "." + suffix
                add(name, "haru." + name, "BF16", shape)
        for name in ("latent_scale", "latent_bias"):
            add(name, "haru." + name, "BF16", ())
        super().__init__(ck, head, headers_only=headers_only)
        self.tensors.update((t.name, t) for t in self.extra.values())
        self.tensors[self.CONTROL_ROWS] = Q.Tensor(self.CONTROL_ROWS, "BF16", "lm_head.weight", "id", [hidden, 2])
        # QAT uses per-expert input scales. Gate and up share one.
        self.act_scales = {}
        for layer in sorted(l for l in self.nvfp4_layers if l < self.n_layers):
            for role, projs in (("gu", ("gate_proj", "up_proj")), ("down", ("down_proj",))):
                name = f"blk.{layer}.exp_act_{role}.scale"
                src = f"{self.LAYER_PREFIX}{layer}.mlp.experts.0.{projs[0]}.input_scale"
                self.act_scales[name] = (layer, projs)
                self.tensors[name] = Q.Tensor(name, "F32", src, "id", [self.n_expert])

    def float_bytes(self, name):
        if name in self.act_scales:
            layer, projs = self.act_scales[name]
            out = np.empty(self.n_expert, "<f4")
            for e in range(self.n_expert):
                base = f"{self.LAYER_PREFIX}{layer}.mlp.experts.{e}."
                v = [float(self.ck.values(base + p + ".input_scale")) for p in projs]
                if any(x != v[0] for x in v):
                    raise S.ConvertError(f"{base}: the gate and up input scales differ")
                if not (np.isfinite(v[0]) and v[0] > 0):
                    raise S.ConvertError(f"{base}{projs[0]}.input_scale: expected a positive finite scale")
                out[e] = v[0]
            return out.tobytes()
        if name == self.CONTROL_ROWS:
            p, offset = self.ck.t["lm_head.weight"][:2]
            width = self.hidden * 2
            with p.open("rb") as f:
                rows = []
                for token in self.control_ids:
                    f.seek(offset + token * width)
                    row = f.read(width)
                    if len(row) != width:
                        raise S.ConvertError("short Haru control head row")
                    rows.append(row)
            return b"".join(rows)
        t = self.tensors[name]
        if t.src in self.extra and not self.ck.t[t.src][3]:
            # Tensor directory scalars occupy one BF16 element.
            return self.ck.raw(t.src).tobytes()
        return super().float_bytes(name)

    def make_kv(self, name):
        kv = super().make_kv(name)
        kv.update({"haru.pad_token_id": self.control_ids[0], "haru.eop_token_id": self.control_ids[1],
                   "haru.eos_token_id": int(self.ck.text["eos_token_id"])})
        return kv


def dry_run(checkpoint, headers, head=None):
    """Estimate production-layout sizes from saved shard headers."""
    ck = C.Checkpoint.__new__(C.Checkpoint)
    ck.dir = Path(checkpoint)
    ck.config = json.loads((ck.dir / "config.json").read_text(encoding="utf-8"))
    if ck.config.get("model_type") != "haru":
        raise S.ConvertError("header-only planning requires a Haru checkpoint config")
    ck.t = {}
    for key, v in json.loads(Path(headers).read_text(encoding="utf-8")).items():
        lo, hi = v["data_offsets"]
        ck.t[key] = (ck.dir / v["shard"], lo, v["dtype"], v["shape"], hi - lo)
    ck.order = sorted(ck.t, key=lambda k: ck.t[k][:2])
    plan = HaruPlan(ck, head, headers_only=True)
    size = 0

    def tensor(name, dtype, shape, n):
        nonlocal size
        size += (-size) % Q.TENSOR_ALIGN + n
        print(f"{name}\t{dtype}\t{shape}\t{n}")

    for name, t in plan.tensors.items():
        tensor(name, t.type_name, t.ne, t.expected_bytes())
        if t.form in ("F8Q", "FP4Q"):
            rows = t.ne[1] if t.form == "F8Q" else 1
            tensor(name.removesuffix(".weight") + ".scale", "F32", [rows], rows * 4)
    routed, layout = plan._layout(range(plan.n_layers))
    print(f"experts\t{plan.n_layers} layers x {plan.n_expert} experts x {plan.blob} bytes\t{routed}")
    print(f"experts.layout\t{len(layout)} bytes")
    print(f"gguf (dense tensors including audio projectors and control rows)\t{size} bytes")
    # 28 MiB covers tokenizer sections, duplicated vocabulary in metadata, and alignment.
    print(f"estimated pack: {(routed + size + (28 << 20)) / 2**30:.3f} GiB "
          f"(includes ~28 MiB tokenizer, metadata and alignment)")


def build(a, Job, fingerprint, die) -> None:
    config = json.loads((Path(a.checkpoint) / "config.json").read_text(encoding="utf-8"))
    if not a.name and config.get("model_type") == "haru":
        a.name = Path(a.checkpoint).resolve().name
    cls = HaruPlan if config.get("model_type") == "haru" else MoePlan
    Q.build(a, Job, fingerprint, die, cls)
