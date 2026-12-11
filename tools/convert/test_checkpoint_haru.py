"""Optional fixtures: published shard headers and three real experts."""
import json
import os
import subprocess
import sys
import tempfile
import unittest
from multiprocessing.pool import ThreadPool
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import checkpoint as C
import checkpoint_qwen35moe as M
from model_file import ModelFile
from test_checkpoint import basalt_values, modelopt_values, write_safetensors
from test_checkpoint_qwen35 import TEXT_CONFIG

FIXTURES = HERE.parents[2]
SAMPLE = FIXTURES / "weights/nvfp4-layer0-sample.safetensors"


class HaruTest(unittest.TestCase):
    @unittest.skipUnless(SAMPLE.is_file(), "needs the official three-expert sample")
    def test_real_expert_bits(self):
        head, start = M.S.read_safetensors_header(SAMPLE)
        ck = C.Checkpoint.__new__(C.Checkpoint)
        ck.t = {}
        for k, v in head.items():
            if k == "__metadata__":
                continue
            a, b = v["data_offsets"]
            ck.t[k] = (SAMPLE, start + a, v["dtype"], v["shape"], b - a)
        plan = M.MoePlan.__new__(M.MoePlan)
        plan.ck, plan.n_expert, plan.nvfp4_layers = ck, 3, {0}
        plan.experts = {0: "lm.layers.0."}
        plan.pad = 128
        for k in list(ck.t):
            if ".experts.255." in k:
                ck.t[k.replace(".255.", ".2.")] = ck.t[k]
        with ThreadPool(1) as pool:
            blob = b"".join(plan._chunks(pool, [0]))
        stride = 5308560
        self.assertEqual(len(blob), 3 * stride)
        self.assertEqual(stride % 144, 0)
        signed_zero_differences = 0
        for slot, e in enumerate((0, 1, 255)):
            offset = slot * stride
            end = (slot + 1) * stride
            scales = np.frombuffer(blob[end-144:end-128], "<f4")
            self.assertEqual(blob[end-132:end], bytes(132))
            self.assertEqual(scales[0], scales[1])
            for i, proj in enumerate(("gate", "up", "down")):
                p = f"lm.layers.0.mlp.experts.{e}.{proj}_proj."
                codes = ck.raw(p + "weight").reshape(ck.t[p + "weight"][3])
                sc = ck.raw(p + "weight_scale").reshape(ck.t[p + "weight_scale"][3])
                gs = ck.values(p + "weight_scale_2")
                self.assertEqual(scales[i].tobytes(), gs.tobytes())
                num_bytes = sc.size + codes.size
                blocks = np.frombuffer(blob, np.uint8, num_bytes, offset)
                cols = 2 * codes.shape[1]
                expected = modelopt_values(codes, sc).astype("f4") * gs
                actual = basalt_values(blocks, cols).astype("f4") * scales[i]
                np.testing.assert_array_equal(actual.view("u4"), expected.view("u4"))
                # artifact/dequant.hpp uses a doubled integer LUT (both zero entries are +0).
                b = blocks.reshape(-1, cols // 64, 36)
                q = b[:, :, 4:].reshape(-1, cols // 64, 4, 8)
                nib = np.concatenate((q & 15, q >> 4), axis=-1)
                lut = np.array([0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12], "f4")
                half_scale = M.Q.UE4M3[b[:, :, :4]] * np.float32(0.5)
                native = (lut[nib] * half_scale[..., None]).reshape(expected.shape) * scales[i]
                np.testing.assert_array_equal(native, expected)
                signed_zero_differences += np.count_nonzero(native.view("u4") != expected.view("u4"))
                offset += num_bytes
            self.assertEqual(offset, end - 144)
        self.assertEqual(signed_zero_differences, 3387867)

    @unittest.skipUnless((FIXTURES / "meta/headers-nvfp4.json").is_file(), "needs the official header inventories")
    def test_header_plans(self):
        for release in ("nvfp4", "bf16"):
            meta = FIXTURES / "meta"
            out = subprocess.check_output([sys.executable, str(HERE / "convert.py"), "--dry-run",
                                           "--checkpoint", str(meta / ("haru-" + release)),
                                           "--headers", str(meta / ("headers-" + release + ".json"))], text=True)
            self.assertIn("48 layers x 256 experts x 5308560 bytes\t65231585280", out)
            dense_bytes = 7294788608 if release == "nvfp4" else 7294398464
            self.assertIn(f"{dense_bytes} bytes", out)
            self.assertIn("blk.47.exp_probs_b.bias\tF32\t[256]\t1024", out)
            self.assertIn("haru.latent_scale\tBF16\t[1]\t2", out)

    def test_invalid_scalar_size(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root / "config.json").write_text("{}")
            for dtype, size in (("F32", 8), ("BF16", 1)):
                with self.subTest(dtype=dtype):
                    write_safetensors(root / "model-00001-of-00001.safetensors",
                                      {"input_scale": (dtype, (), bytes(size))})
                    with self.assertRaisesRegex(C.S.ConvertError, "invalid scalar byte length"):
                        C.Checkpoint(root)

    def test_synthetic_pack(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            h, ff, vocab, latent = 256, 64, 32, 8
            tc = dict(TEXT_CONFIG, model_type="qwen3_5_moe_text", num_hidden_layers=1,
                      layer_types=["full_attention"], hidden_size=h, vocab_size=vocab, eos_token_id=5,
                      linear_num_value_heads=64, num_experts=2, num_experts_per_tok=1,
                      moe_intermediate_size=ff, shared_expert_intermediate_size=ff)
            config = dict(model_type="haru", lm=tc, pad_token_id=7, eop_token_id=9, latent_dim=latent)
            (d / "config.json").write_text(json.dumps(config))
            (d / "tokenizer_config.json").write_text("{}")
            (d / "tokenizer.json").write_text(json.dumps({
                "model": {"type": "BPE", "vocab": {"a": 0, "b": 1}, "merges": [["a", "b"]]},
                "pre_tokenizer": {"pretokenizers": [{"type": "Split", "pattern": {"Regex": C.QWEN35_HF_SPLIT}}]}}))
            tensors = {}

            def bf(k, shape):
                u = (np.arange(int(np.prod(shape)), dtype=np.uint32) % 255 + 0x3e00).astype("<u2")
                tensors[k] = ("BF16", shape, u.tobytes())

            bf("lm_head.weight", (vocab, h))
            bf("lm.embed_tokens.weight", (vocab, h))
            bf("lm.norm.weight", (h,))
            p = "lm.layers.0."
            for k in M.MOE_RULES:
                if k.startswith("linear_attn."):
                    continue
                if "norm" in k:
                    shape = (tc["head_dim"],) if k.startswith("self_attn.") else (h,)
                elif k.endswith(("k_proj.weight", "v_proj.weight")):
                    shape = (tc["head_dim"], h)
                elif k.endswith("o_proj.weight"):
                    shape = (h, 2 * tc["head_dim"])
                elif "shared_expert_gate" in k:
                    shape = (1, h)
                elif "shared_expert." in k:
                    shape = (h, ff) if "down_proj" in k else (ff, h)
                elif k == "mlp.gate.weight":
                    shape = (2, h)
                else:
                    shape = (4 * tc["head_dim"], h)
                bf(p + k, shape)
            tensors[p + "mlp.expert_bias"] = ("F32", (2,), np.array([1.1, -2.2], "<f4").tobytes())
            for stream in ("model_audio_proj.", "user_audio_proj."):
                for k, shape in (("fc1.weight", (h, latent)), ("fc2.weight", (h, h)),
                                 ("fc1.bias", (h,)), ("fc2.bias", (h,)), ("norm.weight", (h,))):
                    bf(stream + k, shape)
            for k in ("latent_bias", "latent_scale", "codec.test", "head.test"):
                bf(k, ())
            for e in range(2):
                for proj in ("gate", "up", "down"):
                    rows, cols = (h, ff) if proj == "down" else (ff, h)
                    stem = p + f"mlp.experts.{e}.{proj}_proj."
                    tensors[stem + "weight"] = ("U8", (rows, cols//2), bytes([0xab]) * (rows*cols//2))
                    tensors[stem + "weight_scale"] = ("F8_E4M3", (rows, cols//16), bytes([56]) * (rows*cols//16))
                    tensors[stem + "weight_scale_2"] = ("F32", (), np.float32(0.5).tobytes())
                    act = 0.25 * (e + 1) if proj != "down" else 1e-7 * (e + 1)
                    tensors[stem + "input_scale"] = ("F32", (), np.float32(act).tobytes())
            shard = d / "model-00001-of-00001.safetensors"
            write_safetensors(shard, tensors)
            pack = d / "test.basalt"
            command = [sys.executable, str(HERE / "convert.py"), "--checkpoint", str(d),
                       "--out", str(pack), "--workers", "1"]
            cpu = dict(os.environ, CUDA_VISIBLE_DEVICES="")
            subprocess.run(command, env=cpu, check=True)
            mf = ModelFile(str(pack))
            meta = json.loads(mf.read("meta"))
            self.assertNotIn("input_scale unused", meta["experts"]["source"])
            self.assertIn("input_scale", meta["experts"]["activation_scales"])
            self.assertNotIn("vision", meta)
            self.assertEqual(meta["mtp"]["layers"], 0)
            self.assertEqual(meta["gguf_kv"]["haru.eop_token_id"], 9)
            self.assertEqual(len(mf.read("experts")), 2 * meta["experts"]["blob_bytes"])
            dense = mf.read("gguf")

            def data(key):
                t = meta["tensors"][key]
                return dense[t["offset"]:t["offset"] + t["bytes"]]

            self.assertEqual(data("blk.0.exp_probs_b.bias"), tensors[p + "mlp.expert_bias"][2])
            self.assertEqual(data("blk.0.exp_act_gu.scale"), np.array([0.25, 0.5], "<f4").tobytes())
            self.assertEqual(data("blk.0.exp_act_down.scale"), np.array([1e-7, 2e-7], "<f4").tobytes())
            self.assertEqual(data("haru.model_audio_proj.fc2.weight"), tensors["model_audio_proj.fc2.weight"][2])
            self.assertEqual(data("haru.latent_bias"), tensors["latent_bias"][2])
            rows = np.frombuffer(tensors["lm_head.weight"][2], "<u2").reshape(vocab, h)
            self.assertEqual(data(M.HaruPlan.CONTROL_ROWS), rows[[7, 9]].tobytes())
            tensors = {k: v for k, v in tensors.items() if ".experts." not in k}
            bf(p + "mlp.experts.gate_up_proj", (2, 2 * ff, h))
            bf(p + "mlp.experts.down_proj", (2, h, ff))
            write_safetensors(shard, tensors)
            ck = C.Checkpoint(d)
            plan = M.HaruPlan(ck)
            self.assertFalse(plan.nvfp4_layers)
            mats = plan._expert_mats(0, 1)
            for (path, offset), key, start in zip(mats, ("gate_up_proj", "gate_up_proj", "down_proj"), (2, 3, 1)):
                u = np.fromfile(path, "<u2", count=ff*h, offset=offset)
                src = tensors[p + "mlp.experts." + key][2]
                self.assertEqual(u.tobytes(), src[start*ff*h*2:(start+1)*ff*h*2])
            subprocess.run(command + ["--force"], env=cpu, check=True)
            bfpack = ModelFile(str(pack))
            self.assertIn("BF16", json.loads(bfpack.read("meta"))["experts"]["source"])
            stride = plan.blob
            blob = bfpack.read("experts")
            self.assertEqual(len(blob), 2 * stride)
            raw_end = stride - plan.pad
            scales = np.frombuffer(blob[stride + raw_end - 16:stride + raw_end], "<f4")
            cursor = stride
            for role, (path, offset) in enumerate(mats):
                rows, cols = (h, ff) if role == 2 else (ff, h)
                matrix = M.S._bf16_to_f32(np.fromfile(path, "<u2", count=ff*h, offset=offset)).reshape(rows, cols)
                codes, block_scales, gs = C.nvfp4_quantize(matrix)
                expected = C.nvfp4_rows(codes, block_scales).tobytes()
                self.assertEqual(blob[cursor:cursor + len(expected)], expected)
                self.assertEqual(scales[role], gs)
                cursor += len(expected)
            del ck.t[p + "mlp.expert_bias"]
            with self.assertRaisesRegex(M.S.ConvertError, "expert_bias"):
                M.HaruPlan(ck)


if __name__ == "__main__":
    unittest.main()
