"""Clone a Qwen4Exp one-copy pack with an MTP runtime export in Q8_0/BF16."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

import checkpoint
import model_sections as sections
from model_file import ModelFile
from replace_pack_sections import clone


def dense_index(lines):
    entries = {}
    for line in lines.splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        name, kind, rows, cols, offset, size = line.split()
        if name in entries:
            raise ValueError(f"duplicate dense tensor: {name}")
        entries[name] = kind, int(rows), int(cols), int(offset), int(size)
    return entries


def dense_sections(pack, runtime, scratch, meta):
    """Copy trained dense rows verbatim and replace their relocated HC matrices in place."""
    expected = dense_index(pack.read("mtp/dense.index").decode())
    expected = {name: row[:3] for name, row in expected.items() if not name.startswith("self_attn.indexer.")}
    hc = meta["hc_fp8"]["tensors"]
    relocated = {name.removeprefix("mtp."): row for name, row in hc.items() if name.startswith("mtp.")}
    expected.update({name: ("bf16", row["rows"], row["cols"]) for name, row in relocated.items()})
    dense = dense_index((runtime / "dense.txt").read_text(encoding="utf-8"))
    if {key: row[:3] for key, row in dense.items()} != expected:
        raise ValueError("MTP runtime dense types or shapes differ from the pack's MTP layer")

    out_dense, out_hc = scratch / "dense.bin", scratch / "hc_fp8.bin"
    src = (runtime / "dense.bin").read_bytes()
    if not pack.verify("hc_fp8"):
        raise ValueError("the input pack's hc_fp8 hash differs")
    out_hc.write_bytes(pack.read("hc_fp8"))
    index = []
    end = 0
    with out_dense.open("wb") as blob, out_hc.open("r+b") as fp8:
        for name, (kind, rows, cols, off, size) in sorted(dense.items(), key=lambda item: item[1][3]):
            width = rows * cols
            size_expected = {"q8_0": width // 32 * 34, "bf16": width * 2, "f32": width * 4}[kind]
            if size != size_expected or off < end or off + size > len(src):
                raise ValueError(f"invalid dense export range for {name}")
            end = off + size
            data = src[off:end]
            if name in relocated:
                row = relocated[name]
                codes, scales = checkpoint.fp8_row_quantize(
                    sections._bf16_to_f32(np.frombuffer(data, dtype="<u2")).reshape(rows, cols))
                fp8.seek(row["codes"])
                fp8.write(codes.tobytes())
                fp8.seek(row["scales"])
                fp8.write(scales.astype("<u2").tobytes())
            else:
                blob.write(b"\0" * (-blob.tell() % 256))
                index.append(f"{name} {kind} {rows} {cols} {blob.tell()} {size}\n")
                blob.write(data)
    return {"mtp/dense": out_dense, "mtp/dense.index": "".join(index).encode(), "hc_fp8": out_hc}


def expert_section(runtime, output, h, ff, ne):
    fields = dict(line.split() for line in (runtime / "experts.txt").read_text(encoding="utf-8").splitlines() if line)
    gu_bytes, down_bytes = ff * (h // 32) * 34, h * (ff // 32) * 34
    stride = 2 * gu_bytes + down_bytes
    required = {"format": "native", "gu_type": "8", "d_type": "8", "n_expert": str(ne),
                "n_embd": str(h), "n_ff": str(ff), "blob_bytes": str(stride)}
    src = runtime / "experts.bin"
    if h % 64 or ff % 64 or any(fields.get(k) != v for k, v in required.items()) or src.stat().st_size != ne * stride:
        raise ValueError("expected native Q8_0 gate/up/down on the pack's MTP geometry")
    with src.open("rb") as stream, output.open("wb") as converted:
        for _ in range(ne):
            raw = np.frombuffer(stream.read(stride), dtype=np.uint8)
            if raw.size != stride:
                raise ValueError("short read from the MTP expert export")
            gu = sections.q8_0_values(raw[:2 * gu_bytes])
            down = sections.q8_0_values(raw[2 * gu_bytes:])
            if not np.isfinite(gu).all() or not np.isfinite(down).all():
                raise ValueError("non-finite MTP expert weights")
            converted.write(sections.mtp_blob(sections.q2_0(gu).reshape(2 * ff, h // 64, 18),
                                             sections.q2_0(down).reshape(h, ff // 64, 18)))
    return output


def replace_mtp(pack_path, runtime, output):
    if output.exists():
        raise FileExistsError(output)
    pack = ModelFile(str(pack_path))
    meta = json.loads(pack.read("meta"))
    kv = meta["gguf_kv"]
    if kv.get("general.architecture") != "qwen4exp" or meta["mtp"]["expert_format"] != "q2_0":
        raise ValueError("expected a Qwen4Exp pack with a native Q2_0 MTP layer")
    h, ff, ne = (int(kv["qwen4exp." + key]) for key in ("embedding_length", "expert_feed_forward_length", "expert_count"))
    with TemporaryDirectory(prefix="basalt-mtp-") as work:
        scratch = Path(work)
        data = dense_sections(pack, runtime, scratch, meta)
        print("repacked dense tensors and HC", flush=True)
        data["mtp/experts"] = expert_section(runtime, scratch / "experts.bin", h, ff, ne)
        print("transcoded MTP experts", flush=True)
        meta["mtp"].pop("source_sha256", None)
        meta["mtp"].update({"dense": {"tuning": None},
                            "from": "Q8_0/BF16 MTP runtime export with routed experts re-quantized to Q2_0"})
        data["meta"] = json.dumps(meta, ensure_ascii=False, separators=(",", ":")).encode()
        clone(pack, output, data)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("pack", "runtime", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    try:
        replace_mtp(args.pack, args.runtime, args.output)
    except (ValueError, KeyError, OSError) as exc:
        parser.exit(1, f"replace-mtp: {exc}\n")
    print(f"done: {args.output} ({args.output.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
