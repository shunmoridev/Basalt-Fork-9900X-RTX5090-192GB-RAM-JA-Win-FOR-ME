"""Clone a .basalt model, replacing named sections without editing the source."""
from __future__ import annotations

import argparse
import json
import math
import struct
from pathlib import Path

import model_sections as sections
from model_file import ModelFile


def clone(base: ModelFile, out: Path, replacements: dict[str, Path | bytes]) -> None:
    """Publish a fresh pack only after every unchanged section matches the source table."""
    if out.exists():
        raise FileExistsError(out)
    if unknown := replacements.keys() - base.sections.keys():
        raise ValueError(f"unknown sections: {', '.join(sorted(unknown))}")
    partial, writer = sections.stage_pack(out)
    try:
        for name, (offset, size, digest) in base.sections.items():
            if name in replacements:
                data = replacements[name]
                if isinstance(data, bytes):
                    writer.add_bytes(name, data)
                else:
                    writer.add_file(name, str(data))
            else:
                writer.add_file(name, base.path, offset, size)
                if writer.entries[-1][3] != digest:
                    raise ValueError(f"{base.path}: section {name} does not match its SHA-256")
        writer.close()
        sections.publish_pack(partial, out, force=False)
    finally:
        writer.f.close()
        partial.unlink(missing_ok=True)


def check_head_i8(base: ModelFile, path: Path, meta: bytes) -> None:
    record = json.loads(base.read("meta"))["head_i8"]
    effective = json.loads(meta)["head_i8"]
    fields = ("section", "in", "out", "bytes", "align", "scales_offset", "scale")
    if any(record[key] != effective[key] for key in fields):
        raise ValueError("head_i8 replacement must keep the source layout")
    width, rows, align = (record[key] for key in ("in", "out", "align"))
    if width <= 0 or rows <= 0 or align <= 0:
        raise ValueError("invalid head_i8 dimensions or alignment")
    scales = width * rows + (-width * rows) % align
    end = scales + 4 * rows
    size = end + (-end) % align
    if (record["section"] != "head_i8" or record["scale"] != "fp32" or record["scales_offset"] != scales
            or record["bytes"] != size or base.section("head_i8")[1] != size):
        raise ValueError("invalid head_i8 section layout in the source pack")
    if path.stat().st_size != size:
        raise ValueError(f"head_i8 replacement must contain {size} bytes")
    with path.open("rb") as handle:
        handle.seek(scales)
        raw = handle.read(4 * rows)
    if len(raw) != 4 * rows or any(not math.isfinite(s) or s < 0 for (s,) in struct.iter_unpack("<f", raw)):
        raise ValueError("head_i8 replacement has invalid row scales")


def replace_pack(src: Path, out: Path, replacements: dict[str, Path], *, drafter: Path | None = None,
                 head_i8: Path | None = None, mtp_experts_q8: Path | None = None) -> None:
    base = ModelFile(str(src))
    data: dict[str, Path | bytes] = dict(replacements)
    if head_i8 is not None:
        if "head_i8" in data:
            raise ValueError("head_i8 was specified twice")
        check_head_i8(base, head_i8, replacements["meta"].read_bytes() if "meta" in data else base.read("meta"))
        data["head_i8"] = head_i8
    if not drafter and mtp_experts_q8 is None and "mtp/draft_vocab" not in data:
        clone(base, out, data)
        return

    meta = json.loads(Path(replacements["meta"]).read_bytes() if "meta" in replacements else base.read("meta"))
    kv = meta["gguf_kv"]
    if mtp_experts_q8 is not None:
        if "mtp/experts" in data or kv.get("general.architecture") != "qwen4exp":
            raise ValueError("--mtp-experts-q8 requires a qwen4exp pack and replaces mtp/experts itself")
        mtp = meta["mtp"]
        if mtp["expert_format"] not in ("q2_0", "q8_0"):
            raise ValueError("unsupported source MTP expert format")
        h, ff, ne = (int(kv["qwen4exp." + key]) for key in
                     ("embedding_length", "expert_feed_forward_length", "expert_count"))
        data["mtp/experts"], _, _ = sections.native_q8_experts(mtp_experts_q8, h, ff, ne)
        mtp.pop("source_sha256", None)
        mtp["expert_format"] = "q8_0"
        mtp["from"] = "Q8_0/BF16 MTP runtime export with native Q8_0 routed experts"
        data["meta"] = json.dumps(meta, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    tokens = kv.get("tokenizer.ggml.tokens")
    vocab = len(tokens) if isinstance(tokens, list) else int(kv.get("qwen4exp.vocab_size", 0))
    if "mtp/draft_vocab" in replacements:
        data["mtp/draft_vocab"] = sections.draft_vocab_bytes(replacements["mtp/draft_vocab"], vocab or None)
    if not drafter:
        clone(base, out, data)
        return

    from dflash2_attach import dflash2_record, staged_section

    if "dflash2" in data or kv.get("general.architecture") != "qwen4exp":
        raise ValueError("--drafter requires a qwen4exp pack and replaces dflash2 itself")
    source = drafter / "model.safetensors"
    config = json.loads((drafter / "config.json").read_text(encoding="utf-8"))
    record = dflash2_record(source, config, int(kv["qwen4exp.embedding_length"]), vocab,
                            int(kv["qwen4exp.block_count"]))
    with staged_section(source, record) as section:
        meta["dflash2"] = record
        data["meta"] = json.dumps(meta, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        data["dflash2"] = section
        clone(base, out, data)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--replace", metavar="SECTION=FILE", action="append", default=[],
                        help="Replace a section. Include related indexes and metadata when the layout changes.")
    parser.add_argument("--drafter", type=Path, help="Replace Qwen4Exp DFlash2 from its safetensors directory.")
    parser.add_argument("--replace-head-i8", type=Path, help="Replace head_i8 with an INT8 code and FP32 scale section of the same shape.")
    parser.add_argument("--mtp-experts-q8", type=Path, metavar="RUNTIME_DIR",
                        help="Copy the MTP runtime export's native Q8_0 experts without requantizing.")
    args = parser.parse_args()
    replacements = {}
    for item in args.replace:
        name, separator, path = item.partition("=")
        if not separator or not name or not path or name in replacements:
            parser.error(f"expected one SECTION=FILE per section, got {item!r}")
        replacements[name] = Path(path)
    if not replacements and args.drafter is None and args.replace_head_i8 is None and args.mtp_experts_q8 is None:
        parser.error("supply --replace, --drafter, --replace-head-i8 or --mtp-experts-q8")
    try:
        replace_pack(args.source, args.output, replacements, drafter=args.drafter, head_i8=args.replace_head_i8,
                     mtp_experts_q8=args.mtp_experts_q8)
    except (KeyError, OSError, ValueError, sections.ConvertError) as exc:
        parser.exit(1, f"replace-pack: {exc}\n")
    print(f"done: {args.output} ({args.output.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
