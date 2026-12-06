"""Clone a .basalt model, replacing named sections without editing the source."""
from __future__ import annotations

import argparse
import json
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


def replace_pack(src: Path, out: Path, replacements: dict[str, Path], *, drafter: Path | None = None) -> None:
    base = ModelFile(str(src))
    data: dict[str, Path | bytes] = dict(replacements)
    if not drafter and "mtp/draft_vocab" not in data:
        clone(base, out, data)
        return

    meta = json.loads(Path(replacements["meta"]).read_bytes() if "meta" in replacements else base.read("meta"))
    kv = meta["gguf_kv"]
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
    args = parser.parse_args()
    replacements = {}
    for item in args.replace:
        name, separator, path = item.partition("=")
        if not separator or not name or not path or name in replacements:
            parser.error(f"expected one SECTION=FILE per section, got {item!r}")
        replacements[name] = Path(path)
    if not replacements and args.drafter is None:
        parser.error("supply --replace or --drafter")
    try:
        replace_pack(args.source, args.output, replacements, drafter=args.drafter)
    except (KeyError, OSError, ValueError, sections.ConvertError) as exc:
        parser.exit(1, f"replace-pack: {exc}\n")
    print(f"done: {args.output} ({args.output.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
