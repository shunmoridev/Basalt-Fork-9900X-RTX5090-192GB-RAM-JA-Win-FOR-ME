import io
import json
import struct
import tempfile
import unittest
from contextlib import redirect_stdout
from unittest.mock import patch
from pathlib import Path

import numpy as np

from model_sections import mtp_blob, q2_0, q8_0, q8_0_values
from model_file import ModelFile, ModelWriter, temporary_section
from replace_mtp_sections import expert_section
from replace_pack_sections import main, replace_pack
from verify_pack import verify


class ReplaceSections(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.directory = Path(tmp.name)
        self.source = self.directory / "source.basalt"
        self.output = self.directory / "output.basalt"
        self.replacement = self.directory / "input.bin"
        self.replacement.write_bytes(b"replacement" * 11)
        writer = ModelWriter(str(self.source))
        writer.add_bytes("dflash2", b"stock")
        writer.add_bytes("mtp/dense", b"payload")
        writer.add_bytes("meta", b"{}")
        writer.close()

    def test_replacement_rehashes_and_rejects_overwrite(self):
        before = self.source.read_bytes()
        replace_pack(self.source, self.output, {"dflash2": self.replacement})
        source = ModelFile(str(self.source))
        output = ModelFile(str(self.output))
        self.assertEqual(output.names(), source.names())
        self.assertEqual(output.read("dflash2"), self.replacement.read_bytes())
        self.assertEqual(output.sections["mtp/dense"][2], source.sections["mtp/dense"][2])
        with redirect_stdout(io.StringIO()):
            self.assertTrue(verify(str(self.output), workers=2))
        with self.assertRaises(FileExistsError):
            replace_pack(self.source, self.output, {"dflash2": self.replacement})
        self.assertEqual(self.source.read_bytes(), before)

    def test_corrupt_unchanged_section_prevents_publish(self):
        offset, _ = ModelFile(str(self.source)).section("mtp/dense")
        with self.source.open("r+b") as handle:
            handle.seek(offset)
            handle.write(b"!")
        with self.assertRaisesRegex(ValueError, "does not match its SHA-256"):
            replace_pack(self.source, self.output, {"dflash2": self.replacement})
        self.assertFalse(self.output.exists())
        self.assertEqual(list(self.directory.glob("*.partial")), [])
        with redirect_stdout(io.StringIO()):
            self.assertFalse(verify(str(self.source), workers=2))

    def test_replace_head_i8_cli_checks_layout_and_changes_only_the_head(self):
        source = self.directory / "with-head.basalt"
        meta = {"head_i8": {"section": "head_i8", "in": 16, "out": 4, "bytes": 80,
                            "align": 16, "scales_offset": 64, "scale": "fp32"}}
        writer = ModelWriter(str(source))
        writer.add_bytes("meta", json.dumps(meta).encode())
        writer.add_bytes("head_i8", b"\x00" * 80)
        writer.add_bytes("dflash2", b"stock")
        writer.close()
        before = source.read_bytes()
        with self.assertRaisesRegex(ValueError, "80 bytes"):
            replace_pack(source, self.output, {}, head_i8=self.replacement)
        self.replacement.write_bytes(b"\x7f" * 64 + struct.pack("<4f", -1, 1, 1, 1))
        with self.assertRaisesRegex(ValueError, "invalid row scales"):
            replace_pack(source, self.output, {}, head_i8=self.replacement)
        self.assertFalse(self.output.exists())
        self.replacement.write_bytes(b"\x7f" * 64 + struct.pack("<4f", 1, 1, 1, 1))
        with patch("sys.argv", ["replace_pack_sections.py", str(source), str(self.output),
                                "--replace-head-i8", str(self.replacement)]), redirect_stdout(io.StringIO()):
            main()
        after = ModelFile(str(self.output))
        self.assertEqual(after.read("head_i8"), self.replacement.read_bytes())
        self.assertEqual(after.read("meta"), ModelFile(str(source)).read("meta"))
        self.assertEqual(after.read("dflash2"), b"stock")
        self.assertEqual(source.read_bytes(), before)
        with redirect_stdout(io.StringIO()):
            self.assertTrue(verify(str(self.output), workers=2))

    def test_temporary_section_can_be_reopened(self):
        with temporary_section(directory=self.directory) as section:
            section.write_bytes(b"drafter data")
            self.assertEqual(section.read_bytes(), b"drafter data")
        self.assertFalse(section.parent.exists())

    def test_native_mtp_expert_transcode(self):
        rng = np.random.default_rng(19)
        source = q8_0(rng.standard_normal((192, 64), dtype=np.float32))
        (self.directory / "experts.bin").write_bytes(source)
        (self.directory / "experts.txt").write_text(
            f"format native\ngu_type 8\nd_type 8\nn_expert 1\nn_embd 64\nn_ff 64\nblob_bytes {len(source)}\n")
        expert_section(self.directory, self.output, 64, 64, 1)
        values = q8_0_values(np.frombuffer(source, dtype=np.uint8)).reshape(192, 64)
        expected = mtp_blob(q2_0(values[:128]).reshape(128, 1, 18), q2_0(values[128:]).reshape(64, 1, 18))
        self.assertEqual(self.output.read_bytes(), expected)

    def test_native_mtp_expert_attachment_copies_bytes(self):
        pack = self.directory / "mtp.basalt"
        meta = {"gguf_kv": {"general.architecture": "qwen4exp", "qwen4exp.embedding_length": 64,
                           "qwen4exp.expert_feed_forward_length": 64, "qwen4exp.expert_count": 1},
                "mtp": {"expert_format": "q2_0"}}
        writer = ModelWriter(str(pack))
        sections = {"dflash2": b"other draft", "mtp/dense": b"dense", "mtp/draft_vocab": b"vocab", "hc_fp8": b"hc"}
        for name, blob in sections.items():
            writer.add_bytes(name, blob)
        writer.add_bytes("mtp/experts", b"old experts")
        writer.add_bytes("meta", json.dumps(meta).encode())
        writer.close()
        size = 3 * 64 * 2 * 34
        raw = (self.directory / "experts.bin")
        fields = (self.directory / "experts.txt")
        fields.write_text(f"format native\ngu_type 8\nd_type 8\nn_expert 1\nn_embd 64\nn_ff 64\nblob_bytes {size}\n")
        raw.write_bytes(b"short")
        with self.assertRaisesRegex(ValueError, "expected native Q8_0"):
            replace_pack(pack, self.output, {}, mtp_experts_q8=self.directory)
        expected = np.random.default_rng(19).bytes(size)
        raw.write_bytes(expected)
        with patch("sys.argv", ["replace_pack_sections.py", str(pack), str(self.output),
                                "--mtp-experts-q8", str(self.directory)]), redirect_stdout(io.StringIO()):
            main()
        out = ModelFile(str(self.output))
        self.assertEqual(out.read("mtp/experts"), expected)
        self.assertEqual(json.loads(out.read("meta"))["mtp"]["expert_format"], "q8_0")
        self.assertEqual(ModelFile(str(pack)).read("mtp/experts"), b"old experts")
        for name, data in sections.items():
            self.assertEqual(out.read(name), data)


if __name__ == "__main__":
    unittest.main()
