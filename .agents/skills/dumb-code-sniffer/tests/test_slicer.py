# SPDX-License-Identifier: Apache-2.0
"""Unit tests for multi-language TreeSitterSlicer delegating to LlamaIndex CodeSplitter."""

import tempfile
import unittest
from pathlib import Path

from scripts.engine.slicer import TreeSitterSlicer


class TestTreeSitterSlicer(unittest.TestCase):

    def setUp(self):
        self.slicer = TreeSitterSlicer()

    def test_python_small_file_single_chunk(self):
        code = (
            "def calculate_total(items: list) -> float:\n"
            "    total = 0.0\n"
            "    for item in items:\n"
            "        total += item['price']\n"
            "    return total\n\n"
            "class OrderService:\n"
            "    def submit(self, order_id: str):\n"
            "        if not order_id:\n"
            "            raise ValueError('empty')\n"
            "        return True\n"
        )
        with tempfile.NamedTemporaryFile(suffix=".py", mode="w", delete=False) as f:
            f.write(code)
            tmp_path = Path(f.name)

        try:
            slices = self.slicer.slice_file(tmp_path, target_chunk_lines=500)
            self.assertEqual(len(slices), 1)

            raw_bytes = tmp_path.read_bytes()
            anchor, slice_text = slices[0]
            self.assertEqual(anchor.start_byte, 0)
            self.assertEqual(anchor.end_byte, len(raw_bytes))
            self.assertEqual(raw_bytes.decode("utf-8"), slice_text)
            self.assertEqual(anchor.language, "python")
        finally:
            tmp_path.unlink()

    def test_python_split_budget(self):
        code = (
            "def func_a():\n"
            "    return 1\n\n"
            "def func_b():\n"
            "    return 2\n\n"
            "def func_c():\n"
            "    return 3\n"
        )
        with tempfile.NamedTemporaryFile(suffix=".py", mode="w", delete=False) as f:
            f.write(code)
            tmp_path = Path(f.name)

        try:
            slices = self.slicer.slice_file(tmp_path, target_chunk_lines=3, max_chunk_chars=30)
            self.assertGreaterEqual(len(slices), 2)

            raw_bytes = tmp_path.read_bytes()
            for anchor, slice_text in slices:
                extracted = raw_bytes[anchor.start_byte : anchor.end_byte].decode("utf-8")
                self.assertEqual(extracted, slice_text)
                self.assertEqual(anchor.language, "python")
        finally:
            tmp_path.unlink()

    def test_rust_slicing_zero_drift(self):
        code = (
            "pub fn calculate_joint_torque(pos: f32, vel: f32) -> f32 {\n"
            "    pos * 2.5 + vel * 0.1\n"
            "}\n\n"
            "pub struct JointState {\n"
            "    pub pos: f32,\n"
            "    pub vel: f32,\n"
            "}\n"
        )
        with tempfile.NamedTemporaryFile(suffix=".rs", mode="w", delete=False) as f:
            f.write(code)
            tmp_path = Path(f.name)

        try:
            slices = self.slicer.slice_file(tmp_path, target_chunk_lines=500)
            self.assertEqual(len(slices), 1)

            raw_bytes = tmp_path.read_bytes()
            for anchor, slice_text in slices:
                extracted = raw_bytes[anchor.start_byte : anchor.end_byte].decode("utf-8")
                self.assertEqual(extracted, slice_text)
                self.assertEqual(anchor.language, "rust")
        finally:
            tmp_path.unlink()

    def test_giant_function_statement_level_split(self):
        """Verify that a single giant function is split into chunks respecting max_chunk_chars."""
        lines = ["pub fn giant_handler() {"]
        for i in range(600):
            lines.append(f'    println!("Step {i}: processing data payload block with some details");')
        lines.append("}")
        code = "\n".join(lines)

        with tempfile.NamedTemporaryFile(suffix=".rs", mode="w", delete=False) as f:
            f.write(code)
            tmp_path = Path(f.name)

        try:
            # target 100 lines, 5000 chars
            slices = self.slicer.slice_file(tmp_path, target_chunk_lines=100, max_chunk_chars=5000)
            self.assertGreater(len(slices), 1, "Giant function must be split into multiple chunks")

            raw_bytes = tmp_path.read_bytes()
            for anchor, slice_text in slices:
                self.assertLessEqual(len(slice_text), 5000, f"Chunk exceeded max_chars: {len(slice_text)}")
                extracted = raw_bytes[anchor.start_byte : anchor.end_byte].decode("utf-8")
                self.assertEqual(extracted, slice_text, "Chunk byte slice must exactly match raw bytes")
        finally:
            tmp_path.unlink()

    def test_real_microduck_robotd_main(self):
        """Verify real-world 3,267-line robotd/src/main.rs produces bounded chunks with zero drift."""
        target_path = Path("playground/microduck/robotd/src/main.rs")
        if not target_path.is_file():
            self.skipTest("robotd/src/main.rs not found")

        raw_bytes = target_path.read_bytes()
        slices = self.slicer.slice_file(target_path, target_chunk_lines=500, max_chunk_chars=20000)

        self.assertGreaterEqual(len(slices), 10, "Expected at least 10 chunks for robotd/src/main.rs")
        for idx, (anchor, slice_text) in enumerate(slices):
            # Strict boundary check
            self.assertLessEqual(
                len(slice_text),
                20000,
                f"Chunk {idx+1} exceeded 20000 chars: {len(slice_text)} chars"
            )
            # Strict Zero-Drift check
            extracted = raw_bytes[anchor.start_byte : anchor.end_byte].decode("utf-8", errors="surrogateescape")
            self.assertEqual(extracted, slice_text, f"Chunk {idx+1} failed zero-drift byte verification")
            self.assertEqual(anchor.language, "rust")
            self.assertGreater(anchor.end_line, 0)
            self.assertGreaterEqual(anchor.end_line, anchor.start_line)


if __name__ == "__main__":
    unittest.main()
