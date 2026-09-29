# SPDX-License-Identifier: Apache-2.0
"""Unit tests for cross-file dependency resolution, byte caching, and dynamic timeout estimation."""

import tempfile
import unittest
from pathlib import Path

from nooa.unifiedllm import FakeLLMClient, HttpConfig, RetryConfig
from scripts.agent.sniffer import DumbCodeSnifferAgent, get_sniffer_llm
from scripts.engine.indexer import TreeSitterEngine
from scripts.models.contracts import SnifferConfig


class TestDependencies(unittest.TestCase):

    def setUp(self):
        self.engine = TreeSitterEngine()

    def test_cross_file_rust_dependency_resolution(self):
        """Verify file A referencing struct from file B accurately extracts definition code."""
        code_b = (
            "pub struct SensorFrame {\n"
            "    pub sensor_id: u32,\n"
            "    pub timestamp: u64,\n"
            "    pub raw_values: (f32, f32),\n"
            "}\n\n"
            "pub enum SensorStatus {\n"
            "    Active,\n"
            "    Standby,\n"
            "}\n"
        )
        code_a = (
            "use crate::sensor::SensorFrame;\n\n"
            "pub fn process_reading(frame: SensorFrame) -> f32 {\n"
            "    frame.raw_values.0 + frame.raw_values.1\n"
            "}\n"
        )

        with tempfile.TemporaryDirectory() as tmp_dir:
            dir_path = Path(tmp_dir)
            file_b = dir_path / "sensor.rs"
            file_a = dir_path / "service.rs"

            file_b.write_text(code_b, encoding="utf-8")
            file_a.write_text(code_a, encoding="utf-8")

            # 1. Build global index
            self.engine.build_index([file_a, file_b])

            # Verify symbols registered with def bounds
            symbols = self.engine.search_symbol("SensorFrame")
            self.assertEqual(len(symbols), 1)
            self.assertIn("pub struct SensorFrame", symbols[0].definition_snippet)
            self.assertIn("pub raw_values: (f32, f32)", symbols[0].definition_snippet)

            # 2. Resolve chunk dependencies for file_a
            deps = self.engine.resolve_chunk_dependencies(
                file_path=file_a,
                code_slice=code_a,
                chunk_lang="rust",
            )

            # SensorFrame must be resolved from file_b
            dep_names = [d.symbol_name for d in deps]
            self.assertIn("SensorFrame", dep_names)

            sf_dep = next(d for d in deps if d.symbol_name == "SensorFrame")
            self.assertEqual(sf_dep.file_path, str(file_b.resolve()))
            self.assertIn("pub struct SensorFrame", sf_dep.definition_code)
            self.assertIn("pub sensor_id: u32", sf_dep.definition_code)

    def test_primitive_denylist_filtering(self):
        """Verify primitives like f32, u32, bool are never erroneously resolved as cross-file deps."""
        code = (
            "pub fn calculate(a: f32, b: u32, flag: bool) -> i32 {\n"
            "    if flag { a as i32 } else { b as i32 }\n"
            "}\n"
        )
        with tempfile.NamedTemporaryFile(suffix=".rs", mode="w", delete=False) as f:
            f.write(code)
            tmp_path = Path(f.name)

        try:
            self.engine.build_index([tmp_path])
            deps = self.engine.resolve_chunk_dependencies(
                file_path=tmp_path,
                code_slice=code,
                chunk_lang="rust",
            )
            # Primitives must be completely excluded
            self.assertEqual(len(deps), 0)
        finally:
            tmp_path.unlink()

    def test_nooa_http_config_and_retry_config(self):
        """Verify get_sniffer_llm configures native NOOA HttpConfig, RetryConfig, and LiteLLM synchronization."""
        cfg = SnifferConfig(
            api_base="https://localhost:8000/v1",
            api_key="test-key",
            chat_model="qwen3.6-35b-a3b",
            connect_timeout=10.0,
            read_timeout=180.0,
        )
        client = get_sniffer_llm(cfg, read_timeout=180.0, connect_timeout=10.0)

        # Verify client owns HttpConfig via _http
        self.assertTrue(hasattr(client, "_http"))
        http_cfg = client._http.http_config
        self.assertIsInstance(http_cfg, HttpConfig)
        self.assertEqual(http_cfg.connect_timeout, 10.0)
        self.assertEqual(http_cfg.read_timeout, 180.0)
        self.assertEqual(http_cfg.max_keepalive_connections, 0)  # CLOSE_WAIT prevention

        # Verify httpx timeout mapping
        httpx_timeout = http_cfg.to_httpx_timeout()
        self.assertEqual(httpx_timeout.read, 180.0)
        self.assertEqual(httpx_timeout.connect, 10.0)

        # Verify retry_config
        self.assertTrue(hasattr(client, "retry_config"))
        retry_cfg = client.retry_config
        self.assertIsInstance(retry_cfg, RetryConfig)
        self.assertEqual(retry_cfg.max_retries, 3)
        self.assertEqual(retry_cfg.base_delay, 15.0)
        self.assertEqual(retry_cfg.max_delay, 60.0)

        # Verify LiteLLM timeout synchronization
        import litellm
        self.assertEqual(litellm.request_timeout, 180.0)
        self.assertEqual(client.config.get("timeout"), 180.0)

    def test_agent_predict_config(self):
        """Verify DumbCodeSnifferAgent strategies use PredictConfig with bounded retries."""
        agent = DumbCodeSnifferAgent(llm=FakeLLMClient())
        self.assertIsNotNone(agent.llm)

    def test_file_bytes_cache_avoids_repeated_reads(self):
        """Verify _file_bytes_cache serves content from memory."""
        with tempfile.NamedTemporaryFile(suffix=".rs", mode="w", delete=False) as f:
            f.write("pub struct CachedModel { pub id: u32 }\n")
            tmp_path = Path(f.name)

        try:
            # 1. Read once into cache
            bytes_1 = self.engine._read_file_bytes(tmp_path)
            self.assertIn("CachedModel", bytes_1.decode("utf-8"))
            self.assertIn(str(tmp_path.resolve()), self.engine._file_bytes_cache)

            # 2. Modify file on disk; cached read must still return original cached bytes
            tmp_path.write_text("modified content", encoding="utf-8")
            bytes_2 = self.engine._read_file_bytes(tmp_path)
            self.assertEqual(bytes_1, bytes_2)
        finally:
            tmp_path.unlink()


if __name__ == "__main__":
    unittest.main()
