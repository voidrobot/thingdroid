"""Unit test verifying ModuleContext extraction via Tree-sitter AST."""
from pathlib import Path
from models import ModuleContext
from preprocessor import RustASTPreprocessor

SAMPLE_RUST_MODULE = b"""//! Module for sensor telemetry and calibration.
//!
//! Provides timestamped packets and filtering.

pub const MAX_PACKET_SIZE: usize = 1024;
const DEFAULT_TIMEOUT_MS: u64 = 50;

pub struct TelemetryPacket {
    pub seq: u64,
    pub timestamp_ns: u64,
    pub payload: Vec<u8>,
}

#[derive(Debug, PartialEq, Eq)]
pub enum SensorStatus {
    Ok,
    Degraded(u8),
    Offline,
}

pub type PacketResult = Result<TelemetryPacket, &'static str>;

pub fn parse_packet(raw: &[u8]) -> PacketResult {
    if raw.is_empty() {
        Err("Empty buffer")
    } else {
        Ok(TelemetryPacket { seq: 1, timestamp_ns: 0, payload: raw.to_vec() })
    }
}
"""

def test_extract_module_context(tmp_path: Path):
    mod_file = tmp_path / "sensor.rs"
    mod_file.write_bytes(SAMPLE_RUST_MODULE)

    preprocessor = RustASTPreprocessor()
    tree = preprocessor.parse_code(SAMPLE_RUST_MODULE)
    ctx = preprocessor.extract_module_context(mod_file, SAMPLE_RUST_MODULE, tree)

    assert isinstance(ctx, ModuleContext)
    assert ctx.file_path == str(mod_file)

    # 1. Verify docstrings
    assert len(ctx.docstrings) >= 2
    assert "Module for sensor telemetry" in ctx.docstrings[0]

    # 2. Verify structs
    assert len(ctx.struct_definitions) == 1
    assert "pub struct TelemetryPacket" in ctx.struct_definitions[0]
    assert "pub seq: u64" in ctx.struct_definitions[0]

    # 3. Verify enums
    assert len(ctx.enum_definitions) == 1
    assert "pub enum SensorStatus" in ctx.enum_definitions[0]
    assert "Degraded(u8)" in ctx.enum_definitions[0]

    # 4. Verify type aliases
    assert len(ctx.type_aliases) == 1
    assert "pub type PacketResult" in ctx.type_aliases[0]

    # 5. Verify constants
    assert len(ctx.constants) == 2
    assert any("MAX_PACKET_SIZE" in c for c in ctx.constants)
    assert any("DEFAULT_TIMEOUT_MS" in c for c in ctx.constants)

    # 6. Verify prompt section formatting
    prompt_sec = ctx.to_prompt_section()
    assert "### Module Purpose & Documentation" in prompt_sec
    assert "### Struct Definitions" in prompt_sec
    assert "### Enum Definitions" in prompt_sec
    assert "### Type Aliases" in prompt_sec
    assert "### Constants" in prompt_sec
