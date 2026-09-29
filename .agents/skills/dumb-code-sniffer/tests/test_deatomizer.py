# SPDX-License-Identifier: Apache-2.0
"""Deterministic unit tests for language-agnostic AST record de-atomization."""

from pathlib import Path
import pytest

from scripts.engine.deatomizer import AstDeatomizer
from scripts.engine.indexer import TreeSitterEngine
from scripts.models.contracts import DumbFinding, MatchAnchor, Severity


def test_rust_struct_deatomization():
    """Verify multiple field findings in a Rust struct are aggregated into one record finding."""
    code = b"""
pub struct RobotPolicy {
    pub mode: String,
    pub skills: Vec<String>,
    pub change_error: Option<String>,
}

pub fn execute() {
    let x = 1;
}
"""
    # 3 field-level findings inside RobotPolicy struct
    f1 = DumbFinding(
        finding_id="F1",
        dumb_title="Primitive Obsession: Raw String for Policy Mode",
        severity=Severity.CRITICAL,
        anchor=MatchAnchor(
            file_path="src/policy.rs",
            start_line=3,
            end_line=3,
            start_byte=33,
            end_byte=50,
            language="rust",
        ),
        culprit_code="pub mode: String,",
        violation_explanation="Raw string used for mode.",
        recommended_direction="Use enum.",
    )
    f2 = DumbFinding(
        finding_id="F2",
        dumb_title="Primitive Obsession: Raw String for Skill Names",
        severity=Severity.CRITICAL,
        anchor=MatchAnchor(
            file_path="src/policy.rs",
            start_line=4,
            end_line=4,
            start_byte=55,
            end_byte=79,
            language="rust",
        ),
        culprit_code="pub skills: Vec<String>,",
        violation_explanation="Raw string used for skills.",
        recommended_direction="Use typed IDs.",
    )
    f3 = DumbFinding(
        finding_id="F3",
        dumb_title="Primitive Obsession: Raw String for Change Error",
        severity=Severity.CRITICAL,
        anchor=MatchAnchor(
            file_path="src/policy.rs",
            start_line=5,
            end_line=5,
            start_byte=84,
            end_byte=117,
            language="rust",
        ),
        culprit_code="pub change_error: Option<String>,",
        violation_explanation="Raw string used for error.",
        recommended_direction="Use error enum.",
    )

    deatomizer = AstDeatomizer()
    deatomized = deatomizer.deatomize([f1, f2, f3], file_path="src/policy.rs", raw_bytes=code)

    assert len(deatomized) == 1
    unified = deatomized[0]
    assert "RobotPolicy" in unified.dumb_title
    assert unified.severity == Severity.INFO
    assert unified.finding_id == "RobotPolicy_AGGREGATED_PRIMITIVE_OBSESSION"
    assert "3 unencapsulated primitive fields" in unified.violation_explanation
    # Full struct span
    assert unified.anchor.start_line == 2
    assert unified.anchor.end_line == 6


def test_python_class_deatomization():
    """Verify multiple field findings in a Python class are aggregated into one record finding."""
    code = b"""
class DeviceConfig:
    host: str
    api_key: str
    region: str

def connect():
    pass
"""
    f1 = DumbFinding(
        finding_id="PY1",
        dumb_title="Primitive Obsession: Raw string for host",
        severity=Severity.CRITICAL,
        anchor=MatchAnchor(
            file_path="config.py",
            start_line=3,
            end_line=3,
            start_byte=25,
            end_byte=34,
            language="python",
        ),
        culprit_code="host: str",
        violation_explanation="host is raw string",
        recommended_direction="Use Hostname newtype",
    )
    f2 = DumbFinding(
        finding_id="PY2",
        dumb_title="Primitive Obsession: Raw string for api_key",
        severity=Severity.CRITICAL,
        anchor=MatchAnchor(
            file_path="config.py",
            start_line=4,
            end_line=4,
            start_byte=39,
            end_byte=51,
            language="python",
        ),
        culprit_code="api_key: str",
        violation_explanation="api_key is raw string",
        recommended_direction="Use SecretStr",
    )

    deatomizer = AstDeatomizer()
    deatomized = deatomizer.deatomize([f1, f2], file_path="config.py", raw_bytes=code)

    assert len(deatomized) == 1
    assert "DeviceConfig" in deatomized[0].dumb_title
    assert deatomized[0].severity == Severity.INFO
    assert "2 unencapsulated primitive fields" in deatomized[0].violation_explanation


def test_typescript_interface_deatomization():
    """Verify multiple field findings in a TypeScript interface are aggregated into one record finding."""
    code = b"""
export interface NetworkPacket {
    header: string;
    payload: string;
}
"""
    f1 = DumbFinding(
        finding_id="TS1",
        dumb_title="Primitive Obsession: Raw string header",
        severity=Severity.CRITICAL,
        anchor=MatchAnchor(
            file_path="packet.ts",
            start_line=3,
            end_line=3,
            start_byte=37,
            end_byte=52,
            language="typescript",
        ),
        culprit_code="header: string;",
        violation_explanation="header is raw string",
        recommended_direction="Use Header type",
    )
    f2 = DumbFinding(
        finding_id="TS2",
        dumb_title="Primitive Obsession: Raw string payload",
        severity=Severity.CRITICAL,
        anchor=MatchAnchor(
            file_path="packet.ts",
            start_line=4,
            end_line=4,
            start_byte=57,
            end_byte=73,
            language="typescript",
        ),
        culprit_code="payload: string;",
        violation_explanation="payload is raw string",
        recommended_direction="Use Payload type",
    )

    deatomizer = AstDeatomizer()
    deatomized = deatomizer.deatomize([f1, f2], file_path="packet.ts", raw_bytes=code)

    assert len(deatomized) == 1
    assert "NetworkPacket" in deatomized[0].dumb_title
    assert deatomized[0].severity == Severity.INFO


def test_preserves_non_primitive_obsession_findings():
    """Verify control flow findings like unwrap panic are never collapsed or suppressed."""
    code = b"""
pub struct User {
    pub name: String,
}

pub fn handle() {
    let val = Some(42).unwrap();
}
"""
    f_unwrap = DumbFinding(
        finding_id="UNWRAP1",
        dumb_title="Blind Panic: Direct unwrap in handler",
        severity=Severity.CRITICAL,
        anchor=MatchAnchor(
            file_path="lib.rs",
            start_line=7,
            end_line=7,
            start_byte=50,
            end_byte=80,
            language="rust",
        ),
        culprit_code="let val = Some(42).unwrap();",
        violation_explanation="Direct unwrap will panic",
        recommended_direction="Use ? operator",
    )
    f_field = DumbFinding(
        finding_id="PO1",
        dumb_title="Primitive Obsession: Raw String for name",
        severity=Severity.WARNING,
        anchor=MatchAnchor(
            file_path="lib.rs",
            start_line=3,
            end_line=3,
            start_byte=22,
            end_byte=39,
            language="rust",
        ),
        culprit_code="pub name: String,",
        violation_explanation="Raw string for name",
        recommended_direction="Use Username newtype",
    )

    deatomizer = AstDeatomizer()
    deatomized = deatomizer.deatomize([f_unwrap, f_field], file_path="lib.rs", raw_bytes=code)

    # 1 unwrap + 1 standalone primitive obsession (not aggregated because len == 1)
    assert len(deatomized) == 2
    titles = [d.dumb_title for d in deatomized]
    assert "Blind Panic: Direct unwrap in handler" in titles
    assert "Primitive Obsession: Raw String for name" in titles
