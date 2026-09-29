# SPDX-License-Identifier: Apache-2.0
"""Unit tests for NOOA contract-based test omission prevention."""

from __future__ import annotations

from unittest.mock import AsyncMock, patch

import pytest
from models import GeneratedTestFunction, RustTestSuiteBlock
from synthesizer import RustTestSynthesizerAgent


def test_rust_test_suite_block_dict_coercion():
    """Verify RustTestSuiteBlock transparently coerces dict {target_fn: test} into list."""
    raw_dict_tests = {
        "calculate_yaw": {
            "target_fn": "calculate_yaw",
            "test_fn_name": "test_calculate_yaw_positive",
            "test_code": "#[test]\nfn test_calculate_yaw_positive() { assert!(true); }",
            "description": "Valid positive yaw calculation",
        },
        "calculate_pitch": {
            # Omitting target_fn explicitly to test key derivation
            "test_fn_name": "test_calculate_pitch_bounds",
            "test_code": "#[test]\nfn test_calculate_pitch_bounds() { assert!(true); }",
            "description": "Boundary pitch limits",
        },
    }

    suite = RustTestSuiteBlock(
        tests=raw_dict_tests,  # type: ignore
        required_imports=["use std::f32::consts::PI;"],
    )

    assert len(suite.tests) == 2
    assert suite.covered_targets == {"calculate_yaw", "calculate_pitch"}
    assert suite.is_complete_for(["calculate_yaw", "calculate_pitch"]) is True
    assert suite.is_complete_for(["calculate_yaw", "calculate_pitch", "calculate_roll"]) is False

    # Check that pitch derived target_fn from dict key
    pitch_test = next(t for t in suite.tests if t.test_fn_name == "test_calculate_pitch_bounds")
    assert pitch_test.target_fn == "calculate_pitch"


def test_rust_test_suite_block_list_compatibility():
    """Verify RustTestSuiteBlock remains 100% compatible with existing list inputs."""
    suite = RustTestSuiteBlock(
        tests=[
            GeneratedTestFunction(
                target_fn="init_sensor",
                test_fn_name="test_init_sensor",
                test_code="#[test]\nfn test_init_sensor() {}",
            )
        ]
    )
    assert len(suite.tests) == 1
    assert suite.covered_targets == {"init_sensor"}
    assert suite.is_complete_for(["init_sensor"]) is True


@pytest.mark.asyncio
async def test_synthesizer_orchestrator_fast_path():
    """Verify that when no targets are omitted in batch, fallback is never invoked."""
    agent = RustTestSynthesizerAgent.__new__(RustTestSynthesizerAgent)

    batch_suite = RustTestSuiteBlock(
        tests=[
            GeneratedTestFunction(
                target_fn="fn_a",
                test_fn_name="test_fn_a",
                test_code="#[test]\nfn test_fn_a() {}",
            ),
            GeneratedTestFunction(
                target_fn="fn_b",
                test_fn_name="test_fn_b",
                test_code="#[test]\nfn test_fn_b() {}",
            ),
        ]
    )

    agent.synthesize_batch = AsyncMock(return_value=batch_suite)
    agent.synthesize_single_test = AsyncMock()

    result = await agent.synthesize_tests(
        code_context="fn fn_a() {} fn fn_b() {}",
        target_functions=["fn_a", "fn_b"],
    )

    agent.synthesize_batch.assert_awaited_once()
    agent.synthesize_single_test.assert_not_awaited()
    assert result.covered_targets == {"fn_a", "fn_b"}


@pytest.mark.asyncio
async def test_synthesizer_orchestrator_detects_omission_and_falls_back():
    """Verify that when LLM omits a target, the orchestrator detects and recovers it."""
    agent = RustTestSynthesizerAgent.__new__(RustTestSynthesizerAgent)

    # Batch LLM only returned fn_a, omitting fn_b
    incomplete_suite = RustTestSuiteBlock(
        tests=[
            GeneratedTestFunction(
                target_fn="fn_a",
                test_fn_name="test_fn_a",
                test_code="#[test]\nfn test_fn_a() {}",
            )
        ],
        required_imports=["use super::*;"],
    )

    recovered_test = GeneratedTestFunction(
        target_fn="fn_b",
        test_fn_name="test_fn_b",
        test_code="#[test]\nfn test_fn_b() { assert_eq!(2, 2); }",
        description="Recovered 1:1 test",
    )

    agent.synthesize_batch = AsyncMock(return_value=incomplete_suite)
    agent.synthesize_single_test = AsyncMock(return_value=recovered_test)

    result = await agent.synthesize_tests(
        code_context="fn fn_a() {} fn fn_b() {}",
        target_functions=["fn_a", "fn_b"],
    )

    # synthesize_single_test must be called for fn_b specifically
    agent.synthesize_batch.assert_awaited_once()
    agent.synthesize_single_test.assert_awaited_once_with(
        code_context="fn fn_a() {} fn fn_b() {}",
        target_fn="fn_b",
        parent_mod_name="super",
    )

    # Resulting suite must contain 100% of targets
    assert result.covered_targets == {"fn_a", "fn_b"}
    assert len(result.tests) == 2
    assert result.is_complete_for(["fn_a", "fn_b"]) is True
