# SPDX-License-Identifier: Apache-2.0
"""Rust Unit Test Synthesizer Agent using NOOA PredictStrategy."""

from __future__ import annotations

import asyncio
import logging
from enum import Enum
from typing import Any, List, Optional

from nooa import Agent, strategy
from nooa.config.strategy_config import PredictConfig
from nooa.context_blocks import ScopedContext
from nooa.runtime.event_query import EventQuery
from nooa.strategies.predict import PredictStrategy
from nooa.unifiedllm import HttpConfig, RetryConfig, get_llm_client

from models import ArchitectConfig, GeneratedTestFunction, ModuleContext, RustTestSuiteBlock

logger = logging.getLogger(__name__)


def get_architect_llm(
    cfg: Optional[ArchitectConfig] = None,
    read_timeout: Optional[float] = None,
    connect_timeout: Optional[float] = None,
):
    """Instantiate unified LLM client using native NOOA HttpConfig and RetryConfig.

    HttpConfig enforces:
    - connect_timeout: 10.0s for TCP handshake (or cfg.connect_timeout).
    - read_timeout: 60.0s between incoming bytes (or cfg.read_timeout). Stream resets timer per byte, ensuring
      large token generations are not truncated while frozen/dead connections fail fast in 60s.
    - max_keepalive_connections: 0 to prevent lingering CLOSE_WAIT socket hangs.

    LiteLLM Synchronisation:
    - Sets litellm.request_timeout = read_timeout to prevent LiteLLM's OpenAI provider from
      overriding the httpx client's read_timeout with its 600s/6000s default.
    - Passes timeout=read_timeout into get_llm_client so api_params carries timeout explicitly.
    """
    import litellm

    config = cfg or ArchitectConfig.load()
    actual_read_timeout = read_timeout if read_timeout is not None else getattr(config, "read_timeout", 60.0)
    actual_connect_timeout = connect_timeout if connect_timeout is not None else getattr(config, "connect_timeout", 10.0)

    # Prevent LiteLLM from overriding httpx read_timeout with 600s/6000s default in OpenAI provider
    litellm.request_timeout = actual_read_timeout

    provider_str = config.provider.value if isinstance(config.provider, Enum) else str(config.provider)
    chat_model_str = str(config.chat_model)

    http_config = HttpConfig(
        connect_timeout=actual_connect_timeout,
        read_timeout=actual_read_timeout,
        max_keepalive_connections=0,
    )
    retry_config = RetryConfig(
        max_retries=3,
        base_delay=1.0,
        max_delay=30.0,
    )

    return get_llm_client(
        f"{provider_str}/{chat_model_str}",
        api_base=config.api_base,
        api_key=config.raw_api_key,
        http_config=http_config,
        retry_config=retry_config,
        timeout=actual_read_timeout,
    )


class RustTestSynthesizerAgent(Agent):
    """Specialized Agent for synthesizing robust Rust unit tests.

    ROLE AND SCOPE:
    You are an expert Rust test engineer. Your task is to write high-value, deterministic unit tests
    for the specified target functions based on the provided production code context.

    CORE TESTING PRINCIPLES:
    1. Scope & White-box Context:
       - The generated tests reside inside the canonical inline `#[cfg(test)] mod tests` block of the source file.
       - Because you are in the same source file, you have complete white-box access to all private functions,
         struct fields, internal enums, and helper methods.
       - Only write tests for the functions and methods listed in `target_functions`.

    2. Behavioral Contracts & Invariants:
       - Understand the contract and causal guarantees of each function or object method.
       - Verify that mathematical properties, state transitions, or return values strictly satisfy
         the contract under both typical and boundary conditions.

    3. STRICT ASSERTION INVARIANT (NO STUBBING):
       - Every single test function MUST contain at least one valid assertion (`assert!`, `assert_eq!`, `assert_ne!`, `assert_matches!`)
         or the `#[should_panic]` attribute.
       - Empty test functions (`fn test_foo() {}`) or tests containing only comments or un-asserted calls are strictly REJECTED.
       - The assertions must be strict enough that the test WOULD FAIL if the implementation returned a wrong constant.

    4. Compile Safety & Clean Output:
       - `use super::*;` is always in effect inside `mod tests`.
       - If additional standard library items are required (e.g. `std::time::Duration`), list them in `required_imports`.
       - Each test in `tests` must have `test_fn_name` starting with `test_` and `test_code` containing
         the full `#[test]` function declaration.
    """

    def __init__(
        self,
        llm: Optional[Any] = None,
        cfg: Optional[ArchitectConfig] = None,
        **kwargs,
    ) -> None:
        client = llm or get_architect_llm(cfg=cfg)
        super().__init__(llm=client, **kwargs)

    @strategy(
        PredictStrategy(config=PredictConfig(max_retries=2)),
        ScopedContext(events=EventQuery.current_call()),
    )
    async def synthesize_single_test(
        self,
        code_context: str,
        target_fn: str,
        parent_mod_name: str = "super",
    ) -> GeneratedTestFunction:
        """Synthesize a comprehensive unit test for exactly one target function or method.

        MANDATORY 1:1 CONTRACT:
        - You must synthesize a single GeneratedTestFunction specifically covering `target_fn`.
        - `target_fn` MUST match the requested target name.
        - `test_fn_name` must start with `test_`.
        - `test_code` must contain the complete `#[test]` function declaration.
        """
        ...

    @strategy(
        PredictStrategy(config=PredictConfig(max_retries=2)),
        ScopedContext(events=EventQuery.current_call()),
    )
    async def synthesize_batch(
        self,
        code_context: str,
        target_functions: List[str],
        parent_mod_name: str = "super",
    ) -> RustTestSuiteBlock:
        """Synthesize unit tests for a batch of target functions in the provided Rust code context.

        MANDATORY BATCH CONTRACT:
        - You MUST provide unit tests covering every single function listed in `target_functions`.
        - Output tests either as a dictionary mapping {target_fn: GeneratedTestFunction} or as a list of GeneratedTestFunction.
        - Do NOT omit any function from `target_functions`.
        """
        ...

    async def synthesize_tests(
        self,
        code_context: str,
        target_functions: List[str],
        parent_mod_name: str = "super",
        module_context: Optional[ModuleContext | str] = None,
    ) -> RustTestSuiteBlock:
        """Synthesize unit tests with NOOA contract audit, enriched context, and zero-omission fallback.

        1. Deduplication: Ensures duplicate target names do not trigger false omission fallbacks.
        2. Context Enrichment: Prepend module domain types, enums, and constants if available.
        3. Fast-Path: Synthesizes tests using synthesize_batch for all target functions.
        4. Contract Audit: Compares returned test targets against requested `target_functions`.
        5. Zero-Omission Fallback: Synthesizes dedicated tests for any missing targets using synthesize_single_test.
        """
        unique_targets = list(dict.fromkeys(target_functions))
        if not unique_targets:
            return RustTestSuiteBlock(tests=[], required_imports=[])

        effective_context = code_context
        if module_context:
            if isinstance(module_context, ModuleContext):
                ctx_str = module_context.to_prompt_section()
            elif isinstance(module_context, str):
                ctx_str = module_context.strip()
            else:
                ctx_str = ""
            if ctx_str:
                effective_context = f"{ctx_str}\n\n### Target Implementation Code\n{code_context}"

        # 1. Fast-path: micro-batch synthesis
        suite: RustTestSuiteBlock = await self.synthesize_batch(
            code_context=effective_context,
            target_functions=unique_targets,
            parent_mod_name=parent_mod_name,
        )

        # 2. Contract Audit: detect any dropped targets
        if isinstance(suite, RustTestSuiteBlock):
            covered = suite.covered_targets
        else:
            tests_list = getattr(suite, "tests", [])
            covered = {t.target_fn for t in tests_list if getattr(t, "target_fn", None)}

        missing = [fn for fn in unique_targets if fn not in covered]

        # 3. Slow-path: targeted 1:1 fallback for omitted functions
        if missing:
            logger.warning(
                "NOOA Contract Audit: Detected %d omitted targets (%s). Triggering targeted 1:1 fallback...",
                len(missing),
                missing,
            )
            fallback_tasks = [
                self.synthesize_single_test(
                    code_context=code_context,
                    target_fn=fn,
                    parent_mod_name=parent_mod_name,
                )
                for fn in missing
            ]
            fallback_results = await asyncio.gather(*fallback_tasks, return_exceptions=True)
            merged_tests: list[GeneratedTestFunction] = list(suite.tests)
            failed_fallbacks: list[tuple[str, Exception]] = []

            for fn, res in zip(missing, fallback_results):
                if isinstance(res, GeneratedTestFunction):
                    merged_tests.append(res)
                elif isinstance(res, Exception):
                    logger.error(
                        "Targeted 1:1 fallback synthesis failed for target '%s': %s",
                        fn,
                        res,
                        exc_info=res,
                    )
                    failed_fallbacks.append((fn, res))
                else:
                    logger.warning(
                        "Targeted 1:1 fallback synthesis returned unexpected type %s for target '%s'",
                        type(res).__name__,
                        fn,
                    )

            if failed_fallbacks:
                logger.warning(
                    "Zero-omission fallback incomplete: %d/%d fallback targets failed synthesis (%s)",
                    len(failed_fallbacks),
                    len(missing),
                    [f[0] for f in failed_fallbacks],
                )

            suite = RustTestSuiteBlock(
                tests=merged_tests,
                required_imports=suite.required_imports,
            )

        return suite

    @strategy(
        PredictStrategy(config=PredictConfig(max_retries=2)),
        ScopedContext(events=EventQuery.current_call()),
    )
    async def repair_tests(
        self,
        code_context: str,
        broken_suite: RustTestSuiteBlock,
        compiler_errors: str,
        parent_mod_name: str = "super",
    ) -> RustTestSuiteBlock:
        """Repair uncompiling or failing Rust unit tests using compiler diagnostic errors.

        ROLE AND SCOPE:
        You are an expert Rust compiler engineer. A previously synthesized test suite failed compilation or test assertions.
        Your task is to fix the imports and test code based on the compiler error diagnostics (stderr).

        DIAGNOSTIC REPAIR RULES:
        1. Fix Unresolved Imports (E0432 / E0433):
           - In inline `mod tests`, `use super::*;` is already in effect.
           - Do NOT invent non-existent submodules or crates.
           - If a symbol is defined in the parent module, it is already accessible via `use super::*;`.
           - Remove invalid import items from `required_imports`.
        2. Fix Syntax & Assertion Errors:
           - Correct argument types, counts, or expected return values as flagged by the compiler.
           - You have full access to private fields and functions in this module.
        3. STRICT ANTI-STUBBING MANDATE:
           - You are strictly FORBIDDEN from deleting assertions or leaving empty test functions (`fn test() {}`).
           - Every repaired test must retain valid assertions (`assert!`, `assert_eq!`, etc.).
        4. Preserve Working Tests:
           - Keep all test functions that were correct and fix only the broken ones.

        Returns:
            RustTestSuiteBlock containing repaired test functions and verified required imports.
        """
        ...
