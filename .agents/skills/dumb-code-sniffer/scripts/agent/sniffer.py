# SPDX-License-Identifier: Apache-2.0
"""High-performance DumbCodeSnifferAgent using NOOA PredictStrategy."""

import json
import logging
import os
from pathlib import Path
from typing import Any, List, Optional

from nooa import Agent, strategy
from nooa.config.strategy_config import PredictConfig
from nooa.context_blocks import ScopedContext
from nooa.runtime.event_query import EventQuery
from nooa.strategies.predict import PredictStrategy
from nooa.unifiedllm import HttpConfig, RetryConfig, get_llm_client
from pydantic import ValidationError

from ..models.contracts import DumbFinding, DumbReport, MatchAnchor, SnifferConfig

logger = logging.getLogger(__name__)


def _find_config_files(start_path: Path) -> List[Path]:
    """Traverse upwards from start_path to locate candidate configuration files."""
    found: List[Path] = []
    curr = start_path.resolve()
    while curr != curr.parent:
        candidates = [
            curr / ".agents" / "skills" / "dumb-code-sniffer" / "config.json",
            curr / ".agents" / "skills" / "sextant" / "config.json",
        ]
        for candidate in candidates:
            if candidate.is_file():
                found.append(candidate)
        if found:
            break
        curr = curr.parent
    return found


def load_sniffer_config(config_path: Optional[Path] = None) -> SnifferConfig:
    """Load configuration from dumb-code-sniffer or sextant config.json with environment fallback."""
    config_files = [config_path] if config_path and config_path.is_file() else _find_config_files(Path(__file__))
    merged: dict = {}
    for candidate in config_files:
        try:
            data = json.loads(candidate.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                for k, v in data.items():
                    if k not in merged or (merged[k] is None and v is not None):
                        merged[k] = v
        except json.JSONDecodeError as e:
            logger.error("Syntax error in configuration file %s: %s", candidate, e)
        except OSError as e:
            logger.debug("Configuration file inaccessible %s: %s", candidate, e)

    # Guarantee API key fallback from environment if not present in config files
    if not merged.get("api_key"):
        env_key = os.environ.get("SEXTANT_API_KEY") or os.environ.get("OPENAI_API_KEY", "")
        if env_key:
            merged["api_key"] = env_key

    try:
        return SnifferConfig.model_validate(merged)
    except ValidationError as e:
        logger.warning("Config validation failed (%s). Falling back to default SnifferConfig.", e)
        return SnifferConfig()


# Backward compatibility alias
load_sextant_config = load_sniffer_config


def get_sniffer_llm(
    cfg: Optional[SnifferConfig] = None,
    read_timeout: Optional[float] = None,
    connect_timeout: Optional[float] = None,
    timeout: Optional[float] = None,
):
    """Instantiate unified LLM client using native NOOA HttpConfig and RetryConfig.

    HttpConfig enforces:
    - connect_timeout: 10.0s for TCP handshake (or cfg.connect_timeout).
    - read_timeout: 60.0s between incoming bytes (or cfg.read_timeout). Stream resets timer per byte, ensuring
      large reports are not truncated while frozen/dead connections fail fast in 60s.
    - max_keepalive_connections: 0 to prevent lingering CLOSE_WAIT socket hangs.

    LiteLLM Synchronisation:
    - Sets litellm.request_timeout = read_timeout to prevent LiteLLM's OpenAI provider from
      overriding the httpx client's read_timeout with its 600s/6000s default.
    - Passes timeout=read_timeout into get_llm_client so api_params carries timeout explicitly.
    """
    from enum import Enum
    import litellm

    config = cfg or load_sniffer_config()
    target_read_timeout = read_timeout if read_timeout is not None else timeout
    actual_read_timeout = target_read_timeout if target_read_timeout is not None else getattr(config, "read_timeout", 180.0)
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
        base_delay=15.0,
        max_delay=60.0,
    )

    return get_llm_client(
        f"{provider_str}/{chat_model_str}",
        api_base=config.api_base,
        api_key=config.raw_api_key,
        http_config=http_config,
        retry_config=retry_config,
        timeout=actual_read_timeout,
    )


class DumbCodeSnifferAgent(Agent):
    """Static code smell and architectural anti-pattern auditor.

    ROLE AND SCOPE:
    Audit the given code slice across all functions, types, and control flows.
    Identify structural code smells and architectural shortcuts.
    Do not stop after the first finding.
    Report distinct structural violations found in the slice.

    EVALUATION PRINCIPLES:
    1. Primitive Obsession & Record De-atomization:
       Do not use raw primitives for domain entities. Make illegal states unrepresentable.
       DE-ATOMIZATION RULE: Do not emit separate findings for individual fields within the same
       composite record (struct, class, interface, enum). If multiple fields in a record suffer
       from primitive obsession, aggregate them into a single record-level domain modeling finding.
    2. Brittle Dispatch and Implicit Contracts:
       Do not control core branching logic with fragile string matching.
       Use structured types and exhaustive pattern matching.
    3. Blind Error Swallowing:
       Do not swallow exceptions or hide failure contexts.
       Fail fast and preserve error traces.
    4. Ad-hoc Data Munging:
       Do not parse structured protocols with manual string splitting.
       Use verified decoders, codecs, and serialization libraries.
    5. Leaky States and Mutable Flags:
       Do not patch state transitions with loose boolean flags.
       Model distinct lifecycle states explicitly.

    TRADE-OFF EVALUATION (POSTEL'S LAW):
    Apply the Robustness Principle to every finding before reporting:
    - Distinguish core domain invariants from boundary interfaces.
    - Accept flexible types at external input boundaries.
    - Enforce strict typing inside core domain logic.
    - Do not report deliberate boundary extensibility as a violation.
    - Discard remedies that destroy system extensibility or third-party compatibility.

    SEVERITY CALIBRATION CONTRACT:
    - CRITICAL: Runtime control-flow destruction (unhandled process panic, thread deadlock, infinite blocking, swallowed silent failures).
    - WARNING: Core behavioral domain logic violations (string-based dispatch, unvalidated business state transitions, broken domain invariants).
    - INFO: Declarative record modeling suggestions (unencapsulated record fields at data boundaries, recommended type wrappers).

    REPORTING RULES:
    Populate the findings list with verified structural violations.
    Write concise and precise technical explanations.
    """

    def __init__(
        self,
        llm: Optional[Any] = None,
        cfg: Optional[SnifferConfig] = None,
        timeout: Optional[float] = None,
        **kwargs,
    ) -> None:
        client = llm or get_sniffer_llm(cfg=cfg, timeout=timeout)
        super().__init__(llm=client, **kwargs)

    @strategy(
        PredictStrategy(config=PredictConfig(max_retries=2)),
        ScopedContext(events=EventQuery.current_call()),
    )
    async def audit_code_slice(
        self,
        code_slice: str,
        anchor: MatchAnchor,
        resolved_dependencies: str = "",
    ) -> DumbReport:
        """Perform an exhaustive line-by-line inspection of the code slice and return all detected findings.

        Args:
            code_slice: Complete source code of the AST chunk to inspect.
            anchor: Physical location metadata (file path, line range, byte bounds).
            resolved_dependencies: Full source definitions of external structs, enums, and types
                referenced by this chunk across other files in the project.

        Returns:
            DumbReport with chunk_id and the findings list containing every single architectural
            violation, code smell, or primitive obsession found in the code slice.
        """
        ...
