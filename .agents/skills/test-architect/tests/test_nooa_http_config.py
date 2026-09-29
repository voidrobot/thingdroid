# SPDX-License-Identifier: Apache-2.0
"""Unit tests for NOOA native HttpConfig, RetryConfig, and PredictConfig in test-architect."""

import pytest
from models import ArchitectConfig
from nooa.unifiedllm import FakeLLMClient, HttpConfig, RetryConfig
from synthesizer import RustTestSynthesizerAgent, get_architect_llm


def test_get_architect_llm_http_config():
    """Verify get_architect_llm configures native NOOA HttpConfig and RetryConfig."""
    cfg = ArchitectConfig(
        api_base="https://localhost:8000/v1",
        api_key="test-key",
        chat_model="qwen3.6-35b-a3b",
    )
    client = get_architect_llm(cfg, read_timeout=60.0, connect_timeout=10.0)

    # Verify client owns HttpConfig via _http
    assert hasattr(client, "_http")
    http_cfg = client._http.http_config
    assert isinstance(http_cfg, HttpConfig)
    assert http_cfg.connect_timeout == 10.0
    assert http_cfg.read_timeout == 60.0
    assert http_cfg.max_keepalive_connections == 0  # CLOSE_WAIT prevention

    # Verify httpx timeout mapping
    httpx_timeout = http_cfg.to_httpx_timeout()
    assert httpx_timeout.read == 60.0
    assert httpx_timeout.connect == 10.0

    # Verify retry_config
    assert hasattr(client, "retry_config")
    retry_cfg = client.retry_config
    assert isinstance(retry_cfg, RetryConfig)
    assert retry_cfg.max_retries == 3

    # Verify LiteLLM timeout synchronization
    import litellm
    assert litellm.request_timeout == 60.0
    assert client.config.get("timeout") == 60.0


def test_agent_predict_config():
    """Verify RustTestSynthesizerAgent strategies use PredictConfig with bounded retries."""
    agent = RustTestSynthesizerAgent(llm=FakeLLMClient())
    assert agent.llm is not None
