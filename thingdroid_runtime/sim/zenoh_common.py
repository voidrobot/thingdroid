"""Shared Zenoh UDS + SHM constants and client-session helper for `thingdroid_runtime/sim`."""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

import zenoh

ENV_ZENOH_SOCKET = "THINGDROID_ZENOH_SOCKET"

KEY_HAL_HELLO = "td/hal/hello"
KEY_HAL_STEP = "td/hal/step"
KEY_CMD_VEL = "td/cmd/vel"
KEY_CMD_MODE = "td/cmd/mode"
KEY_STATE = "td/state"
KEY_SAFETY_FALL = "td/safety/fall"
KEY_SIM_DISTURB = "td/sim/disturb"


def default_socket_path() -> str:
    """Resolve canonical local UDS socket path matching `thingdroid_ipc::default_socket_path`."""
    env_sock = os.environ.get(ENV_ZENOH_SOCKET, "").strip()
    if env_sock:
        return env_sock
    runtime_dir = os.environ.get("XDG_RUNTIME_DIR", "").strip()
    if runtime_dir:
        return str(Path(runtime_dir) / "thingdroid" / "zenoh.sock")
    return "/tmp/thingdroid/zenoh.sock"


def format_uds_endpoint(socket_or_endpoint: str) -> str:
    if socket_or_endpoint.startswith(("unixsock-stream/", "tcp/", "udp/")):
        return socket_or_endpoint
    return f"unixsock-stream/{socket_or_endpoint}"


def open_zenoh_client(
    socket_or_endpoint: str,
    label: str,
    max_attempts: int | None = None,
    retry_delay_s: float = 0.3,
) -> zenoh.Session:
    """Open an isolated local UDS + Shared Memory Zenoh client session with retry."""
    endpoint = format_uds_endpoint(socket_or_endpoint)
    cfg = zenoh.Config()
    cfg.insert_json5("mode", '"client"')
    cfg.insert_json5("scouting/multicast/enabled", "false")
    cfg.insert_json5("connect/endpoints", json.dumps([endpoint]))
    cfg.insert_json5("transport/shared_memory/enabled", "true")
    attempt = 0
    while True:
        attempt += 1
        try:
            return zenoh.open(cfg)
        except Exception as exc:
            if max_attempts is not None and attempt >= max_attempts:
                raise RuntimeError(
                    f"[{label}] failed to connect to thingdroid-ipcd at {endpoint} after {attempt} attempts: {exc}"
                ) from exc
            print(f"[{label}] waiting for thingdroid-ipcd at {endpoint}: {exc}", flush=True)
            time.sleep(retry_delay_s)
