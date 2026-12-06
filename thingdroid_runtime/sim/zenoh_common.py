"""Shared Zenoh constants and client-session helper for `thingdroid_runtime/sim`."""

from __future__ import annotations

import json
import time

import zenoh

DEFAULT_ENDPOINT = "tcp/127.0.0.1:7447"

KEY_HAL_HELLO = "td/hal/hello"
KEY_HAL_STEP = "td/hal/step"
KEY_CMD_VEL = "td/cmd/vel"
KEY_CMD_MODE = "td/cmd/mode"
KEY_STATE = "td/state"
KEY_SAFETY_FALL = "td/safety/fall"
KEY_SIM_DISTURB = "td/sim/disturb"


def open_zenoh_client(
    endpoint: str,
    label: str,
    max_attempts: int | None = None,
    retry_delay_s: float = 0.3,
) -> zenoh.Session:
    """Open a Zenoh client session to `endpoint` with retry."""
    cfg = zenoh.Config()
    cfg.insert_json5("mode", '"client"')
    cfg.insert_json5("scouting/multicast/enabled", "false")
    cfg.insert_json5("connect/endpoints", json.dumps([endpoint]))
    attempt = 0
    while True:
        attempt += 1
        try:
            return zenoh.open(cfg)
        except Exception as exc:
            if max_attempts is not None and attempt >= max_attempts:
                raise RuntimeError(
                    f"[{label}] failed to connect to zenoh hub at {endpoint} after {attempt} attempts: {exc}"
                ) from exc
            print(f"[{label}] waiting for zenoh hub at {endpoint}: {exc}", flush=True)
            time.sleep(retry_delay_s)
