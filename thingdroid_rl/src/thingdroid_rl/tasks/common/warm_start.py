"""Explicit warm-start runner subclasses replacing import-time monkey-patching.

When ``THINGDROID_WARM_START=1``, loading a checkpoint preserves weights,
observation normalizers, and optimizer state while resetting
``common_step_counter`` and ``current_learning_iteration`` to 0 so step-based
curricula restart cleanly on new motors or tasks.
"""

from __future__ import annotations

import os
from typing import Any

from mjlab.rl import MjlabOnPolicyRunner
from mjlab.tasks.velocity.rl import VelocityOnPolicyRunner

WARM_START_ENV = "THINGDROID_WARM_START"


class _WarmStartMixin:
    def load(self, path: str, *args: Any, **kwargs: Any) -> Any:
        infos = super().load(path, *args, **kwargs)  # type: ignore[misc]
        if os.environ.get(WARM_START_ENV, "") not in ("", "0"):
            restored = self.env.unwrapped.common_step_counter  # type: ignore[attr-defined]
            self.env.unwrapped.common_step_counter = 0  # type: ignore[attr-defined]
            self.current_learning_iteration = 0
            print(
                f"[thingdroid_rl] WARM START from {path}: common_step_counter "
                f"{restored} -> 0, iteration -> 0 (curricula restart; weights/normalizer/optimizer kept)"
            )
        return infos


class WarmStartOnPolicyRunner(_WarmStartMixin, MjlabOnPolicyRunner):
    """MjlabOnPolicyRunner with optional `THINGDROID_WARM_START=1` curriculum reset."""


class WarmStartVelocityOnPolicyRunner(_WarmStartMixin, VelocityOnPolicyRunner):
    """VelocityOnPolicyRunner with optional `THINGDROID_WARM_START=1` curriculum reset."""
