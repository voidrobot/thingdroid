"""Fall-recovery difficulty curriculum."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch

from thingdroid_rl.tasks.common.curricula import resolve_stage
from thingdroid_rl.tasks.recovery.constants import RECOVERY_BUCKETS

if TYPE_CHECKING:
    from mjlab.envs import ManagerBasedRlEnv


@dataclass(frozen=True)
class RecoveryDifficultyStage:
    """Step-indexed fall-recovery initial pose difficulty stage."""

    step: int
    bucket_probs: tuple[float, ...]
    tilt_scale: float
    joint_noise_scale: float
    crouch_prob: float = 0.0
    crouch_depth: float = 0.0

    def __post_init__(self) -> None:
        if self.step < 0:
            raise ValueError(f"RecoveryDifficultyStage.step must be non-negative: {self.step}")
        if len(self.bucket_probs) != len(RECOVERY_BUCKETS):
            raise ValueError(
                f"bucket_probs length ({len(self.bucket_probs)}) must match "
                f"RECOVERY_BUCKETS ({len(RECOVERY_BUCKETS)})."
            )
        if any(p < 0.0 for p in self.bucket_probs) or sum(self.bucket_probs) <= 0.0:
            raise ValueError(
                f"bucket_probs must be non-negative with positive sum: {self.bucket_probs}"
            )
        if self.tilt_scale < 0.0 or self.joint_noise_scale < 0.0 or self.crouch_depth < 0.0:
            raise ValueError("tilt_scale, joint_noise_scale, and crouch_depth must be non-negative.")
        if not (0.0 <= self.crouch_prob <= 1.0):
            raise ValueError(f"crouch_prob must be in [0, 1]: {self.crouch_prob}")


def recovery_difficulty_curriculum(
    env: ManagerBasedRlEnv,
    env_ids: torch.Tensor,
    event_name: str = "reset_recovery",
    stages: Sequence[RecoveryDifficultyStage] = (),
) -> torch.Tensor:
    """Ramp recovery bucket probabilities, tilt scale, and initial joint noise."""
    del env_ids
    if not stages:
        return torch.tensor(0.0, device=env.device)
    event_cfg = env.event_manager.get_term_cfg(event_name)
    active_idx, st = resolve_stage(env.common_step_counter, stages)
    event_cfg.params["bucket_probs"] = st.bucket_probs
    event_cfg.params["tilt_scale"] = float(st.tilt_scale)
    event_cfg.params["joint_noise_scale"] = float(st.joint_noise_scale)
    event_cfg.params["crouch_prob"] = float(st.crouch_prob)
    event_cfg.params["crouch_depth"] = float(st.crouch_depth)
    return torch.tensor(float(active_idx + 1), device=env.device)
