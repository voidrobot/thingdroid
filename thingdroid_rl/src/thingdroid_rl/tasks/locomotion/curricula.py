"""Omnidirectional locomotion command curriculum."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch

from thingdroid_rl.tasks.common.curricula import resolve_stage
from thingdroid_rl.tasks.locomotion.commands import AxisAlignedVelocityCommand

if TYPE_CHECKING:
    from mjlab.envs import ManagerBasedRlEnv


@dataclass(frozen=True)
class OmniCommandStage:
    """Step-indexed omnidirectional command distribution stage."""

    step: int
    forward_prob: float
    backward_prob: float
    crab_pos_prob: float
    crab_neg_prob: float
    turn_pos_prob: float
    turn_neg_prob: float
    omni_prob: float
    resampling_time_range: tuple[float, float] | None = None

    def __post_init__(self) -> None:
        if self.step < 0:
            raise ValueError(f"OmniCommandStage.step must be non-negative: {self.step}")
        probs = (
            self.forward_prob,
            self.backward_prob,
            self.crab_pos_prob,
            self.crab_neg_prob,
            self.turn_pos_prob,
            self.turn_neg_prob,
            self.omni_prob,
        )
        if any(p < 0.0 for p in probs):
            raise ValueError(f"OmniCommandStage probabilities must be non-negative: {probs}")
        if sum(probs) > 1.0 + 1e-6:
            raise ValueError(f"OmniCommandStage probability sum exceeds 1.0: {sum(probs):.4f}")
        if self.resampling_time_range is not None:
            lo, hi = self.resampling_time_range
            if lo <= 0.0 or hi < lo:
                raise ValueError(
                    f"OmniCommandStage.resampling_time_range must satisfy 0 < lo <= hi: "
                    f"{self.resampling_time_range}"
                )


def omni_command_curriculum(
    env: ManagerBasedRlEnv,
    env_ids: torch.Tensor,
    command_name: str = "twist",
    stages: Sequence[OmniCommandStage] = (),
) -> torch.Tensor:
    """Update omnidirectional command distribution by step stage."""
    del env_ids
    if not stages:
        return torch.tensor(0.0, device=env.device)
    cmd_term = env.command_manager.get_term(command_name)
    assert isinstance(cmd_term, AxisAlignedVelocityCommand)
    active_idx, st = resolve_stage(env.common_step_counter, stages)
    cmd_term.cfg.forward_prob = float(st.forward_prob)
    cmd_term.cfg.backward_prob = float(st.backward_prob)
    cmd_term.cfg.crab_pos_prob = float(st.crab_pos_prob)
    cmd_term.cfg.crab_neg_prob = float(st.crab_neg_prob)
    cmd_term.cfg.turn_pos_prob = float(st.turn_pos_prob)
    cmd_term.cfg.turn_neg_prob = float(st.turn_neg_prob)
    cmd_term.cfg.omni_prob = float(st.omni_prob)
    if st.resampling_time_range is not None:
        cmd_term.cfg.resampling_time_range = st.resampling_time_range
    return torch.tensor(float(active_idx + 1), device=env.device)
