"""Locomotion command curricula (differential-drive and omnidirectional)."""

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
class DiffDriveCommandStage:
    """Step-indexed differential-drive command distribution stage."""

    step: int
    forward_prob: float
    turn_pos_prob: float
    turn_neg_prob: float
    curve_prob: float
    resampling_time_range: tuple[float, float] | None = None


def diff_drive_command_curriculum(
    env: ManagerBasedRlEnv,
    env_ids: torch.Tensor,
    command_name: str = "twist",
    stages: Sequence[DiffDriveCommandStage] = (),
) -> torch.Tensor:
    """Update differential-drive command probabilities & resampling interval by step stage."""
    del env_ids
    if not stages:
        return torch.tensor(0.0, device=env.device)
    cmd_term = env.command_manager.get_term(command_name)
    assert isinstance(cmd_term, AxisAlignedVelocityCommand)
    active_idx, st = resolve_stage(env.common_step_counter, stages)
    cmd_term.cfg.forward_prob = float(st.forward_prob)
    cmd_term.cfg.backward_prob = 0.0
    cmd_term.cfg.crab_pos_prob = 0.0
    cmd_term.cfg.crab_neg_prob = 0.0
    cmd_term.cfg.turn_pos_prob = float(st.turn_pos_prob)
    cmd_term.cfg.turn_neg_prob = float(st.turn_neg_prob)
    cmd_term.cfg.curve_prob = float(st.curve_prob)
    cmd_term.cfg.omni_prob = 0.0
    if st.resampling_time_range is not None:
        cmd_term.cfg.resampling_time_range = st.resampling_time_range
    return torch.tensor(float(active_idx + 1), device=env.device)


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
    cmd_term.cfg.curve_prob = 0.0
    cmd_term.cfg.omni_prob = float(st.omni_prob)
    if st.resampling_time_range is not None:
        cmd_term.cfg.resampling_time_range = st.resampling_time_range
    return torch.tensor(float(active_idx + 1), device=env.device)
