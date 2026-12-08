"""Shared step-based curriculum primitives for ThingDroid RL tasks."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Protocol

import torch

if TYPE_CHECKING:
    from mjlab.envs import ManagerBasedRlEnv


class StepStage(Protocol):
    """Protocol for step-indexed curriculum stage descriptors."""

    @property
    def step(self) -> int: ...


@dataclass(frozen=True)
class RewardWeightStage:
    """Step-indexed target weight for a reward term."""

    step: int
    weight: float


@dataclass(frozen=True)
class ComRangeStage:
    """Step-indexed symmetric CoM randomization range (meters)."""

    step: int
    range: float


def resolve_stage[TStage: StepStage](step: int, stages: Sequence[TStage]) -> tuple[int, TStage]:
    """Return `(stage_idx, stage)` for the highest stage with `stage.step <= step`."""
    if not stages:
        raise ValueError("Curriculum stages sequence must not be empty.")
    prev_step = -1
    selected_idx = 0
    selected = stages[0]
    for idx, stage in enumerate(stages):
        if stage.step < prev_step:
            raise ValueError(
                f"Curriculum stages must be sorted by non-decreasing step: "
                f"{[s.step for s in stages]}"
            )
        prev_step = stage.step
        if step >= stage.step:
            selected_idx = idx
            selected = stage
    return selected_idx, selected


def reward_weight(
    env: ManagerBasedRlEnv,
    env_ids: torch.Tensor,
    reward_name: str,
    weight_stages: Sequence[RewardWeightStage],
    ramp_steps: int = 0,
) -> torch.Tensor:
    """Step-based reward weight curriculum with optional smooth linear transition window.

    When `ramp_steps > 0`, each stage transition at `stage[i].step` ramps linearly from
    `stage[i-1].weight` to `stage[i].weight` over `[stage[i].step, stage[i].step + ramp_steps]`,
    preserving flat plateaus before each stage while eliminating abrupt Critic value cliffs.
    """
    del env_ids
    term_cfg = env.reward_manager.get_term_cfg(reward_name)
    step = int(env.common_step_counter)
    idx, stage = resolve_stage(step, weight_stages)
    if ramp_steps <= 0 or idx == 0:
        term_cfg.weight = float(stage.weight)
        return torch.tensor(term_cfg.weight, device=env.device)

    prev = weight_stages[idx - 1]
    elapsed = step - stage.step
    if elapsed >= ramp_steps:
        w = float(stage.weight)
    else:
        t = max(0.0, min(1.0, elapsed / float(ramp_steps)))
        w = (1.0 - t) * float(prev.weight) + t * float(stage.weight)
    term_cfg.weight = w
    return torch.tensor(term_cfg.weight, device=env.device)


def com_range_curriculum(
    env: ManagerBasedRlEnv,
    env_ids: torch.Tensor,
    event_name: str = "base_com",
    range_stages: Sequence[ComRangeStage] = (),
) -> torch.Tensor:
    """Ramp the live EventManager CoM randomization range (meters) by training step.

    Requires `event_name` (`base_com`) to run with `mode="reset"` so updated ranges
    take effect on subsequent episode resets.
    """
    del env_ids
    if not range_stages:
        return torch.tensor(0.0, device=env.device)
    event_cfg = env.event_manager.get_term_cfg(event_name)
    _, stage = resolve_stage(env.common_step_counter, range_stages)
    current_range = float(stage.range)
    event_cfg.params["ranges"] = {
        0: (-current_range, current_range),
        1: (-current_range, current_range),
        2: (-current_range, current_range),
    }
    return torch.tensor(current_range, device=env.device)
