"""Shared reward terms across ThingDroid RL tasks."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from mjlab.managers.scene_entity_config import SceneEntityCfg

if TYPE_CHECKING:
    from mjlab.envs import ManagerBasedRlEnv

_DEFAULT_ROBOT_CFG = SceneEntityCfg("robot")


def dof_torques_l2(
    env: ManagerBasedRlEnv,
    asset_cfg: SceneEntityCfg = _DEFAULT_ROBOT_CFG,
) -> torch.Tensor:
    """Penalize L2 sum of actuator torques (respects `asset_cfg.joint_ids` when specified)."""
    asset = env.scene[asset_cfg.name]
    forces = asset.data.actuator_force
    joint_ids = asset_cfg.joint_ids
    if not isinstance(joint_ids, slice):
        forces = forces[:, joint_ids]
    return torch.sum(torch.square(forces), dim=1)
