"""Shared termination terms across ThingDroid RL tasks."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from mjlab.managers.scene_entity_config import SceneEntityCfg

if TYPE_CHECKING:
    from mjlab.envs import ManagerBasedRlEnv

_DEFAULT_ROBOT_CFG = SceneEntityCfg("robot")


def nan_state(
    env: ManagerBasedRlEnv,
    asset_cfg: SceneEntityCfg = _DEFAULT_ROBOT_CFG,
) -> torch.Tensor:
    """Terminate any environment whose root or joint state becomes non-finite."""
    asset = env.scene[asset_cfg.name]
    bad_root_pos = ~torch.isfinite(asset.data.root_link_pose_w).all(dim=-1)
    bad_root_vel = ~torch.isfinite(asset.data.root_link_vel_w).all(dim=-1)
    bad_jpos = ~torch.isfinite(asset.data.joint_pos).all(dim=-1)
    bad_jvel = ~torch.isfinite(asset.data.joint_vel).all(dim=-1)
    return bad_root_pos | bad_root_vel | bad_jpos | bad_jvel
