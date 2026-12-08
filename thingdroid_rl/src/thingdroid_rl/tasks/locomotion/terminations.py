"""Locomotion termination terms."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import torch
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.utils.lab_api.math import quat_apply_inverse

if TYPE_CHECKING:
    from mjlab.envs import ManagerBasedRlEnv

_DEFAULT_ROBOT_CFG = SceneEntityCfg("robot")
_HOME_GRAV_CACHE: dict[tuple[str, tuple[float, float, float, float]], torch.Tensor] = {}


def _home_projected_gravity(
    home_rot_wxyz: tuple[float, float, float, float],
    device: str | torch.device,
) -> torch.Tensor:
    key = (str(torch.device(device)), home_rot_wxyz)
    cached = _HOME_GRAV_CACHE.get(key)
    if cached is None:
        q = torch.tensor(home_rot_wxyz, device=device, dtype=torch.float32).unsqueeze(0)
        q = q / torch.clamp(torch.norm(q, dim=-1, keepdim=True), min=1e-8)
        g_w = torch.tensor([[0.0, 0.0, -1.0]], device=device, dtype=torch.float32)
        cached = quat_apply_inverse(q, g_w)  # (1, 3)
        _HOME_GRAV_CACHE[key] = cached
    return cached


def min_base_height(
    env: ManagerBasedRlEnv,
    min_height: float = 0.085,
    asset_cfg: SceneEntityCfg = _DEFAULT_ROBOT_CFG,
) -> torch.Tensor:
    """Terminate if `root_body` drops below `min_height` (prevents knuckle-collapse local optima)."""
    asset = env.scene[asset_cfg.name]
    return asset.data.root_link_pos_w[:, 2] < min_height


def relative_bad_orientation(
    env: ManagerBasedRlEnv,
    home_rot_wxyz: tuple[float, float, float, float],
    limit_angle: float = math.radians(45.0),
    asset_cfg: SceneEntityCfg = _DEFAULT_ROBOT_CFG,
) -> torch.Tensor:
    """Terminate if gravity direction in `root_body` deviates from `home_rot_wxyz` by > `limit_angle`.

    Unlike world-vertical `bad_orientation`, this provides symmetric pitch/roll fall margins
    around tilted home stances (e.g. Crab `-28.65 deg` pitch) while remaining yaw-invariant.
    """
    asset = env.scene[asset_cfg.name]
    home_g_b = _home_projected_gravity(home_rot_wxyz, env.device)
    cos_sim = torch.sum(asset.data.projected_gravity_b * home_g_b, dim=-1).clamp(-1.0, 1.0)
    return torch.acos(cos_sim) > limit_angle
