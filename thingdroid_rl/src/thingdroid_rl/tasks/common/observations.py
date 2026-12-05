"""Shared actor IMU misalignment and NaN-safe critic sensor observations."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING
from weakref import WeakKeyDictionary

import torch
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.tasks.velocity import mdp as velocity_mdp
from mjlab.utils.lab_api.math import quat_apply, quat_from_angle_axis

if TYPE_CHECKING:
    from mjlab.envs import ManagerBasedRlEnv

_DEFAULT_ROBOT_CFG = SceneEntityCfg("robot")

# Per-env IMU mounting-misalignment quaternions keyed by (env, max_angle_rad).
# WeakKeyDictionary prevents retaining destroyed ManagerBasedRlEnv instances.
_IMU_MISALIGN_CACHE: WeakKeyDictionary[ManagerBasedRlEnv, dict[float, torch.Tensor]] = WeakKeyDictionary()


def _imu_misalignment_quat(env: ManagerBasedRlEnv, max_angle_rad: float) -> torch.Tensor:
    """Return per-env constant IMU mounting-misalignment rotation for `max_angle_rad`."""
    per_env = _IMU_MISALIGN_CACHE.setdefault(env, {})
    q = per_env.get(max_angle_rad)
    if q is None or q.shape[0] != env.num_envs or q.device != torch.device(env.device):
        n = env.num_envs
        axis = torch.randn(n, 3, device=env.device)
        axis = axis / (torch.norm(axis, dim=-1, keepdim=True) + 1e-8)
        angle = torch.rand(n, device=env.device) * max_angle_rad
        q = quat_from_angle_axis(angle, axis)
        per_env[max_angle_rad] = q
    return q


def projected_gravity_imu_misaligned(
    env: ManagerBasedRlEnv,
    max_angle_deg: float = 5.0,
    asset_cfg: SceneEntityCfg = _DEFAULT_ROBOT_CFG,
) -> torch.Tensor:
    """Actor-only projected gravity rotated by a per-env constant IMU mounting error."""
    asset = env.scene[asset_cfg.name]
    q = _imu_misalignment_quat(env, math.radians(max_angle_deg))
    return quat_apply(q, asset.data.projected_gravity_b)


def base_ang_vel_imu_misaligned(
    env: ManagerBasedRlEnv,
    max_angle_deg: float = 5.0,
    asset_cfg: SceneEntityCfg = _DEFAULT_ROBOT_CFG,
) -> torch.Tensor:
    """Actor-only base angular velocity rotated by the same per-env IMU mounting error."""
    asset = env.scene[asset_cfg.name]
    q = _imu_misalignment_quat(env, math.radians(max_angle_deg))
    return quat_apply(q, asset.data.root_link_ang_vel_b)


def _sanitize(tensor: torch.Tensor) -> torch.Tensor:
    return torch.nan_to_num(tensor, nan=0.0, posinf=0.0, neginf=0.0)


def foot_contact_forces_safe(env: ManagerBasedRlEnv, sensor_name: str) -> torch.Tensor:
    return _sanitize(velocity_mdp.foot_contact_forces(env, sensor_name=sensor_name))


def foot_height_safe(env: ManagerBasedRlEnv, sensor_name: str) -> torch.Tensor:
    return _sanitize(velocity_mdp.foot_height(env, sensor_name=sensor_name))


def foot_air_time_safe(env: ManagerBasedRlEnv, sensor_name: str) -> torch.Tensor:
    return _sanitize(velocity_mdp.foot_air_time(env, sensor_name=sensor_name))
