"""Shared domain-randomization events for ThingDroid RL tasks."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.utils.lab_api.math import quat_from_euler_xyz, quat_mul, sample_uniform

if TYPE_CHECKING:
    from mjlab.envs import ManagerBasedRlEnv

_DEFAULT_ROBOT_CFG = SceneEntityCfg("robot")


def reset_root_state_world_yaw(
    env: ManagerBasedRlEnv,
    env_ids: torch.Tensor | None,
    pose_range: dict[str, tuple[float, float]],
    velocity_range: dict[str, tuple[float, float]] | None = None,
    asset_cfg: SceneEntityCfg = _DEFAULT_ROBOT_CFG,
) -> None:
    """Reset floating-base root state applying pose delta in WORLD frame (`quat_mul(delta, q_default)`).

    Unlike `mjlab.envs.mdp.reset_root_state_uniform` (which right-multiplies `quat_mul(q_default, delta)`
    around the tilted local Z axis and tips tilted bases like ThingDroid's `-24 deg` pitch `HOME_FRAME`
    upside-down when `yaw ≈ ±pi`), left-multiplying rotates cleanly around world +Z while preserving
    exact 5-fingertip floor alignment.
    """
    if env_ids is None:
        env_ids = torch.arange(env.num_envs, device=env.device, dtype=torch.int)
    if len(env_ids) == 0:
        return

    asset = env.scene[asset_cfg.name]
    default_root_state = asset.data.default_root_state
    assert default_root_state is not None
    root_states = default_root_state[env_ids].clone()

    pose_ranges = torch.tensor(
        [pose_range.get(k, (0.0, 0.0)) for k in ("x", "y", "z", "roll", "pitch", "yaw")],
        device=env.device,
    )
    pose_samples = sample_uniform(pose_ranges[:, 0], pose_ranges[:, 1], (len(env_ids), 6), device=env.device)
    positions = root_states[:, 0:3] + pose_samples[:, 0:3] + env.scene.env_origins[env_ids]
    orientations_delta = quat_from_euler_xyz(pose_samples[:, 3], pose_samples[:, 4], pose_samples[:, 5])
    orientations = quat_mul(orientations_delta, root_states[:, 3:7])

    vel_range = velocity_range or {}
    vel_ranges = torch.tensor(
        [vel_range.get(k, (0.0, 0.0)) for k in ("x", "y", "z", "roll", "pitch", "yaw")],
        device=env.device,
    )
    vel_samples = sample_uniform(vel_ranges[:, 0], vel_ranges[:, 1], (len(env_ids), 6), device=env.device)
    velocities = root_states[:, 7:13] + vel_samples

    asset.write_root_link_pose_to_sim(torch.cat([positions, orientations], dim=-1), env_ids=env_ids)
    asset.write_root_link_velocity_to_sim(velocities, env_ids=env_ids)


def randomize_bam_friction(
    env: ManagerBasedRlEnv,
    env_ids: torch.Tensor | None,
    asset_cfg: SceneEntityCfg = _DEFAULT_ROBOT_CFG,
    scale_range: tuple[float, float] = (0.20, 1.50),
) -> None:
    """Sample per-joint BAM friction multiplier on reset."""
    if env_ids is None:
        env_ids = torch.arange(env.num_envs, device=env.device)
    if len(env_ids) == 0:
        return
    asset = env.scene[asset_cfg.name]
    lo, hi = scale_range
    for act in asset.actuators:
        if hasattr(act, "set_friction_scale") and getattr(act, "friction_scale", None) is not None:
            ncols = int(act.friction_scale.shape[1])
            scales = torch.empty((len(env_ids), ncols), device=env.device).uniform_(lo, hi)
            act.set_friction_scale(env_ids, scales)


def randomize_bam_gains(
    env: ManagerBasedRlEnv,
    env_ids: torch.Tensor | None,
    asset_cfg: SceneEntityCfg = _DEFAULT_ROBOT_CFG,
    kp_scale_range: tuple[float, float] = (0.70, 1.40),
    kd_scale_range: tuple[float, float] = (0.40, 1.15),
) -> None:
    """Sample per-env BAM `kp_scale` and back-EMF `kd_scale` on reset."""
    if env_ids is None:
        env_ids = torch.arange(env.num_envs, device=env.device)
    if len(env_ids) == 0:
        return
    asset = env.scene[asset_cfg.name]
    kp_lo, kp_hi = kp_scale_range
    kd_lo, kd_hi = kd_scale_range
    kp_scales = torch.empty((len(env_ids), 1), device=env.device).uniform_(kp_lo, kp_hi)
    kd_scales = torch.empty((len(env_ids), 1), device=env.device).uniform_(kd_lo, kd_hi)
    for act in asset.actuators:
        if hasattr(act, "set_gains"):
            act.set_gains(env_ids, kp_scale=kp_scales, kd_scale=kd_scales)


def randomize_bam_current_limit(
    env: ManagerBasedRlEnv,
    env_ids: torch.Tensor | None,
    asset_cfg: SceneEntityCfg = _DEFAULT_ROBOT_CFG,
    scale_range: tuple[float, float] = (0.80, 1.25),
) -> None:
    """Sample per-env BAM phase-current limit multiplier on reset."""
    if env_ids is None:
        env_ids = torch.arange(env.num_envs, device=env.device)
    if len(env_ids) == 0:
        return
    asset = env.scene[asset_cfg.name]
    lo, hi = scale_range
    scales = torch.empty((len(env_ids), 1), device=env.device).uniform_(lo, hi)
    for act in asset.actuators:
        if hasattr(act, "set_current_limit_scale"):
            act.set_current_limit_scale(env_ids, scales)
