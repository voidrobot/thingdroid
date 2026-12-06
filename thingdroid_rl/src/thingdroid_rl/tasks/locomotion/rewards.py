"""Gait-agnostic locomotion rewards for 5-finger ThingDroid policies."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.sensor import ContactSensor

from thingdroid_rl.robot import NON_TIP_BODY_PATTERN
from thingdroid_rl.tasks.locomotion.gait_clock import is_moving_cmd

if TYPE_CHECKING:
    from mjlab.envs import ManagerBasedRlEnv

_DEFAULT_ROBOT_CFG = SceneEntityCfg("robot")
_DEFAULT_NON_TIP_CFG = SceneEntityCfg("robot", body_names=(NON_TIP_BODY_PATTERN,))


def vel_progress(
    env: ManagerBasedRlEnv,
    command_name: str = "twist",
    cmd_thresh: float = 0.02,
    min_proj: float = -0.10,
    asset_cfg: SceneEntityCfg = _DEFAULT_ROBOT_CFG,
) -> torch.Tensor:
    """Dense linear progress reward along the commanded XY velocity direction (capped at `|cmd_xy|`)."""
    asset = env.scene[asset_cfg.name]
    cmd = env.command_manager.get_command(command_name)
    assert cmd is not None
    cmd_xy = cmd[:, :2]
    cmd_speed = torch.norm(cmd_xy, dim=1)
    active = cmd_speed > cmd_thresh
    cmd_dir = cmd_xy / torch.clamp(cmd_speed.unsqueeze(-1), min=1e-6)
    vel_xy = asset.data.root_link_lin_vel_b[:, :2]
    proj = torch.sum(vel_xy * cmd_dir, dim=1)
    progress = torch.minimum(torch.clamp(proj, min=min_proj), cmd_speed)
    return torch.where(active, progress, torch.zeros_like(progress))


def ang_progress(
    env: ManagerBasedRlEnv,
    command_name: str = "twist",
    cmd_thresh: float = 0.15,
    min_proj: float = -0.5,
    asset_cfg: SceneEntityCfg = _DEFAULT_ROBOT_CFG,
) -> torch.Tensor:
    """Dense angular progress reward along the commanded yaw direction (capped at `|cmd_wz|`)."""
    asset = env.scene[asset_cfg.name]
    cmd = env.command_manager.get_command(command_name)
    assert cmd is not None
    cmd_wz = cmd[:, 2]
    cmd_mag = torch.abs(cmd_wz)
    active = cmd_mag > cmd_thresh
    wz = asset.data.root_link_ang_vel_b[:, 2]
    proj = wz * torch.sign(cmd_wz)
    progress = torch.minimum(torch.clamp(proj, min=min_proj), cmd_mag)
    return torch.where(active, progress, torch.zeros_like(progress))


def stillness_penalty(
    env: ManagerBasedRlEnv,
    command_name: str = "twist",
    lin_cmd_thresh: float = 0.03,
    lin_vel_thresh: float = 0.02,
    ang_cmd_thresh: float = 0.20,
    ang_vel_thresh: float = 0.08,
    asset_cfg: SceneEntityCfg = _DEFAULT_ROBOT_CFG,
) -> torch.Tensor:
    """Return 1.0 when commanded to move/turn while staying nearly frozen."""
    asset = env.scene[asset_cfg.name]
    cmd = env.command_manager.get_command(command_name)
    assert cmd is not None
    lin_cmd = torch.norm(cmd[:, :2], dim=1)
    ang_cmd = torch.abs(cmd[:, 2])
    lin_vel = torch.norm(asset.data.root_link_lin_vel_b[:, :2], dim=1)
    ang_vel = torch.abs(asset.data.root_link_ang_vel_b[:, 2])
    still_lin = (lin_cmd > lin_cmd_thresh) & (lin_vel < lin_vel_thresh)
    still_ang = (ang_cmd > ang_cmd_thresh) & (ang_vel < ang_vel_thresh)
    return (still_lin | still_ang).float()


def base_height_l2(
    env: ManagerBasedRlEnv,
    target_height: float = 0.135,
    asset_cfg: SceneEntityCfg = _DEFAULT_ROBOT_CFG,
) -> torch.Tensor:
    """Penalize squared deviation of `root_body` height from `target_height`."""
    asset = env.scene[asset_cfg.name]
    z = asset.data.root_link_pos_w[:, 2]
    return torch.square(z - target_height)


def undesired_contacts(
    env: ManagerBasedRlEnv,
    sensor_name: str,
) -> torch.Tensor:
    """Count active undesired contacts (palm or non-tip links touching terrain)."""
    sensor: ContactSensor = env.scene[sensor_name]
    assert sensor.data.found is not None
    return torch.sum((sensor.data.found > 0).float(), dim=1)


def self_collision_penalty(
    env: ManagerBasedRlEnv,
    sensor_name: str = "self_collision",
) -> torch.Tensor:
    """Penalize any robot-to-robot self-collision."""
    sensor: ContactSensor = env.scene[sensor_name]
    assert sensor.data.found is not None
    return (torch.sum(sensor.data.found, dim=1) > 0).float()


def non_tip_clearance_penalty(
    env: ManagerBasedRlEnv,
    min_z: float = 0.022,
    asset_cfg: SceneEntityCfg = _DEFAULT_NON_TIP_CFG,
) -> torch.Tensor:
    """Penalize non-tip finger links dropping below `min_z` (prevents knuckle-pivot exploits)."""
    asset = env.scene[asset_cfg.name]
    z = asset.data.body_link_pos_w[:, asset_cfg.body_ids, 2]
    return torch.sum(torch.clamp(min_z - z, min=0.0), dim=1)


def yaw_drift_penalty(
    env: ManagerBasedRlEnv,
    command_name: str = "twist",
    lin_cmd_thresh: float = 0.02,
    ang_cmd_thresh: float = 0.05,
    asset_cfg: SceneEntityCfg = _DEFAULT_ROBOT_CFG,
) -> torch.Tensor:
    """Penalize unwanted yaw angular velocity during pure linear translation commands."""
    asset = env.scene[asset_cfg.name]
    cmd = env.command_manager.get_command(command_name)
    assert cmd is not None
    active = (torch.norm(cmd[:, :2], dim=1) > lin_cmd_thresh) & (
        torch.abs(cmd[:, 2]) < ang_cmd_thresh
    )
    wz = asset.data.root_link_ang_vel_b[:, 2]
    return torch.square(wz) * active.float()


def standing_stillness(
    env: ManagerBasedRlEnv,
    command_name: str = "twist",
    lin_std: float = 0.03,
    ang_std: float = 0.15,
    asset_cfg: SceneEntityCfg = _DEFAULT_ROBOT_CFG,
) -> torch.Tensor:
    """Reward zero body linear and angular velocity when commanded to stand still."""
    asset = env.scene[asset_cfg.name]
    is_standing = (~is_moving_cmd(env, command_name=command_name)).float()
    lin_sq = torch.sum(torch.square(asset.data.root_link_lin_vel_b[:, :2]), dim=1)
    ang_sq = torch.sum(torch.square(asset.data.root_link_ang_vel_b), dim=1)
    return is_standing * torch.exp(-lin_sq / (lin_std * lin_std) - ang_sq / (ang_std * ang_std))


def standing_joint_vel_l2(
    env: ManagerBasedRlEnv,
    command_name: str = "twist",
    asset_cfg: SceneEntityCfg = _DEFAULT_ROBOT_CFG,
) -> torch.Tensor:
    """Penalize squared joint velocities only when commanded to stand still."""
    asset = env.scene[asset_cfg.name]
    is_standing = (~is_moving_cmd(env, command_name=command_name)).float()
    return torch.sum(torch.square(asset.data.joint_vel), dim=1) * is_standing


def standing_action_rate_l2(
    env: ManagerBasedRlEnv,
    command_name: str = "twist",
) -> torch.Tensor:
    """Penalize squared action deltas only when commanded to stand still."""
    is_standing = (~is_moving_cmd(env, command_name=command_name)).float()
    diff = env.action_manager.action - env.action_manager.prev_action
    return torch.sum(torch.square(diff), dim=1) * is_standing
