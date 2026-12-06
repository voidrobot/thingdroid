"""Phase-conditioned periodic gait clock observations and contact/swing rewards."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import torch
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.sensor import ContactSensor

from thingdroid_rl.robot import FINGER_TIP_RADIUS_M

if TYPE_CHECKING:
    from mjlab.envs import ManagerBasedRlEnv

_DEFAULT_ROBOT_CFG = SceneEntityCfg("robot")
_DEFAULT_WAVE_OFFSETS: tuple[float, ...] = (0.0, 0.2, 0.4, 0.6, 0.8)
_OFFSET_TENSOR_CACHE: dict[tuple[str, tuple[float, ...]], torch.Tensor] = {}


def _cached_offsets(phase_offsets: tuple[float, ...], device: str | torch.device) -> torch.Tensor:
    key = (str(device), phase_offsets)
    tensor = _OFFSET_TENSOR_CACHE.get(key)
    if tensor is None:
        tensor = torch.tensor(phase_offsets, device=device, dtype=torch.float32)
        _OFFSET_TENSOR_CACHE[key] = tensor
    return tensor


def gait_phase(env: ManagerBasedRlEnv, frequency: float = 1.2) -> torch.Tensor:
    """Return deterministic gait clock phase in `[0, 1)` derived from `episode_length_buf`."""
    return (env.episode_length_buf.float() * (env.step_dt * frequency)) % 1.0


def is_moving_cmd(
    env: ManagerBasedRlEnv,
    command_name: str = "twist",
    lin_cmd_thresh: float = 0.02,
    ang_cmd_thresh: float = 0.15,
) -> torch.Tensor:
    """Return boolean mask of environments commanded to translate or yaw."""
    cmd = env.command_manager.get_command(command_name)
    assert cmd is not None
    return (torch.norm(cmd[:, :2], dim=1) > lin_cmd_thresh) | (torch.abs(cmd[:, 2]) > ang_cmd_thresh)


def gait_phase_obs(
    env: ManagerBasedRlEnv,
    command_name: str = "twist",
    frequency: float = 1.2,
) -> torch.Tensor:
    """2D continuous gait clock observation `[sin(2*pi*phi), cos(2*pi*phi)]` (`[0, 1]` when standing)."""
    phi = gait_phase(env, frequency=frequency)
    active = is_moving_cmd(env, command_name=command_name)
    angle = 2.0 * math.pi * phi
    sin_v = torch.where(active, torch.sin(angle), torch.zeros_like(angle))
    cos_v = torch.where(active, torch.cos(angle), torch.ones_like(angle))
    return torch.stack((sin_v, cos_v), dim=-1)


def gait_contact_match(
    env: ManagerBasedRlEnv,
    sensor_name: str = "feet_ground_contact",
    command_name: str = "twist",
    frequency: float = 1.2,
    duty_factor: float = 0.78,
    phase_offsets: tuple[float, ...] = _DEFAULT_WAVE_OFFSETS,
) -> torch.Tensor:
    """Reward matching scheduled stance/swing contact state per finger (all-stance when standing)."""
    sensor: ContactSensor = env.scene[sensor_name]
    assert sensor.data.found is not None
    in_contact = sensor.data.found > 0
    phi = gait_phase(env, frequency=frequency)
    offsets = _cached_offsets(phase_offsets, env.device)
    local_phi = (phi.unsqueeze(-1) + offsets.unsqueeze(0)) % 1.0
    want_stance = local_phi < duty_factor
    active = is_moving_cmd(env, command_name=command_name)
    match_move = (in_contact == want_stance).float().mean(dim=1)
    match_stand = in_contact.float().mean(dim=1)
    return torch.where(active, match_move, match_stand)


def gait_swing_height(
    env: ManagerBasedRlEnv,
    command_name: str = "twist",
    frequency: float = 1.2,
    duty_factor: float = 0.78,
    phase_offsets: tuple[float, ...] = _DEFAULT_WAVE_OFFSETS,
    target_height: float | tuple[float, ...] = 0.026,
    tip_radius: float = FINGER_TIP_RADIUS_M,
    std: float = 0.010,
    asset_cfg: SceneEntityCfg = _DEFAULT_ROBOT_CFG,
) -> torch.Tensor:
    """Reward lifting each swing-phase fingertip along a sinusoidal clearance arc up to `target_height`."""
    asset = env.scene[asset_cfg.name]
    phi = gait_phase(env, frequency=frequency)
    offsets = _cached_offsets(phase_offsets, env.device)
    local_phi = (phi.unsqueeze(-1) + offsets.unsqueeze(0)) % 1.0
    is_swing = local_phi >= duty_factor
    swing_prog = torch.clamp((local_phi - duty_factor) / max(1.0 - duty_factor, 1e-6), 0.0, 1.0)
    if isinstance(target_height, tuple):
        th = _cached_offsets(target_height, env.device).unsqueeze(0)
    else:
        th = target_height
    h_target = th * torch.sin(math.pi * swing_prog)
    h_actual = torch.clamp(asset.data.site_pos_w[:, asset_cfg.site_ids, 2] - tip_radius, min=0.0)
    track = torch.exp(-torch.square((h_actual - h_target) / std))
    active = is_moving_cmd(env, command_name=command_name)
    return (track * is_swing.float()).mean(dim=1) * active.float()
