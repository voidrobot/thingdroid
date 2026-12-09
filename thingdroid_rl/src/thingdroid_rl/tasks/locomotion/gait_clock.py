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
_DIR_TABLE_CACHE: dict[tuple[str, tuple[tuple[float, ...], ...]], torch.Tensor] = {}


def _cached_offsets(phase_offsets: tuple[float, ...], device: str | torch.device) -> torch.Tensor:
    key = (str(torch.device(device)), phase_offsets)
    tensor = _OFFSET_TENSOR_CACHE.get(key)
    if tensor is None:
        tensor = torch.tensor(phase_offsets, device=device, dtype=torch.float32)
        _OFFSET_TENSOR_CACHE[key] = tensor
    return tensor


def _cached_dir_table(
    table: tuple[tuple[float, ...], ...], device: str | torch.device
) -> torch.Tensor:
    key = (str(torch.device(device)), table)
    tensor = _DIR_TABLE_CACHE.get(key)
    if tensor is None:
        tensor = torch.tensor(table, device=device, dtype=torch.float32)
        _DIR_TABLE_CACHE[key] = tensor
    return tensor


def _dominant_direction_index(cmd: torch.Tensor) -> torch.Tensor:
    """Map 3D twist command `(vx, vy, wz)` to canonical direction index 0..5.

    Index order matches `GAIT_DIRECTIONS`:
    0=forward(+Y), 1=backward(-Y), 2=crab_pos(+X), 3=crab_neg(-X), 4=turn_pos(+Z), 5=turn_neg(-Z).
    """
    vx, vy, wz = cmd[:, 0], cmd[:, 1], cmd[:, 2]
    lin_active = torch.norm(cmd[:, :2], dim=1) > 0.02
    y_dom = vy.abs() >= vx.abs()
    lin_idx = torch.where(
        y_dom,
        torch.where(vy >= 0.0, torch.zeros_like(vx, dtype=torch.long), torch.ones_like(vx, dtype=torch.long)),
        torch.where(vx >= 0.0, torch.full_like(vx, 2, dtype=torch.long), torch.full_like(vx, 3, dtype=torch.long)),
    )
    turn_idx = torch.where(
        wz >= 0.0,
        torch.full_like(vx, 4, dtype=torch.long),
        torch.full_like(vx, 5, dtype=torch.long),
    )
    return torch.where(lin_active, lin_idx, turn_idx)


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
    dir_phase_offsets: tuple[tuple[float, ...], ...] | None = None,
    finger_duty_factors: tuple[float, ...] | None = None,
    finger_weights: tuple[float, ...] | None = None,
    moving_only: bool = False,
) -> torch.Tensor:
    """Reward matching scheduled stance/swing contact state per finger (all-stance or zero when standing)."""
    sensor: ContactSensor = env.scene[sensor_name]
    assert sensor.data.found is not None
    in_contact = sensor.data.found > 0
    phi = gait_phase(env, frequency=frequency)
    if dir_phase_offsets is not None:
        cmd = env.command_manager.get_command(command_name)
        assert cmd is not None
        dom_dir = _dominant_direction_index(cmd)
        offsets = _cached_dir_table(dir_phase_offsets, env.device)[dom_dir]
    else:
        offsets = _cached_offsets(phase_offsets, env.device).unsqueeze(0)
    local_phi = (phi.unsqueeze(-1) + offsets) % 1.0
    if finger_duty_factors is not None:
        duty_t: float | torch.Tensor = _cached_offsets(finger_duty_factors, env.device).unsqueeze(0)
    else:
        duty_t = duty_factor
    want_stance = local_phi < duty_t
    active = is_moving_cmd(env, command_name=command_name)
    matched = (in_contact == want_stance).float()
    if finger_weights is not None:
        w = _cached_offsets(finger_weights, env.device).unsqueeze(0)
        w_sum = w.sum().clamp(min=1e-6)
        match_move = (matched * w).sum(dim=1) / w_sum
        match_stand = (in_contact.float() * w).sum(dim=1) / w_sum
    else:
        match_move = matched.mean(dim=1)
        match_stand = in_contact.float().mean(dim=1)
    if moving_only:
        return torch.where(active, match_move, torch.zeros_like(match_move))
    return torch.where(active, match_move, match_stand)


def gait_swing_height(
    env: ManagerBasedRlEnv,
    command_name: str = "twist",
    frequency: float = 1.2,
    duty_factor: float = 0.78,
    phase_offsets: tuple[float, ...] = _DEFAULT_WAVE_OFFSETS,
    target_height: float | tuple[float, ...] = 0.026,
    dir_phase_offsets: tuple[tuple[float, ...], ...] | None = None,
    dir_target_heights: tuple[tuple[float, ...], ...] | None = None,
    finger_duty_factors: tuple[float, ...] | None = None,
    finger_weights: tuple[float, ...] | None = None,
    tip_radius: float = FINGER_TIP_RADIUS_M,
    std: float = 0.010,
    asset_cfg: SceneEntityCfg = _DEFAULT_ROBOT_CFG,
) -> torch.Tensor:
    """Reward lifting each swing-phase fingertip along a sinusoidal clearance arc up to `target_height`.

    When `dir_phase_offsets` / `dir_target_heights` (shape `(6, 5)` matching `GAIT_DIRECTIONS`)
    are provided from CEM calibration, per-direction phase offsets and swing heights are used.
    Normalized by active swing count `is_swing.sum().clamp(min=1.0)`.
    """
    asset = env.scene[asset_cfg.name]
    cmd = env.command_manager.get_command(command_name)
    assert cmd is not None
    phi = gait_phase(env, frequency=frequency)

    dom_dir = _dominant_direction_index(cmd) if (dir_phase_offsets is not None or dir_target_heights is not None) else None
    if dir_phase_offsets is not None and dom_dir is not None:
        offsets = _cached_dir_table(dir_phase_offsets, env.device)[dom_dir]  # (N, 5)
    else:
        offsets = _cached_offsets(phase_offsets, env.device).unsqueeze(0)

    local_phi = (phi.unsqueeze(-1) + offsets) % 1.0
    if finger_duty_factors is not None:
        duty_t: float | torch.Tensor = _cached_offsets(finger_duty_factors, env.device).unsqueeze(0)
        is_swing = local_phi >= duty_t
        swing_prog = torch.clamp((local_phi - duty_t) / torch.clamp(1.0 - duty_t, min=1e-6), 0.0, 1.0)
    else:
        is_swing = local_phi >= duty_factor
        swing_prog = torch.clamp((local_phi - duty_factor) / max(1.0 - duty_factor, 1e-6), 0.0, 1.0)

    if dir_target_heights is not None and dom_dir is not None:
        th: float | torch.Tensor = _cached_dir_table(dir_target_heights, env.device)[dom_dir]
    elif isinstance(target_height, tuple):
        th = _cached_offsets(target_height, env.device).unsqueeze(0)
    else:
        th = target_height

    h_target = th * torch.sin(math.pi * swing_prog)
    h_actual = torch.clamp(asset.data.site_pos_w[:, asset_cfg.site_ids, 2] - tip_radius, min=0.0)
    track = torch.exp(-torch.square((h_actual - h_target) / std))
    active = is_moving_cmd(env, command_name=command_name)
    swing_f = is_swing.float()
    denom = swing_f.sum(dim=1).clamp(min=1.0)
    if finger_weights is not None:
        w = _cached_offsets(finger_weights, env.device).unsqueeze(0)
        return (track * swing_f * w).sum(dim=1) / denom * active.float()
    return (track * swing_f).sum(dim=1) / denom * active.float()
