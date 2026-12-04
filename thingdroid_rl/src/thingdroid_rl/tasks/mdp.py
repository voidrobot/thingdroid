"""ThingDroid 5-finger locomotion MDP terms: commands, rewards, observations, events, terminations."""

from __future__ import annotations

from dataclasses import dataclass
import math
import os
from typing import TYPE_CHECKING, Any

import torch
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.sensor import ContactSensor
from mjlab.tasks.velocity import mdp as velocity_mdp
from mjlab.tasks.velocity.mdp.velocity_command import (
    UniformVelocityCommand,
    UniformVelocityCommandCfg,
)
from mjlab.utils.lab_api.math import quat_apply, quat_from_angle_axis

if TYPE_CHECKING:
    from mjlab.envs import ManagerBasedRlEnv

# ---------------------------------------------------------------------------
# Warm-start patch (ported from microduck_rl Patch 5):
# When THINGDROID_WARM_START=1, loading a checkpoint preserves weights,
# normalizer, and optimizer while resetting common_step_counter and iteration
# to 0 so step-based curricula restart cleanly on new motors/tasks.
# ---------------------------------------------------------------------------
WARM_START_ENV = "THINGDROID_WARM_START"

try:
    from mjlab.rl.runner import MjlabOnPolicyRunner as _MjlabRunner

    if not getattr(_MjlabRunner.load, "_thingdroid_warm_start_patched", False):
        _orig_runner_load = _MjlabRunner.load

        def _load_with_warm_start(self, path, *args, **kwargs):
            infos = _orig_runner_load(self, path, *args, **kwargs)
            if os.environ.get(WARM_START_ENV, "") not in ("", "0"):
                restored = self.env.unwrapped.common_step_counter
                self.env.unwrapped.common_step_counter = 0
                self.current_learning_iteration = 0
                print(
                    f"[thingdroid_mdp] WARM START from {path}: common_step_counter "
                    f"{restored} -> 0, iteration -> 0 (curricula restart; weights/normalizer/optimizer kept)"
                )
            return infos

        _load_with_warm_start._thingdroid_warm_start_patched = True  # type: ignore[attr-defined]
        _MjlabRunner.load = _load_with_warm_start
except Exception:  # pragma: no cover
    pass


class AxisAlignedVelocityCommand(UniformVelocityCommand):
    """Axis-aligned velocity command sampler for 5-finger gait bootstrapping.

    Uses `root_body` (real BNO055 IMU frame: +X=pinky, +Y=middle/forward, +Z=up):
    - Forward (+Y, middle-finger direction): `forward_prob`
    - Backward (-Y, wrist direction): `backward_prob`
    - Crab +X (+X, pinky lateral direction): `crab_pos_prob`
    - Crab -X (-X, thumb lateral direction): `crab_neg_prob`
    - Turn +Z (+Z CCW yaw rotation): `turn_pos_prob`
    - Turn -Z (-Z CW yaw rotation): `turn_neg_prob`
    - Curve (+Y forward + +/-Z steering): `curve_prob`
    - Turn +/-Z (50/50 random sign yaw rotation, legacy): `turn_prob`
    - Standing ([0, 0, 0]): remaining probability (`1 - sum`)
    """

    cfg: AxisAlignedVelocityCommandCfg

    def _resample_command(self, env_ids: torch.Tensor) -> None:
        n = len(env_ids)
        if n == 0:
            return
        dev = self.device
        u = torch.rand(n, device=dev)

        self.vel_command_b[env_ids] = 0.0
        self.is_heading_env[env_ids] = False
        self.is_world_env[env_ids] = False
        self.is_forward_env[env_ids] = False
        self.is_standing_env[env_ids] = False

        p_fwd = self.cfg.forward_prob
        p_bwd = p_fwd + self.cfg.backward_prob
        p_cpos = p_bwd + self.cfg.crab_pos_prob
        p_cneg = p_cpos + self.cfg.crab_neg_prob
        p_tpos = p_cneg + self.cfg.turn_pos_prob
        p_tneg = p_tpos + self.cfg.turn_neg_prob
        p_curve = p_tneg + self.cfg.curve_prob
        p_turn = p_curve + self.cfg.turn_prob

        # 1. Pure forward (+Y, middle-finger direction)
        fwd_mask = u < p_fwd
        if fwd_mask.any():
            ids = env_ids[fwd_mask]
            lo, hi = self.cfg.forward_speed_range
            self.vel_command_b[ids, 1] = torch.empty(len(ids), device=dev).uniform_(lo, hi)

        # 2. Pure backward (-Y, wrist direction)
        bwd_mask = (u >= p_fwd) & (u < p_bwd)
        if bwd_mask.any():
            ids = env_ids[bwd_mask]
            lo, hi = self.cfg.backward_speed_range
            self.vel_command_b[ids, 1] = -torch.empty(len(ids), device=dev).uniform_(lo, hi)

        # 3. Pure crab +X (pinky lateral direction)
        cpos_mask = (u >= p_bwd) & (u < p_cpos)
        if cpos_mask.any():
            ids = env_ids[cpos_mask]
            lo, hi = self.cfg.crab_pos_speed_range
            self.vel_command_b[ids, 0] = torch.empty(len(ids), device=dev).uniform_(lo, hi)

        # 4. Pure crab -X (thumb lateral direction)
        cneg_mask = (u >= p_cpos) & (u < p_cneg)
        if cneg_mask.any():
            ids = env_ids[cneg_mask]
            lo, hi = self.cfg.crab_neg_speed_range
            self.vel_command_b[ids, 0] = -torch.empty(len(ids), device=dev).uniform_(lo, hi)

        # 5. Pure turn +Z (+Z CCW yaw)
        tpos_mask = (u >= p_cneg) & (u < p_tpos)
        if tpos_mask.any():
            ids = env_ids[tpos_mask]
            lo, hi = self.cfg.turn_pos_speed_range
            self.vel_command_b[ids, 2] = torch.empty(len(ids), device=dev).uniform_(lo, hi)

        # 6. Pure turn -Z (-Z CW yaw)
        tneg_mask = (u >= p_tpos) & (u < p_tneg)
        if tneg_mask.any():
            ids = env_ids[tneg_mask]
            lo, hi = self.cfg.turn_neg_speed_range
            self.vel_command_b[ids, 2] = -torch.empty(len(ids), device=dev).uniform_(lo, hi)

        # 7. Differential-drive curve (+Y forward + +/-Z steering)
        curve_mask = (u >= p_tneg) & (u < p_curve)
        if curve_mask.any():
            ids = env_ids[curve_mask]
            v_lo, v_hi = self.cfg.curve_speed_range
            w_lo, w_hi = self.cfg.curve_yaw_range
            self.vel_command_b[ids, 1] = torch.empty(len(ids), device=dev).uniform_(v_lo, v_hi)
            w_mag = torch.empty(len(ids), device=dev).uniform_(w_lo, w_hi)
            sign = torch.where(
                torch.rand(len(ids), device=dev) < 0.5,
                torch.ones(len(ids), device=dev),
                -torch.ones(len(ids), device=dev),
            )
            self.vel_command_b[ids, 2] = sign * w_mag

        # 8. Pure turn-in-place (+/-Z random sign yaw, legacy)
        turn_mask = (u >= p_curve) & (u < p_turn)
        if turn_mask.any():
            ids = env_ids[turn_mask]
            lo, hi = self.cfg.turn_speed_range
            mag = torch.empty(len(ids), device=dev).uniform_(lo, hi)
            sign = torch.where(
                torch.rand(len(ids), device=dev) < 0.5,
                torch.ones(len(ids), device=dev),
                -torch.ones(len(ids), device=dev),
            )
            self.vel_command_b[ids, 2] = sign * mag

        # 8. Standing ([0, 0, 0])
        stand_mask = u >= p_turn
        if stand_mask.any():
            self.is_standing_env[env_ids[stand_mask]] = True

        self.vel_command_w[env_ids] = self.vel_command_b[env_ids]


@dataclass(kw_only=True)
class AxisAlignedVelocityCommandCfg(UniformVelocityCommandCfg):
    """Configuration for `AxisAlignedVelocityCommand`."""

    forward_prob: float = 0.35
    backward_prob: float = 0.15
    crab_pos_prob: float = 0.15
    crab_neg_prob: float = 0.15
    turn_pos_prob: float = 0.09
    turn_neg_prob: float = 0.09
    curve_prob: float = 0.0
    turn_prob: float = 0.0
    forward_speed_range: tuple[float, float] = (0.05, 0.20)
    backward_speed_range: tuple[float, float] = (0.04, 0.15)
    crab_pos_speed_range: tuple[float, float] = (0.04, 0.15)
    crab_neg_speed_range: tuple[float, float] = (0.04, 0.15)
    turn_pos_speed_range: tuple[float, float] = (0.30, 0.70)
    turn_neg_speed_range: tuple[float, float] = (0.20, 0.50)
    curve_speed_range: tuple[float, float] = (0.05, 0.14)
    curve_yaw_range: tuple[float, float] = (0.20, 0.45)
    turn_speed_range: tuple[float, float] = (0.40, 1.00)

    def __post_init__(self) -> None:
        super().__post_init__()
        probs = (
            self.forward_prob,
            self.backward_prob,
            self.crab_pos_prob,
            self.crab_neg_prob,
            self.turn_pos_prob,
            self.turn_neg_prob,
            self.curve_prob,
            self.turn_prob,
        )
        if any(p < 0.0 for p in probs):
            raise ValueError(f"Direction probabilities must be non-negative: {probs}")
        if sum(probs) > 1.0 + 1e-6:
            raise ValueError(f"Sum of direction probabilities exceeds 1.0: {sum(probs):.4f}")

    def build(self, env: ManagerBasedRlEnv) -> AxisAlignedVelocityCommand:
        return AxisAlignedVelocityCommand(self, env)


# ---------------------------------------------------------------------------
# 5-finger rewards
# ---------------------------------------------------------------------------


def feet_air_time_mean(
    env: ManagerBasedRlEnv,
    sensor_name: str,
    threshold_min: float = 0.05,
    threshold_max: float = 0.25,
    command_name: str | None = "twist",
    command_threshold: float = 0.03,
) -> torch.Tensor:
    """Reward fingertip air time normalized by the number of fingers (5) to prevent wave-gait exploits."""
    sensor: ContactSensor = env.scene[sensor_name]
    current_air_time = sensor.data.current_air_time
    assert current_air_time is not None
    in_range = (current_air_time > threshold_min) & (current_air_time < threshold_max)
    num_feet = float(current_air_time.shape[1])
    reward = torch.sum(in_range.float(), dim=1) / num_feet

    if command_name is not None:
        command = env.command_manager.get_command(command_name)
        if command is not None:
            total_cmd = torch.norm(command[:, :2], dim=1) + torch.abs(command[:, 2])
            reward = reward * (total_cmd > command_threshold).float()
    return reward


def vel_progress(
    env: ManagerBasedRlEnv,
    command_name: str = "twist",
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Dense linear progress reward along the commanded XY velocity direction (capped at |cmd_xy|)."""
    asset = env.scene[asset_cfg.name]
    cmd = env.command_manager.get_command(command_name)
    cmd_xy = cmd[:, :2]
    cmd_speed = torch.norm(cmd_xy, dim=1)
    active = cmd_speed > 0.02
    cmd_dir = cmd_xy / torch.clamp(cmd_speed.unsqueeze(-1), min=1e-6)
    vel_xy = asset.data.root_link_lin_vel_b[:, :2]
    proj = torch.sum(vel_xy * cmd_dir, dim=1)
    # Linear reward capped at commanded speed; penalize backward drift slightly
    progress = torch.clamp(proj, min=-0.10)
    progress = torch.minimum(progress, cmd_speed)
    return torch.where(active, progress, torch.zeros_like(progress))


def ang_progress(
    env: ManagerBasedRlEnv,
    command_name: str = "twist",
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Dense angular progress reward along the commanded yaw direction (capped at |cmd_wz|)."""
    asset = env.scene[asset_cfg.name]
    cmd = env.command_manager.get_command(command_name)
    cmd_wz = cmd[:, 2]
    cmd_mag = torch.abs(cmd_wz)
    active = cmd_mag > 0.15
    wz = asset.data.root_link_ang_vel_b[:, 2]
    proj = wz * torch.sign(cmd_wz)
    progress = torch.minimum(torch.clamp(proj, min=-0.5), cmd_mag)
    return torch.where(active, progress, torch.zeros_like(progress))


def stillness_penalty(
    env: ManagerBasedRlEnv,
    command_name: str = "twist",
    lin_cmd_thresh: float = 0.03,
    lin_vel_thresh: float = 0.02,
    ang_cmd_thresh: float = 0.20,
    ang_vel_thresh: float = 0.08,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Return 1.0 when commanded to move/turn but staying nearly frozen (breaks 3-finger tripod statue)."""
    asset = env.scene[asset_cfg.name]
    cmd = env.command_manager.get_command(command_name)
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
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Penalize squared deviation of `base_link` height from `target_height`."""
    asset = env.scene[asset_cfg.name]
    z = asset.data.root_link_pos_w[:, 2]
    return torch.square(z - target_height)


def undesired_contacts(
    env: ManagerBasedRlEnv,
    sensor_name: str,
) -> torch.Tensor:
    """Count active undesired contacts (e.g., palm or non-tip links touching terrain)."""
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


def dof_torques_l2(
    env: ManagerBasedRlEnv,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Penalize squared actuator torques."""
    asset = env.scene[asset_cfg.name]
    return torch.sum(torch.square(asset.data.actuator_force), dim=1)


def non_tip_clearance_penalty(
    env: ManagerBasedRlEnv,
    min_z: float = 0.022,
    asset_cfg: SceneEntityCfg = SceneEntityCfg(
        "robot", body_names=(r"^(thumb|index|middle|ring|pinky)_[123]$",)
    ),
) -> torch.Tensor:
    """Penalize non-tip finger links dropping below `min_z` (prevents knuckle-pivot exploits)."""
    asset = env.scene[asset_cfg.name]
    z = asset.data.body_link_pos_w[:, asset_cfg.body_ids, 2]
    return torch.sum(torch.clamp(min_z - z, min=0.0), dim=1)


def long_air_time_penalty(
    env: ManagerBasedRlEnv,
    sensor_name: str = "feet_ground_contact",
    max_air_time: float = 0.45,
    command_name: str = "twist",
    lin_cmd_thresh: float = 0.02,
    ang_cmd_thresh: float = 0.15,
) -> torch.Tensor:
    """Penalize any fingertip staying airborne longer than `max_air_time` during locomotion."""
    sensor: ContactSensor = env.scene[sensor_name]
    current_air_time = sensor.data.current_air_time
    assert current_air_time is not None
    cmd = env.command_manager.get_command(command_name)
    active = (torch.norm(cmd[:, :2], dim=1) > lin_cmd_thresh) | (
        torch.abs(cmd[:, 2]) > ang_cmd_thresh
    )
    excess = torch.sum(torch.clamp(current_air_time - max_air_time, min=0.0), dim=1)
    return excess * active.float()


def long_contact_time_penalty(
    env: ManagerBasedRlEnv,
    sensor_name: str = "feet_ground_contact",
    max_contact_time: float = 0.70,
    command_name: str = "twist",
    lin_cmd_thresh: float = 0.02,
    ang_cmd_thresh: float = 0.15,
) -> torch.Tensor:
    """Penalize any fingertip staying planted longer than `max_contact_time` during locomotion."""
    sensor: ContactSensor = env.scene[sensor_name]
    current_contact_time = sensor.data.current_contact_time
    assert current_contact_time is not None
    cmd = env.command_manager.get_command(command_name)
    active = (torch.norm(cmd[:, :2], dim=1) > lin_cmd_thresh) | (
        torch.abs(cmd[:, 2]) > ang_cmd_thresh
    )
    excess = torch.sum(torch.clamp(current_contact_time - max_contact_time, min=0.0), dim=1)
    return excess * active.float()


def yaw_drift_penalty(
    env: ManagerBasedRlEnv,
    command_name: str = "twist",
    lin_cmd_thresh: float = 0.02,
    ang_cmd_thresh: float = 0.05,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Penalize unwanted yaw angular velocity during pure linear translation commands."""
    asset = env.scene[asset_cfg.name]
    cmd = env.command_manager.get_command(command_name)
    active = (torch.norm(cmd[:, :2], dim=1) > lin_cmd_thresh) & (
        torch.abs(cmd[:, 2]) < ang_cmd_thresh
    )
    wz = asset.data.root_link_ang_vel_b[:, 2]
    return torch.square(wz) * active.float()


# ---------------------------------------------------------------------------
# Phase-conditioned 5-finger gait clock (overlapping 3-2 alternating tripod)
# ---------------------------------------------------------------------------


def _gait_phase(env: ManagerBasedRlEnv, frequency: float = 1.6) -> torch.Tensor:
    """Return deterministic gait clock phase in [0, 1) derived from episode_length_buf."""
    return (env.episode_length_buf.float() * (env.step_dt * frequency)) % 1.0


def _is_moving_cmd(
    env: ManagerBasedRlEnv,
    command_name: str = "twist",
    lin_cmd_thresh: float = 0.02,
    ang_cmd_thresh: float = 0.15,
) -> torch.Tensor:
    cmd = env.command_manager.get_command(command_name)
    return (torch.norm(cmd[:, :2], dim=1) > lin_cmd_thresh) | (
        torch.abs(cmd[:, 2]) > ang_cmd_thresh
    )


def gait_phase_obs(
    env: ManagerBasedRlEnv,
    command_name: str = "twist",
    frequency: float = 1.6,
) -> torch.Tensor:
    """2D continuous gait clock observation `[sin(2*pi*phi), cos(2*pi*phi)]` (fixed [0, 1] when standing)."""
    phi = _gait_phase(env, frequency=frequency)
    active = _is_moving_cmd(env, command_name=command_name)
    angle = 2.0 * math.pi * phi
    sin_v = torch.where(active, torch.sin(angle), torch.zeros_like(angle))
    cos_v = torch.where(active, torch.cos(angle), torch.ones_like(angle))
    return torch.stack((sin_v, cos_v), dim=-1)


def gait_contact_match(
    env: ManagerBasedRlEnv,
    sensor_name: str = "feet_ground_contact",
    command_name: str = "twist",
    frequency: float = 1.6,
    duty_factor: float = 0.60,
    phase_offsets: tuple[float, ...] = (0.0, 0.5, 0.0, 0.5, 0.0),
) -> torch.Tensor:
    """Reward matching the scheduled stance/swing contact state per finger (all-stance when standing)."""
    sensor: ContactSensor = env.scene[sensor_name]
    assert sensor.data.found is not None
    in_contact = sensor.data.found > 0
    phi = _gait_phase(env, frequency=frequency)
    offsets = torch.tensor(phase_offsets, device=env.device, dtype=phi.dtype)
    local_phi = (phi.unsqueeze(-1) + offsets.unsqueeze(0)) % 1.0
    want_stance = local_phi < duty_factor
    active = _is_moving_cmd(env, command_name=command_name)
    match_move = (in_contact == want_stance).float().mean(dim=1)
    match_stand = in_contact.float().mean(dim=1)
    return torch.where(active, match_move, match_stand)


def gait_swing_height(
    env: ManagerBasedRlEnv,
    command_name: str = "twist",
    frequency: float = 1.6,
    duty_factor: float = 0.60,
    phase_offsets: tuple[float, ...] = (0.0, 0.5, 0.0, 0.5, 0.0),
    target_height: float = 0.025,
    tip_radius: float = 0.011,
    std: float = 0.010,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Reward lifting each swing-phase fingertip along a sinusoidal clearance arc up to `target_height`."""
    asset = env.scene[asset_cfg.name]
    phi = _gait_phase(env, frequency=frequency)
    offsets = torch.tensor(phase_offsets, device=env.device, dtype=phi.dtype)
    local_phi = (phi.unsqueeze(-1) + offsets.unsqueeze(0)) % 1.0
    is_swing = local_phi >= duty_factor
    swing_prog = torch.clamp((local_phi - duty_factor) / max(1.0 - duty_factor, 1e-6), 0.0, 1.0)
    h_target = target_height * torch.sin(math.pi * swing_prog)
    h_actual = torch.clamp(asset.data.site_pos_w[:, asset_cfg.site_ids, 2] - tip_radius, min=0.0)
    track = torch.exp(-torch.square((h_actual - h_target) / std))
    active = _is_moving_cmd(env, command_name=command_name)
    # Normalize by 5 fingers so reward scale stays bounded even during 5-finger overlap windows
    return (track * is_swing.float()).mean(dim=1) * active.float()


_REF_TRAJ_CACHE: dict[tuple[str, float, float, float], tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}


def _interp_table(table: torch.Tensor, i0: torch.Tensor, i1: torch.Tensor, alpha: torch.Tensor) -> torch.Tensor:
    return (1.0 - alpha) * table[i0] + alpha * table[i1]


def ref_gait_tracking(
    env: ManagerBasedRlEnv,
    command_name: str = "twist",
    frequency: float = 1.2,
    stride_y: float = 0.024,
    yaw_stride_rad: float = 0.24,
    lift_height: float = 0.025,
    std: float = 0.28,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot", joint_names=(r"^joint.*",)),
) -> torch.Tensor:
    """Command-conditioned DeepMimic joint reference tracking for Differential Drive (+Y, +Z, -Z, Curve)."""
    from thingdroid_rl.tasks.reference_gait import (
        get_forward_reference_gait,
        get_turn_reference_gait,
    )

    asset = env.scene[asset_cfg.name]
    cache_key = (str(env.device), stride_y, yaw_stride_rad, lift_height)
    tables = _REF_TRAJ_CACHE.get(cache_key)
    if tables is None:
        q_fwd_np, _, _, _ = get_forward_reference_gait(stride_y=stride_y, lift_height=lift_height)
        q_tpos_np, _, _, _ = get_turn_reference_gait(yaw_stride_rad=abs(yaw_stride_rad), lift_height=lift_height)
        q_tneg_np, _, _, _ = get_turn_reference_gait(yaw_stride_rad=-abs(yaw_stride_rad), lift_height=lift_height)
        tables = (
            torch.as_tensor(q_fwd_np, device=env.device, dtype=torch.float32),
            torch.as_tensor(q_tpos_np, device=env.device, dtype=torch.float32),
            torch.as_tensor(q_tneg_np, device=env.device, dtype=torch.float32),
        )
        _REF_TRAJ_CACHE[cache_key] = tables

    q_fwd_tbl, q_tpos_tbl, q_tneg_tbl = tables
    num_phases = q_fwd_tbl.shape[0]
    phi = _gait_phase(env, frequency=frequency)
    fidx = phi * num_phases
    i0 = torch.floor(fidx).long() % num_phases
    i1 = (i0 + 1) % num_phases
    alpha = (fidx - torch.floor(fidx)).unsqueeze(-1)

    q_fwd = _interp_table(q_fwd_tbl, i0, i1, alpha)[:, asset_cfg.joint_ids]
    q_tpos = _interp_table(q_tpos_tbl, i0, i1, alpha)[:, asset_cfg.joint_ids]
    q_tneg = _interp_table(q_tneg_tbl, i0, i1, alpha)[:, asset_cfg.joint_ids]

    q_cur = asset.data.joint_pos[:, asset_cfg.joint_ids]
    q_home = asset.data.default_joint_pos[:, asset_cfg.joint_ids]
    cmd = env.command_manager.get_command(command_name)
    has_fwd = cmd[:, 1] > 0.02
    has_pos_z = cmd[:, 2] >= 0.10
    has_neg_z = cmd[:, 2] <= -0.10

    target = q_home
    # Pure forward (+Y)
    pure_fwd = has_fwd & (~has_pos_z) & (~has_neg_z)
    target = torch.where(pure_fwd.unsqueeze(-1), q_fwd, target)
    # Pure turn +Z / -Z
    pure_tpos = (~has_fwd) & has_pos_z
    pure_tneg = (~has_fwd) & has_neg_z
    target = torch.where(pure_tpos.unsqueeze(-1), q_tpos, target)
    target = torch.where(pure_tneg.unsqueeze(-1), q_tneg, target)
    # Curve (+Y with +Z or -Z steering): 60% forward + 40% turn blend
    curve_pos = has_fwd & has_pos_z
    curve_neg = has_fwd & has_neg_z
    target = torch.where(curve_pos.unsqueeze(-1), 0.6 * q_fwd + 0.4 * q_tpos, target)
    target = torch.where(curve_neg.unsqueeze(-1), 0.6 * q_fwd + 0.4 * q_tneg, target)

    mse = torch.mean(torch.square(q_cur - target), dim=1)
    return torch.exp(-mse / (std * std))


def diff_drive_command_curriculum(
    env: ManagerBasedRlEnv,
    env_ids: torch.Tensor,
    command_name: str = "twist",
    stages: list[dict[str, Any]] | None = None,
) -> torch.Tensor:
    """Update Differential Drive command probabilities & resampling interval by step stage."""
    del env_ids
    if not stages:
        return torch.tensor(0.0, device=env.device)
    cmd_term = env.command_manager.get_term(command_name)
    assert isinstance(cmd_term, AxisAlignedVelocityCommand)
    active_idx = 0
    for idx, stage in enumerate(stages):
        if env.common_step_counter >= int(stage["step"]):
            active_idx = idx
    st = stages[active_idx]
    cmd_term.cfg.forward_prob = float(st["forward_prob"])
    cmd_term.cfg.backward_prob = 0.0
    cmd_term.cfg.crab_pos_prob = 0.0
    cmd_term.cfg.crab_neg_prob = 0.0
    cmd_term.cfg.turn_pos_prob = float(st["turn_pos_prob"])
    cmd_term.cfg.turn_neg_prob = float(st["turn_neg_prob"])
    cmd_term.cfg.curve_prob = float(st["curve_prob"])
    cmd_term.cfg.turn_prob = 0.0
    if "resampling_time_range" in st:
        cmd_term.cfg.resampling_time_range = tuple(st["resampling_time_range"])
    return torch.tensor(float(active_idx + 1), device=env.device)


# ---------------------------------------------------------------------------
# Microduck-ported Domain Randomization: IMU mounting misalignment & CoM ramp
# ---------------------------------------------------------------------------


def _imu_misalignment_quat(env: ManagerBasedRlEnv, max_angle_rad: float) -> torch.Tensor:
    """Per-env constant IMU mounting-misalignment rotation (sampled once, cached on env)."""
    q = getattr(env, "_imu_misalign_quat", None)
    if q is None or q.shape[0] != env.num_envs:
        n = env.num_envs
        axis = torch.randn(n, 3, device=env.device)
        axis = axis / (torch.norm(axis, dim=-1, keepdim=True) + 1e-8)
        angle = torch.rand(n, device=env.device) * max_angle_rad
        q = quat_from_angle_axis(angle, axis)
        env._imu_misalign_quat = q  # type: ignore[attr-defined]
    return q


def projected_gravity_imu_misaligned(
    env: ManagerBasedRlEnv,
    max_angle_deg: float = 5.0,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Actor-only projected gravity rotated by a per-env constant IMU mounting error."""
    asset = env.scene[asset_cfg.name]
    q = _imu_misalignment_quat(env, math.radians(max_angle_deg))
    return quat_apply(q, asset.data.projected_gravity_b)


def base_ang_vel_imu_misaligned(
    env: ManagerBasedRlEnv,
    max_angle_deg: float = 5.0,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Actor-only base angular velocity rotated by the same per-env IMU mounting error."""
    asset = env.scene[asset_cfg.name]
    q = _imu_misalignment_quat(env, math.radians(max_angle_deg))
    return quat_apply(q, asset.data.root_link_ang_vel_b)


def com_range_curriculum(
    env: ManagerBasedRlEnv,
    env_ids: torch.Tensor,
    event_name: str = "base_com",
    range_stages: list[dict[str, Any]] | None = None,
) -> torch.Tensor:
    """Ramp the live EventManager CoM randomization range (meters) by training step."""
    del env_ids
    if not range_stages:
        return torch.tensor(0.0, device=env.device)
    event_cfg = env.event_manager.get_term_cfg(event_name)
    current_range = float(range_stages[0]["range"])
    for stage in range_stages:
        if env.common_step_counter >= int(stage["step"]):
            current_range = float(stage["range"])
    event_cfg.params["ranges"] = {
        0: (-current_range, current_range),
        1: (-current_range, current_range),
        2: (-current_range, current_range),
    }
    return torch.tensor(current_range, device=env.device)


# ---------------------------------------------------------------------------
# Critic sensor NaN-safe wrappers
# ---------------------------------------------------------------------------


def _sanitize(tensor: torch.Tensor) -> torch.Tensor:
    return torch.nan_to_num(tensor, nan=0.0, posinf=0.0, neginf=0.0)


def foot_contact_forces_safe(env: ManagerBasedRlEnv, sensor_name: str) -> torch.Tensor:
    return _sanitize(velocity_mdp.foot_contact_forces(env, sensor_name=sensor_name))


def foot_height_safe(env: ManagerBasedRlEnv, sensor_name: str) -> torch.Tensor:
    return _sanitize(velocity_mdp.foot_height(env, sensor_name=sensor_name))


def foot_air_time_safe(env: ManagerBasedRlEnv, sensor_name: str) -> torch.Tensor:
    return _sanitize(velocity_mdp.foot_air_time(env, sensor_name=sensor_name))


# ---------------------------------------------------------------------------
# Terminations, events, and curricula
# ---------------------------------------------------------------------------


def min_base_height(
    env: ManagerBasedRlEnv,
    min_height: float = 0.085,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Terminate if `root_body` drops below `min_height` (prevents knuckle-collapse local optima)."""
    asset = env.scene[asset_cfg.name]
    return asset.data.root_link_pos_w[:, 2] < min_height


def nan_state(
    env: ManagerBasedRlEnv,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Terminate any environment whose root or joint state becomes non-finite."""
    asset = env.scene[asset_cfg.name]
    bad_root_pos = ~torch.isfinite(asset.data.root_link_pose_w).all(dim=-1)
    bad_root_vel = ~torch.isfinite(asset.data.root_link_vel_w).all(dim=-1)
    bad_jpos = ~torch.isfinite(asset.data.joint_pos).all(dim=-1)
    bad_jvel = ~torch.isfinite(asset.data.joint_vel).all(dim=-1)
    return bad_root_pos | bad_root_vel | bad_jpos | bad_jvel


def randomize_bam_friction(
    env: ManagerBasedRlEnv,
    env_ids: torch.Tensor | None,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    scale_range: tuple[float, float] = (0.9, 1.1),
) -> None:
    """Sample per-env BAM friction multiplier on reset."""
    if env_ids is None:
        env_ids = torch.arange(env.num_envs, device=env.device)
    if len(env_ids) == 0:
        return
    asset = env.scene[asset_cfg.name]
    lo, hi = scale_range
    scales = torch.empty((len(env_ids), 1), device=env.device).uniform_(lo, hi)
    for act in asset.actuators:
        if hasattr(act, "set_friction_scale"):
            act.set_friction_scale(env_ids, scales)


def reward_weight(
    env: ManagerBasedRlEnv,
    env_ids: torch.Tensor,
    reward_name: str,
    weight_stages: list[dict[str, Any]],
) -> torch.Tensor:
    """Step-based reward weight curriculum."""
    del env_ids
    term_cfg = env.reward_manager.get_term_cfg(reward_name)
    for stage in weight_stages:
        if env.common_step_counter >= stage["step"]:
            term_cfg.weight = float(stage["weight"])
    return torch.tensor(term_cfg.weight, device=env.device)
