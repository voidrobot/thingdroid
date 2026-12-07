"""Gait-agnostic locomotion rewards and CEM/IK reference-gait tracking for 5-finger ThingDroid."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.sensor import ContactSensor
from mjlab.utils.lab_api.math import quat_apply

from thingdroid_rl.robot import ALL_JOINTS_PATTERN, NON_TIP_BODY_PATTERN
from thingdroid_rl.tasks.locomotion.gait_clock import gait_phase, is_moving_cmd
from thingdroid_rl.tasks.locomotion.profiles import LocomotionProfile
from thingdroid_rl.tasks.locomotion.reference_gait import (
    GAIT_DIRECTIONS,
    GaitDirection,
    get_reference_gait,
    load_cem_reference_gait,
)

if TYPE_CHECKING:
    from mjlab.envs import ManagerBasedRlEnv

_DEFAULT_ROBOT_CFG = SceneEntityCfg("robot")
_DEFAULT_JOINTS_CFG = SceneEntityCfg("robot", joint_names=(ALL_JOINTS_PATTERN,))
_DEFAULT_NON_TIP_CFG = SceneEntityCfg("robot", body_names=(NON_TIP_BODY_PATTERN,))

_REF_TORCH_CACHE: dict[
    tuple[str, str, bool, float, float, float],
    tuple[dict[GaitDirection, torch.Tensor], dict[GaitDirection, float]],
] = {}


def _interp_table(
    table: torch.Tensor, i0: torch.Tensor, i1: torch.Tensor, alpha: torch.Tensor
) -> torch.Tensor:
    return (1.0 - alpha) * table[i0] + alpha * table[i1]


def _get_ref_torch_tables(
    profile: LocomotionProfile,
    device: str | torch.device,
    stride: float,
    yaw_stride_rad: float,
    lift_height: float,
    *,
    use_cem: bool = True,
) -> tuple[dict[GaitDirection, torch.Tensor], dict[GaitDirection, float]]:
    has_cem = use_cem and profile.references_npz.is_file()
    key = (profile.name, str(device), has_cem, stride, yaw_stride_rad, lift_height)
    cached = _REF_TORCH_CACHE.get(key)
    if cached is None:
        directions: tuple[GaitDirection, ...] = (
            ("forward", "turn_pos", "turn_neg")
            if profile.steering_mode == "diff_drive"
            else GAIT_DIRECTIONS
        )
        tables: dict[GaitDirection, torch.Tensor] = {}
        scales: dict[GaitDirection, float] = {}
        for direction in directions:
            if has_cem:
                q_np, _, _, meta = load_cem_reference_gait(profile, direction, source="obs")
                if direction in ("turn_pos", "turn_neg"):
                    scales[direction] = max(0.15, abs(float(meta["wz_mean"])))
                else:
                    scales[direction] = max(0.015, abs(float(meta["v_par"])))
            else:
                q_np, _, _, _ = get_reference_gait(
                    profile,
                    direction,
                    stride=stride,
                    yaw_stride_rad=yaw_stride_rad,
                    lift_height=lift_height,
                )
                scales[direction] = 0.40 if direction in ("turn_pos", "turn_neg") else 0.06
            tables[direction] = torch.as_tensor(q_np, device=device, dtype=torch.float32)
        cached = (tables, scales)
        _REF_TORCH_CACHE[key] = cached
    return cached


def ref_gait_tracking(
    env: ManagerBasedRlEnv,
    profile: LocomotionProfile,
    command_name: str = "twist",
    frequency: float = 1.2,
    stride: float | None = None,
    yaw_stride_rad: float | None = None,
    lift_height: float | None = None,
    std: float = 0.25,
    ref_vx_scale: float = 0.06,
    ref_vy_scale: float = 0.06,
    ref_wz_scale: float = 0.40,
    lin_cmd_thresh: float = 0.02,
    ang_cmd_thresh: float = 0.15,
    curve_fwd_blend: float = 0.6,
    moving_only: bool = False,
    asset_cfg: SceneEntityCfg = _DEFAULT_JOINTS_CFG,
) -> torch.Tensor:
    """Unified DeepMimic reference gait tracking (prefers phase-aligned CEM `q_obs` when present)."""
    s = profile.stride if stride is None else stride
    ys = profile.yaw_stride_rad if yaw_stride_rad is None else yaw_stride_rad
    lh = profile.lift_height if lift_height is None else lift_height

    asset = env.scene[asset_cfg.name]
    tables, ref_scales = _get_ref_torch_tables(profile, env.device, s, ys, lh)
    num_phases = tables["forward"].shape[0]
    phi = gait_phase(env, frequency=frequency)
    fidx = phi * num_phases
    i0 = torch.floor(fidx).long() % num_phases
    i1 = (i0 + 1) % num_phases
    alpha = (fidx - torch.floor(fidx)).unsqueeze(-1)

    jids = asset_cfg.joint_ids
    q_cur = asset.data.joint_pos[:, jids]
    q_home = asset.data.default_joint_pos[:, jids]

    cmd = env.command_manager.get_command(command_name)
    assert cmd is not None

    if profile.steering_mode == "diff_drive":
        q_fwd = _interp_table(tables["forward"], i0, i1, alpha)[:, jids]
        q_tpos = _interp_table(tables["turn_pos"], i0, i1, alpha)[:, jids]
        q_tneg = _interp_table(tables["turn_neg"], i0, i1, alpha)[:, jids]

        has_fwd = cmd[:, 1] > lin_cmd_thresh
        has_pos_z = cmd[:, 2] >= ang_cmd_thresh
        has_neg_z = cmd[:, 2] <= -ang_cmd_thresh

        curve_turn_blend = 1.0 - curve_fwd_blend
        target = q_home
        target = torch.where((has_fwd & (~has_pos_z) & (~has_neg_z)).unsqueeze(-1), q_fwd, target)
        target = torch.where(((~has_fwd) & has_pos_z).unsqueeze(-1), q_tpos, target)
        target = torch.where(((~has_fwd) & has_neg_z).unsqueeze(-1), q_tneg, target)
        target = torch.where(
            (has_fwd & has_pos_z).unsqueeze(-1),
            curve_fwd_blend * q_fwd + curve_turn_blend * q_tpos,
            target,
        )
        target = torch.where(
            (has_fwd & has_neg_z).unsqueeze(-1),
            curve_fwd_blend * q_fwd + curve_turn_blend * q_tneg,
            target,
        )
    else:
        dq_fwd = _interp_table(tables["forward"], i0, i1, alpha)[:, jids] - q_home
        dq_bwd = _interp_table(tables["backward"], i0, i1, alpha)[:, jids] - q_home
        dq_cpos = _interp_table(tables["crab_pos"], i0, i1, alpha)[:, jids] - q_home
        dq_cneg = _interp_table(tables["crab_neg"], i0, i1, alpha)[:, jids] - q_home
        dq_tpos = _interp_table(tables["turn_pos"], i0, i1, alpha)[:, jids] - q_home
        dq_tneg = _interp_table(tables["turn_neg"], i0, i1, alpha)[:, jids] - q_home

        vx, vy, wz = cmd[:, 0], cmd[:, 1], cmd[:, 2]
        lin_active = torch.norm(cmd[:, :2], dim=1) > lin_cmd_thresh
        sx = torch.where(
            vx >= 0.0,
            torch.full_like(vx, ref_scales.get("crab_pos", ref_vx_scale)),
            torch.full_like(vx, ref_scales.get("crab_neg", ref_vx_scale)),
        )
        sy = torch.where(
            vy >= 0.0,
            torch.full_like(vy, ref_scales.get("forward", ref_vy_scale)),
            torch.full_like(vy, ref_scales.get("backward", ref_vy_scale)),
        )
        sw = torch.where(
            wz >= 0.0,
            torch.full_like(wz, ref_scales.get("turn_pos", ref_wz_scale)),
            torch.full_like(wz, ref_scales.get("turn_neg", ref_wz_scale)),
        )
        wx = torch.where(lin_active, torch.clamp(vx / sx, -1.0, 1.0), torch.zeros_like(vx))
        wy = torch.where(lin_active, torch.clamp(vy / sy, -1.0, 1.0), torch.zeros_like(vy))
        w_yaw = torch.where(
            wz.abs() > ang_cmd_thresh, torch.clamp(wz / sw, -1.0, 1.0), torch.zeros_like(wz)
        )

        dq_x = torch.where((wx >= 0.0).unsqueeze(-1), dq_cpos, dq_cneg)
        dq_y = torch.where((wy >= 0.0).unsqueeze(-1), dq_fwd, dq_bwd)
        dq_z = torch.where((w_yaw >= 0.0).unsqueeze(-1), dq_tpos, dq_tneg)

        ax, ay, az = wx.abs(), wy.abs(), w_yaw.abs()
        denom = torch.clamp(ax + ay + az, min=1.0).unsqueeze(-1)
        delta = (ax.unsqueeze(-1) * dq_x + ay.unsqueeze(-1) * dq_y + az.unsqueeze(-1) * dq_z) / denom
        target = q_home + delta

    mse = torch.mean(torch.square(q_cur - target), dim=1)
    rew = torch.exp(-mse / (std * std))
    if moving_only:
        rew = rew * is_moving_cmd(env, command_name=command_name).float()
    return rew


class imitation_gated_linear_velocity:
    """EMA linear velocity tracking (eliminates intra-cycle oscillation tax) with imitation gating."""

    def __init__(self, cfg: RewardTermCfg, env: ManagerBasedRlEnv) -> None:
        del cfg
        self._ema_vel = torch.zeros((env.num_envs, 2), device=env.device, dtype=torch.float32)
        self._prev_cmd = torch.zeros((env.num_envs, 3), device=env.device, dtype=torch.float32)

    def reset(self, env_ids: torch.Tensor | None = None) -> None:
        if env_ids is None:
            self._ema_vel.zero_()
            self._prev_cmd.zero_()
        else:
            self._ema_vel[env_ids] = 0.0
            self._prev_cmd[env_ids] = 0.0

    def __call__(
        self,
        env: ManagerBasedRlEnv,
        profile: LocomotionProfile,
        command_name: str = "twist",
        std: float = 0.035,
        stand_std: float = 0.10,
        tau_s: float = 0.4,
        min_style_scale: float = 0.4,
        imitation_std: float = 0.28,
        frequency: float = 1.2,
        asset_cfg: SceneEntityCfg = _DEFAULT_JOINTS_CFG,
    ) -> torch.Tensor:
        asset = env.scene[asset_cfg.name]
        cmd = env.command_manager.get_command(command_name)
        assert cmd is not None
        actual_xy = asset.data.root_link_lin_vel_b[:, :2]

        cmd_changed = torch.any(torch.abs(cmd - self._prev_cmd) > 1e-4, dim=1)
        self._ema_vel = torch.where(cmd_changed.unsqueeze(-1), actual_xy, self._ema_vel)
        self._prev_cmd.copy_(cmd)

        alpha = min(1.0, float(env.step_dt) / max(tau_s, 1e-3))
        self._ema_vel = (1.0 - alpha) * self._ema_vel + alpha * actual_xy

        moving = is_moving_cmd(env, command_name=command_name)
        # Moving: track EMA XY velocity (ignores step-to-step bounce); standing: track instantaneous.
        err_move = torch.sum(torch.square(cmd[:, :2] - self._ema_vel), dim=1)
        vel_rew_move = torch.exp(-err_move / (std * std))

        err_stand = torch.sum(torch.square(actual_xy), dim=1) + torch.square(
            asset.data.root_link_lin_vel_b[:, 2]
        )
        vel_rew_stand = torch.exp(-err_stand / (stand_std * stand_std))

        r_imit = ref_gait_tracking(
            env,
            profile=profile,
            command_name=command_name,
            frequency=frequency,
            std=imitation_std,
            asset_cfg=asset_cfg,
        )
        style_scale = min_style_scale + (1.0 - min_style_scale) * r_imit
        return torch.where(moving, vel_rew_move * style_scale, vel_rew_stand)


class ema_track_angular_velocity:
    """EMA yaw angular velocity tracking (eliminates intra-cycle yaw oscillation tax while moving)."""

    def __init__(self, cfg: RewardTermCfg, env: ManagerBasedRlEnv) -> None:
        del cfg
        self._ema_wz = torch.zeros(env.num_envs, device=env.device, dtype=torch.float32)
        self._prev_cmd = torch.zeros((env.num_envs, 3), device=env.device, dtype=torch.float32)

    def reset(self, env_ids: torch.Tensor | None = None) -> None:
        if env_ids is None:
            self._ema_wz.zero_()
            self._prev_cmd.zero_()
        else:
            self._ema_wz[env_ids] = 0.0
            self._prev_cmd[env_ids] = 0.0

    def __call__(
        self,
        env: ManagerBasedRlEnv,
        command_name: str = "twist",
        std: float = 0.25,
        stand_std: float = 0.18,
        tau_s: float = 0.4,
        asset_cfg: SceneEntityCfg = _DEFAULT_ROBOT_CFG,
    ) -> torch.Tensor:
        asset = env.scene[asset_cfg.name]
        cmd = env.command_manager.get_command(command_name)
        assert cmd is not None
        wz = asset.data.root_link_ang_vel_b[:, 2]

        cmd_changed = torch.any(torch.abs(cmd - self._prev_cmd) > 1e-4, dim=1)
        self._ema_wz = torch.where(cmd_changed, wz, self._ema_wz)
        self._prev_cmd.copy_(cmd)

        alpha = min(1.0, float(env.step_dt) / max(tau_s, 1e-3))
        self._ema_wz = (1.0 - alpha) * self._ema_wz + alpha * wz

        moving = is_moving_cmd(env, command_name=command_name)
        rew_move = torch.exp(-torch.square(cmd[:, 2] - self._ema_wz) / (std * std))
        rew_stand = torch.exp(-torch.square(wz) / (stand_std * stand_std))
        return torch.where(moving, rew_move, rew_stand)


class ema_yaw_drift_penalty:
    """Penalize L1 magnitude of 1-cycle EMA yaw rate during pure linear commands (DC bias only)."""

    def __init__(self, cfg: RewardTermCfg, env: ManagerBasedRlEnv) -> None:
        del cfg
        self._ema = torch.zeros(env.num_envs, device=env.device, dtype=torch.float32)

    def reset(self, env_ids: torch.Tensor | None = None) -> None:
        if env_ids is None:
            self._ema.zero_()
        else:
            self._ema[env_ids] = 0.0

    def __call__(
        self,
        env: ManagerBasedRlEnv,
        command_name: str = "twist",
        tau_s: float = 0.8,
        lin_cmd_thresh: float = 0.02,
        ang_cmd_thresh: float = 0.05,
        asset_cfg: SceneEntityCfg = _DEFAULT_ROBOT_CFG,
    ) -> torch.Tensor:
        asset = env.scene[asset_cfg.name]
        cmd = env.command_manager.get_command(command_name)
        assert cmd is not None
        active = (torch.norm(cmd[:, :2], dim=1) > lin_cmd_thresh) & (
            torch.abs(cmd[:, 2]) < ang_cmd_thresh
        )
        alpha = min(1.0, float(env.step_dt) / max(tau_s, 1e-3))
        wz = asset.data.root_link_ang_vel_b[:, 2]
        self._ema = torch.where(
            active,
            (1.0 - alpha) * self._ema + alpha * wz,
            torch.zeros_like(self._ema),
        )
        return torch.abs(self._ema) * active.float()


class ema_ortho_vel_penalty:
    """Penalize L1 magnitude of 1-cycle EMA signed orthogonal velocity (DC crab drift only)."""

    def __init__(self, cfg: RewardTermCfg, env: ManagerBasedRlEnv) -> None:
        del cfg
        self._ema = torch.zeros(env.num_envs, device=env.device, dtype=torch.float32)
        self._prev_cmd = torch.zeros((env.num_envs, 3), device=env.device, dtype=torch.float32)

    def reset(self, env_ids: torch.Tensor | None = None) -> None:
        if env_ids is None:
            self._ema.zero_()
            self._prev_cmd.zero_()
        else:
            self._ema[env_ids] = 0.0
            self._prev_cmd[env_ids] = 0.0

    def __call__(
        self,
        env: ManagerBasedRlEnv,
        command_name: str = "twist",
        tau_s: float = 0.8,
        cmd_thresh: float = 0.02,
        asset_cfg: SceneEntityCfg = _DEFAULT_ROBOT_CFG,
    ) -> torch.Tensor:
        asset = env.scene[asset_cfg.name]
        cmd = env.command_manager.get_command(command_name)
        assert cmd is not None
        cmd_changed = torch.any(torch.abs(cmd - self._prev_cmd) > 1e-4, dim=1)
        self._ema = torch.where(cmd_changed, torch.zeros_like(self._ema), self._ema)
        self._prev_cmd.copy_(cmd)
        cmd_xy = cmd[:, :2]
        cmd_speed = torch.norm(cmd_xy, dim=1)
        active = cmd_speed > cmd_thresh
        cmd_dir = cmd_xy / torch.clamp(cmd_speed.unsqueeze(-1), min=1e-6)
        vel_xy = asset.data.root_link_lin_vel_b[:, :2]
        # Signed orthogonal component: (-dir_y) * vx + dir_x * vy
        v_perp = -cmd_dir[:, 1] * vel_xy[:, 0] + cmd_dir[:, 0] * vel_xy[:, 1]
        alpha = min(1.0, float(env.step_dt) / max(tau_s, 1e-3))
        self._ema = torch.where(
            active,
            (1.0 - alpha) * self._ema + alpha * v_perp,
            torch.zeros_like(self._ema),
        )
        return torch.abs(self._ema) * active.float()


class ema_foot_propulsion_penalty:
    """Penalize per-finger 1-cycle EMA positive tangential propulsion dropping below `f_prop_min`."""

    def __init__(self, cfg: RewardTermCfg, env: ManagerBasedRlEnv) -> None:
        self._f_prop_min = float(cfg.params.get("f_prop_min", 0.12))
        self._ema = torch.full(
            (env.num_envs, 5), self._f_prop_min, device=env.device, dtype=torch.float32
        )
        self._prev_cmd = torch.zeros((env.num_envs, 3), device=env.device, dtype=torch.float32)

    def reset(self, env_ids: torch.Tensor | None = None) -> None:
        if env_ids is None:
            self._ema.fill_(self._f_prop_min)
            self._prev_cmd.zero_()
        else:
            self._ema[env_ids] = self._f_prop_min
            self._prev_cmd[env_ids] = 0.0

    def __call__(
        self,
        env: ManagerBasedRlEnv,
        sensor_name: str = "feet_ground_contact",
        command_name: str = "twist",
        tau_s: float = 0.8,
        f_prop_min: float = 0.12,
        cmd_thresh: float = 0.02,
        asset_cfg: SceneEntityCfg = _DEFAULT_ROBOT_CFG,
    ) -> torch.Tensor:
        asset = env.scene[asset_cfg.name]
        sensor: ContactSensor = env.scene[sensor_name]
        assert sensor.data.force is not None and sensor.data.found is not None
        cmd = env.command_manager.get_command(command_name)
        assert cmd is not None
        cmd_changed = torch.any(torch.abs(cmd - self._prev_cmd) > 1e-4, dim=1)
        self._ema = torch.where(
            cmd_changed.unsqueeze(-1), torch.full_like(self._ema, f_prop_min), self._ema
        )
        self._prev_cmd.copy_(cmd)
        cmd_xy = cmd[:, :2]
        active = torch.norm(cmd_xy, dim=1) > cmd_thresh

        # sensor.data.force is foot-on-terrain in world frame -> ground-on-foot is -force.
        f_w = (
            -torch.nan_to_num(sensor.data.force, nan=0.0, posinf=0.0, neginf=0.0)
            * (sensor.data.found > 0).float().unsqueeze(-1)
        )
        cmd_vec_b = torch.zeros((env.num_envs, 3), device=env.device, dtype=torch.float32)
        cmd_vec_b[:, :2] = cmd_xy
        cmd_dir_w = quat_apply(asset.data.root_link_quat_w, cmd_vec_b)[:, :2]
        cmd_dir_w = cmd_dir_w / torch.clamp(torch.norm(cmd_dir_w, dim=-1, keepdim=True), min=1e-6)
        f_prop_pos = torch.clamp((f_w[:, :, :2] * cmd_dir_w.unsqueeze(1)).sum(dim=-1), min=0.0)

        alpha = min(1.0, float(env.step_dt) / max(tau_s, 1e-3))
        self._ema = torch.where(
            active.unsqueeze(-1),
            (1.0 - alpha) * self._ema + alpha * f_prop_pos,
            torch.full_like(self._ema, f_prop_min),
        )
        deficit = torch.clamp(f_prop_min - self._ema, min=0.0) / max(f_prop_min, 1e-3)
        return torch.mean(deficit, dim=1) * active.float()


class action_acc_l2:
    """Penalize squared 2nd-order action difference `||a_t - 2*a_{t-1} + a_{t-2}||^2`."""

    def __init__(self, cfg: RewardTermCfg, env: ManagerBasedRlEnv) -> None:
        del cfg
        act_dim = env.action_manager.total_action_dim
        self._prev_prev = torch.zeros((env.num_envs, act_dim), device=env.device, dtype=torch.float32)
        self._steps = torch.zeros(env.num_envs, device=env.device, dtype=torch.long)

    def reset(self, env_ids: torch.Tensor | None = None) -> None:
        if env_ids is None:
            self._prev_prev.zero_()
            self._steps.zero_()
        else:
            self._prev_prev[env_ids] = 0.0
            self._steps[env_ids] = 0

    def __call__(self, env: ManagerBasedRlEnv) -> torch.Tensor:
        a_cur = env.action_manager.action
        a_prev = env.action_manager.prev_action
        diff2 = a_cur - 2.0 * a_prev + self._prev_prev
        valid = (self._steps >= 2).float()
        pen = torch.sum(torch.square(diff2), dim=1) * valid
        self._prev_prev = a_prev.clone()
        self._steps += 1
        return pen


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
    ang_std: float = 0.08,
    asset_cfg: SceneEntityCfg = _DEFAULT_ROBOT_CFG,
) -> torch.Tensor:
    """Reward zero body linear and angular velocity when commanded to stand still."""
    asset = env.scene[asset_cfg.name]
    is_standing = (~is_moving_cmd(env, command_name=command_name)).float()
    lin_sq = torch.sum(torch.square(asset.data.root_link_lin_vel_b[:, :2]), dim=1)
    ang_sq = torch.sum(torch.square(asset.data.root_link_ang_vel_b), dim=1)
    return is_standing * torch.exp(-lin_sq / (lin_std * lin_std) - ang_sq / (ang_std * ang_std))


def standing_pose(
    env: ManagerBasedRlEnv,
    command_name: str = "twist",
    std: float = 0.08,
    asset_cfg: SceneEntityCfg = _DEFAULT_JOINTS_CFG,
) -> torch.Tensor:
    """Reward returning joints to `q_home` exclusively when commanded to stand still."""
    asset = env.scene[asset_cfg.name]
    is_standing = (~is_moving_cmd(env, command_name=command_name)).float()
    jids = asset_cfg.joint_ids
    mse = torch.mean(
        torch.square(asset.data.joint_pos[:, jids] - asset.data.default_joint_pos[:, jids]),
        dim=1,
    )
    return is_standing * torch.exp(-mse / (std * std))


def standing_contact_all(
    env: ManagerBasedRlEnv,
    sensor_name: str = "feet_ground_contact",
    command_name: str = "twist",
) -> torch.Tensor:
    """Reward all 5 fingertips planted on the ground exclusively when commanded to stand still."""
    sensor: ContactSensor = env.scene[sensor_name]
    assert sensor.data.found is not None
    is_standing = (~is_moving_cmd(env, command_name=command_name)).float()
    return is_standing * (sensor.data.found > 0).float().mean(dim=1)


def standing_joint_stillness(
    env: ManagerBasedRlEnv,
    command_name: str = "twist",
    std: float = 0.15,
    asset_cfg: SceneEntityCfg = _DEFAULT_ROBOT_CFG,
) -> torch.Tensor:
    """Bounded positive Gaussian reward for near-zero joint velocity exclusively when standing."""
    asset = env.scene[asset_cfg.name]
    is_standing = (~is_moving_cmd(env, command_name=command_name)).float()
    dq_mse = torch.mean(torch.square(asset.data.joint_vel), dim=1)
    return is_standing * torch.exp(-dq_mse / (std * std))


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
