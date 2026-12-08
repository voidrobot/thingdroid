"""Fall-recovery stratified pose sampling and reset state management."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING
from weakref import WeakKeyDictionary

import torch
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.utils.lab_api.math import quat_mul

from thingdroid_rl.tasks.locomotion.constants import HERMIT_CRAB_HOME_FRAME
from thingdroid_rl.tasks.recovery.constants import RECOVERY_BUCKETS, RecoveryBucket

if TYPE_CHECKING:
    from mjlab.envs import ManagerBasedRlEnv

_DEFAULT_ROBOT_CFG = SceneEntityCfg("robot")


@dataclass
class RecoveryEpisodeState:
    """Per-env episode state shared cleanly between `reset_recovery_pose` and `recovery_ref_tracking`."""

    bucket_idx: torch.Tensor
    init_q: torch.Tensor
    is_crouch: torch.Tensor
    env_arange: torch.Tensor


_RECOVERY_STATES: WeakKeyDictionary[ManagerBasedRlEnv, RecoveryEpisodeState] = WeakKeyDictionary()


def get_recovery_state(env: ManagerBasedRlEnv) -> RecoveryEpisodeState | None:
    """Return the active per-env recovery episode state, or `None` before the first reset."""
    return _RECOVERY_STATES.get(env)


@dataclass(frozen=True)
class _TiltBucketSpec:
    axis: str  # "pitch" or "roll"
    sign: float
    lo_base_deg: float
    lo_scale_deg: float
    hi_base_deg: float
    hi_scale_deg: float
    cross_lim_deg: float = 15.0
    z_base: float = 0.135
    z_span: float = 0.020


TILT_BUCKET_SPECS: dict[RecoveryBucket, _TiltBucketSpec] = {
    RecoveryBucket.PINKY_SIDE: _TiltBucketSpec("pitch", +1.0, 40.0, 25.0, 55.0, 40.0, z_base=0.145),
    RecoveryBucket.THUMB_SIDE: _TiltBucketSpec("pitch", -1.0, 40.0, 25.0, 55.0, 45.0, z_base=0.155),
    RecoveryBucket.WRIST_BACK: _TiltBucketSpec("roll", +1.0, 35.0, 30.0, 50.0, 45.0, z_base=0.075),
    RecoveryBucket.FINGER_NOSE: _TiltBucketSpec("roll", -1.0, 35.0, 30.0, 50.0, 45.0, z_base=0.235),
}
_TILT_BUCKET_SPECS = TILT_BUCKET_SPECS


def quat_from_euler_xyz(
    roll: torch.Tensor, pitch: torch.Tensor, yaw: torch.Tensor
) -> torch.Tensor:
    """Build `(N, 4)` wxyz quaternions from extrinsic XYZ Euler angles (rad)."""
    hr, hp, hy = 0.5 * roll, 0.5 * pitch, 0.5 * yaw
    cr, sr = torch.cos(hr), torch.sin(hr)
    cp, sp = torch.cos(hp), torch.sin(hp)
    cy, sy = torch.cos(hy), torch.sin(hy)
    zeros = torch.zeros_like(cr)
    qx = torch.stack([cr, sr, zeros, zeros], dim=-1)
    qy = torch.stack([cp, zeros, sp, zeros], dim=-1)
    qz = torch.stack([cy, zeros, zeros, sy], dim=-1)
    return quat_mul(qz, quat_mul(qy, qx))


_quat_from_euler_xyz = quat_from_euler_xyz


def sample_bucket_root_pose(
    bucket: str | RecoveryBucket,
    n: int,
    device: str | torch.device,
    tilt_scale: float = 1.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Sample `(pos_offset[N, 3], quat_wxyz[N, 4])` for a named fall-recovery bucket."""
    try:
        b_enum = RecoveryBucket(bucket)
    except ValueError as exc:
        raise ValueError(f"Unknown recovery bucket: {bucket!r}") from exc

    yaw = (torch.rand(n, device=device) * 2.0 - 1.0) * math.pi
    if b_enum is RecoveryBucket.PALM_COLLAPSE:
        lim = math.radians(25.0)
        roll = (torch.rand(n, device=device) * 2.0 - 1.0) * lim
        pitch = (torch.rand(n, device=device) * 2.0 - 1.0) * lim
        z = 0.085 + torch.rand(n, device=device) * 0.025
    else:
        spec = _TILT_BUCKET_SPECS[b_enum]
        lo = math.radians(spec.lo_base_deg + spec.lo_scale_deg * tilt_scale)
        hi = math.radians(spec.hi_base_deg + spec.hi_scale_deg * tilt_scale)
        primary = spec.sign * (lo + torch.rand(n, device=device) * (hi - lo))
        cross = (torch.rand(n, device=device) * 2.0 - 1.0) * math.radians(spec.cross_lim_deg)
        if spec.axis == "pitch":
            pitch, roll = primary, cross
        else:
            roll, pitch = primary, cross
        z = spec.z_base + torch.rand(n, device=device) * spec.z_span

    pos = torch.zeros((n, 3), device=device)
    pos[:, 2] = z
    return pos, _quat_from_euler_xyz(roll, pitch, yaw)


def reset_recovery_pose(
    env: ManagerBasedRlEnv,
    env_ids: torch.Tensor | None,
    bucket_probs: tuple[float, float, float, float, float] = (0.20, 0.22, 0.20, 0.14, 0.24),
    tilt_scale: float = 1.0,
    joint_noise_scale: float = 0.5,
    crouch_prob: float = 0.0,
    crouch_depth: float = 0.0,
    target_rot: tuple[float, float, float, float] = HERMIT_CRAB_HOME_FRAME.rot,
    target_z: float = float(HERMIT_CRAB_HOME_FRAME.pos[2]),
    asset_cfg: SceneEntityCfg | None = None,
) -> None:
    """Reset environments to stratified collapsed/tilted fall-recovery buckets."""
    if env_ids is None:
        env_ids = torch.arange(env.num_envs, device=env.device)
    n = int(env_ids.numel())
    if n == 0:
        return
    if len(bucket_probs) != len(RECOVERY_BUCKETS):
        raise ValueError(
            f"bucket_probs length ({len(bucket_probs)}) must match RECOVERY_BUCKETS ({len(RECOVERY_BUCKETS)})."
        )
    if any(p < 0.0 for p in bucket_probs) or sum(bucket_probs) <= 0.0:
        raise ValueError(f"bucket_probs must be non-negative with positive sum: {bucket_probs}")

    entity_name = "robot" if asset_cfg is None else asset_cfg.name
    asset = env.scene[entity_name]
    probs = torch.tensor(bucket_probs, dtype=torch.float32, device=env.device)
    probs = probs / probs.sum()
    bucket_idx = torch.multinomial(probs, num_samples=n, replacement=True)

    root_pos = env.scene.env_origins[env_ids].clone()
    root_quat = torch.zeros((n, 4), device=env.device)
    root_quat[:, 0] = 1.0

    is_crouch = torch.rand(n, device=env.device) < float(crouch_prob)
    n_crouch = int(is_crouch.sum().item())
    if n_crouch > 0:
        q_home_rot = (
            torch.tensor(target_rot, dtype=torch.float32, device=env.device)
            .unsqueeze(0)
            .expand(n_crouch, -1)
        )
        yaw = (torch.rand(n_crouch, device=env.device) * 2.0 - 1.0) * math.pi
        tilt_lim = math.radians(28.0 * float(crouch_depth))
        droll = (torch.rand(n_crouch, device=env.device) * 2.0 - 1.0) * tilt_lim
        dpitch = (torch.rand(n_crouch, device=env.device) * 2.0 - 1.0) * tilt_lim
        root_quat[is_crouch] = quat_mul(_quat_from_euler_xyz(droll, dpitch, yaw), q_home_rot)
        z_drop = float(crouch_depth) * (0.025 + torch.rand(n_crouch, device=env.device) * 0.055)
        root_pos[is_crouch, 2] += torch.clamp(target_z - z_drop, min=0.075, max=target_z)

    for b_i, b_name in enumerate(RECOVERY_BUCKETS):
        mask = (~is_crouch) & (bucket_idx == b_i)
        count = int(mask.sum().item())
        if count == 0:
            continue
        pos_b, quat_b = sample_bucket_root_pose(
            b_name, count, env.device, tilt_scale=tilt_scale
        )
        root_pos[mask, 2] += pos_b[:, 2]
        root_quat[mask] = quat_b

    root_vel = torch.zeros((n, 6), device=env.device)
    asset.write_root_state_to_sim(torch.cat([root_pos, root_quat, root_vel], dim=-1), env_ids=env_ids)

    default_q = asset.data.default_joint_pos[env_ids]
    soft_lim = asset.data.soft_joint_pos_limits[env_ids]
    lo, hi = soft_lim[..., 0], soft_lim[..., 1]
    neutral_q = torch.clamp(torch.zeros_like(default_q), lo, hi)
    palm_idx = RECOVERY_BUCKETS.index(RecoveryBucket.PALM_COLLAPSE.value)
    is_palm = (~is_crouch) & (bucket_idx == palm_idx)
    base_q = torch.where(is_palm.unsqueeze(-1), neutral_q, 0.35 * default_q)
    base_q = torch.where(is_crouch.unsqueeze(-1), default_q, base_q)
    rand_q = lo + torch.rand_like(default_q) * (hi - lo)
    alpha_bucket = torch.rand((n, 1), device=env.device) * float(joint_noise_scale)
    alpha_crouch = torch.rand((n, 1), device=env.device) * (0.35 * float(crouch_depth))
    alpha = torch.where(is_crouch.unsqueeze(-1), alpha_crouch, alpha_bucket)
    q_init = torch.clamp((1.0 - alpha) * base_q + alpha * rand_q, lo, hi)
    asset.write_joint_state_to_sim(q_init, torch.zeros_like(q_init), env_ids=env_ids)

    state = _RECOVERY_STATES.get(env)
    if state is None or state.bucket_idx.shape[0] != env.num_envs:
        state = RecoveryEpisodeState(
            bucket_idx=torch.zeros(env.num_envs, dtype=torch.long, device=env.device),
            init_q=asset.data.default_joint_pos.clone(),
            is_crouch=torch.zeros(env.num_envs, dtype=torch.bool, device=env.device),
            env_arange=torch.arange(env.num_envs, device=env.device),
        )
        _RECOVERY_STATES[env] = state
    state.bucket_idx[env_ids] = bucket_idx
    state.init_q[env_ids] = q_init
    state.is_crouch[env_ids] = is_crouch
