"""DeepMimic reference gait tracking reward for hermit-crab 5-finger wave locomotion."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from mjlab.managers.scene_entity_config import SceneEntityCfg

from thingdroid_rl.robot import ALL_JOINTS_PATTERN
from thingdroid_rl.tasks.locomotion.gait_clock import gait_phase
from thingdroid_rl.tasks.locomotion.hermit_crab.reference_gait import (
    get_forward_reference_gait,
    get_turn_reference_gait,
)

if TYPE_CHECKING:
    from mjlab.envs import ManagerBasedRlEnv

_DEFAULT_JOINTS_CFG = SceneEntityCfg("robot", joint_names=(ALL_JOINTS_PATTERN,))
_REF_TRAJ_CACHE: dict[
    tuple[str, float, float, float], tuple[torch.Tensor, torch.Tensor, torch.Tensor]
] = {}


def _interp_table(
    table: torch.Tensor, i0: torch.Tensor, i1: torch.Tensor, alpha: torch.Tensor
) -> torch.Tensor:
    return (1.0 - alpha) * table[i0] + alpha * table[i1]


def _get_ref_tables(
    device: str | torch.device,
    stride_y: float,
    yaw_stride_rad: float,
    lift_height: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    key = (str(device), stride_y, yaw_stride_rad, lift_height)
    tables = _REF_TRAJ_CACHE.get(key)
    if tables is None:
        q_fwd_np, _, _, _ = get_forward_reference_gait(stride_y=stride_y, lift_height=lift_height)
        q_tpos_np, _, _, _ = get_turn_reference_gait(
            yaw_stride_rad=abs(yaw_stride_rad), lift_height=lift_height
        )
        q_tneg_np, _, _, _ = get_turn_reference_gait(
            yaw_stride_rad=-abs(yaw_stride_rad), lift_height=lift_height
        )
        tables = (
            torch.as_tensor(q_fwd_np, device=device, dtype=torch.float32),
            torch.as_tensor(q_tpos_np, device=device, dtype=torch.float32),
            torch.as_tensor(q_tneg_np, device=device, dtype=torch.float32),
        )
        _REF_TRAJ_CACHE[key] = tables
    return tables


def ref_gait_tracking(
    env: ManagerBasedRlEnv,
    command_name: str = "twist",
    frequency: float = 1.2,
    stride_y: float = 0.024,
    yaw_stride_rad: float = 0.24,
    lift_height: float = 0.025,
    std: float = 0.28,
    fwd_cmd_thresh: float = 0.02,
    yaw_cmd_thresh: float = 0.10,
    curve_fwd_blend: float = 0.6,
    asset_cfg: SceneEntityCfg = _DEFAULT_JOINTS_CFG,
) -> torch.Tensor:
    """Command-conditioned DeepMimic joint reference tracking (+Y, +Z, -Z, Curve)."""
    asset = env.scene[asset_cfg.name]
    q_fwd_tbl, q_tpos_tbl, q_tneg_tbl = _get_ref_tables(
        env.device, stride_y, yaw_stride_rad, lift_height
    )
    num_phases = q_fwd_tbl.shape[0]
    phi = gait_phase(env, frequency=frequency)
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
    assert cmd is not None
    has_fwd = cmd[:, 1] > fwd_cmd_thresh
    has_pos_z = cmd[:, 2] >= yaw_cmd_thresh
    has_neg_z = cmd[:, 2] <= -yaw_cmd_thresh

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

    mse = torch.mean(torch.square(q_cur - target), dim=1)
    return torch.exp(-mse / (std * std))
