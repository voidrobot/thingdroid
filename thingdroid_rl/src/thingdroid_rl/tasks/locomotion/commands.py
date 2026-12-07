"""Axis-aligned & differential-drive velocity command sampler for 5-finger locomotion."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch
from mjlab.tasks.velocity.mdp import UniformVelocityCommand, UniformVelocityCommandCfg

if TYPE_CHECKING:
    from mjlab.envs import ManagerBasedRlEnv


def _sample_uniform(n: int, lo: float, hi: float, device: str | torch.device) -> torch.Tensor:
    return torch.empty(n, device=device).uniform_(lo, hi)


def _sample_random_sign(n: int, device: str | torch.device) -> torch.Tensor:
    return torch.where(
        torch.rand(n, device=device) < 0.5,
        torch.ones(n, device=device),
        -torch.ones(n, device=device),
    )


class AxisAlignedVelocityCommand(UniformVelocityCommand):
    """Table-driven velocity command sampler on `root_body` (BNO055 IMU frame).

    Frame convention: `+X` pinky, `+Y` middle/forward, `+Z` up.
    Modes: forward (`+Y`), backward (`-Y`), crab (`+X`/`-X`), turn (`+Z`/`-Z`),
    differential-drive curve (`+Y` + `+/-Z`), and standing (`[0, 0, 0]`).
    """

    cfg: AxisAlignedVelocityCommandCfg

    def _resample_command(self, env_ids: torch.Tensor) -> None:
        n = len(env_ids)
        if n == 0:
            return
        dev = self.device

        self.vel_command_b[env_ids] = 0.0
        self.is_heading_env[env_ids] = False
        self.is_world_env[env_ids] = False
        self.is_forward_env[env_ids] = False
        self.is_standing_env[env_ids] = False

        # Single-axis modes: (probability, axis_index, sign, speed_range)
        single_axis_modes: tuple[tuple[float, int, float, tuple[float, float]], ...] = (
            (self.cfg.forward_prob, 1, 1.0, self.cfg.forward_speed_range),
            (self.cfg.backward_prob, 1, -1.0, self.cfg.backward_speed_range),
            (self.cfg.crab_pos_prob, 0, 1.0, self.cfg.crab_pos_speed_range),
            (self.cfg.crab_neg_prob, 0, -1.0, self.cfg.crab_neg_speed_range),
            (self.cfg.turn_pos_prob, 2, 1.0, self.cfg.turn_pos_speed_range),
            (self.cfg.turn_neg_prob, 2, -1.0, self.cfg.turn_neg_speed_range),
        )

        # Build categorical probability vector: 6 single-axis + curve + omni + standing
        probs_list = [m[0] for m in single_axis_modes] + [self.cfg.curve_prob, self.cfg.omni_prob]
        stand_prob = max(0.0, 1.0 - sum(probs_list))
        probs = torch.tensor(probs_list + [stand_prob], device=dev, dtype=torch.float32)
        mode_idx = torch.multinomial(probs, num_samples=n, replacement=True)

        for idx, (_, axis, sign, (lo, hi)) in enumerate(single_axis_modes):
            mask = mode_idx == idx
            if mask.any():
                ids = env_ids[mask]
                self.vel_command_b[ids, axis] = sign * _sample_uniform(len(ids), lo, hi, dev)

        curve_idx = len(single_axis_modes)
        curve_mask = mode_idx == curve_idx
        if curve_mask.any():
            ids = env_ids[curve_mask]
            v_lo, v_hi = self.cfg.curve_speed_range
            w_lo, w_hi = self.cfg.curve_yaw_range
            self.vel_command_b[ids, 1] = _sample_uniform(len(ids), v_lo, v_hi, dev)
            self.vel_command_b[ids, 2] = _sample_random_sign(len(ids), dev) * _sample_uniform(
                len(ids), w_lo, w_hi, dev
            )

        omni_idx = curve_idx + 1
        omni_mask = mode_idx == omni_idx
        if omni_mask.any():
            ids = env_ids[omni_mask]
            vx_lo, vx_hi = self.cfg.omni_lin_x_range
            vy_lo, vy_hi = self.cfg.omni_lin_y_range
            wz_lo, wz_hi = self.cfg.omni_yaw_range
            self.vel_command_b[ids, 0] = _sample_uniform(len(ids), vx_lo, vx_hi, dev)
            self.vel_command_b[ids, 1] = _sample_uniform(len(ids), vy_lo, vy_hi, dev)
            self.vel_command_b[ids, 2] = _sample_uniform(len(ids), wz_lo, wz_hi, dev)
            # Snap sub-threshold omni samples to exact standing so moving/standing gates never conflict.
            dead = (torch.norm(self.vel_command_b[ids, :2], dim=1) <= 0.02) & (
                torch.abs(self.vel_command_b[ids, 2]) <= 0.15
            )
            if dead.any():
                dead_ids = ids[dead]
                self.vel_command_b[dead_ids] = 0.0
                self.is_standing_env[dead_ids] = True

        stand_mask = mode_idx == (omni_idx + 1)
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
    omni_prob: float = 0.0
    forward_speed_range: tuple[float, float] = (0.05, 0.20)
    backward_speed_range: tuple[float, float] = (0.04, 0.15)
    crab_pos_speed_range: tuple[float, float] = (0.04, 0.15)
    crab_neg_speed_range: tuple[float, float] = (0.04, 0.15)
    turn_pos_speed_range: tuple[float, float] = (0.30, 0.70)
    turn_neg_speed_range: tuple[float, float] = (0.20, 0.50)
    curve_speed_range: tuple[float, float] = (0.05, 0.14)
    curve_yaw_range: tuple[float, float] = (0.20, 0.45)
    omni_lin_x_range: tuple[float, float] = (-0.12, 0.12)
    omni_lin_y_range: tuple[float, float] = (-0.12, 0.12)
    omni_yaw_range: tuple[float, float] = (-0.45, 0.45)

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
            self.omni_prob,
        )
        if any(p < 0.0 for p in probs):
            raise ValueError(f"Direction probabilities must be non-negative: {probs}")
        if sum(probs) > 1.0 + 1e-6:
            raise ValueError(f"Sum of direction probabilities exceeds 1.0: {sum(probs):.4f}")

    def build(self, env: ManagerBasedRlEnv) -> AxisAlignedVelocityCommand:
        return AxisAlignedVelocityCommand(self, env)
