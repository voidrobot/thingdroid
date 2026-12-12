"""Shared 5-finger omnidirectional locomotion template builder and tuning contract."""

from __future__ import annotations

import copy
import math
from dataclasses import dataclass

import numpy as np
from mjlab.envs import ManagerBasedRlEnvCfg, mdp
from mjlab.managers.curriculum_manager import CurriculumTermCfg
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.observation_manager import ObservationTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.managers.termination_manager import TerminationTermCfg
from mjlab.rl import RslRlOnPolicyRunnerCfg
from mjlab.tasks.velocity import mdp as velocity_mdp

from thingdroid_rl.robot import (
    ALL_JOINTS_PATTERN,
    FINGER_TIP_RADIUS_M,
    FINGER_TIP_SITES,
    FIVE_FINGER_COLLISION,
    NON_TIP_BODY_PATTERN,
    make_thingdroid_robot_cfg,
)
from thingdroid_rl.tasks.common import (
    NUM_STEPS_PER_ENV,
    DomainRandomizationCfg,
    RewardWeightStage,
    dof_torques_l2,
    make_thingdroid_base_env_cfg,
    make_thingdroid_rl_cfg,
    reset_root_state_world_yaw,
    reward_weight,
)
from thingdroid_rl.tasks.locomotion.commands import AxisAlignedVelocityCommandCfg
from thingdroid_rl.tasks.locomotion.curricula import (
    OmniCommandStage,
    omni_command_curriculum,
)
from thingdroid_rl.tasks.locomotion.gait_clock import (
    gait_contact_match,
    gait_phase_obs,
    gait_swing_height,
)
from thingdroid_rl.tasks.locomotion.profiles import LocomotionProfile
from thingdroid_rl.tasks.locomotion.reference_gait import GAIT_DIRECTIONS
from thingdroid_rl.tasks.locomotion.rewards import (
    action_acc_l2,
    base_height_l2,
    ema_foot_propulsion_penalty,
    ema_ortho_vel_penalty,
    ema_reward_state_obs,
    ema_track_angular_velocity,
    ema_yaw_drift_penalty,
    imitation_gated_linear_velocity,
    non_tip_clearance_penalty,
    ref_gait_tracking,
    self_collision_penalty,
    standing_contact_all,
    standing_joint_stillness,
    standing_pose,
    standing_stillness,
    stillness_penalty,
    undesired_contacts,
    vel_progress,
)
from thingdroid_rl.tasks.locomotion.terminations import min_base_height, relative_bad_orientation

_DEFAULT_ACTION_RATE_STAGES: tuple[RewardWeightStage, ...] = (
    RewardWeightStage(step=0, weight=-0.001),
    RewardWeightStage(step=600 * NUM_STEPS_PER_ENV, weight=-0.02),
    RewardWeightStage(step=1200 * NUM_STEPS_PER_ENV, weight=-0.10),
    RewardWeightStage(step=1800 * NUM_STEPS_PER_ENV, weight=-0.45),
)
_DEFAULT_ACTION_ACC_STAGES: tuple[RewardWeightStage, ...] = (
    RewardWeightStage(step=0, weight=0.0),
    RewardWeightStage(step=1000 * NUM_STEPS_PER_ENV, weight=-0.04),
    RewardWeightStage(step=1800 * NUM_STEPS_PER_ENV, weight=-0.12),
)
_DEFAULT_REF_GAIT_DECAY_STAGES: tuple[RewardWeightStage, ...] = (
    RewardWeightStage(step=0, weight=4.0),
    RewardWeightStage(step=1000 * NUM_STEPS_PER_ENV, weight=2.0),
)
_DEFAULT_REF_THUMB_DECAY_STAGES: tuple[RewardWeightStage, ...] = (
    RewardWeightStage(step=0, weight=5.5),
    RewardWeightStage(step=1000 * NUM_STEPS_PER_ENV, weight=2.5),
)
_DEFAULT_VEL_PROGRESS_DECAY_STAGES: tuple[RewardWeightStage, ...] = (
    RewardWeightStage(step=0, weight=10.0),
    RewardWeightStage(step=600 * NUM_STEPS_PER_ENV, weight=3.0),
    RewardWeightStage(step=1300 * NUM_STEPS_PER_ENV, weight=0.0),
)
_DEFAULT_EMA_YAW_DRIFT_STAGES: tuple[RewardWeightStage, ...] = (
    RewardWeightStage(step=0, weight=0.0),
    RewardWeightStage(step=600 * NUM_STEPS_PER_ENV, weight=-4.0),
    RewardWeightStage(step=1300 * NUM_STEPS_PER_ENV, weight=-8.0),
)
_DEFAULT_EMA_ORTHO_VEL_STAGES: tuple[RewardWeightStage, ...] = (
    RewardWeightStage(step=0, weight=0.0),
    RewardWeightStage(step=600 * NUM_STEPS_PER_ENV, weight=-15.0),
    RewardWeightStage(step=1300 * NUM_STEPS_PER_ENV, weight=-30.0),
)
_DEFAULT_EMA_FOOT_PROPULSION_STAGES: tuple[RewardWeightStage, ...] = (
    RewardWeightStage(step=0, weight=0.0),
    RewardWeightStage(step=300 * NUM_STEPS_PER_ENV, weight=-1.0),
    RewardWeightStage(step=600 * NUM_STEPS_PER_ENV, weight=-2.0),
)
_DEFAULT_STANDING_JOINT_STILLNESS_STAGES: tuple[RewardWeightStage, ...] = (
    RewardWeightStage(step=0, weight=0.0),
    RewardWeightStage(step=1400 * NUM_STEPS_PER_ENV, weight=1.5),
    RewardWeightStage(step=1800 * NUM_STEPS_PER_ENV, weight=2.5),
)
_DEFAULT_OMNI_COMMAND_STAGES: tuple[OmniCommandStage, ...] = (
    OmniCommandStage(
        step=0,
        forward_prob=0.25,
        backward_prob=0.15,
        crab_pos_prob=0.175,
        crab_neg_prob=0.175,
        turn_pos_prob=0.10,
        turn_neg_prob=0.10,
        omni_prob=0.0,
        resampling_time_range=(7.0, 11.0),
    ),
    OmniCommandStage(
        step=600 * NUM_STEPS_PER_ENV,
        forward_prob=0.15,
        backward_prob=0.13,
        crab_pos_prob=0.15,
        crab_neg_prob=0.15,
        turn_pos_prob=0.09,
        turn_neg_prob=0.09,
        omni_prob=0.19,
        resampling_time_range=(5.0, 9.0),
    ),
    OmniCommandStage(
        step=1400 * NUM_STEPS_PER_ENV,
        forward_prob=0.14,
        backward_prob=0.11,
        crab_pos_prob=0.14,
        crab_neg_prob=0.14,
        turn_pos_prob=0.09,
        turn_neg_prob=0.09,
        omni_prob=0.14,
        resampling_time_range=(5.0, 9.0),
    ),
    OmniCommandStage(
        step=1800 * NUM_STEPS_PER_ENV,
        forward_prob=0.12,
        backward_prob=0.10,
        crab_pos_prob=0.12,
        crab_neg_prob=0.12,
        turn_pos_prob=0.09,
        turn_neg_prob=0.09,
        omni_prob=0.11,
        resampling_time_range=(5.0, 9.0),
    ),
)


@dataclass(frozen=True)
class LocomotionTuningCfg:
    """Per-task reward weights, curriculum schedules, and PPO runner knobs.

    Defaults match the verified Stage 1 4-zone EMA baseline. Individual pattern modules
    (`spider_env_cfg.py`, `crab_env_cfg.py`, `hermit_crab_env_cfg.py`) instantiate this
    contract and override only the fields that diverge for that stance.
    """

    # --- 1. Common safety & smoothness weights ---
    alive_weight: float = 1.0
    base_height_weight: float = -20.0
    palm_contact_weight: float = -8.0
    non_tip_clearance_weight: float = -20.0
    self_collision_weight: float = -1.0
    dof_pos_limits_weight: float = -1.5
    dof_torques_weight: float = -0.02

    # --- 2. 2-scale EMA velocity tracking weights ---
    track_linear_velocity_weight: float = 4.5
    track_linear_velocity_imitation_pattern: str = ALL_JOINTS_PATTERN
    track_angular_velocity_weight: float = 3.0

    # --- 3. Moving-only imitation & EMA DC-drift weights ---
    gait_swing_height_weight: float = 2.0
    gait_contact_match_weight: float = 0.0
    gait_contact_match_moving_only: bool = False
    min_swing_height_m: float = 0.006
    finger_duty_factors: tuple[float, ...] | None = None
    finger_swing_weights: tuple[float, ...] | None = None
    ema_foot_propulsion_finger_mask: tuple[float, ...] | None = None
    stillness_weight: float = -3.0
    foot_slip_weight: float = -0.2
    soft_landing_weight: float = -1e-4

    # --- 4. Standing-only stillness, pose & 5-tip planting weights ---
    standing_stillness_weight: float = 4.0
    standing_pose_weight: float = 1.5
    standing_pose_std: float = 0.08
    standing_contact_all_weight: float = 2.5

    # --- Curriculum schedules (stage[0].weight is the SSOT initial weight) ---
    action_rate_stages: tuple[RewardWeightStage, ...] = _DEFAULT_ACTION_RATE_STAGES
    action_acc_stages: tuple[RewardWeightStage, ...] = _DEFAULT_ACTION_ACC_STAGES
    ref_gait_decay_stages: tuple[RewardWeightStage, ...] = _DEFAULT_REF_GAIT_DECAY_STAGES
    ref_thumb_decay_stages: tuple[RewardWeightStage, ...] = _DEFAULT_REF_THUMB_DECAY_STAGES
    vel_progress_decay_stages: tuple[RewardWeightStage, ...] = _DEFAULT_VEL_PROGRESS_DECAY_STAGES
    ema_yaw_drift_stages: tuple[RewardWeightStage, ...] = _DEFAULT_EMA_YAW_DRIFT_STAGES
    ema_ortho_vel_stages: tuple[RewardWeightStage, ...] = _DEFAULT_EMA_ORTHO_VEL_STAGES
    ema_foot_propulsion_stages: tuple[RewardWeightStage, ...] = _DEFAULT_EMA_FOOT_PROPULSION_STAGES
    standing_joint_stillness_stages: tuple[RewardWeightStage, ...] = (
        _DEFAULT_STANDING_JOINT_STILLNESS_STAGES
    )
    omni_command_stages: tuple[OmniCommandStage, ...] = _DEFAULT_OMNI_COMMAND_STAGES
    curriculum_ramp_steps: int = 100 * NUM_STEPS_PER_ENV

    # --- Domain randomization & actuator operating point ---
    kp_fw: float = 320.0
    kd_fw: float = 950.0
    max_current: float = 0.80
    foot_friction_range: tuple[float, float] = (0.6, 2.2)
    entropy_coef: float = 0.005
    max_iterations: int = 2600
    save_interval: int = 200

    def __post_init__(self) -> None:
        stage_fields = (
            ("action_rate_stages", self.action_rate_stages),
            ("action_acc_stages", self.action_acc_stages),
            ("ref_gait_decay_stages", self.ref_gait_decay_stages),
            ("ref_thumb_decay_stages", self.ref_thumb_decay_stages),
            ("vel_progress_decay_stages", self.vel_progress_decay_stages),
            ("ema_yaw_drift_stages", self.ema_yaw_drift_stages),
            ("ema_ortho_vel_stages", self.ema_ortho_vel_stages),
            ("ema_foot_propulsion_stages", self.ema_foot_propulsion_stages),
            ("standing_joint_stillness_stages", self.standing_joint_stillness_stages),
            ("omni_command_stages", self.omni_command_stages),
        )
        for name, stages in stage_fields:
            if not stages:
                raise ValueError(f"LocomotionTuningCfg.{name} must be non-empty.")
            steps = [s.step for s in stages]
            if steps != sorted(steps):
                raise ValueError(f"LocomotionTuningCfg.{name} steps must be non-decreasing: {steps}")
        if self.curriculum_ramp_steps < 0:
            raise ValueError("curriculum_ramp_steps must be non-negative.")
        if self.standing_pose_std <= 0.0:
            raise ValueError(f"standing_pose_std must be positive: {self.standing_pose_std}")
        if self.finger_duty_factors is not None:
            if len(self.finger_duty_factors) != 5 or any(not (0.0 < d < 1.0) for d in self.finger_duty_factors):
                raise ValueError(f"finger_duty_factors must be 5 floats in (0, 1): {self.finger_duty_factors}")
        if self.finger_swing_weights is not None:
            if len(self.finger_swing_weights) != 5 or any(w < 0.0 for w in self.finger_swing_weights) or sum(self.finger_swing_weights) <= 0.0:
                raise ValueError(f"finger_swing_weights must be 5 non-negative floats with positive sum: {self.finger_swing_weights}")
        if self.ema_foot_propulsion_finger_mask is not None:
            if len(self.ema_foot_propulsion_finger_mask) != 5 or any(w < 0.0 for w in self.ema_foot_propulsion_finger_mask) or sum(self.ema_foot_propulsion_finger_mask) <= 0.0:
                raise ValueError(f"ema_foot_propulsion_finger_mask must be 5 non-negative floats with positive sum: {self.ema_foot_propulsion_finger_mask}")


def _initial_stage_weight(stages: tuple[RewardWeightStage, ...]) -> float:
    return float(stages[0].weight)


def _load_cem_calibration(
    profile: LocomotionProfile,
    *,
    min_swing_height_m: float = 0.006,
) -> tuple[
    dict[str, tuple[float, float]],
    tuple[float, ...] | None,
    tuple[tuple[float, ...], ...] | None,
    tuple[tuple[float, ...], ...] | None,
]:
    """Derive achievable command speed ranges, per-direction swing heights & CEM phase offsets."""
    if not profile.references_npz.is_file():
        return {}, None, None, None
    with np.load(profile.references_npz, allow_pickle=False) as data:
        if "gait_freq" in data:
            cem_freq = float(data["gait_freq"])
            if not math.isclose(cem_freq, profile.gait_freq, abs_tol=1e-2):
                raise ValueError(
                    f"CEM artifact {profile.references_npz} gait_freq={cem_freq:.3f} Hz does not "
                    f"match profile.gait_freq={profile.gait_freq:.3f} Hz. "
                    f"Regenerate with --freq {profile.gait_freq}."
                )
        dirs = [str(d) for d in data["directions"].tolist()]
        v_par = np.asarray(data["v_par"])
        wz_mean = np.asarray(data["wz_mean"])
        peak_h_mm = np.asarray(data["peak_h_mm"])  # (D, 5)
        thetas = np.asarray(data["thetas"]) if "thetas" in data else None

    ranges: dict[str, tuple[float, float]] = {}
    for idx, d in enumerate(dirs):
        if d in ("forward", "backward", "crab_pos", "crab_neg"):
            v_cem = max(0.015, float(v_par[idx]))
            lo = round(max(0.03, 0.9 * v_cem), 3)
            hi = round(min(0.12, max(0.09, 3.0 * v_cem)), 3)
            ranges[d] = (lo, hi)
        else:
            w_cem = max(0.20, abs(float(wz_mean[idx])))
            lo = round(max(0.20, 0.45 * w_cem), 3)
            hi = round(min(0.65, max(0.45, 1.15 * w_cem)), 3)
            ranges[d] = (lo, hi)

    # Per-finger CEM clearance clamped to [min_swing_height_m, 28 mm].
    max_swing_height_m = max(0.028, min_swing_height_m)
    mean_h_m = np.clip(peak_h_mm.mean(axis=0) / 1000.0, min_swing_height_m, max_swing_height_m)
    swing_heights = tuple(round(float(x), 4) for x in mean_h_m)

    dir_to_idx = {d: i for i, d in enumerate(dirs)}
    dir_target_heights: tuple[tuple[float, ...], ...] | None = None
    dir_phase_offsets: tuple[tuple[float, ...], ...] | None = None
    if all(d in dir_to_idx for d in GAIT_DIRECTIONS):
        h_rows: list[tuple[float, ...]] = []
        po_rows: list[tuple[float, ...]] = []
        for d in GAIT_DIRECTIONS:
            idx = dir_to_idx[d]
            row_h = np.clip(peak_h_mm[idx] / 1000.0, min_swing_height_m, max_swing_height_m)
            h_rows.append(tuple(round(float(x), 4) for x in row_h))
            if thetas is not None and thetas.shape[1] >= 20:
                po_rows.append(
                    tuple(
                        round((float(base_po) + float(d_po)) % 1.0, 5)
                        for base_po, d_po in zip(profile.wave_offsets, thetas[idx, 15:20], strict=True)
                    )
                )
            else:
                po_rows.append(profile.wave_offsets)
        dir_target_heights = tuple(h_rows)
        dir_phase_offsets = tuple(po_rows)

    return ranges, swing_heights, dir_phase_offsets, dir_target_heights


def _make_omni_command_cfg(
    cem_ranges: dict[str, tuple[float, float]],
    tuning: LocomotionTuningCfg,
    *,
    play: bool,
) -> AxisAlignedVelocityCommandCfg:
    fwd_r = cem_ranges.get("forward", (0.04, 0.10))
    bwd_r = cem_ranges.get("backward", (0.03, 0.08))
    cpos_r = cem_ranges.get("crab_pos", (0.03, 0.08))
    cneg_r = cem_ranges.get("crab_neg", (0.04, 0.10))
    tpos_r = cem_ranges.get("turn_pos", (0.25, 0.60))
    tneg_r = cem_ranges.get("turn_neg", (0.25, 0.65))
    max_x = max(cpos_r[1], cneg_r[1])
    max_y = max(fwd_r[1], bwd_r[1])
    max_w = max(tpos_r[1], tneg_r[1])

    stage0 = tuning.omni_command_stages[0]
    train_resample = stage0.resampling_time_range if stage0.resampling_time_range is not None else (7.0, 11.0)

    return AxisAlignedVelocityCommandCfg(
        entity_name="robot",
        resampling_time_range=(5.0, 9.0) if play else train_resample,
        rel_standing_envs=0.0,
        rel_heading_envs=0.0,
        rel_forward_envs=0.0,
        heading_command=False,
        debug_vis=True,
        forward_prob=0.15 if play else stage0.forward_prob,
        backward_prob=0.13 if play else stage0.backward_prob,
        crab_pos_prob=0.15 if play else stage0.crab_pos_prob,
        crab_neg_prob=0.15 if play else stage0.crab_neg_prob,
        turn_pos_prob=0.09 if play else stage0.turn_pos_prob,
        turn_neg_prob=0.09 if play else stage0.turn_neg_prob,
        omni_prob=0.14 if play else stage0.omni_prob,
        forward_speed_range=fwd_r,
        backward_speed_range=bwd_r,
        crab_pos_speed_range=cpos_r,
        crab_neg_speed_range=cneg_r,
        turn_pos_speed_range=tpos_r,
        turn_neg_speed_range=tneg_r,
        omni_lin_x_range=(-max_x * 0.85, max_x * 0.85),
        omni_lin_y_range=(-max_y * 0.85, max_y * 0.85),
        omni_yaw_range=(-round(max_w * 0.75, 3), round(max_w * 0.75, 3)),
        ranges=AxisAlignedVelocityCommandCfg.Ranges(
            lin_vel_x=(-cneg_r[1], cpos_r[1]),
            lin_vel_y=(-bwd_r[1], fwd_r[1]),
            ang_vel_z=(-max_w, max_w),
        ),
    )


def build_locomotion_env_cfg(
    profile: LocomotionProfile,
    tuning: LocomotionTuningCfg,
    *,
    play: bool = False,
) -> ManagerBasedRlEnvCfg:
    """Assemble an omnidirectional 5-finger locomotion env config from `profile` and `tuning`."""
    cem_ranges, cem_swing_heights, dir_phase_offsets, dir_target_heights = _load_cem_calibration(
        profile,
        min_swing_height_m=tuning.min_swing_height_m,
    )
    swing_target: float | tuple[float, ...] = (
        cem_swing_heights if cem_swing_heights is not None else profile.lift_height
    )

    dr_cfg = DomainRandomizationCfg(foot_friction_range=tuning.foot_friction_range)
    cfg = make_thingdroid_base_env_cfg(
        robot_cfg=make_thingdroid_robot_cfg(
            collision=FIVE_FINGER_COLLISION,
            play=play,
            init_state=copy.deepcopy(profile.home_frame),
            kp_fw=tuning.kp_fw,
            kd_fw=tuning.kd_fw,
            max_current=tuning.max_current,
        ),
        action_scale=0.5,
        episode_length_s=20.0,
        dr_cfg=dr_cfg,
        play=play,
    )

    cfg.commands["twist"] = _make_omni_command_cfg(cem_ranges, tuning, play=play)

    # +5 dims appended after the 66D proprioceptive prefix -> 71D Actor / 114D Critic (+10D EMA state)
    # Keeps `profile.gait_freq` (1.2 Hz) to match `thingdroid_runtime` `GAIT_FREQ_HZ` contract.
    for group in ("actor", "critic"):
        cfg.observations[group].terms["command"] = ObservationTermCfg(
            func=mdp.generated_commands,
            params={"command_name": "twist"},
        )
        cfg.observations[group].terms["gait_phase"] = ObservationTermCfg(
            func=gait_phase_obs,
            params={"command_name": "twist", "frequency": profile.gait_freq},
        )
    cfg.observations["critic"].terms["ema_reward_state"] = ObservationTermCfg(
        func=ema_reward_state_obs,
    )

    cfg.rewards.update(
        {
            # --- 1. Common safety & smoothness (always active) ---
            "alive": RewardTermCfg(
                func=mdp.is_alive,
                weight=tuning.alive_weight,
            ),
            "base_height": RewardTermCfg(
                func=base_height_l2,
                weight=tuning.base_height_weight,
                params={"target_height": profile.target_height, "asset_cfg": SceneEntityCfg("robot")},
            ),
            "palm_contact": RewardTermCfg(
                func=undesired_contacts,
                weight=tuning.palm_contact_weight,
                params={"sensor_name": "palm_ground_contact"},
            ),
            "non_tip_clearance": RewardTermCfg(
                func=non_tip_clearance_penalty,
                weight=tuning.non_tip_clearance_weight,
                params={
                    "min_z": profile.non_tip_min_z,
                    "asset_cfg": SceneEntityCfg("robot", body_names=(NON_TIP_BODY_PATTERN,)),
                },
            ),
            "self_collision": RewardTermCfg(
                func=self_collision_penalty,
                weight=tuning.self_collision_weight,
                params={"sensor_name": "self_collision"},
            ),
            "dof_pos_limits": RewardTermCfg(
                func=mdp.joint_pos_limits,
                weight=tuning.dof_pos_limits_weight,
            ),
            "dof_torques": RewardTermCfg(
                func=dof_torques_l2,
                weight=tuning.dof_torques_weight,
                params={"asset_cfg": SceneEntityCfg("robot")},
            ),
            "action_rate_l2": RewardTermCfg(
                func=mdp.action_rate_l2,
                weight=_initial_stage_weight(tuning.action_rate_stages),
            ),
            "action_acc_l2": RewardTermCfg(
                func=action_acc_l2,
                weight=_initial_stage_weight(tuning.action_acc_stages),
            ),
            # --- 2. 2-scale EMA velocity tracking (eliminates intra-cycle oscillation tax) ---
            "track_linear_velocity": RewardTermCfg(
                func=imitation_gated_linear_velocity,
                weight=tuning.track_linear_velocity_weight,
                params={
                    "profile": profile,
                    "command_name": "twist",
                    "std": 0.035,
                    "stand_std": 0.10,
                    "tau_s": 0.4,
                    "min_style_scale": 0.6,
                    "imitation_std": 0.28,
                    "frequency": profile.gait_freq,
                    "asset_cfg": SceneEntityCfg(
                        "robot", joint_names=(tuning.track_linear_velocity_imitation_pattern,)
                    ),
                },
            ),
            "track_angular_velocity": RewardTermCfg(
                func=ema_track_angular_velocity,
                weight=tuning.track_angular_velocity_weight,
                params={
                    "command_name": "twist",
                    "std": 0.25,
                    "stand_std": 0.18,
                    "tau_s": 0.4,
                    "asset_cfg": SceneEntityCfg("robot"),
                },
            ),
            # --- 3. Moving-only imitation & EMA DC-drift suppression ---
            "ref_gait_tracking": RewardTermCfg(
                func=ref_gait_tracking,
                weight=_initial_stage_weight(tuning.ref_gait_decay_stages),
                params={
                    "profile": profile,
                    "command_name": "twist",
                    "frequency": profile.gait_freq,
                    "stride": profile.stride,
                    "yaw_stride_rad": profile.yaw_stride_rad,
                    "lift_height": profile.lift_height,
                    "std": 0.25,
                    "moving_only": True,
                    "asset_cfg": SceneEntityCfg("robot", joint_names=(r"^joint[1-4].*",)),
                },
            ),
            "ref_thumb_tracking": RewardTermCfg(
                func=ref_gait_tracking,
                weight=_initial_stage_weight(tuning.ref_thumb_decay_stages),
                params={
                    "profile": profile,
                    "command_name": "twist",
                    "frequency": profile.gait_freq,
                    "stride": profile.stride,
                    "yaw_stride_rad": profile.yaw_stride_rad,
                    "lift_height": profile.lift_height,
                    "std": 0.22,
                    "moving_only": True,
                    "asset_cfg": SceneEntityCfg("robot", joint_names=(r"^joint0.*",)),
                },
            ),
            "gait_swing_height": RewardTermCfg(
                func=gait_swing_height,
                weight=tuning.gait_swing_height_weight,
                params={
                    "command_name": "twist",
                    "frequency": profile.gait_freq,
                    "duty_factor": profile.wave_duty,
                    "phase_offsets": profile.wave_offsets,
                    "target_height": swing_target,
                    "dir_phase_offsets": dir_phase_offsets,
                    "dir_target_heights": dir_target_heights,
                    "finger_duty_factors": tuning.finger_duty_factors,
                    "finger_weights": tuning.finger_swing_weights,
                    "tip_radius": FINGER_TIP_RADIUS_M,
                    "std": 0.010,
                    "asset_cfg": SceneEntityCfg("robot", site_names=FINGER_TIP_SITES),
                },
            ),
            **(
                {
                    "gait_contact_match": RewardTermCfg(
                        func=gait_contact_match,
                        weight=tuning.gait_contact_match_weight,
                        params={
                            "sensor_name": "feet_ground_contact",
                            "command_name": "twist",
                            "frequency": profile.gait_freq,
                            "duty_factor": profile.wave_duty,
                            "phase_offsets": profile.wave_offsets,
                            "dir_phase_offsets": dir_phase_offsets,
                            "finger_duty_factors": tuning.finger_duty_factors,
                            "finger_weights": tuning.finger_swing_weights,
                            "moving_only": tuning.gait_contact_match_moving_only,
                        },
                    )
                }
                if tuning.gait_contact_match_weight > 0.0
                else {}
            ),
            "vel_progress": RewardTermCfg(
                func=vel_progress,
                weight=_initial_stage_weight(tuning.vel_progress_decay_stages),
                params={"command_name": "twist", "asset_cfg": SceneEntityCfg("robot")},
            ),
            "ema_yaw_drift": RewardTermCfg(
                func=ema_yaw_drift_penalty,
                weight=_initial_stage_weight(tuning.ema_yaw_drift_stages),
                params={"command_name": "twist", "tau_s": 0.8, "asset_cfg": SceneEntityCfg("robot")},
            ),
            "ema_ortho_vel": RewardTermCfg(
                func=ema_ortho_vel_penalty,
                weight=_initial_stage_weight(tuning.ema_ortho_vel_stages),
                params={"command_name": "twist", "tau_s": 0.8, "asset_cfg": SceneEntityCfg("robot")},
            ),
            "ema_foot_propulsion": RewardTermCfg(
                func=ema_foot_propulsion_penalty,
                weight=_initial_stage_weight(tuning.ema_foot_propulsion_stages),
                params={
                    "sensor_name": "feet_ground_contact",
                    "command_name": "twist",
                    "tau_s": 0.8,
                    "f_prop_min": 0.12,
                    "finger_mask": tuning.ema_foot_propulsion_finger_mask,
                    "asset_cfg": SceneEntityCfg("robot"),
                },
            ),
            "stillness": RewardTermCfg(
                func=stillness_penalty,
                weight=tuning.stillness_weight,
                params={
                    "command_name": "twist",
                    "tau_s": 0.4,
                    "lin_cmd_thresh": 0.02,
                    "lin_vel_thresh": 0.02,
                    "ang_cmd_thresh": 0.15,
                    "ang_vel_thresh": 0.15,
                    "asset_cfg": SceneEntityCfg("robot"),
                },
            ),
            "foot_slip": RewardTermCfg(
                func=velocity_mdp.feet_slip,
                weight=tuning.foot_slip_weight,
                params={
                    "sensor_name": "feet_ground_contact",
                    "command_name": "twist",
                    "command_threshold": 0.02,
                    "asset_cfg": SceneEntityCfg("robot", site_names=FINGER_TIP_SITES),
                },
            ),
            "soft_landing": RewardTermCfg(
                func=velocity_mdp.soft_landing,
                weight=tuning.soft_landing_weight,
                params={
                    "sensor_name": "feet_ground_contact",
                    "command_name": "twist",
                    "command_threshold": 0.02,
                },
            ),
            # --- 4. Standing-only stillness, pose & 5-tip planting ---
            "standing_stillness": RewardTermCfg(
                func=standing_stillness,
                weight=tuning.standing_stillness_weight,
                params={
                    "command_name": "twist",
                    "lin_std": 0.03,
                    "ang_std": 0.08,
                    "asset_cfg": SceneEntityCfg("robot"),
                },
            ),
            "standing_pose": RewardTermCfg(
                func=standing_pose,
                weight=tuning.standing_pose_weight,
                params={
                    "command_name": "twist",
                    "std": tuning.standing_pose_std,
                    "asset_cfg": SceneEntityCfg("robot", joint_names=(ALL_JOINTS_PATTERN,)),
                },
            ),
            "standing_contact_all": RewardTermCfg(
                func=standing_contact_all,
                weight=tuning.standing_contact_all_weight,
                params={"sensor_name": "feet_ground_contact", "command_name": "twist"},
            ),
            "standing_joint_stillness": RewardTermCfg(
                func=standing_joint_stillness,
                weight=_initial_stage_weight(tuning.standing_joint_stillness_stages),
                params={
                    "command_name": "twist",
                    "std": 0.15,
                    "asset_cfg": SceneEntityCfg("robot", joint_names=(ALL_JOINTS_PATTERN,)),
                },
            ),
        }
    )

    cfg.events["reset_base"] = EventTermCfg(
        func=reset_root_state_world_yaw,
        mode="reset",
        params={
            "pose_range": {
                "x": (-0.2, 0.2),
                "y": (-0.2, 0.2),
                "z": (0.0, 0.005),
                "yaw": (-math.pi, math.pi),
            },
            "velocity_range": {},
        },
    )
    cfg.events["reset_robot_joints"] = EventTermCfg(
        func=mdp.reset_joints_by_offset,
        mode="reset",
        params={
            "position_range": (0.0, 0.0) if play else (-0.05, 0.05),
            "velocity_range": (0.0, 0.0),
            "asset_cfg": SceneEntityCfg("robot", joint_names=(ALL_JOINTS_PATTERN,)),
        },
    )
    if not play:
        cfg.events["push_robot"] = EventTermCfg(
            func=mdp.push_by_setting_velocity,
            mode="interval",
            interval_range_s=(4.0, 8.0),
            params={
                "velocity_range": {
                    "x": (-0.15, 0.15),
                    "y": (-0.15, 0.15),
                    "z": (-0.05, 0.05),
                    "roll": (-0.15, 0.15),
                    "pitch": (-0.15, 0.15),
                    "yaw": (-0.25, 0.25),
                },
            },
        )

    cfg.terminations["fell_over"] = TerminationTermCfg(
        func=relative_bad_orientation,
        params={
            "home_rot_wxyz": tuple(float(x) for x in profile.home_frame.rot),
            "limit_angle": math.radians(45.0),
            "asset_cfg": SceneEntityCfg("robot"),
        },
    )
    cfg.terminations["min_height"] = TerminationTermCfg(
        func=min_base_height,
        params={"min_height": profile.min_height_termination, "asset_cfg": SceneEntityCfg("robot")},
    )

    if not play:
        ramp_steps = tuning.curriculum_ramp_steps
        cfg.curriculum["action_rate_weight"] = CurriculumTermCfg(
            func=reward_weight,
            params={
                "reward_name": "action_rate_l2",
                "weight_stages": tuning.action_rate_stages,
                "ramp_steps": ramp_steps,
            },
        )
        cfg.curriculum["action_acc_weight"] = CurriculumTermCfg(
            func=reward_weight,
            params={
                "reward_name": "action_acc_l2",
                "weight_stages": tuning.action_acc_stages,
                "ramp_steps": ramp_steps,
            },
        )
        cfg.curriculum["ref_gait_decay"] = CurriculumTermCfg(
            func=reward_weight,
            params={
                "reward_name": "ref_gait_tracking",
                "weight_stages": tuning.ref_gait_decay_stages,
                "ramp_steps": ramp_steps,
            },
        )
        cfg.curriculum["ref_thumb_decay"] = CurriculumTermCfg(
            func=reward_weight,
            params={
                "reward_name": "ref_thumb_tracking",
                "weight_stages": tuning.ref_thumb_decay_stages,
                "ramp_steps": ramp_steps,
            },
        )
        cfg.curriculum["vel_progress_decay"] = CurriculumTermCfg(
            func=reward_weight,
            params={
                "reward_name": "vel_progress",
                "weight_stages": tuning.vel_progress_decay_stages,
                "ramp_steps": ramp_steps,
            },
        )
        cfg.curriculum["ema_yaw_drift_ramp"] = CurriculumTermCfg(
            func=reward_weight,
            params={
                "reward_name": "ema_yaw_drift",
                "weight_stages": tuning.ema_yaw_drift_stages,
                "ramp_steps": ramp_steps,
            },
        )
        cfg.curriculum["ema_ortho_vel_ramp"] = CurriculumTermCfg(
            func=reward_weight,
            params={
                "reward_name": "ema_ortho_vel",
                "weight_stages": tuning.ema_ortho_vel_stages,
                "ramp_steps": ramp_steps,
            },
        )
        cfg.curriculum["ema_foot_propulsion_ramp"] = CurriculumTermCfg(
            func=reward_weight,
            params={
                "reward_name": "ema_foot_propulsion",
                "weight_stages": tuning.ema_foot_propulsion_stages,
                "ramp_steps": ramp_steps,
            },
        )
        cfg.curriculum["standing_joint_stillness_ramp"] = CurriculumTermCfg(
            func=reward_weight,
            params={
                "reward_name": "standing_joint_stillness",
                "weight_stages": tuning.standing_joint_stillness_stages,
                "ramp_steps": ramp_steps,
            },
        )
        cfg.curriculum["omni_commands"] = CurriculumTermCfg(
            func=omni_command_curriculum,
            params={
                "command_name": "twist",
                "stages": tuning.omni_command_stages,
            },
        )

    return cfg


def build_locomotion_rl_cfg(
    profile: LocomotionProfile,
    tuning: LocomotionTuningCfg,
) -> RslRlOnPolicyRunnerCfg:
    """Assemble the PPO runner config from `profile` and `tuning`."""
    return make_thingdroid_rl_cfg(
        experiment_name=profile.experiment_name,
        entropy_coef=tuning.entropy_coef,
        max_iterations=tuning.max_iterations,
        save_interval=tuning.save_interval,
    )
