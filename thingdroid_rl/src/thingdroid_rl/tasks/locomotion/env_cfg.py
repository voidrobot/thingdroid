"""Unified 5-finger locomotion environment and PPO runner builder (v2 CEM-imitation budget)."""

from __future__ import annotations

import math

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
    DiffDriveCommandStage,
    OmniCommandStage,
    diff_drive_command_curriculum,
    omni_command_curriculum,
)
from thingdroid_rl.tasks.locomotion.gait_clock import (
    gait_contact_match,
    gait_phase_obs,
    gait_swing_height,
)
from thingdroid_rl.tasks.locomotion.profiles import (
    CRAB_PROFILE,
    HERMIT_CRAB_PROFILE,
    SPIDER_PROFILE,
    LocomotionProfile,
    get_locomotion_profile,
)
from thingdroid_rl.tasks.locomotion.rewards import (
    action_acc_l2,
    ang_progress,
    base_height_l2,
    ema_foot_propulsion_penalty,
    ema_ortho_vel_penalty,
    ema_yaw_drift_penalty,
    imitation_gated_linear_velocity,
    non_tip_clearance_penalty,
    ref_gait_tracking,
    self_collision_penalty,
    standing_contact_all,
    standing_joint_vel_l2,
    standing_pose,
    standing_stillness,
    stillness_penalty,
    undesired_contacts,
    vel_progress,
    yaw_drift_penalty,
)
from thingdroid_rl.tasks.locomotion.terminations import min_base_height


def _load_cem_calibration(
    profile: LocomotionProfile,
) -> tuple[dict[str, tuple[float, float]], tuple[float, ...] | None]:
    """Derive physically achievable command speed ranges & per-finger swing heights from CEM `.npz`."""
    if not profile.references_npz.is_file():
        return {}, None
    data = np.load(profile.references_npz, allow_pickle=False)
    if "gait_freq" in data:
        cem_freq = float(data["gait_freq"])
        if not math.isclose(cem_freq, profile.gait_freq, abs_tol=1e-2):
            raise ValueError(
                f"CEM artifact {profile.references_npz} gait_freq={cem_freq:.3f} Hz does not "
                f"match profile.gait_freq={profile.gait_freq:.3f} Hz. Regenerate with --freq {profile.gait_freq}."
            )
    dirs = [str(d) for d in data["directions"].tolist()]
    v_par = data["v_par"]
    wz_mean = data["wz_mean"]
    peak_h_mm = data["peak_h_mm"]  # (D, 5)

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

    # Per-finger mean CEM clearance clamped to [12, 28] mm so swing reward aligns with CEM physics.
    mean_h_m = np.clip(peak_h_mm.mean(axis=0) / 1000.0, 0.012, 0.028)
    swing_heights = tuple(round(float(x), 4) for x in mean_h_m)
    return ranges, swing_heights


def _make_command_cfg(
    profile: LocomotionProfile,
    cem_ranges: dict[str, tuple[float, float]],
    *,
    play: bool,
) -> AxisAlignedVelocityCommandCfg:
    if profile.steering_mode == "diff_drive":
        fwd_r = cem_ranges.get("forward", (0.04, 0.12))
        tpos_r = cem_ranges.get("turn_pos", (0.25, 0.65))
        tneg_r = cem_ranges.get("turn_neg", (0.20, 0.50))
        return AxisAlignedVelocityCommandCfg(
            entity_name="robot",
            resampling_time_range=(5.0, 9.0) if play else (8.0, 12.0),
            rel_standing_envs=0.0,
            rel_heading_envs=0.0,
            rel_forward_envs=0.0,
            heading_command=False,
            debug_vis=True,
            forward_prob=0.30 if play else 0.85,
            backward_prob=0.0,
            crab_pos_prob=0.0,
            crab_neg_prob=0.0,
            turn_pos_prob=0.15 if play else 0.0,
            turn_neg_prob=0.15 if play else 0.0,
            curve_prob=0.30 if play else 0.0,
            omni_prob=0.0,
            forward_speed_range=fwd_r,
            backward_speed_range=(0.0, 0.0),
            crab_pos_speed_range=(0.0, 0.0),
            crab_neg_speed_range=(0.0, 0.0),
            turn_pos_speed_range=tpos_r,
            turn_neg_speed_range=tneg_r,
            curve_speed_range=(fwd_r[0], min(fwd_r[1], 0.10)),
            curve_yaw_range=(0.20, 0.45),
            ranges=AxisAlignedVelocityCommandCfg.Ranges(
                lin_vel_x=(0.0, 0.0),
                lin_vel_y=(0.0, fwd_r[1]),
                ang_vel_z=(-tneg_r[1], tpos_r[1]),
            ),
        )

    fwd_r = cem_ranges.get("forward", (0.04, 0.10))
    bwd_r = cem_ranges.get("backward", (0.03, 0.08))
    cpos_r = cem_ranges.get("crab_pos", (0.03, 0.08))
    cneg_r = cem_ranges.get("crab_neg", (0.04, 0.10))
    tpos_r = cem_ranges.get("turn_pos", (0.25, 0.60))
    tneg_r = cem_ranges.get("turn_neg", (0.25, 0.65))
    max_x = max(cpos_r[1], cneg_r[1])
    max_y = max(fwd_r[1], bwd_r[1])
    max_w = max(tpos_r[1], tneg_r[1])

    return AxisAlignedVelocityCommandCfg(
        entity_name="robot",
        resampling_time_range=(5.0, 9.0) if play else (7.0, 11.0),
        rel_standing_envs=0.0,
        rel_heading_envs=0.0,
        rel_forward_envs=0.0,
        heading_command=False,
        debug_vis=True,
        forward_prob=0.15 if play else 0.25,
        backward_prob=0.13 if play else 0.15,
        crab_pos_prob=0.15 if play else 0.175,
        crab_neg_prob=0.15 if play else 0.175,
        turn_pos_prob=0.09 if play else 0.10,
        turn_neg_prob=0.09 if play else 0.10,
        curve_prob=0.0,
        omni_prob=0.14 if play else 0.0,
        forward_speed_range=fwd_r,
        backward_speed_range=bwd_r,
        crab_pos_speed_range=cpos_r,
        crab_neg_speed_range=cneg_r,
        turn_pos_speed_range=tpos_r,
        turn_neg_speed_range=tneg_r,
        omni_lin_x_range=(-max_x * 0.85, max_x * 0.85),
        omni_lin_y_range=(-max_y * 0.85, max_y * 0.85),
        omni_yaw_range=(-0.45, 0.45),
        ranges=AxisAlignedVelocityCommandCfg.Ranges(
            lin_vel_x=(-cneg_r[1], cpos_r[1]),
            lin_vel_y=(-bwd_r[1], fwd_r[1]),
            ang_vel_z=(-max_w, max_w),
        ),
    )


def make_locomotion_env_cfg(
    profile: LocomotionProfile | str = HERMIT_CRAB_PROFILE,
    *,
    play: bool = False,
) -> ManagerBasedRlEnvCfg:
    """Build a unified 5-finger locomotion env config with v2 imitation-first orthogonal rewards."""
    prof = get_locomotion_profile(profile) if isinstance(profile, str) else profile
    is_diff = prof.steering_mode == "diff_drive"
    cem_ranges, cem_swing_heights = _load_cem_calibration(prof)
    swing_target: float | tuple[float, ...] = (
        cem_swing_heights if cem_swing_heights is not None else prof.lift_height
    )

    dr_cfg = DomainRandomizationCfg(foot_friction_range=(0.7, 1.2))
    cfg = make_thingdroid_base_env_cfg(
        robot_cfg=make_thingdroid_robot_cfg(
            collision=FIVE_FINGER_COLLISION,
            play=play,
            init_state=prof.home_frame,
        ),
        action_scale=0.5,
        episode_length_s=20.0,
        dr_cfg=dr_cfg,
        play=play,
    )

    cfg.commands["twist"] = _make_command_cfg(prof, cem_ranges, play=play)

    # +5 dims appended after the 66D proprioceptive prefix -> 71D Actor / 104D Critic
    # Keeps `prof.gait_freq` (1.2 Hz) to match `thingdroid_runtime` `GAIT_FREQ_HZ` contract.
    for group in ("actor", "critic"):
        cfg.observations[group].terms["command"] = ObservationTermCfg(
            func=mdp.generated_commands,
            params={"command_name": "twist"},
        )
        cfg.observations[group].terms["gait_phase"] = ObservationTermCfg(
            func=gait_phase_obs,
            params={"command_name": "twist", "frequency": prof.gait_freq},
        )

    cfg.rewards.update(
        {
            # --- 1. Common safety & smoothness (always active) ---
            "alive": RewardTermCfg(
                func=mdp.is_alive,
                weight=1.0,
            ),
            "base_height": RewardTermCfg(
                func=base_height_l2,
                weight=-20.0,
                params={"target_height": prof.target_height, "asset_cfg": SceneEntityCfg("robot")},
            ),
            "palm_contact": RewardTermCfg(
                func=undesired_contacts,
                weight=-8.0,
                params={"sensor_name": "palm_ground_contact"},
            ),
            "non_tip_clearance": RewardTermCfg(
                func=non_tip_clearance_penalty,
                weight=-20.0,
                params={
                    "min_z": prof.non_tip_min_z,
                    "asset_cfg": SceneEntityCfg("robot", body_names=(NON_TIP_BODY_PATTERN,)),
                },
            ),
            "self_collision": RewardTermCfg(
                func=self_collision_penalty,
                weight=-1.0,
                params={"sensor_name": "self_collision"},
            ),
            "dof_pos_limits": RewardTermCfg(
                func=mdp.joint_pos_limits,
                weight=-1.5,
            ),
            "dof_torques": RewardTermCfg(
                func=dof_torques_l2,
                weight=-0.02,
                params={"asset_cfg": SceneEntityCfg("robot")},
            ),
            "action_rate_l2": RewardTermCfg(
                func=mdp.action_rate_l2,
                weight=-0.001,
            ),
            "action_acc_l2": RewardTermCfg(
                func=action_acc_l2,
                weight=0.0,
            ),
            # --- 2. 2-scale velocity tracking (always active; style-gated while moving) ---
            "track_linear_velocity": RewardTermCfg(
                func=imitation_gated_linear_velocity,
                weight=4.0,
                params={
                    "profile": prof,
                    "command_name": "twist",
                    "std": 0.10,
                    "min_style_scale": 0.4,
                    "imitation_std": 0.28,
                    "frequency": prof.gait_freq,
                    "asset_cfg": SceneEntityCfg("robot", joint_names=(ALL_JOINTS_PATTERN,)),
                },
            ),
            "track_angular_velocity": RewardTermCfg(
                func=velocity_mdp.track_angular_velocity,
                weight=2.5,
                params={"command_name": "twist", "std": 0.22 if is_diff else 0.18},
            ),
            # --- 3. Moving-only imitation & EMA DC-drift suppression ---
            "ref_gait_tracking": RewardTermCfg(
                func=ref_gait_tracking,
                weight=4.0,
                params={
                    "profile": prof,
                    "command_name": "twist",
                    "frequency": prof.gait_freq,
                    "stride": prof.stride,
                    "yaw_stride_rad": prof.yaw_stride_rad,
                    "lift_height": prof.lift_height,
                    "std": 0.25,
                    "moving_only": True,
                    "asset_cfg": SceneEntityCfg("robot", joint_names=(r"^joint[1-4].*",)),
                },
            ),
            "ref_thumb_tracking": RewardTermCfg(
                func=ref_gait_tracking,
                weight=5.5,
                params={
                    "profile": prof,
                    "command_name": "twist",
                    "frequency": prof.gait_freq,
                    "stride": prof.stride,
                    "yaw_stride_rad": prof.yaw_stride_rad,
                    "lift_height": prof.lift_height,
                    "std": 0.22,
                    "moving_only": True,
                    "asset_cfg": SceneEntityCfg("robot", joint_names=(r"^joint0.*",)),
                },
            ),
            "gait_contact_match": RewardTermCfg(
                func=gait_contact_match,
                weight=1.5,
                params={
                    "sensor_name": "feet_ground_contact",
                    "command_name": "twist",
                    "frequency": prof.gait_freq,
                    "duty_factor": prof.wave_duty,
                    "phase_offsets": prof.wave_offsets,
                },
            ),
            "gait_swing_height": RewardTermCfg(
                func=gait_swing_height,
                weight=3.0,
                params={
                    "command_name": "twist",
                    "frequency": prof.gait_freq,
                    "duty_factor": prof.wave_duty,
                    "phase_offsets": prof.wave_offsets,
                    "target_height": swing_target,
                    "tip_radius": FINGER_TIP_RADIUS_M,
                    "std": 0.010,
                    "asset_cfg": SceneEntityCfg("robot", site_names=FINGER_TIP_SITES),
                },
            ),
            "vel_progress": RewardTermCfg(
                func=vel_progress,
                weight=10.0,
                params={"command_name": "twist", "asset_cfg": SceneEntityCfg("robot")},
            ),
            "ang_progress": RewardTermCfg(
                func=ang_progress,
                weight=5.0,
                params={"command_name": "twist", "asset_cfg": SceneEntityCfg("robot")},
            ),
            "ema_yaw_drift": RewardTermCfg(
                func=ema_yaw_drift_penalty,
                weight=0.0,
                params={"command_name": "twist", "tau_s": 0.8, "asset_cfg": SceneEntityCfg("robot")},
            ),
            "ema_ortho_vel": RewardTermCfg(
                func=ema_ortho_vel_penalty,
                weight=0.0,
                params={"command_name": "twist", "tau_s": 0.8, "asset_cfg": SceneEntityCfg("robot")},
            ),
            "ema_foot_propulsion": RewardTermCfg(
                func=ema_foot_propulsion_penalty,
                weight=0.0,
                params={
                    "sensor_name": "feet_ground_contact",
                    "command_name": "twist",
                    "tau_s": 0.8,
                    "f_prop_min": 0.12,
                    "asset_cfg": SceneEntityCfg("robot"),
                },
            ),
            "yaw_drift": RewardTermCfg(
                func=yaw_drift_penalty,
                weight=-3.0,
                params={"command_name": "twist", "asset_cfg": SceneEntityCfg("robot")},
            ),
            "stillness": RewardTermCfg(
                func=stillness_penalty,
                weight=-3.0,
                params={
                    "command_name": "twist",
                    "ang_vel_thresh": 0.15,
                    "asset_cfg": SceneEntityCfg("robot"),
                },
            ),
            "foot_slip": RewardTermCfg(
                func=velocity_mdp.feet_slip,
                weight=-0.2,
                params={
                    "sensor_name": "feet_ground_contact",
                    "command_name": "twist",
                    "command_threshold": 0.02,
                    "asset_cfg": SceneEntityCfg("robot", site_names=FINGER_TIP_SITES),
                },
            ),
            "soft_landing": RewardTermCfg(
                func=velocity_mdp.soft_landing,
                weight=-1e-4,
                params={
                    "sensor_name": "feet_ground_contact",
                    "command_name": "twist",
                    "command_threshold": 0.02,
                },
            ),
            # --- 4. Standing-only stillness, pose & 5-tip planting ---
            "standing_stillness": RewardTermCfg(
                func=standing_stillness,
                weight=4.0,
                params={
                    "command_name": "twist",
                    "lin_std": 0.03,
                    "ang_std": 0.08,
                    "asset_cfg": SceneEntityCfg("robot"),
                },
            ),
            "standing_pose": RewardTermCfg(
                func=standing_pose,
                weight=1.5,
                params={
                    "command_name": "twist",
                    "std": 0.08,
                    "asset_cfg": SceneEntityCfg("robot", joint_names=(ALL_JOINTS_PATTERN,)),
                },
            ),
            "standing_contact_all": RewardTermCfg(
                func=standing_contact_all,
                weight=1.5,
                params={"sensor_name": "feet_ground_contact", "command_name": "twist"},
            ),
            "standing_joint_vel_l2": RewardTermCfg(
                func=standing_joint_vel_l2,
                weight=0.0,
                params={"command_name": "twist", "asset_cfg": SceneEntityCfg("robot")},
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
        func=mdp.bad_orientation,
        params={"limit_angle": math.radians(60.0)},
    )
    cfg.terminations["min_height"] = TerminationTermCfg(
        func=min_base_height,
        params={"min_height": prof.min_height_termination, "asset_cfg": SceneEntityCfg("robot")},
    )

    if not play:
        # Smoothness ramps (shared across moving & standing; prevents servo jitter without cliff)
        cfg.curriculum["action_rate_weight"] = CurriculumTermCfg(
            func=reward_weight,
            params={
                "reward_name": "action_rate_l2",
                "weight_stages": (
                    RewardWeightStage(step=0, weight=-0.001),
                    RewardWeightStage(step=600 * NUM_STEPS_PER_ENV, weight=-0.02),
                    RewardWeightStage(step=1200 * NUM_STEPS_PER_ENV, weight=-0.08),
                    RewardWeightStage(step=1800 * NUM_STEPS_PER_ENV, weight=-0.25),
                ),
            },
        )
        cfg.curriculum["action_acc_weight"] = CurriculumTermCfg(
            func=reward_weight,
            params={
                "reward_name": "action_acc_l2",
                "weight_stages": (
                    RewardWeightStage(step=0, weight=0.0),
                    RewardWeightStage(step=1000 * NUM_STEPS_PER_ENV, weight=-0.02),
                    RewardWeightStage(step=1800 * NUM_STEPS_PER_ENV, weight=-0.06),
                ),
            },
        )
        # Imitation tracking retains high floor (3.0 / 4.0) so style never collapses.
        cfg.curriculum["ref_gait_decay"] = CurriculumTermCfg(
            func=reward_weight,
            params={
                "reward_name": "ref_gait_tracking",
                "weight_stages": (
                    RewardWeightStage(step=0, weight=4.0),
                    RewardWeightStage(step=1000 * NUM_STEPS_PER_ENV, weight=3.0),
                ),
            },
        )
        cfg.curriculum["ref_thumb_decay"] = CurriculumTermCfg(
            func=reward_weight,
            params={
                "reward_name": "ref_thumb_tracking",
                "weight_stages": (
                    RewardWeightStage(step=0, weight=5.5),
                    RewardWeightStage(step=1000 * NUM_STEPS_PER_ENV, weight=4.0),
                ),
            },
        )
        # Bootstrap progress terms fade out once gait is established.
        cfg.curriculum["vel_progress_decay"] = CurriculumTermCfg(
            func=reward_weight,
            params={
                "reward_name": "vel_progress",
                "weight_stages": (
                    RewardWeightStage(step=0, weight=10.0),
                    RewardWeightStage(step=600 * NUM_STEPS_PER_ENV, weight=3.0),
                    RewardWeightStage(step=1300 * NUM_STEPS_PER_ENV, weight=0.0),
                ),
            },
        )
        cfg.curriculum["ang_progress_decay"] = CurriculumTermCfg(
            func=reward_weight,
            params={
                "reward_name": "ang_progress",
                "weight_stages": (
                    RewardWeightStage(step=0, weight=5.0),
                    RewardWeightStage(step=1300 * NUM_STEPS_PER_ENV, weight=1.5),
                ),
            },
        )
        # EMA DC drift penalties ramp after initial gait discovery.
        cfg.curriculum["ema_yaw_drift_ramp"] = CurriculumTermCfg(
            func=reward_weight,
            params={
                "reward_name": "ema_yaw_drift",
                "weight_stages": (
                    RewardWeightStage(step=0, weight=0.0),
                    RewardWeightStage(step=600 * NUM_STEPS_PER_ENV, weight=-4.0),
                    RewardWeightStage(step=1300 * NUM_STEPS_PER_ENV, weight=-8.0),
                ),
            },
        )
        cfg.curriculum["ema_ortho_vel_ramp"] = CurriculumTermCfg(
            func=reward_weight,
            params={
                "reward_name": "ema_ortho_vel",
                "weight_stages": (
                    RewardWeightStage(step=0, weight=0.0),
                    RewardWeightStage(step=600 * NUM_STEPS_PER_ENV, weight=-15.0),
                    RewardWeightStage(step=1300 * NUM_STEPS_PER_ENV, weight=-30.0),
                ),
            },
        )
        cfg.curriculum["ema_foot_propulsion_ramp"] = CurriculumTermCfg(
            func=reward_weight,
            params={
                "reward_name": "ema_foot_propulsion",
                "weight_stages": (
                    RewardWeightStage(step=0, weight=0.0),
                    RewardWeightStage(step=300 * NUM_STEPS_PER_ENV, weight=-1.0),
                    RewardWeightStage(step=600 * NUM_STEPS_PER_ENV, weight=-2.0),
                ),
            },
        )
        cfg.curriculum["standing_joint_vel_ramp"] = CurriculumTermCfg(
            func=reward_weight,
            params={
                "reward_name": "standing_joint_vel_l2",
                "weight_stages": (
                    RewardWeightStage(step=0, weight=0.0),
                    RewardWeightStage(step=1400 * NUM_STEPS_PER_ENV, weight=-0.25),
                    RewardWeightStage(step=1800 * NUM_STEPS_PER_ENV, weight=-0.50),
                ),
            },
        )

        if is_diff:
            cfg.curriculum["diff_drive_commands"] = CurriculumTermCfg(
                func=diff_drive_command_curriculum,
                params={
                    "command_name": "twist",
                    "stages": (
                        DiffDriveCommandStage(
                            step=0,
                            forward_prob=0.85,
                            turn_pos_prob=0.0,
                            turn_neg_prob=0.0,
                            curve_prob=0.0,
                            resampling_time_range=(8.0, 12.0),
                        ),
                        DiffDriveCommandStage(
                            step=600 * NUM_STEPS_PER_ENV,
                            forward_prob=0.45,
                            turn_pos_prob=0.20,
                            turn_neg_prob=0.20,
                            curve_prob=0.0,
                            resampling_time_range=(8.0, 12.0),
                        ),
                        DiffDriveCommandStage(
                            step=1300 * NUM_STEPS_PER_ENV,
                            forward_prob=0.30,
                            turn_pos_prob=0.15,
                            turn_neg_prob=0.15,
                            curve_prob=0.30,
                            resampling_time_range=(5.0, 9.0),
                        ),
                        DiffDriveCommandStage(
                            step=1800 * NUM_STEPS_PER_ENV,
                            forward_prob=0.25,
                            turn_pos_prob=0.125,
                            turn_neg_prob=0.125,
                            curve_prob=0.25,
                            resampling_time_range=(5.0, 9.0),
                        ),
                    ),
                },
            )
        else:
            cfg.curriculum["omni_commands"] = CurriculumTermCfg(
                func=omni_command_curriculum,
                params={
                    "command_name": "twist",
                    "stages": (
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
                    ),
                },
            )

    return cfg


def make_locomotion_rl_cfg(
    profile: LocomotionProfile | str = HERMIT_CRAB_PROFILE,
) -> RslRlOnPolicyRunnerCfg:
    """Create the PPO runner configuration for a `LocomotionProfile`."""
    prof = get_locomotion_profile(profile) if isinstance(profile, str) else profile
    return make_thingdroid_rl_cfg(
        experiment_name=prof.experiment_name,
        entropy_coef=0.005,
        max_iterations=2600,
        save_interval=200,
    )


def make_hermit_crab_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    """Build the ThingDroid hermit-crab locomotion env config."""
    return make_locomotion_env_cfg(HERMIT_CRAB_PROFILE, play=play)


def make_spider_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    """Build the ThingDroid spider omnidirectional locomotion env config."""
    return make_locomotion_env_cfg(SPIDER_PROFILE, play=play)


def make_crab_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    """Build the ThingDroid crab omnidirectional locomotion env config."""
    return make_locomotion_env_cfg(CRAB_PROFILE, play=play)


HermitCrabRlCfg = make_locomotion_rl_cfg(HERMIT_CRAB_PROFILE)
SpiderRlCfg = make_locomotion_rl_cfg(SPIDER_PROFILE)
CrabRlCfg = make_locomotion_rl_cfg(CRAB_PROFILE)
