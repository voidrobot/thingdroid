"""Hermit-crab (5-finger sequential wave differential-drive) locomotion environment config.

Gait character: 5-finger sequential wave gait (`duty=0.78`, `freq=1.2 Hz`) with
differential-drive steering (`+Y` forward, `+/-Z` in-place yaw, and `+Y +/-Z` curves)
on `root_body` (BNO055 IMU frame).
"""

from __future__ import annotations

import math

from mjlab.envs import ManagerBasedRlEnvCfg, mdp
from mjlab.managers.curriculum_manager import CurriculumTermCfg
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.observation_manager import ObservationTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.managers.termination_manager import TerminationTermCfg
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
    diff_drive_command_curriculum,
)
from thingdroid_rl.tasks.locomotion.gait_clock import (
    gait_contact_match,
    gait_phase_obs,
    gait_swing_height,
)
from thingdroid_rl.tasks.locomotion.hermit_crab.reference_gait import (
    DEFAULT_WAVE_DUTY,
    DEFAULT_WAVE_OFFSETS,
)
from thingdroid_rl.tasks.locomotion.hermit_crab.rewards import ref_gait_tracking
from thingdroid_rl.tasks.locomotion.rewards import (
    ang_progress,
    base_height_l2,
    non_tip_clearance_penalty,
    self_collision_penalty,
    standing_action_rate_l2,
    standing_joint_vel_l2,
    standing_stillness,
    stillness_penalty,
    undesired_contacts,
    vel_progress,
    yaw_drift_penalty,
)
from thingdroid_rl.tasks.locomotion.terminations import min_base_height

HERMIT_CRAB_GAIT_FREQ = 1.2
HERMIT_CRAB_GAIT_DUTY = DEFAULT_WAVE_DUTY
HERMIT_CRAB_GAIT_OFFSETS = DEFAULT_WAVE_OFFSETS


def make_hermit_crab_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    """Build the ThingDroid hermit-crab 5-finger differential-drive locomotion env config."""
    dr_cfg = DomainRandomizationCfg(foot_friction_range=(0.7, 1.2))
    cfg = make_thingdroid_base_env_cfg(
        robot_cfg=make_thingdroid_robot_cfg(collision=FIVE_FINGER_COLLISION, play=play),
        action_scale=0.5,
        episode_length_s=20.0,
        dr_cfg=dr_cfg,
        play=play,
    )

    # --- Commands (Differential Drive on root_body == IMU frame) ---
    cfg.commands["twist"] = AxisAlignedVelocityCommandCfg(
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
        forward_speed_range=(0.05, 0.18),
        backward_speed_range=(0.0, 0.0),
        crab_pos_speed_range=(0.0, 0.0),
        crab_neg_speed_range=(0.0, 0.0),
        turn_pos_speed_range=(0.30, 0.70),
        turn_neg_speed_range=(0.20, 0.50),
        curve_speed_range=(0.05, 0.14),
        curve_yaw_range=(0.20, 0.45),
        ranges=AxisAlignedVelocityCommandCfg.Ranges(
            lin_vel_x=(0.0, 0.0),
            lin_vel_y=(0.0, 0.18),
            ang_vel_z=(-0.70, 0.70),
        ),
    )

    # --- Locomotion Observations (+5 dims -> 71D Actor / 104D Critic) ---
    # Appended strictly after the 66D proprioceptive prefix so recovery(66D) is an exact prefix.
    cmd_obs = ObservationTermCfg(
        func=mdp.generated_commands,
        params={"command_name": "twist"},
    )
    gait_obs = ObservationTermCfg(
        func=gait_phase_obs,
        params={"command_name": "twist", "frequency": HERMIT_CRAB_GAIT_FREQ},
    )
    cfg.observations["actor"].terms["command"] = cmd_obs
    cfg.observations["actor"].terms["gait_phase"] = gait_obs
    cfg.observations["critic"].terms["command"] = ObservationTermCfg(
        func=mdp.generated_commands,
        params={"command_name": "twist"},
    )
    cfg.observations["critic"].terms["gait_phase"] = ObservationTermCfg(
        func=gait_phase_obs,
        params={"command_name": "twist", "frequency": HERMIT_CRAB_GAIT_FREQ},
    )

    # --- Rewards ---
    std_standing = {ALL_JOINTS_PATTERN: 0.12}
    std_walking = {ALL_JOINTS_PATTERN: 0.65}
    cfg.rewards.update(
        {
            "track_linear_velocity": RewardTermCfg(
                func=velocity_mdp.track_linear_velocity,
                weight=3.0,
                params={"command_name": "twist", "std": 0.12},
            ),
            "track_angular_velocity": RewardTermCfg(
                func=velocity_mdp.track_angular_velocity,
                weight=2.0,
                params={"command_name": "twist", "std": 0.25},
            ),
            "vel_progress": RewardTermCfg(
                func=vel_progress,
                weight=15.0,
                params={"command_name": "twist", "asset_cfg": SceneEntityCfg("robot")},
            ),
            "ang_progress": RewardTermCfg(
                func=ang_progress,
                weight=6.0,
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
            "pose": RewardTermCfg(
                func=velocity_mdp.variable_posture,
                weight=0.15,
                params={
                    "asset_cfg": SceneEntityCfg("robot", joint_names=(ALL_JOINTS_PATTERN,)),
                    "command_name": "twist",
                    "std_standing": std_standing,
                    "std_walking": std_walking,
                    "std_running": std_walking,
                    "walking_threshold": 0.02,
                },
            ),
            "gait_contact_match": RewardTermCfg(
                func=gait_contact_match,
                weight=1.5,
                params={
                    "sensor_name": "feet_ground_contact",
                    "command_name": "twist",
                    "frequency": HERMIT_CRAB_GAIT_FREQ,
                    "duty_factor": HERMIT_CRAB_GAIT_DUTY,
                    "phase_offsets": HERMIT_CRAB_GAIT_OFFSETS,
                },
            ),
            "gait_swing_height": RewardTermCfg(
                func=gait_swing_height,
                weight=2.5,
                params={
                    "command_name": "twist",
                    "frequency": HERMIT_CRAB_GAIT_FREQ,
                    "duty_factor": HERMIT_CRAB_GAIT_DUTY,
                    "phase_offsets": HERMIT_CRAB_GAIT_OFFSETS,
                    "target_height": 0.026,
                    "tip_radius": FINGER_TIP_RADIUS_M,
                    "std": 0.010,
                    "asset_cfg": SceneEntityCfg("robot", site_names=FINGER_TIP_SITES),
                },
            ),
            "ref_gait_tracking": RewardTermCfg(
                func=ref_gait_tracking,
                weight=3.0,
                params={
                    "command_name": "twist",
                    "frequency": HERMIT_CRAB_GAIT_FREQ,
                    "stride_y": 0.024,
                    "lift_height": 0.025,
                    "std": 0.28,
                    "asset_cfg": SceneEntityCfg("robot", joint_names=(r"^joint[1-4].*",)),
                },
            ),
            "ref_thumb_tracking": RewardTermCfg(
                func=ref_gait_tracking,
                weight=6.0,
                params={
                    "command_name": "twist",
                    "frequency": HERMIT_CRAB_GAIT_FREQ,
                    "stride_y": 0.024,
                    "lift_height": 0.025,
                    "std": 0.22,
                    "asset_cfg": SceneEntityCfg("robot", joint_names=(r"^joint0.*",)),
                },
            ),
            "thumb_swing_height": RewardTermCfg(
                func=gait_swing_height,
                weight=3.0,
                params={
                    "command_name": "twist",
                    "frequency": HERMIT_CRAB_GAIT_FREQ,
                    "duty_factor": HERMIT_CRAB_GAIT_DUTY,
                    "phase_offsets": (0.0,),
                    "target_height": 0.030,
                    "tip_radius": FINGER_TIP_RADIUS_M,
                    "std": 0.010,
                    "asset_cfg": SceneEntityCfg("robot", site_names=("thumb_tip",)),
                },
            ),
            "foot_slip": RewardTermCfg(
                func=velocity_mdp.feet_slip,
                weight=-1.0,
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
            "dof_pos_limits": RewardTermCfg(
                func=mdp.joint_pos_limits,
                weight=-1.5,
            ),
            "action_rate_l2": RewardTermCfg(
                func=mdp.action_rate_l2,
                weight=-0.001,
            ),
            "base_height": RewardTermCfg(
                func=base_height_l2,
                weight=-22.0,
                params={"target_height": 0.140, "asset_cfg": SceneEntityCfg("robot")},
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
                    "min_z": 0.022,
                    "asset_cfg": SceneEntityCfg("robot", body_names=(NON_TIP_BODY_PATTERN,)),
                },
            ),
            "yaw_drift": RewardTermCfg(
                func=yaw_drift_penalty,
                weight=-1.0,
                params={"command_name": "twist", "asset_cfg": SceneEntityCfg("robot")},
            ),
            "self_collision": RewardTermCfg(
                func=self_collision_penalty,
                weight=-1.0,
                params={"sensor_name": "self_collision"},
            ),
            "dof_torques": RewardTermCfg(
                func=dof_torques_l2,
                weight=-0.02,
                params={"asset_cfg": SceneEntityCfg("robot")},
            ),
            "standing_stillness": RewardTermCfg(
                func=standing_stillness,
                weight=4.0,
                params={"command_name": "twist", "asset_cfg": SceneEntityCfg("robot")},
            ),
            "standing_joint_vel_l2": RewardTermCfg(
                func=standing_joint_vel_l2,
                weight=-0.50,
                params={"command_name": "twist", "asset_cfg": SceneEntityCfg("robot")},
            ),
            "standing_action_rate_l2": RewardTermCfg(
                func=standing_action_rate_l2,
                weight=-3.0,
                params={"command_name": "twist"},
            ),
        }
    )

    # --- Locomotion Reset & Disturbance Events ---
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

    # --- Terminations ---
    cfg.terminations["fell_over"] = TerminationTermCfg(
        func=mdp.bad_orientation,
        params={"limit_angle": math.radians(60.0)},
    )
    cfg.terminations["min_height"] = TerminationTermCfg(
        func=min_base_height,
        params={"min_height": 0.085, "asset_cfg": SceneEntityCfg("robot")},
    )

    # --- Curricula (disabled in play=True so Stage 3 command mix is never clobbered) ---
    if not play:
        cfg.curriculum["action_rate_weight"] = CurriculumTermCfg(
            func=reward_weight,
            params={
                "reward_name": "action_rate_l2",
                "weight_stages": (
                    RewardWeightStage(step=0, weight=-0.001),
                    RewardWeightStage(step=400 * NUM_STEPS_PER_ENV, weight=-0.02),
                    RewardWeightStage(step=800 * NUM_STEPS_PER_ENV, weight=-0.08),
                    RewardWeightStage(step=1200 * NUM_STEPS_PER_ENV, weight=-0.20),
                ),
            },
        )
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
        cfg.curriculum["ref_gait_decay"] = CurriculumTermCfg(
            func=reward_weight,
            params={
                "reward_name": "ref_gait_tracking",
                "weight_stages": (
                    RewardWeightStage(step=0, weight=3.0),
                    RewardWeightStage(step=600 * NUM_STEPS_PER_ENV, weight=1.8),
                    RewardWeightStage(step=1300 * NUM_STEPS_PER_ENV, weight=1.05),
                ),
            },
        )
        cfg.curriculum["ref_thumb_decay"] = CurriculumTermCfg(
            func=reward_weight,
            params={
                "reward_name": "ref_thumb_tracking",
                "weight_stages": (
                    RewardWeightStage(step=0, weight=6.0),
                    RewardWeightStage(step=600 * NUM_STEPS_PER_ENV, weight=3.6),
                    RewardWeightStage(step=1300 * NUM_STEPS_PER_ENV, weight=2.1),
                ),
            },
        )

    return cfg


HermitCrabRlCfg = make_thingdroid_rl_cfg(
    experiment_name="thingdroid_hermit_crab",
    entropy_coef=0.005,
    max_iterations=2600,
    save_interval=200,
)
