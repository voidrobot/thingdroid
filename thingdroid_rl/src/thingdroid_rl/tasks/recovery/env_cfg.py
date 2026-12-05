"""Unified 5-finger fall-recovery environment configuration for ThingDroid."""

from __future__ import annotations

from mjlab.envs import ManagerBasedRlEnvCfg, mdp
from mjlab.managers.curriculum_manager import CurriculumTermCfg
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.tasks.velocity import mdp as velocity_mdp

from thingdroid_rl.robot import (
    ALL_JOINTS_PATTERN,
    FINGER_TIP_SITES,
    RECOVERY_COLLISION,
    make_thingdroid_robot_cfg,
)
from thingdroid_rl.tasks.common import (
    NUM_STEPS_PER_ENV,
    DomainRandomizationCfg,
    RewardWeightStage,
    dof_torques_l2,
    make_thingdroid_base_env_cfg,
    make_thingdroid_rl_cfg,
    reward_weight,
)
from thingdroid_rl.tasks.recovery.constants import HANDOFF_MIN_TIPS
from thingdroid_rl.tasks.recovery.curricula import (
    RecoveryDifficultyStage,
    recovery_difficulty_curriculum,
)
from thingdroid_rl.tasks.recovery.events import reset_recovery_pose
from thingdroid_rl.tasks.recovery.rewards import (
    recovery_height,
    recovery_home_pose,
    recovery_orientation,
    recovery_ref_tracking,
    recovery_stillness,
    recovery_success_bonus,
    recovery_tip_support,
    recovery_upright_action_rate,
    recovery_upright_bonus,
    recovery_upright_dq_l2,
)


def make_recovery_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    """Build the ThingDroid 5-finger flat fall-recovery environment config."""
    dr_cfg = DomainRandomizationCfg(foot_friction_range=(0.7, 1.3))
    cfg = make_thingdroid_base_env_cfg(
        robot_cfg=make_thingdroid_robot_cfg(collision=RECOVERY_COLLISION, play=play),
        action_scale=1.5,
        episode_length_s=7.0,
        dr_cfg=dr_cfg,
        play=play,
    )

    # --- Rewards (CEM DeepMimic ignition + 5-tip planted tremor-free settling) ---
    cfg.rewards.update(
        {
            "recovery_ref_tracking": RewardTermCfg(
                func=recovery_ref_tracking,
                weight=8.0,
                params={"std": 0.45, "seg_steps": 12, "asset_cfg": SceneEntityCfg("robot")},
            ),
            "recovery_orientation": RewardTermCfg(
                func=recovery_orientation,
                weight=5.0,
                params={"std": 0.65, "asset_cfg": SceneEntityCfg("robot")},
            ),
            "recovery_height": RewardTermCfg(
                func=recovery_height,
                weight=6.0,
                params={
                    "target_height": 0.138,
                    "min_height": 0.030,
                    "orient_std": 0.85,
                    "asset_cfg": SceneEntityCfg("robot"),
                },
            ),
            "recovery_tip_support": RewardTermCfg(
                func=recovery_tip_support,
                weight=6.0,
                params={
                    "feet_sensor_name": "feet_ground_contact",
                    "palm_sensor_name": "palm_ground_contact",
                    "min_z": 0.055,
                    "tip_target_z": 0.0108,
                    "tip_prox_std": 0.0035,
                    "asset_cfg": SceneEntityCfg("robot", site_names=FINGER_TIP_SITES),
                },
            ),
            "recovery_home_pose": RewardTermCfg(
                func=recovery_home_pose,
                weight=4.0,
                params={
                    "std": 0.50,
                    "min_z": 0.055,
                    "orient_std": 0.75,
                    "asset_cfg": SceneEntityCfg("robot"),
                },
            ),
            "recovery_stillness": RewardTermCfg(
                func=recovery_stillness,
                weight=5.0,
                params={
                    "min_z": 0.120,
                    "orient_std": 0.45,
                    "asset_cfg": SceneEntityCfg("robot"),
                },
            ),
            "recovery_upright_dq_l2": RewardTermCfg(
                func=recovery_upright_dq_l2,
                weight=-0.02,
                params={
                    "start_step": 180,
                    "end_step": 230,
                    "asset_cfg": SceneEntityCfg("robot"),
                },
            ),
            "recovery_upright_action_rate": RewardTermCfg(
                func=recovery_upright_action_rate,
                weight=-0.02,
                params={"start_step": 180, "end_step": 230},
            ),
            "recovery_upright": RewardTermCfg(
                func=recovery_upright_bonus,
                weight=3.5,
                params={
                    "palm_sensor_name": "palm_ground_contact",
                    "asset_cfg": SceneEntityCfg("robot"),
                },
            ),
            "recovery_success": RewardTermCfg(
                func=recovery_success_bonus,
                weight=5.0,
                params={
                    "palm_sensor_name": "palm_ground_contact",
                    "feet_sensor_name": "feet_ground_contact",
                    "min_tips": HANDOFF_MIN_TIPS,
                    "asset_cfg": SceneEntityCfg("robot"),
                },
            ),
            "action_rate_l2": RewardTermCfg(
                func=mdp.action_rate_l2,
                weight=-0.002,
            ),
            "dof_pos_limits": RewardTermCfg(
                func=mdp.joint_pos_limits,
                weight=-1.5,
                params={"asset_cfg": SceneEntityCfg("robot", joint_names=(ALL_JOINTS_PATTERN,))},
            ),
            "dof_torques": RewardTermCfg(
                func=dof_torques_l2,
                weight=-0.01,
                params={"asset_cfg": SceneEntityCfg("robot", joint_names=(ALL_JOINTS_PATTERN,))},
            ),
            "self_collision": RewardTermCfg(
                func=velocity_mdp.self_collision_cost,
                weight=-1.0,
                params={"sensor_name": "self_collision"},
            ),
        }
    )

    # --- Recovery Stratified Reset Event ---
    cfg.events["reset_recovery"] = EventTermCfg(
        func=reset_recovery_pose,
        mode="reset",
        params={
            "bucket_probs": (0.25, 0.20, 0.20, 0.15, 0.20) if play else (0.20, 0.22, 0.20, 0.14, 0.24),
            "tilt_scale": 1.0 if play else 0.85,
            "joint_noise_scale": 0.60 if play else 0.40,
            "crouch_prob": 0.0,
            "crouch_depth": 0.0,
            "asset_cfg": SceneEntityCfg("robot"),
        },
    )

    # --- Curricula (disabled in play=True) ---
    if not play:
        cfg.curriculum["recovery_ref_decay"] = CurriculumTermCfg(
            func=reward_weight,
            params={
                "reward_name": "recovery_ref_tracking",
                "weight_stages": (
                    RewardWeightStage(step=0, weight=8.0),
                    RewardWeightStage(step=250 * NUM_STEPS_PER_ENV, weight=5.0),
                    RewardWeightStage(step=500 * NUM_STEPS_PER_ENV, weight=2.5),
                    RewardWeightStage(step=1000 * NUM_STEPS_PER_ENV, weight=0.5),
                ),
            },
        )
        cfg.curriculum["recovery_difficulty"] = CurriculumTermCfg(
            func=recovery_difficulty_curriculum,
            params={
                "event_name": "reset_recovery",
                "stages": (
                    RecoveryDifficultyStage(
                        step=0,
                        bucket_probs=(0.20, 0.22, 0.20, 0.14, 0.24),
                        tilt_scale=0.85,
                        joint_noise_scale=0.40,
                    ),
                    RecoveryDifficultyStage(
                        step=300 * NUM_STEPS_PER_ENV,
                        bucket_probs=(0.20, 0.22, 0.20, 0.14, 0.24),
                        tilt_scale=1.00,
                        joint_noise_scale=0.50,
                    ),
                ),
            },
        )
        cfg.curriculum["action_rate_weight"] = CurriculumTermCfg(
            func=reward_weight,
            params={
                "reward_name": "action_rate_l2",
                "weight_stages": (
                    RewardWeightStage(step=0, weight=-0.002),
                    RewardWeightStage(step=600 * NUM_STEPS_PER_ENV, weight=-0.006),
                    RewardWeightStage(step=1300 * NUM_STEPS_PER_ENV, weight=-0.010),
                ),
            },
        )
        cfg.curriculum["settle_dq_weight"] = CurriculumTermCfg(
            func=reward_weight,
            params={
                "reward_name": "recovery_upright_dq_l2",
                "weight_stages": (
                    RewardWeightStage(step=0, weight=-0.02),
                    RewardWeightStage(step=250 * NUM_STEPS_PER_ENV, weight=-0.15),
                    RewardWeightStage(step=450 * NUM_STEPS_PER_ENV, weight=-0.35),
                ),
            },
        )
        cfg.curriculum["settle_act_rate_weight"] = CurriculumTermCfg(
            func=reward_weight,
            params={
                "reward_name": "recovery_upright_action_rate",
                "weight_stages": (
                    RewardWeightStage(step=0, weight=-0.02),
                    RewardWeightStage(step=250 * NUM_STEPS_PER_ENV, weight=-0.20),
                    RewardWeightStage(step=450 * NUM_STEPS_PER_ENV, weight=-0.50),
                ),
            },
        )

    return cfg


ThingDroidRecoveryRlCfg = make_thingdroid_rl_cfg(
    experiment_name="thingdroid_recovery",
    entropy_coef=0.002,
    max_iterations=2000,
    save_interval=200,
)
