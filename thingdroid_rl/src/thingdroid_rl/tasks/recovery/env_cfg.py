"""Unified 5-finger fall-recovery environment configuration for ThingDroid."""

from __future__ import annotations

from mjlab.envs import ManagerBasedRlEnvCfg, mdp
from mjlab.managers.curriculum_manager import CurriculumTermCfg
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.rl import RslRlOnPolicyRunnerCfg
from mjlab.tasks.velocity import mdp as velocity_mdp

from thingdroid_rl.robot import (
    ALL_JOINTS_PATTERN,
    FINGER_TIP_RADIUS_M,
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
from thingdroid_rl.tasks.recovery.profiles import (
    CRAB_RECOVERY_PROFILE,
    HERMIT_CRAB_RECOVERY_PROFILE,
    SPIDER_RECOVERY_PROFILE,
    RecoveryProfile,
)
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

_DEFAULT_ROBOT_CFG = SceneEntityCfg("robot")
_DEFAULT_JOINTS_CFG = SceneEntityCfg("robot", joint_names=(ALL_JOINTS_PATTERN,))
_DEFAULT_TIPS_CFG = SceneEntityCfg("robot", site_names=FINGER_TIP_SITES)

_SETTLE_START_STEP = 180
_SETTLE_END_STEP = 230
_MIN_LIFT_COM_Z = 0.055
_TIP_TARGET_Z = FINGER_TIP_RADIUS_M - 0.0002

_PLAY_BUCKET_PROBS = (0.25, 0.20, 0.20, 0.15, 0.20)

_REF_DECAY_STAGES = (
    RewardWeightStage(step=0, weight=8.0),
    RewardWeightStage(step=250 * NUM_STEPS_PER_ENV, weight=5.0),
    RewardWeightStage(step=500 * NUM_STEPS_PER_ENV, weight=2.5),
    RewardWeightStage(step=1000 * NUM_STEPS_PER_ENV, weight=0.5),
)
_ACTION_RATE_STAGES = (
    RewardWeightStage(step=0, weight=-0.002),
    RewardWeightStage(step=600 * NUM_STEPS_PER_ENV, weight=-0.006),
    RewardWeightStage(step=1300 * NUM_STEPS_PER_ENV, weight=-0.010),
)
_SETTLE_DQ_STAGES = (
    RewardWeightStage(step=0, weight=-0.02),
    RewardWeightStage(step=250 * NUM_STEPS_PER_ENV, weight=-0.15),
    RewardWeightStage(step=450 * NUM_STEPS_PER_ENV, weight=-0.35),
)
_SETTLE_ACT_RATE_STAGES = (
    RewardWeightStage(step=0, weight=-0.02),
    RewardWeightStage(step=250 * NUM_STEPS_PER_ENV, weight=-0.20),
    RewardWeightStage(step=450 * NUM_STEPS_PER_ENV, weight=-0.50),
)


def make_recovery_env_cfg(
    profile: RecoveryProfile = HERMIT_CRAB_RECOVERY_PROFILE,
    *,
    play: bool = False,
) -> ManagerBasedRlEnvCfg:
    """Build the ThingDroid 5-finger flat fall-recovery environment config for `profile`."""
    dr_cfg = DomainRandomizationCfg(foot_friction_range=(0.7, 1.3))
    cfg = make_thingdroid_base_env_cfg(
        robot_cfg=make_thingdroid_robot_cfg(
            init_state=profile.target_frame,
            collision=RECOVERY_COLLISION,
            play=play,
        ),
        action_scale=1.5,
        episode_length_s=7.0,
        dr_cfg=dr_cfg,
        play=play,
    )

    difficulty_stages = (
        RecoveryDifficultyStage(
            step=0,
            bucket_probs=profile.train_bucket_probs,
            tilt_scale=0.85,
            joint_noise_scale=0.40,
        ),
        RecoveryDifficultyStage(
            step=300 * NUM_STEPS_PER_ENV,
            bucket_probs=profile.train_bucket_probs,
            tilt_scale=1.00,
            joint_noise_scale=0.50,
        ),
    )
    stage0_diff = difficulty_stages[0]

    # --- Rewards (CEM DeepMimic ignition + 5-tip planted tremor-free settling) ---
    cfg.rewards.update(
        {
            "recovery_ref_tracking": RewardTermCfg(
                func=recovery_ref_tracking,
                weight=_REF_DECAY_STAGES[0].weight,
                params={
                    "std": 0.45,
                    "seg_steps": 12,
                    "waypoints_path": str(profile.waypoints_npz),
                    "settle_q_offsets": profile.settle_q_offsets,
                    "asset_cfg": _DEFAULT_ROBOT_CFG,
                },
            ),
            "recovery_orientation": RewardTermCfg(
                func=recovery_orientation,
                weight=5.0,
                params={
                    "std": 0.65,
                    "target_rot": profile.target_rot,
                    "asset_cfg": _DEFAULT_ROBOT_CFG,
                },
            ),
            "recovery_height": RewardTermCfg(
                func=recovery_height,
                weight=6.0,
                params={
                    "target_height": profile.target_height,
                    "min_height": 0.030,
                    "orient_std": 0.85,
                    "target_rot": profile.target_rot,
                    "asset_cfg": _DEFAULT_ROBOT_CFG,
                },
            ),
            "recovery_tip_support": RewardTermCfg(
                func=recovery_tip_support,
                weight=6.0,
                params={
                    "feet_sensor_name": "feet_ground_contact",
                    "palm_sensor_name": "palm_ground_contact",
                    "min_z": _MIN_LIFT_COM_Z,
                    "tip_target_z": _TIP_TARGET_Z,
                    "tip_prox_std": 0.0035,
                    "asset_cfg": _DEFAULT_TIPS_CFG,
                },
            ),
            "recovery_home_pose": RewardTermCfg(
                func=recovery_home_pose,
                weight=4.0,
                params={
                    "std": 0.50,
                    "min_z": _MIN_LIFT_COM_Z,
                    "orient_std": 0.75,
                    "target_rot": profile.target_rot,
                    "settle_q_offsets": profile.settle_q_offsets,
                    "asset_cfg": _DEFAULT_ROBOT_CFG,
                },
            ),
            "recovery_stillness": RewardTermCfg(
                func=recovery_stillness,
                weight=5.0,
                params={
                    "min_z": profile.stillness_min_z,
                    "orient_std": 0.45,
                    "target_rot": profile.target_rot,
                    "asset_cfg": _DEFAULT_ROBOT_CFG,
                },
            ),
            "recovery_upright_dq_l2": RewardTermCfg(
                func=recovery_upright_dq_l2,
                weight=_SETTLE_DQ_STAGES[0].weight,
                params={
                    "start_step": _SETTLE_START_STEP,
                    "end_step": _SETTLE_END_STEP,
                    "asset_cfg": _DEFAULT_ROBOT_CFG,
                },
            ),
            "recovery_upright_action_rate": RewardTermCfg(
                func=recovery_upright_action_rate,
                weight=_SETTLE_ACT_RATE_STAGES[0].weight,
                params={"start_step": _SETTLE_START_STEP, "end_step": _SETTLE_END_STEP},
            ),
            "recovery_upright": RewardTermCfg(
                func=recovery_upright_bonus,
                weight=3.5,
                params={
                    "palm_sensor_name": "palm_ground_contact",
                    "target_rot": profile.target_rot,
                    "handoff_root_z_min": profile.handoff_root_z_min,
                    "asset_cfg": _DEFAULT_ROBOT_CFG,
                },
            ),
            "recovery_success": RewardTermCfg(
                func=recovery_success_bonus,
                weight=5.0,
                params={
                    "palm_sensor_name": "palm_ground_contact",
                    "feet_sensor_name": "feet_ground_contact",
                    "min_tips": HANDOFF_MIN_TIPS,
                    "target_rot": profile.target_rot,
                    "handoff_root_z_min": profile.handoff_root_z_min,
                    "asset_cfg": _DEFAULT_ROBOT_CFG,
                },
            ),
            "action_rate_l2": RewardTermCfg(
                func=mdp.action_rate_l2,
                weight=_ACTION_RATE_STAGES[0].weight,
            ),
            "dof_pos_limits": RewardTermCfg(
                func=mdp.joint_pos_limits,
                weight=-1.5,
                params={"asset_cfg": _DEFAULT_JOINTS_CFG},
            ),
            "dof_torques": RewardTermCfg(
                func=dof_torques_l2,
                weight=-0.01,
                params={"asset_cfg": _DEFAULT_JOINTS_CFG},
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
            "bucket_probs": _PLAY_BUCKET_PROBS if play else stage0_diff.bucket_probs,
            "tilt_scale": 1.0 if play else stage0_diff.tilt_scale,
            "joint_noise_scale": 0.60 if play else stage0_diff.joint_noise_scale,
            "crouch_prob": 0.0,
            "crouch_depth": 0.0,
            "target_rot": profile.target_rot,
            "target_z": profile.target_z,
            "asset_cfg": _DEFAULT_ROBOT_CFG,
        },
    )

    # --- Curricula (disabled in play=True) ---
    if not play:
        cfg.curriculum["recovery_ref_decay"] = CurriculumTermCfg(
            func=reward_weight,
            params={
                "reward_name": "recovery_ref_tracking",
                "weight_stages": _REF_DECAY_STAGES,
            },
        )
        cfg.curriculum["recovery_difficulty"] = CurriculumTermCfg(
            func=recovery_difficulty_curriculum,
            params={
                "event_name": "reset_recovery",
                "stages": difficulty_stages,
            },
        )
        cfg.curriculum["action_rate_weight"] = CurriculumTermCfg(
            func=reward_weight,
            params={
                "reward_name": "action_rate_l2",
                "weight_stages": _ACTION_RATE_STAGES,
            },
        )
        cfg.curriculum["settle_dq_weight"] = CurriculumTermCfg(
            func=reward_weight,
            params={
                "reward_name": "recovery_upright_dq_l2",
                "weight_stages": _SETTLE_DQ_STAGES,
            },
        )
        cfg.curriculum["settle_act_rate_weight"] = CurriculumTermCfg(
            func=reward_weight,
            params={
                "reward_name": "recovery_upright_action_rate",
                "weight_stages": _SETTLE_ACT_RATE_STAGES,
            },
        )

    return cfg


def make_recovery_rl_cfg(profile: RecoveryProfile) -> RslRlOnPolicyRunnerCfg:
    """Create the PPO runner config for a recovery profile."""
    return make_thingdroid_rl_cfg(
        experiment_name=profile.experiment_name,
        entropy_coef=0.002,
        max_iterations=2000,
        save_interval=200,
    )


HermitCrabRecoveryRlCfg = make_recovery_rl_cfg(HERMIT_CRAB_RECOVERY_PROFILE)
SpiderRecoveryRlCfg = make_recovery_rl_cfg(SPIDER_RECOVERY_PROFILE)
CrabRecoveryRlCfg = make_recovery_rl_cfg(CRAB_RECOVERY_PROFILE)
ThingDroidRecoveryRlCfg = HermitCrabRecoveryRlCfg
