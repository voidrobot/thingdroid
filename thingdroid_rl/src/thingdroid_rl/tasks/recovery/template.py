"""Shared 5-finger fall-recovery template builder and declarative tuning contract."""

from __future__ import annotations

import copy
from dataclasses import dataclass

from mjlab.envs import ManagerBasedRlEnvCfg, mdp
from mjlab.managers.curriculum_manager import CurriculumTermCfg
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.observation_manager import ObservationTermCfg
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
from thingdroid_rl.tasks.recovery.profiles import RecoveryProfile
from thingdroid_rl.tasks.recovery.rewards import (
    recovery_critic_state_obs,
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

_MIN_LIFT_COM_Z = 0.055
_TIP_TARGET_Z = FINGER_TIP_RADIUS_M - 0.0002
_PLAY_BUCKET_PROBS = (0.25, 0.20, 0.20, 0.15, 0.20)

_DEFAULT_REF_DECAY_STAGES: tuple[RewardWeightStage, ...] = (
    RewardWeightStage(step=0, weight=8.0),
    RewardWeightStage(step=250 * NUM_STEPS_PER_ENV, weight=5.0),
    RewardWeightStage(step=500 * NUM_STEPS_PER_ENV, weight=2.5),
    RewardWeightStage(step=1000 * NUM_STEPS_PER_ENV, weight=0.5),
)
_DEFAULT_ACTION_RATE_STAGES: tuple[RewardWeightStage, ...] = (
    RewardWeightStage(step=0, weight=-0.002),
    RewardWeightStage(step=600 * NUM_STEPS_PER_ENV, weight=-0.006),
    RewardWeightStage(step=1300 * NUM_STEPS_PER_ENV, weight=-0.010),
)
_DEFAULT_SETTLE_DQ_STAGES: tuple[RewardWeightStage, ...] = (
    RewardWeightStage(step=0, weight=-0.02),
    RewardWeightStage(step=250 * NUM_STEPS_PER_ENV, weight=-0.15),
    RewardWeightStage(step=450 * NUM_STEPS_PER_ENV, weight=-0.35),
)
_DEFAULT_SETTLE_ACT_RATE_STAGES: tuple[RewardWeightStage, ...] = (
    RewardWeightStage(step=0, weight=-0.02),
    RewardWeightStage(step=250 * NUM_STEPS_PER_ENV, weight=-0.20),
    RewardWeightStage(step=450 * NUM_STEPS_PER_ENV, weight=-0.50),
)


@dataclass(frozen=True)
class RecoveryTuningCfg:
    """Per-task reward weights, curriculum schedules, settling window, and PPO runner knobs.

    Individual stance modules (`hermit_crab_env_cfg.py`, `spider_env_cfg.py`, `crab_env_cfg.py`)
    instantiate this contract and override only the fields that diverge for that stance.
    """

    # --- Static reward weights ---
    recovery_orientation_weight: float = 5.0
    recovery_height_weight: float = 6.0
    recovery_tip_support_weight: float = 6.0
    recovery_home_pose_weight: float = 4.0
    recovery_stillness_weight: float = 5.0
    recovery_upright_weight: float = 3.5
    recovery_success_weight: float = 5.0
    dof_pos_limits_weight: float = -1.5
    dof_torques_weight: float = -0.01
    self_collision_weight: float = -1.0

    # --- Curriculum-controlled reward schedules (stage[0].weight is SSOT initial weight) ---
    ref_decay_stages: tuple[RewardWeightStage, ...] = _DEFAULT_REF_DECAY_STAGES
    action_rate_stages: tuple[RewardWeightStage, ...] = _DEFAULT_ACTION_RATE_STAGES
    settle_dq_stages: tuple[RewardWeightStage, ...] = _DEFAULT_SETTLE_DQ_STAGES
    settle_act_rate_stages: tuple[RewardWeightStage, ...] = _DEFAULT_SETTLE_ACT_RATE_STAGES
    curriculum_ramp_steps: int = 100 * NUM_STEPS_PER_ENV

    # --- Settling gate & difficulty ramp ---
    settle_start_step: int = 180
    settle_end_step: int = 230
    init_tilt_scale: float = 0.85
    init_joint_noise_scale: float = 0.40
    full_difficulty_step: int = 300 * NUM_STEPS_PER_ENV
    full_joint_noise_scale: float = 0.60

    # --- Domain randomization & actuator operating point ---
    kp_fw: float = 250.0
    kd_fw: float = 950.0
    max_current: float = 0.80
    foot_friction_range: tuple[float, float] = (0.6, 2.2)
    entropy_coef: float = 0.002
    max_iterations: int = 2000
    save_interval: int = 200

    def __post_init__(self) -> None:
        stage_fields = (
            ("ref_decay_stages", self.ref_decay_stages),
            ("action_rate_stages", self.action_rate_stages),
            ("settle_dq_stages", self.settle_dq_stages),
            ("settle_act_rate_stages", self.settle_act_rate_stages),
        )
        for name, stages in stage_fields:
            if not stages:
                raise ValueError(f"RecoveryTuningCfg.{name} must be non-empty.")
            steps = [s.step for s in stages]
            if steps != sorted(steps):
                raise ValueError(f"RecoveryTuningCfg.{name} steps must be non-decreasing: {steps}")
        if self.settle_end_step < self.settle_start_step:
            raise ValueError("settle_end_step must be >= settle_start_step.")
        if self.curriculum_ramp_steps < 0:
            raise ValueError("curriculum_ramp_steps must be non-negative.")


def _initial_stage_weight(stages: tuple[RewardWeightStage, ...]) -> float:
    return float(stages[0].weight)


def build_recovery_env_cfg(
    profile: RecoveryProfile,
    tuning: RecoveryTuningCfg,
    *,
    play: bool = False,
) -> ManagerBasedRlEnvCfg:
    """Assemble a 5-finger fall-recovery env config from `profile` and `tuning`."""
    dr_cfg = DomainRandomizationCfg(foot_friction_range=tuning.foot_friction_range)
    cfg = make_thingdroid_base_env_cfg(
        robot_cfg=make_thingdroid_robot_cfg(
            init_state=copy.deepcopy(profile.target_frame),
            collision=RECOVERY_COLLISION,
            play=play,
            kp_fw=tuning.kp_fw,
            kd_fw=tuning.kd_fw,
            max_current=tuning.max_current,
        ),
        action_scale=1.5,
        episode_length_s=7.0,
        dr_cfg=dr_cfg,
        play=play,
    )

    # +7D privileged Critic obs (episode progress, settle gate, bucket one-hot) -> 66D Actor / 106D Critic
    cfg.observations["critic"].terms["recovery_state"] = ObservationTermCfg(
        func=recovery_critic_state_obs,
        params={
            "settle_start_step": tuning.settle_start_step,
            "settle_end_step": tuning.settle_end_step,
        },
    )

    difficulty_stages = (
        RecoveryDifficultyStage(
            step=0,
            bucket_probs=profile.train_bucket_probs,
            tilt_scale=tuning.init_tilt_scale,
            joint_noise_scale=tuning.init_joint_noise_scale,
        ),
        RecoveryDifficultyStage(
            step=tuning.full_difficulty_step,
            bucket_probs=profile.train_bucket_probs,
            tilt_scale=1.00,
            joint_noise_scale=tuning.full_joint_noise_scale,
        ),
    )
    stage0_diff = difficulty_stages[0]

    # Fresh SceneEntityCfg per term so mjlab's in-place resolve() never mutates shared singletons.
    cfg.rewards.update(
        {
            "recovery_ref_tracking": RewardTermCfg(
                func=recovery_ref_tracking,
                weight=_initial_stage_weight(tuning.ref_decay_stages),
                params={
                    "std": 0.45,
                    "seg_steps": 12,
                    "waypoints_path": str(profile.waypoints_npz),
                    "settle_q_offsets": profile.settle_q_offsets,
                    "target_rot": profile.target_rot,
                    "asset_cfg": SceneEntityCfg("robot"),
                },
            ),
            "recovery_orientation": RewardTermCfg(
                func=recovery_orientation,
                weight=tuning.recovery_orientation_weight,
                params={
                    "std": 0.65,
                    "target_rot": profile.target_rot,
                    "asset_cfg": SceneEntityCfg("robot"),
                },
            ),
            "recovery_height": RewardTermCfg(
                func=recovery_height,
                weight=tuning.recovery_height_weight,
                params={
                    "target_height": profile.target_height,
                    "min_height": 0.030,
                    "orient_std": 0.85,
                    "target_rot": profile.target_rot,
                    "asset_cfg": SceneEntityCfg("robot"),
                },
            ),
            "recovery_tip_support": RewardTermCfg(
                func=recovery_tip_support,
                weight=tuning.recovery_tip_support_weight,
                params={
                    "feet_sensor_name": "feet_ground_contact",
                    "palm_sensor_name": "palm_ground_contact",
                    "min_z": _MIN_LIFT_COM_Z,
                    "tip_target_z": _TIP_TARGET_Z,
                    "tip_prox_std": 0.0035,
                    "asset_cfg": SceneEntityCfg("robot", site_names=FINGER_TIP_SITES),
                },
            ),
            "recovery_home_pose": RewardTermCfg(
                func=recovery_home_pose,
                weight=tuning.recovery_home_pose_weight,
                params={
                    "std": 0.50,
                    "min_z": _MIN_LIFT_COM_Z,
                    "orient_std": 0.75,
                    "target_rot": profile.target_rot,
                    "settle_q_offsets": profile.settle_q_offsets,
                    "asset_cfg": SceneEntityCfg("robot"),
                },
            ),
            "recovery_stillness": RewardTermCfg(
                func=recovery_stillness,
                weight=tuning.recovery_stillness_weight,
                params={
                    "min_z": profile.stillness_min_z,
                    "orient_std": 0.45,
                    "target_rot": profile.target_rot,
                    "asset_cfg": SceneEntityCfg("robot"),
                },
            ),
            "recovery_upright_dq_l2": RewardTermCfg(
                func=recovery_upright_dq_l2,
                weight=_initial_stage_weight(tuning.settle_dq_stages),
                params={
                    "start_step": tuning.settle_start_step,
                    "end_step": tuning.settle_end_step,
                    "asset_cfg": SceneEntityCfg("robot"),
                },
            ),
            "recovery_upright_action_rate": RewardTermCfg(
                func=recovery_upright_action_rate,
                weight=_initial_stage_weight(tuning.settle_act_rate_stages),
                params={
                    "start_step": tuning.settle_start_step,
                    "end_step": tuning.settle_end_step,
                },
            ),
            "recovery_upright": RewardTermCfg(
                func=recovery_upright_bonus,
                weight=tuning.recovery_upright_weight,
                params={
                    "palm_sensor_name": "palm_ground_contact",
                    "target_rot": profile.target_rot,
                    "handoff_root_z_min": profile.handoff_root_z_min,
                    "asset_cfg": SceneEntityCfg("robot"),
                },
            ),
            "recovery_success": RewardTermCfg(
                func=recovery_success_bonus,
                weight=tuning.recovery_success_weight,
                params={
                    "palm_sensor_name": "palm_ground_contact",
                    "feet_sensor_name": "feet_ground_contact",
                    "min_tips": HANDOFF_MIN_TIPS,
                    "target_rot": profile.target_rot,
                    "handoff_root_z_min": profile.handoff_root_z_min,
                    "asset_cfg": SceneEntityCfg("robot"),
                },
            ),
            "action_rate_l2": RewardTermCfg(
                func=mdp.action_rate_l2,
                weight=_initial_stage_weight(tuning.action_rate_stages),
            ),
            "dof_pos_limits": RewardTermCfg(
                func=mdp.joint_pos_limits,
                weight=tuning.dof_pos_limits_weight,
                params={"asset_cfg": SceneEntityCfg("robot", joint_names=(ALL_JOINTS_PATTERN,))},
            ),
            "dof_torques": RewardTermCfg(
                func=dof_torques_l2,
                weight=tuning.dof_torques_weight,
                params={"asset_cfg": SceneEntityCfg("robot", joint_names=(ALL_JOINTS_PATTERN,))},
            ),
            "self_collision": RewardTermCfg(
                func=velocity_mdp.self_collision_cost,
                weight=tuning.self_collision_weight,
                params={"sensor_name": "self_collision"},
            ),
        }
    )

    cfg.events["reset_recovery"] = EventTermCfg(
        func=reset_recovery_pose,
        mode="reset",
        params={
            "bucket_probs": _PLAY_BUCKET_PROBS if play else stage0_diff.bucket_probs,
            "tilt_scale": 1.0 if play else stage0_diff.tilt_scale,
            "joint_noise_scale": tuning.full_joint_noise_scale
            if play
            else stage0_diff.joint_noise_scale,
            "crouch_prob": 0.0,
            "crouch_depth": 0.0,
            "target_rot": profile.target_rot,
            "target_z": profile.target_z,
            "asset_cfg": SceneEntityCfg("robot"),
        },
    )

    if not play:
        cfg.curriculum["recovery_ref_decay"] = CurriculumTermCfg(
            func=reward_weight,
            params={
                "reward_name": "recovery_ref_tracking",
                "weight_stages": tuning.ref_decay_stages,
                "ramp_steps": tuning.curriculum_ramp_steps,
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
                "weight_stages": tuning.action_rate_stages,
                "ramp_steps": tuning.curriculum_ramp_steps,
            },
        )
        cfg.curriculum["settle_dq_weight"] = CurriculumTermCfg(
            func=reward_weight,
            params={
                "reward_name": "recovery_upright_dq_l2",
                "weight_stages": tuning.settle_dq_stages,
                "ramp_steps": tuning.curriculum_ramp_steps,
            },
        )
        cfg.curriculum["settle_act_rate_weight"] = CurriculumTermCfg(
            func=reward_weight,
            params={
                "reward_name": "recovery_upright_action_rate",
                "weight_stages": tuning.settle_act_rate_stages,
                "ramp_steps": tuning.curriculum_ramp_steps,
            },
        )

    return cfg


def build_recovery_rl_cfg(
    profile: RecoveryProfile,
    tuning: RecoveryTuningCfg,
) -> RslRlOnPolicyRunnerCfg:
    """Assemble the PPO runner config from `profile` and `tuning`."""
    return make_thingdroid_rl_cfg(
        experiment_name=profile.experiment_name,
        entropy_coef=tuning.entropy_coef,
        max_iterations=tuning.max_iterations,
        save_interval=tuning.save_interval,
    )
