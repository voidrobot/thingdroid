"""ThingDroid 5-finger fall-recovery environment configuration."""

from __future__ import annotations

import math
from copy import deepcopy

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs.mdp import dr
from mjlab.envs.mdp.actions import JointPositionActionCfg
from mjlab.managers import (
    CurriculumTermCfg,
    EventTermCfg,
    ObservationTermCfg,
    RewardTermCfg,
    TerminationTermCfg,
)
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.rl import RslRlModelCfg, RslRlOnPolicyRunnerCfg, RslRlPpoAlgorithmCfg
from mjlab.sensor import (
    ContactMatch,
    ContactSensorCfg,
    ObjRef,
    RingPatternCfg,
    TerrainHeightSensorCfg,
)
from mjlab.tasks.velocity import mdp
from mjlab.tasks.velocity.velocity_env_cfg import make_velocity_env_cfg
from mjlab.utils.noise import UniformNoiseCfg as Unoise

from thingdroid_rl.robot import (
    FINGER_TIP_COLLISION_GEOMS,
    FINGER_TIP_SITES,
    THINGDROID_RECOVERY_ROBOT_CFG,
)
from thingdroid_rl.tasks import mdp as td_mdp
from thingdroid_rl.tasks import recovery_mdp

NUM_STEPS_PER_ENV = 24

# Microduck-ported Domain Randomization toggles & ThingDroid-scaled ranges
ENABLE_MASS_INERTIA_DR = True
MASS_INERTIA_RANGE = (0.95, 1.05)  # +/-5% physics-consistent mass + inertia via dr.pseudo_inertia
ENABLE_IMU_ORIENTATION_DR = True
IMU_MISALIGN_MAX_DEG = 5.0  # per-env constant BNO055 mounting error (Actor only)
ENABLE_IMU_DELAY_DR = True
IMU_DELAY_MAX_LAG = 1  # 0..1 control step (+/-20 ms at 50 Hz, Actor only)
IMU_DELAY_UPDATE_PERIOD = 64
ENABLE_ENCODER_BIAS_DR = True
ENCODER_BIAS_RANGE = (-0.015, 0.015)  # +/-0.86 deg per-joint constant bias (Actor only)
ENABLE_COM_CURRICULUM = True
COM_INIT_RANGE = 0.003  # +/-3 mm initial, ramped to +/-8 mm


def make_thingdroid_recovery_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    """Build the ThingDroid 5-finger flat fall-recovery environment config."""
    cfg = make_velocity_env_cfg()

    # --- Sensors ---
    feet_ground_cfg = ContactSensorCfg(
        name="feet_ground_contact",
        primary=ContactMatch(
            mode="geom",
            pattern=r"^(thumb|index|middle|ring|pinky)_tip_collision$",
            entity="robot",
        ),
        secondary=ContactMatch(mode="body", pattern="terrain"),
        fields=("found", "force"),
        reduce="netforce",
        num_slots=1,
        track_air_time=True,
    )

    undesired_ground_cfg = ContactSensorCfg(
        name="palm_ground_contact",
        primary=ContactMatch(
            mode="geom",
            pattern=r"^(palm|(thumb|index|middle|ring|pinky)_[0123])_collision$",
            entity="robot",
        ),
        secondary=ContactMatch(mode="body", pattern="terrain"),
        fields=("found",),
        reduce="none",
        num_slots=1,
    )

    self_collision_cfg = ContactSensorCfg(
        name="self_collision",
        primary=ContactMatch(mode="subtree", pattern="root_body", entity="robot"),
        secondary=ContactMatch(mode="subtree", pattern="root_body", entity="robot"),
        fields=("found",),
        reduce="none",
        num_slots=1,
    )

    foot_height_scan_cfg = TerrainHeightSensorCfg(
        name="foot_height_scan",
        frame=tuple(ObjRef(type="site", name=s, entity="robot") for s in FINGER_TIP_SITES),
        pattern=RingPatternCfg.single_ring(radius=0.010, num_samples=2),
        ray_alignment="yaw",
        max_distance=0.5,
        exclude_parent_body=True,
        include_geom_groups=(0,),
        debug_vis=False,
    )

    # --- Scene & Simulation (condim=3 full-body friction via THINGDROID_RECOVERY_ROBOT_CFG) ---
    cfg.scene.entities = {"robot": THINGDROID_RECOVERY_ROBOT_CFG}
    cfg.scene.sensors = (
        feet_ground_cfg,
        undesired_ground_cfg,
        self_collision_cfg,
        foot_height_scan_cfg,
    )
    cfg.scene.terrain.terrain_type = "plane"
    cfg.scene.terrain.terrain_generator = None
    cfg.viewer.body_name = "root_body"
    cfg.viewer.distance = 0.6

    cfg.sim.nconmax = 160
    cfg.sim.mujoco.timestep = 0.005
    cfg.sim.mujoco.iterations = 20
    cfg.sim.mujoco.ls_iterations = 30
    cfg.decimation = 4  # 50 Hz policy control
    cfg.episode_length_s = 8.0  # 400 steps @ 50 Hz

    # --- Actions (20 DOF joint position offsets from HOME_FRAME; scale=1.5 covers full ROM) ---
    joint_pos_action = cfg.actions["joint_pos"]
    assert isinstance(joint_pos_action, JointPositionActionCfg)
    joint_pos_action.scale = 1.5

    # --- Commands (none: pure fall-recovery task) ---
    cfg.commands.clear()

    # --- Observations (66-dim Actor / 99-dim Critic: exact proprioceptive prefix of walking 71D/104D) ---
    del cfg.observations["actor"].terms["base_lin_vel"]
    del cfg.observations["actor"].terms["height_scan"]
    del cfg.observations["actor"].terms["command"]
    del cfg.observations["critic"].terms["height_scan"]
    del cfg.observations["critic"].terms["command"]

    for grp in ("actor", "critic"):
        for term in ("base_ang_vel", "projected_gravity", "joint_pos", "joint_vel"):
            cfg.observations[grp].terms[term] = deepcopy(cfg.observations[grp].terms[term])

    cfg.observations["actor"].terms["base_ang_vel"].noise = Unoise(n_min=-0.03, n_max=0.03)
    cfg.observations["actor"].terms["projected_gravity"].noise = Unoise(n_min=-0.01, n_max=0.01)
    cfg.observations["actor"].terms["joint_pos"].noise = Unoise(n_min=-0.002, n_max=0.002)
    cfg.observations["actor"].terms["joint_vel"].noise = Unoise(n_min=-0.25, n_max=0.25)

    if ENABLE_IMU_ORIENTATION_DR and not play:
        cfg.observations["actor"].terms["base_ang_vel"].func = td_mdp.base_ang_vel_imu_misaligned
        cfg.observations["actor"].terms["base_ang_vel"].params = {
            "max_angle_deg": IMU_MISALIGN_MAX_DEG,
            "asset_cfg": SceneEntityCfg("robot"),
        }
        cfg.observations["actor"].terms["projected_gravity"].func = (
            td_mdp.projected_gravity_imu_misaligned
        )
        cfg.observations["actor"].terms["projected_gravity"].params = {
            "max_angle_deg": IMU_MISALIGN_MAX_DEG,
            "asset_cfg": SceneEntityCfg("robot"),
        }
    if ENABLE_IMU_DELAY_DR and not play:
        for imu_term in ("base_ang_vel", "projected_gravity"):
            cfg.observations["actor"].terms[imu_term].delay_min_lag = 0
            cfg.observations["actor"].terms[imu_term].delay_max_lag = IMU_DELAY_MAX_LAG
            cfg.observations["actor"].terms[imu_term].delay_update_period = IMU_DELAY_UPDATE_PERIOD

    if ENABLE_ENCODER_BIAS_DR and not play:
        cfg.events["encoder_bias"].params["bias_range"] = ENCODER_BIAS_RANGE
        cfg.observations["actor"].terms["joint_pos"].params["biased"] = True
        cfg.observations["critic"].terms["joint_pos"].params["biased"] = False
    else:
        cfg.events.pop("encoder_bias", None)
        cfg.observations["actor"].terms["joint_pos"].params["biased"] = False
        cfg.observations["critic"].terms["joint_pos"].params["biased"] = False

    cfg.observations["actor"].terms["joint_vel"].delay_min_lag = 1
    cfg.observations["actor"].terms["joint_vel"].delay_max_lag = 1
    cfg.observations["actor"].terms["joint_vel"].delay_update_period = 0

    cfg.observations["critic"].terms["foot_contact_forces"] = ObservationTermCfg(
        func=td_mdp.foot_contact_forces_safe,
        params={"sensor_name": "feet_ground_contact"},
    )
    cfg.observations["critic"].terms["foot_height"] = ObservationTermCfg(
        func=td_mdp.foot_height_safe,
        params={"sensor_name": "foot_height_scan"},
    )
    cfg.observations["critic"].terms["foot_air_time"] = ObservationTermCfg(
        func=td_mdp.foot_air_time_safe,
        params={"sensor_name": "feet_ground_contact"},
    )

    # --- Rewards (CEM DeepMimic ignition + 5-tip planted tremor-free settling) ---
    cfg.rewards.clear()
    cfg.rewards["recovery_ref_tracking"] = RewardTermCfg(
        func=recovery_mdp.recovery_ref_tracking,
        weight=8.0,
        params={"std": 0.45, "seg_steps": 12, "asset_cfg": SceneEntityCfg("robot")},
    )
    cfg.rewards["recovery_orientation"] = RewardTermCfg(
        func=recovery_mdp.recovery_orientation,
        weight=5.0,
        params={"std": 0.65, "asset_cfg": SceneEntityCfg("robot")},
    )
    cfg.rewards["recovery_height"] = RewardTermCfg(
        func=recovery_mdp.recovery_height,
        weight=6.0,
        params={
            "target_height": 0.138,
            "min_height": 0.030,
            "orient_std": 0.85,
            "asset_cfg": SceneEntityCfg("robot"),
        },
    )
    cfg.rewards["recovery_tip_support"] = RewardTermCfg(
        func=recovery_mdp.recovery_tip_support,
        weight=6.0,
        params={
            "feet_sensor_name": "feet_ground_contact",
            "palm_sensor_name": "palm_ground_contact",
            "min_z": 0.055,
            "tip_target_z": 0.0108,
            "tip_prox_std": 0.0035,
            "asset_cfg": SceneEntityCfg("robot"),
        },
    )
    cfg.rewards["recovery_home_pose"] = RewardTermCfg(
        func=recovery_mdp.recovery_home_pose,
        weight=4.0,
        params={
            "std": 0.50,
            "min_z": 0.055,
            "orient_std": 0.75,
            "asset_cfg": SceneEntityCfg("robot"),
        },
    )
    cfg.rewards["recovery_stillness"] = RewardTermCfg(
        func=recovery_mdp.recovery_stillness,
        weight=5.0,
        params={
            "min_z": 0.120,
            "orient_std": 0.45,
            "asset_cfg": SceneEntityCfg("robot"),
        },
    )
    cfg.rewards["recovery_upright_dq_l2"] = RewardTermCfg(
        func=recovery_mdp.recovery_upright_dq_l2,
        weight=-0.02,
        params={
            "start_step": 180,
            "end_step": 230,
            "asset_cfg": SceneEntityCfg("robot"),
        },
    )
    cfg.rewards["recovery_upright_action_rate"] = RewardTermCfg(
        func=recovery_mdp.recovery_upright_action_rate,
        weight=-0.02,
        params={
            "start_step": 180,
            "end_step": 230,
        },
    )
    cfg.rewards["recovery_upright"] = RewardTermCfg(
        func=recovery_mdp.recovery_upright_bonus,
        weight=3.5,
        params={
            "palm_sensor_name": "palm_ground_contact",
            "asset_cfg": SceneEntityCfg("robot"),
        },
    )
    cfg.rewards["recovery_success"] = RewardTermCfg(
        func=recovery_mdp.recovery_success_bonus,
        weight=5.0,
        params={
            "palm_sensor_name": "palm_ground_contact",
            "feet_sensor_name": "feet_ground_contact",
            "min_tips": 5,
            "asset_cfg": SceneEntityCfg("robot"),
        },
    )
    cfg.rewards["action_rate_l2"] = RewardTermCfg(
        func=mdp.action_rate_l2,
        weight=-0.002,
    )
    cfg.rewards["dof_pos_limits"] = RewardTermCfg(
        func=mdp.joint_pos_limits,
        weight=-1.5,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=(r"^joint.*",))},
    )
    cfg.rewards["dof_torques"] = RewardTermCfg(
        func=td_mdp.dof_torques_l2,
        weight=-0.01,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=(r"^joint.*",))},
    )
    cfg.rewards["self_collision"] = RewardTermCfg(
        func=mdp.self_collision_cost,
        weight=-1.0,
        params={"sensor_name": "self_collision"},
    )

    # --- Events & Domain Randomization ---
    cfg.events.pop("reset_base", None)
    cfg.events.pop("reset_robot_joints", None)
    cfg.events.pop("push_robot", None)

    cfg.events["reset_recovery"] = EventTermCfg(
        func=recovery_mdp.reset_recovery_pose,
        mode="reset",
        params={
            "bucket_probs": (0.25, 0.20, 0.20, 0.15, 0.20) if play else (0.35, 0.20, 0.10, 0.15, 0.20),
            "tilt_scale": 1.0 if play else 0.75,
            "joint_noise_scale": 0.60 if play else 0.25,
            "crouch_prob": 0.0,
            "crouch_depth": 0.0,
            "asset_cfg": SceneEntityCfg("robot"),
        },
    )

    cfg.events["foot_friction"].params["asset_cfg"].geom_names = FINGER_TIP_COLLISION_GEOMS
    cfg.events["foot_friction"].params["ranges"] = (0.7, 1.3)

    cfg.events["base_com"].params["asset_cfg"].body_names = ("root_body",)
    com_r = COM_INIT_RANGE if ENABLE_COM_CURRICULUM else 0.008
    cfg.events["base_com"].params["ranges"] = {
        0: (-com_r, com_r),
        1: (-com_r, com_r),
        2: (-com_r, com_r),
    }

    if ENABLE_MASS_INERTIA_DR and not play:
        _mi_lo, _mi_hi = MASS_INERTIA_RANGE
        cfg.events["randomize_mass_inertia"] = EventTermCfg(
            func=dr.pseudo_inertia,
            mode="startup",
            params={
                "asset_cfg": SceneEntityCfg("robot", body_names=("root_body",)),
                # dr.pseudo_inertia scales mass & inertia by exp(2 * alpha) -> convert to log-scale
                "alpha_range": (math.log(_mi_lo) / 2.0, math.log(_mi_hi) / 2.0),
            },
        )

    cfg.events["expand_dof_frictionloss"] = EventTermCfg(
        func=dr.joint_friction,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", joint_names=(r"^joint.*",)),
            "operation": "scale",
            "ranges": (1.0, 1.0),
        },
    )
    cfg.events["expand_dof_damping"] = EventTermCfg(
        func=dr.joint_damping,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", joint_names=(r"^joint.*",)),
            "operation": "scale",
            "ranges": (1.0, 1.0),
        },
    )
    cfg.events["randomize_bam_friction"] = EventTermCfg(
        func=td_mdp.randomize_bam_friction,
        mode="reset",
        params={"asset_cfg": SceneEntityCfg("robot"), "scale_range": (0.9, 1.1)},
    )
    cfg.events["randomize_armature"] = EventTermCfg(
        func=dr.joint_armature,
        mode="reset",
        params={
            "asset_cfg": SceneEntityCfg("robot", joint_names=(r"^joint.*",)),
            "operation": "scale",
            "ranges": (0.9, 1.1),
        },
    )

    # --- Terminations ---
    cfg.terminations.pop("fell_over", None)
    cfg.terminations.pop("out_of_terrain_bounds", None)
    cfg.terminations["nan_state"] = TerminationTermCfg(
        func=td_mdp.nan_state,
        params={"asset_cfg": SceneEntityCfg("robot")},
    )

    # --- Curricula ---
    cfg.curriculum.clear()
    cfg.curriculum["recovery_ref_decay"] = CurriculumTermCfg(
        func=td_mdp.reward_weight,
        params={
            "reward_name": "recovery_ref_tracking",
            "weight_stages": [
                {"step": 0, "weight": 8.0},
                {"step": 250 * NUM_STEPS_PER_ENV, "weight": 5.0},
                {"step": 500 * NUM_STEPS_PER_ENV, "weight": 2.5},
                {"step": 1000 * NUM_STEPS_PER_ENV, "weight": 0.5},
            ],
        },
    )
    cfg.curriculum["recovery_difficulty"] = CurriculumTermCfg(
        func=recovery_mdp.recovery_difficulty_curriculum,
        params={
            "event_name": "reset_recovery",
            "stages": [
                {
                    "step": 0,
                    "bucket_probs": (0.35, 0.20, 0.10, 0.15, 0.20),
                    "tilt_scale": 0.75,
                    "joint_noise_scale": 0.25,
                    "crouch_prob": 0.0,
                    "crouch_depth": 0.0,
                },
                {
                    "step": 300 * NUM_STEPS_PER_ENV,
                    "bucket_probs": (0.25, 0.20, 0.20, 0.15, 0.20),
                    "tilt_scale": 1.00,
                    "joint_noise_scale": 0.50,
                    "crouch_prob": 0.0,
                    "crouch_depth": 0.0,
                },
            ],
        },
    )
    cfg.curriculum["action_rate_weight"] = CurriculumTermCfg(
        func=td_mdp.reward_weight,
        params={
            "reward_name": "action_rate_l2",
            "weight_stages": [
                {"step": 0, "weight": -0.002},
                {"step": 600 * NUM_STEPS_PER_ENV, "weight": -0.006},
                {"step": 1300 * NUM_STEPS_PER_ENV, "weight": -0.010},
            ],
        },
    )
    cfg.curriculum["settle_dq_weight"] = CurriculumTermCfg(
        func=td_mdp.reward_weight,
        params={
            "reward_name": "recovery_upright_dq_l2",
            "weight_stages": [
                {"step": 0, "weight": -0.02},
                {"step": 250 * NUM_STEPS_PER_ENV, "weight": -0.15},
                {"step": 450 * NUM_STEPS_PER_ENV, "weight": -0.35},
            ],
        },
    )
    cfg.curriculum["settle_act_rate_weight"] = CurriculumTermCfg(
        func=td_mdp.reward_weight,
        params={
            "reward_name": "recovery_upright_action_rate",
            "weight_stages": [
                {"step": 0, "weight": -0.02},
                {"step": 250 * NUM_STEPS_PER_ENV, "weight": -0.20},
                {"step": 450 * NUM_STEPS_PER_ENV, "weight": -0.50},
            ],
        },
    )
    if ENABLE_COM_CURRICULUM:
        cfg.curriculum["com_range"] = CurriculumTermCfg(
            func=td_mdp.com_range_curriculum,
            params={
                "event_name": "base_com",
                "range_stages": [
                    {"step": 0, "range": 0.003},
                    {"step": 400 * NUM_STEPS_PER_ENV, "range": 0.005},
                    {"step": 800 * NUM_STEPS_PER_ENV, "range": 0.008},
                ],
            },
        )

    cfg.metrics.clear()

    if play:
        cfg.observations["actor"].enable_corruption = False
        cfg.events.pop("encoder_bias", None)
        cfg.curriculum.clear()

    return cfg


ThingDroidRecoveryRlCfg = RslRlOnPolicyRunnerCfg(
    actor=RslRlModelCfg(
        hidden_dims=(512, 256, 128),
        activation="elu",
        obs_normalization=True,
        distribution_cfg={
            "class_name": "GaussianDistribution",
            "init_std": 0.5,
            "std_type": "scalar",
        },
    ),
    critic=RslRlModelCfg(
        hidden_dims=(512, 256, 128),
        activation="elu",
        obs_normalization=True,
    ),
    algorithm=RslRlPpoAlgorithmCfg(
        value_loss_coef=1.0,
        use_clipped_value_loss=True,
        clip_param=0.2,
        entropy_coef=0.001,
        num_learning_epochs=5,
        num_mini_batches=4,
        learning_rate=1.0e-3,
        schedule="adaptive",
        gamma=0.99,
        lam=0.95,
        desired_kl=0.01,
        max_grad_norm=1.0,
    ),
    experiment_name="thingdroid_recovery",
    logger="tensorboard",
    save_interval=200,
    num_steps_per_env=NUM_STEPS_PER_ENV,
    max_iterations=2000,
)
