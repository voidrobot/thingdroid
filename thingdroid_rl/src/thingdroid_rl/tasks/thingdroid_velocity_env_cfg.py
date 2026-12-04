"""ThingDroid 5-finger flat/rough velocity tracking environment configuration."""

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
from mjlab.sensor import ContactMatch, ContactSensorCfg, ObjRef, RingPatternCfg, TerrainHeightSensorCfg
from mjlab.tasks.velocity import mdp
from mjlab.tasks.velocity.velocity_env_cfg import make_velocity_env_cfg
from mjlab.utils.noise import UniformNoiseCfg as Unoise

from thingdroid_rl.robot import (
    FINGER_TIP_COLLISION_GEOMS,
    FINGER_TIP_SITES,
    THINGDROID_RIGHT_ROBOT_CFG,
)
from thingdroid_rl.tasks import mdp as td_mdp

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
COM_INIT_RANGE = 0.003  # +/-3 mm initial, ramped to +/-8 mm (within +19 mm 4-finger margin)


def make_thingdroid_velocity_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    """Build the ThingDroid 5-finger flat velocity tracking environment config."""
    cfg = make_velocity_env_cfg()

    # --- Sensors (5-finger dedicated) ---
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

    # Fingertip sphere radius is 11 mm -> use a compact 10 mm scan ring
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

    # --- Scene & Simulation ---
    cfg.scene.entities = {"robot": THINGDROID_RIGHT_ROBOT_CFG}
    cfg.scene.sensors = (feet_ground_cfg, undesired_ground_cfg, self_collision_cfg, foot_height_scan_cfg)
    cfg.scene.terrain.terrain_type = "plane"
    cfg.scene.terrain.terrain_generator = None
    cfg.viewer.body_name = "root_body"
    cfg.viewer.distance = 0.6

    # 5-finger simultaneous contacts require larger contact budget than bipedal default (35)
    cfg.sim.nconmax = 120
    cfg.sim.mujoco.timestep = 0.005
    cfg.sim.mujoco.iterations = 20
    cfg.sim.mujoco.ls_iterations = 30
    cfg.decimation = 4  # 50 Hz policy control
    cfg.episode_length_s = 20.0

    # --- Actions (20 DOF joint position offsets from HOME_FRAME) ---
    joint_pos_action = cfg.actions["joint_pos"]
    assert isinstance(joint_pos_action, JointPositionActionCfg)
    joint_pos_action.scale = 0.5

    # --- Commands (Differential Drive on root_body == IMU frame: vx=0, +Y forward, +/-Z turn, Curve) ---
    # Training starts at Stage 1 (+Y 85% / Stand 15%) and expands via diff_drive_commands curriculum.
    # Play mode defaults to full Stage 3 Differential Drive mix.
    cfg.commands["twist"] = td_mdp.AxisAlignedVelocityCommandCfg(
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
        turn_prob=0.0,
        forward_speed_range=(0.05, 0.18),
        backward_speed_range=(0.0, 0.0),
        crab_pos_speed_range=(0.0, 0.0),
        crab_neg_speed_range=(0.0, 0.0),
        turn_pos_speed_range=(0.30, 0.70),
        turn_neg_speed_range=(0.20, 0.50),
        curve_speed_range=(0.05, 0.14),
        curve_yaw_range=(0.20, 0.45),
        turn_speed_range=(0.30, 0.70),
        ranges=td_mdp.AxisAlignedVelocityCommandCfg.Ranges(
            lin_vel_x=(0.0, 0.0),
            lin_vel_y=(0.0, 0.18),
            ang_vel_z=(-0.70, 0.70),
        ),
    )

    # --- Observations (69-dim Actor: ang_vel 3 + gravity 3 + jpos 20 + jvel 20 + act 20 + cmd 3) ---
    del cfg.observations["actor"].terms["base_lin_vel"]
    del cfg.observations["actor"].terms["height_scan"]
    del cfg.observations["critic"].terms["height_scan"]

    # Deepcopy both actor and critic terms before mutating params/noise/delay (prevents shared-dict leaks)
    for grp in ("actor", "critic"):
        for term in ("base_ang_vel", "projected_gravity", "joint_pos", "joint_vel"):
            cfg.observations[grp].terms[term] = deepcopy(cfg.observations[grp].terms[term])

    cfg.observations["actor"].terms["base_ang_vel"].noise = Unoise(n_min=-0.03, n_max=0.03)
    cfg.observations["actor"].terms["projected_gravity"].noise = Unoise(n_min=-0.01, n_max=0.01)
    cfg.observations["actor"].terms["joint_pos"].noise = Unoise(n_min=-0.002, n_max=0.002)
    cfg.observations["actor"].terms["joint_vel"].noise = Unoise(n_min=-0.25, n_max=0.25)

    # Actor-only IMU mounting-misalignment DR & IMU observation delay (disabled in play mode)
    if ENABLE_IMU_ORIENTATION_DR and not play:
        cfg.observations["actor"].terms["base_ang_vel"].func = td_mdp.base_ang_vel_imu_misaligned
        cfg.observations["actor"].terms["base_ang_vel"].params = {
            "max_angle_deg": IMU_MISALIGN_MAX_DEG,
            "asset_cfg": SceneEntityCfg("robot"),
        }
        cfg.observations["actor"].terms["projected_gravity"].func = td_mdp.projected_gravity_imu_misaligned
        cfg.observations["actor"].terms["projected_gravity"].params = {
            "max_angle_deg": IMU_MISALIGN_MAX_DEG,
            "asset_cfg": SceneEntityCfg("robot"),
        }
    if ENABLE_IMU_DELAY_DR and not play:
        for imu_term in ("base_ang_vel", "projected_gravity"):
            cfg.observations["actor"].terms[imu_term].delay_min_lag = 0
            cfg.observations["actor"].terms[imu_term].delay_max_lag = IMU_DELAY_MAX_LAG
            cfg.observations["actor"].terms[imu_term].delay_update_period = IMU_DELAY_UPDATE_PERIOD

    # Actor-only encoder bias DR (critic always receives unbiased true joint positions)
    if ENABLE_ENCODER_BIAS_DR and not play:
        cfg.events["encoder_bias"].params["bias_range"] = ENCODER_BIAS_RANGE
        cfg.observations["actor"].terms["joint_pos"].params["biased"] = True
        cfg.observations["critic"].terms["joint_pos"].params["biased"] = False
    else:
        cfg.events.pop("encoder_bias", None)
        cfg.observations["actor"].terms["joint_pos"].params["biased"] = False
        cfg.observations["critic"].terms["joint_pos"].params["biased"] = False

    # 1-step lag on joint velocity matching Dynamixel moving-average present velocity
    cfg.observations["actor"].terms["joint_vel"].delay_min_lag = 1
    cfg.observations["actor"].terms["joint_vel"].delay_max_lag = 1
    cfg.observations["actor"].terms["joint_vel"].delay_update_period = 0

    # Phase-conditioned 5-finger wave gait clock observation (+2 dims -> 71 actor / 104 critic)
    gait_freq = 1.2
    gait_duty = 0.78
    gait_offsets = (0.0, 0.2, 0.4, 0.6, 0.8)  # 4-finger stance + 1-finger swing wave gait
    cfg.observations["actor"].terms["gait_phase"] = ObservationTermCfg(
        func=td_mdp.gait_phase_obs,
        params={"command_name": "twist", "frequency": gait_freq},
    )
    cfg.observations["critic"].terms["gait_phase"] = ObservationTermCfg(
        func=td_mdp.gait_phase_obs,
        params={"command_name": "twist", "frequency": gait_freq},
    )

    # Critic privileged sensor terms wrapped with NaN sanitizer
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

    # --- Rewards (anti-statue 5-finger participation & yaw-precision recipe) ---
    cfg.rewards["track_linear_velocity"].weight = 3.0
    cfg.rewards["track_linear_velocity"].params["std"] = 0.12
    cfg.rewards["track_angular_velocity"].weight = 2.0
    cfg.rewards["track_angular_velocity"].params["std"] = 0.25

    cfg.rewards["vel_progress"] = RewardTermCfg(
        func=td_mdp.vel_progress,
        weight=15.0,
        params={"command_name": "twist", "asset_cfg": SceneEntityCfg("robot")},
    )
    cfg.rewards["ang_progress"] = RewardTermCfg(
        func=td_mdp.ang_progress,
        weight=6.0,
        params={"command_name": "twist", "asset_cfg": SceneEntityCfg("robot")},
    )
    cfg.rewards["stillness"] = RewardTermCfg(
        func=td_mdp.stillness_penalty,
        weight=-3.0,
        params={
            "command_name": "twist",
            "ang_vel_thresh": 0.15,
            "asset_cfg": SceneEntityCfg("robot"),
        },
    )

    # Allow natural roll/pitch weight-shifting for asymmetric 5-finger gait (fell_over=60 deg guards flip)
    cfg.rewards["upright"].weight = 0.0
    cfg.rewards["upright"].params["asset_cfg"] = SceneEntityCfg("robot", body_names=("root_body",))
    cfg.rewards["upright"].params["std"] = math.sqrt(0.15)

    std_standing = {r"^joint.*": 0.12}
    std_walking = {r"^joint.*": 0.65}
    cfg.rewards["pose"].weight = 0.15
    cfg.rewards["pose"].params["std_standing"] = std_standing
    cfg.rewards["pose"].params["std_walking"] = std_walking
    cfg.rewards["pose"].params["std_running"] = std_walking
    cfg.rewards["pose"].params["walking_threshold"] = 0.02
    cfg.rewards["pose"].params["asset_cfg"] = SceneEntityCfg("robot", joint_names=(r"^joint.*",))

    cfg.rewards["body_ang_vel"].weight = 0.0
    cfg.rewards["body_ang_vel"].params["asset_cfg"] = SceneEntityCfg("robot", body_names=("root_body",))
    cfg.rewards["angular_momentum"].weight = 0.0

    # Phase-conditioned overlapping 3-2 tripod gait rewards (replaces unphased air_time/clearance)
    cfg.rewards["air_time"] = RewardTermCfg(
        func=td_mdp.feet_air_time_mean,
        weight=0.0,
        params={
            "sensor_name": "feet_ground_contact",
            "threshold_min": 0.06,
            "threshold_max": 0.25,
            "command_name": "twist",
            "command_threshold": 0.02,
        },
    )
    cfg.rewards["gait_contact_match"] = RewardTermCfg(
        func=td_mdp.gait_contact_match,
        weight=1.5,
        params={
            "sensor_name": "feet_ground_contact",
            "command_name": "twist",
            "frequency": gait_freq,
            "duty_factor": gait_duty,
            "phase_offsets": gait_offsets,
        },
    )
    cfg.rewards["gait_swing_height"] = RewardTermCfg(
        func=td_mdp.gait_swing_height,
        weight=2.5,
        params={
            "command_name": "twist",
            "frequency": gait_freq,
            "duty_factor": gait_duty,
            "phase_offsets": gait_offsets,
            "target_height": 0.026,
            "tip_radius": 0.011,
            "std": 0.010,
            "asset_cfg": SceneEntityCfg("robot", site_names=FINGER_TIP_SITES),
        },
    )
    cfg.rewards["ref_gait_tracking"] = RewardTermCfg(
        func=td_mdp.ref_gait_tracking,
        weight=3.0,
        params={
            "command_name": "twist",
            "frequency": gait_freq,
            "stride_y": 0.024,
            "lift_height": 0.025,
            "std": 0.28,
            "asset_cfg": SceneEntityCfg("robot", joint_names=(r"^joint[1-4].*",)),
        },
    )
    cfg.rewards["ref_thumb_tracking"] = RewardTermCfg(
        func=td_mdp.ref_gait_tracking,
        weight=6.0,
        params={
            "command_name": "twist",
            "frequency": gait_freq,
            "stride_y": 0.024,
            "lift_height": 0.025,
            "std": 0.22,
            "asset_cfg": SceneEntityCfg("robot", joint_names=(r"^joint0.*",)),
        },
    )
    cfg.rewards["thumb_swing_height"] = RewardTermCfg(
        func=td_mdp.gait_swing_height,
        weight=3.0,
        params={
            "command_name": "twist",
            "frequency": gait_freq,
            "duty_factor": gait_duty,
            "phase_offsets": (0.0,),
            "target_height": 0.030,
            "tip_radius": 0.011,
            "std": 0.010,
            "asset_cfg": SceneEntityCfg("robot", site_names=("thumb_tip",)),
        },
    )

    # Disable unphased clearance/swing terms (superseded by gait_swing_height)
    cfg.rewards["foot_clearance"].weight = 0.0
    cfg.rewards["foot_clearance"].params["target_height"] = 0.020
    cfg.rewards["foot_clearance"].params["command_threshold"] = 0.02
    cfg.rewards["foot_clearance"].params["asset_cfg"] = SceneEntityCfg("robot", site_names=FINGER_TIP_SITES)

    cfg.rewards["foot_swing_height"].weight = 0.0
    cfg.rewards["foot_swing_height"].params["target_height"] = 0.020
    cfg.rewards["foot_swing_height"].params["command_threshold"] = 0.02

    cfg.rewards["foot_slip"].weight = -1.0
    cfg.rewards["foot_slip"].params["command_threshold"] = 0.02
    cfg.rewards["foot_slip"].params["asset_cfg"] = SceneEntityCfg("robot", site_names=FINGER_TIP_SITES)

    cfg.rewards["soft_landing"].weight = -1e-4
    cfg.rewards["soft_landing"].params["command_threshold"] = 0.02

    cfg.rewards["dof_pos_limits"].weight = -1.5
    cfg.rewards["action_rate_l2"].weight = -0.001

    # Additional 5-finger stability & safety terms
    cfg.rewards["base_height"] = RewardTermCfg(
        func=td_mdp.base_height_l2,
        weight=-22.0,
        params={"target_height": 0.140, "asset_cfg": SceneEntityCfg("robot")},
    )
    cfg.rewards["palm_contact"] = RewardTermCfg(
        func=td_mdp.undesired_contacts,
        weight=-8.0,
        params={"sensor_name": "palm_ground_contact"},
    )
    cfg.rewards["non_tip_clearance"] = RewardTermCfg(
        func=td_mdp.non_tip_clearance_penalty,
        weight=-20.0,
        params={
            "min_z": 0.022,
            "asset_cfg": SceneEntityCfg(
                "robot", body_names=(r"^(thumb|index|middle|ring|pinky)_[123]$",)
            ),
        },
    )
    cfg.rewards["long_air_time"] = RewardTermCfg(
        func=td_mdp.long_air_time_penalty,
        weight=0.0,
        params={
            "sensor_name": "feet_ground_contact",
            "max_air_time": 0.45,
            "command_name": "twist",
        },
    )
    cfg.rewards["long_contact_time"] = RewardTermCfg(
        func=td_mdp.long_contact_time_penalty,
        weight=0.0,
        params={
            "sensor_name": "feet_ground_contact",
            "max_contact_time": 0.55,
            "command_name": "twist",
        },
    )
    cfg.rewards["yaw_drift"] = RewardTermCfg(
        func=td_mdp.yaw_drift_penalty,
        weight=-1.0,
        params={"command_name": "twist", "asset_cfg": SceneEntityCfg("robot")},
    )
    cfg.rewards["self_collision"] = RewardTermCfg(
        func=td_mdp.self_collision_penalty,
        weight=-1.0,
        params={"sensor_name": "self_collision"},
    )
    cfg.rewards["dof_torques"] = RewardTermCfg(
        func=td_mdp.dof_torques_l2,
        weight=-0.02,
        params={"asset_cfg": SceneEntityCfg("robot")},
    )

    # --- Events & Domain Randomization (conservative Stage 1 bootstrap ranges) ---
    cfg.events["reset_base"].params["pose_range"] = {
        "x": (-0.2, 0.2),
        "y": (-0.2, 0.2),
        "z": (0.0, 0.005),
        "yaw": (-math.pi, math.pi),
    }
    cfg.events["reset_robot_joints"].params["position_range"] = (-0.05, 0.05)
    cfg.events["foot_friction"].params["asset_cfg"] = SceneEntityCfg(
        "robot", geom_names=FINGER_TIP_COLLISION_GEOMS
    )
    cfg.events["foot_friction"].params["ranges"] = (0.7, 1.2)
    cfg.events["base_com"].params["asset_cfg"] = SceneEntityCfg("robot", body_names=("root_body",))
    cfg.events["base_com"].params["ranges"] = {
        0: (-COM_INIT_RANGE, COM_INIT_RANGE),
        1: (-COM_INIT_RANGE, COM_INIT_RANGE),
        2: (-COM_INIT_RANGE, COM_INIT_RANGE),
    }
    if ENABLE_MASS_INERTIA_DR:
        _mi_lo, _mi_hi = MASS_INERTIA_RANGE
        cfg.events["randomize_mass_inertia"] = EventTermCfg(
            func=dr.pseudo_inertia,
            mode="startup",
            params={
                "asset_cfg": SceneEntityCfg("robot", body_names=("root_body",)),
                "alpha_range": (math.log(_mi_lo) / 2.0, math.log(_mi_hi) / 2.0),
            },
        )
    cfg.events["push_robot"].interval_range_s = (4.0, 8.0)
    cfg.events["push_robot"].params["velocity_range"] = {
        "x": (-0.15, 0.15),
        "y": (-0.15, 0.15),
        "z": (-0.05, 0.05),
        "roll": (-0.15, 0.15),
        "pitch": (-0.15, 0.15),
        "yaw": (-0.25, 0.25),
    }
    # Expand dof_frictionloss and dof_damping per world so BamActuator can write per-env friction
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
    cfg.terminations["fell_over"].params["limit_angle"] = math.radians(60.0)
    cfg.terminations["min_height"] = TerminationTermCfg(
        func=td_mdp.min_base_height,
        params={"min_height": 0.085, "asset_cfg": SceneEntityCfg("robot")},
    )
    cfg.terminations["nan_state"] = TerminationTermCfg(
        func=td_mdp.nan_state,
        params={"asset_cfg": SceneEntityCfg("robot")},
    )

    # --- Curricula ---
    cfg.curriculum.pop("terrain_levels", None)
    cfg.curriculum.pop("command_vel", None)
    cfg.curriculum["action_rate_weight"] = CurriculumTermCfg(
        func=td_mdp.reward_weight,
        params={
            "reward_name": "action_rate_l2",
            "weight_stages": [
                {"step": 0, "weight": -0.001},
                {"step": 400 * NUM_STEPS_PER_ENV, "weight": -0.02},
                {"step": 800 * NUM_STEPS_PER_ENV, "weight": -0.08},
                {"step": 1200 * NUM_STEPS_PER_ENV, "weight": -0.20},
            ],
        },
    )
    cfg.curriculum["diff_drive_commands"] = CurriculumTermCfg(
        func=td_mdp.diff_drive_command_curriculum,
        params={
            "command_name": "twist",
            "stages": [
                {
                    "step": 0,
                    "forward_prob": 0.85,
                    "turn_pos_prob": 0.0,
                    "turn_neg_prob": 0.0,
                    "curve_prob": 0.0,
                    "resampling_time_range": (8.0, 12.0),
                },
                {
                    "step": 600 * NUM_STEPS_PER_ENV,
                    "forward_prob": 0.45,
                    "turn_pos_prob": 0.20,
                    "turn_neg_prob": 0.20,
                    "curve_prob": 0.0,
                    "resampling_time_range": (8.0, 12.0),
                },
                {
                    "step": 1300 * NUM_STEPS_PER_ENV,
                    "forward_prob": 0.30,
                    "turn_pos_prob": 0.15,
                    "turn_neg_prob": 0.15,
                    "curve_prob": 0.30,
                    "resampling_time_range": (5.0, 9.0),
                },
            ],
        },
    )
    cfg.curriculum["ref_gait_decay"] = CurriculumTermCfg(
        func=td_mdp.reward_weight,
        params={
            "reward_name": "ref_gait_tracking",
            "weight_stages": [
                {"step": 0, "weight": 3.0},
                {"step": 600 * NUM_STEPS_PER_ENV, "weight": 1.8},
                {"step": 1300 * NUM_STEPS_PER_ENV, "weight": 1.05},
            ],
        },
    )
    cfg.curriculum["ref_thumb_decay"] = CurriculumTermCfg(
        func=td_mdp.reward_weight,
        params={
            "reward_name": "ref_thumb_tracking",
            "weight_stages": [
                {"step": 0, "weight": 6.0},
                {"step": 600 * NUM_STEPS_PER_ENV, "weight": 3.6},
                {"step": 1300 * NUM_STEPS_PER_ENV, "weight": 2.1},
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

    if play:
        cfg.observations["actor"].enable_corruption = False
        cfg.events.pop("push_robot", None)
        cfg.events.pop("encoder_bias", None)

    return cfg


ThingDroidRlCfg = RslRlOnPolicyRunnerCfg(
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
        entropy_coef=0.01,
        num_learning_epochs=5,
        num_mini_batches=4,
        learning_rate=1.0e-3,
        schedule="adaptive",
        gamma=0.99,
        lam=0.95,
        desired_kl=0.01,
        max_grad_norm=1.0,
    ),
    logger="tensorboard",
    experiment_name="thingdroid_velocity",
    run_name="flat",
    save_interval=100,
    num_steps_per_env=NUM_STEPS_PER_ENV,
    max_iterations=2000,
)
