"""Shared base environment config, sensors, DR, and PPO runner template for ThingDroid."""

from __future__ import annotations

import math
from dataclasses import dataclass

from mjlab.entity import EntityCfg
from mjlab.envs import ManagerBasedRlEnvCfg, mdp
from mjlab.envs.mdp import dr
from mjlab.envs.mdp.actions import JointPositionActionCfg
from mjlab.managers.curriculum_manager import CurriculumTermCfg
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.observation_manager import ObservationGroupCfg, ObservationTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.managers.termination_manager import TerminationTermCfg
from mjlab.rl import (
    RslRlModelCfg,
    RslRlOnPolicyRunnerCfg,
    RslRlPpoAlgorithmCfg,
)
from mjlab.scene import SceneCfg
from mjlab.sensor import (
    ContactMatch,
    ContactSensorCfg,
    ObjRef,
    RingPatternCfg,
    TerrainHeightSensorCfg,
)
from mjlab.sim import MujocoCfg, SimulationCfg
from mjlab.tasks.velocity import mdp as velocity_mdp
from mjlab.terrains import TerrainEntityCfg
from mjlab.utils.noise import UniformNoiseCfg as Unoise
from mjlab.viewer import ViewerConfig

from thingdroid_rl.robot import (
    ALL_JOINTS_PATTERN,
    FINGER_TIP_COLLISION_GEOMS,
    FINGER_TIP_COLLISION_PATTERN,
    FINGER_TIP_SITES,
    PALM_PHALANX_COLLISION_PATTERN,
    ROOT_BODY_NAME,
)
from thingdroid_rl.tasks.common.curricula import ComRangeStage, com_range_curriculum
from thingdroid_rl.tasks.common.events import (
    randomize_bam_current_limit,
    randomize_bam_friction,
    randomize_bam_gains,
)
from thingdroid_rl.tasks.common.observations import (
    base_ang_vel_imu_misaligned,
    foot_air_time_safe,
    foot_contact_forces_safe,
    foot_height_safe,
    projected_gravity_imu_misaligned,
)
from thingdroid_rl.tasks.common.terminations import nan_state

NUM_STEPS_PER_ENV = 24


@dataclass(frozen=True)
class DomainRandomizationCfg:
    """Domain randomization toggles and bounds shared across ThingDroid tasks."""

    enable_imu_orientation: bool = True
    enable_imu_delay: bool = True
    enable_encoder_bias: bool = True
    enable_mass_inertia: bool = True
    enable_com_curriculum: bool = True
    imu_misalign_max_deg: float = 5.0
    imu_delay_max_lag: int = 1
    imu_delay_update_period: int = 200
    encoder_bias_range: tuple[float, float] = (-0.015, 0.015)
    mass_inertia_range: tuple[float, float] = (0.80, 1.15)
    com_init_range: float = 0.003
    com_fixed_range: float = 0.014
    foot_friction_range: tuple[float, float] = (0.6, 2.2)
    bam_friction_scale_range: tuple[float, float] = (0.45, 2.80)
    armature_scale_range: tuple[float, float] = (0.50, 1.50)
    bam_kp_scale_range: tuple[float, float] = (0.75, 1.25)
    bam_kd_scale_range: tuple[float, float] = (0.70, 1.30)
    bam_current_limit_scale_range: tuple[float, float] = (0.70, 1.15)


def make_thingdroid_sensors() -> tuple[ContactSensorCfg | TerrainHeightSensorCfg, ...]:
    """Build the 4 canonical 5-finger ThingDroid contact and height sensors."""
    feet_ground_cfg = ContactSensorCfg(
        name="feet_ground_contact",
        primary=ContactMatch(
            mode="geom",
            pattern=FINGER_TIP_COLLISION_PATTERN,
            entity="robot",
        ),
        secondary=ContactMatch(mode="body", pattern="terrain"),
        fields=("found", "force"),
        reduce="netforce",
        num_slots=1,
        track_air_time=True,
    )

    palm_ground_cfg = ContactSensorCfg(
        name="palm_ground_contact",
        primary=ContactMatch(
            mode="geom",
            pattern=PALM_PHALANX_COLLISION_PATTERN,
            entity="robot",
        ),
        secondary=ContactMatch(mode="body", pattern="terrain"),
        fields=("found",),
        reduce="netforce",
        num_slots=1,
    )

    self_collision_cfg = ContactSensorCfg(
        name="self_collision",
        primary=ContactMatch(mode="subtree", pattern=ROOT_BODY_NAME, entity="robot"),
        secondary=ContactMatch(mode="subtree", pattern=ROOT_BODY_NAME, entity="robot"),
        fields=("found",),
        reduce="netforce",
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
    return (feet_ground_cfg, palm_ground_cfg, self_collision_cfg, foot_height_scan_cfg)


def make_thingdroid_base_env_cfg(
    *,
    robot_cfg: EntityCfg,
    action_scale: float,
    episode_length_s: float,
    dr_cfg: DomainRandomizationCfg = DomainRandomizationCfg(),
    play: bool = False,
) -> ManagerBasedRlEnvCfg:
    """Construct the additive base ManagerBasedRlEnvCfg shared by all ThingDroid tasks.

    Contract:
    - Actor starts with the exact 66D proprioceptive prefix:
      `base_ang_vel(3), projected_gravity(3), joint_pos(20), joint_vel(20), actions(20)`.
    - Critic starts with the exact 99D privileged observation:
      `base_lin_vel(3)` + 66D proprioception + `foot_height(5), foot_air_time(5),
      foot_contact(5), foot_contact_forces(15)`.
    - When `play=True`, all physics/sensor/actuator DR and curricula are disabled so
      evaluation runs deterministically at nominal `1.2072 kg` mass.
    """
    use_imu_dr = dr_cfg.enable_imu_orientation and not play
    use_imu_delay = dr_cfg.enable_imu_delay and not play
    use_encoder_bias = dr_cfg.enable_encoder_bias and not play

    actor_terms: dict[str, ObservationTermCfg] = {
        "base_ang_vel": ObservationTermCfg(
            func=base_ang_vel_imu_misaligned if use_imu_dr else mdp.builtin_sensor,
            params=(
                {"max_angle_deg": dr_cfg.imu_misalign_max_deg, "asset_cfg": SceneEntityCfg("robot")}
                if use_imu_dr
                else {"sensor_name": "robot/imu_ang_vel"}
            ),
            noise=Unoise(n_min=-0.03, n_max=0.03),
            delay_min_lag=0,
            delay_max_lag=dr_cfg.imu_delay_max_lag if use_imu_delay else 0,
            delay_update_period=dr_cfg.imu_delay_update_period if use_imu_delay else 0,
        ),
        "projected_gravity": ObservationTermCfg(
            func=projected_gravity_imu_misaligned if use_imu_dr else mdp.projected_gravity,
            params=(
                {"max_angle_deg": dr_cfg.imu_misalign_max_deg, "asset_cfg": SceneEntityCfg("robot")}
                if use_imu_dr
                else {}
            ),
            noise=Unoise(n_min=-0.01, n_max=0.01),
            delay_min_lag=0,
            delay_max_lag=dr_cfg.imu_delay_max_lag if use_imu_delay else 0,
            delay_update_period=dr_cfg.imu_delay_update_period if use_imu_delay else 0,
        ),
        "joint_pos": ObservationTermCfg(
            func=mdp.joint_pos_rel,
            params={"biased": use_encoder_bias},
            noise=Unoise(n_min=-0.002, n_max=0.002),
        ),
        "joint_vel": ObservationTermCfg(
            func=mdp.joint_vel_rel,
            noise=Unoise(n_min=-0.25, n_max=0.25),
            # 1-step lag matching Dynamixel moving-average present velocity
            delay_min_lag=1,
            delay_max_lag=1,
            delay_update_period=0,
        ),
        "actions": ObservationTermCfg(func=mdp.last_action),
    }

    critic_terms: dict[str, ObservationTermCfg] = {
        "base_lin_vel": ObservationTermCfg(
            func=mdp.builtin_sensor,
            params={"sensor_name": "robot/imu_lin_vel"},
        ),
        "base_ang_vel": ObservationTermCfg(
            func=mdp.builtin_sensor,
            params={"sensor_name": "robot/imu_ang_vel"},
        ),
        "projected_gravity": ObservationTermCfg(func=mdp.projected_gravity),
        "joint_pos": ObservationTermCfg(
            func=mdp.joint_pos_rel,
            params={"biased": False},
        ),
        "joint_vel": ObservationTermCfg(func=mdp.joint_vel_rel),
        "actions": ObservationTermCfg(func=mdp.last_action),
        "foot_height": ObservationTermCfg(
            func=foot_height_safe,
            params={"sensor_name": "foot_height_scan"},
        ),
        "foot_air_time": ObservationTermCfg(
            func=foot_air_time_safe,
            params={"sensor_name": "feet_ground_contact"},
        ),
        "foot_contact": ObservationTermCfg(
            func=velocity_mdp.foot_contact,
            params={"sensor_name": "feet_ground_contact"},
        ),
        "foot_contact_forces": ObservationTermCfg(
            func=foot_contact_forces_safe,
            params={"sensor_name": "feet_ground_contact"},
        ),
    }

    events: dict[str, EventTermCfg] = {
        # Expand dof_frictionloss and dof_damping per world so BamActuator writes per-env friction.
        "expand_dof_frictionloss": EventTermCfg(
            func=dr.joint_friction,
            mode="startup",
            params={
                "asset_cfg": SceneEntityCfg("robot", joint_names=(ALL_JOINTS_PATTERN,)),
                "operation": "scale",
                "ranges": (1.0, 1.0),
            },
        ),
        "expand_dof_damping": EventTermCfg(
            func=dr.joint_damping,
            mode="startup",
            params={
                "asset_cfg": SceneEntityCfg("robot", joint_names=(ALL_JOINTS_PATTERN,)),
                "operation": "scale",
                "ranges": (1.0, 1.0),
            },
        ),
    }

    curricula: dict[str, CurriculumTermCfg] = {}

    if not play:
        events["foot_friction"] = EventTermCfg(
            func=dr.geom_friction,
            mode="startup",
            params={
                "asset_cfg": SceneEntityCfg("robot", geom_names=FINGER_TIP_COLLISION_GEOMS),
                "operation": "abs",
                "ranges": dr_cfg.foot_friction_range,
                "shared_random": True,
            },
        )
        if use_encoder_bias:
            events["encoder_bias"] = EventTermCfg(
                func=dr.encoder_bias,
                mode="startup",
                params={
                    "asset_cfg": SceneEntityCfg("robot"),
                    "bias_range": dr_cfg.encoder_bias_range,
                },
            )
        if dr_cfg.enable_mass_inertia:
            mi_lo, mi_hi = dr_cfg.mass_inertia_range
            events["randomize_mass_inertia"] = EventTermCfg(
                func=dr.pseudo_inertia,
                mode="startup",
                params={
                    "asset_cfg": SceneEntityCfg("robot", body_names=(ROOT_BODY_NAME,)),
                    # dr.pseudo_inertia scales mass & inertia by exp(2 * alpha)
                    "alpha_range": (math.log(mi_lo) / 2.0, math.log(mi_hi) / 2.0),
                },
            )
        # mode="reset" ensures (1) startup dr.pseudo_inertia never wipes base_com,
        # and (2) com_range_curriculum updates take effect on subsequent resets.
        com_r = dr_cfg.com_init_range if dr_cfg.enable_com_curriculum else dr_cfg.com_fixed_range
        events["base_com"] = EventTermCfg(
            func=dr.body_com_offset,
            mode="reset",
            params={
                "asset_cfg": SceneEntityCfg("robot", body_names=(ROOT_BODY_NAME,)),
                "operation": "add",
                "ranges": {0: (-com_r, com_r), 1: (-com_r, com_r), 2: (-com_r, com_r)},
            },
        )
        events["randomize_bam_friction"] = EventTermCfg(
            func=randomize_bam_friction,
            mode="reset",
            params={
                "asset_cfg": SceneEntityCfg("robot"),
                "scale_range": dr_cfg.bam_friction_scale_range,
            },
        )
        events["randomize_bam_gains"] = EventTermCfg(
            func=randomize_bam_gains,
            mode="reset",
            params={
                "asset_cfg": SceneEntityCfg("robot"),
                "kp_scale_range": dr_cfg.bam_kp_scale_range,
                "kd_scale_range": dr_cfg.bam_kd_scale_range,
            },
        )
        events["randomize_bam_current_limit"] = EventTermCfg(
            func=randomize_bam_current_limit,
            mode="reset",
            params={
                "asset_cfg": SceneEntityCfg("robot"),
                "scale_range": dr_cfg.bam_current_limit_scale_range,
            },
        )
        events["randomize_armature"] = EventTermCfg(
            func=dr.joint_armature,
            mode="reset",
            params={
                "asset_cfg": SceneEntityCfg("robot", joint_names=(ALL_JOINTS_PATTERN,)),
                "operation": "scale",
                "ranges": dr_cfg.armature_scale_range,
            },
        )
        if dr_cfg.enable_com_curriculum:
            curricula["com_range"] = CurriculumTermCfg(
                func=com_range_curriculum,
                params={
                    "event_name": "base_com",
                    "range_stages": (
                        ComRangeStage(step=0, range=0.003),
                        ComRangeStage(step=400 * NUM_STEPS_PER_ENV, range=0.006),
                        ComRangeStage(step=800 * NUM_STEPS_PER_ENV, range=0.010),
                        ComRangeStage(step=1200 * NUM_STEPS_PER_ENV, range=0.014),
                    ),
                },
            )

    return ManagerBasedRlEnvCfg(
        decimation=4,  # 50 Hz policy control
        episode_length_s=episode_length_s,
        scene=SceneCfg(
            num_envs=1 if play else 2048,
            env_spacing=1.5,
            terrain=TerrainEntityCfg(terrain_type="plane", terrain_generator=None),
            entities={"robot": robot_cfg},
            sensors=make_thingdroid_sensors(),
        ),
        sim=SimulationCfg(
            nconmax=120,
            njmax=1500,
            mujoco=MujocoCfg(
                timestep=0.005,
                iterations=20,
                ls_iterations=30,
            ),
        ),
        viewer=ViewerConfig(
            body_name=ROOT_BODY_NAME,
            distance=0.6,
        ),
        actions={
            "joint_pos": JointPositionActionCfg(
                entity_name="robot",
                actuator_names=(ALL_JOINTS_PATTERN,),
                scale=action_scale,
                use_default_offset=True,
            ),
        },
        observations={
            "actor": ObservationGroupCfg(
                terms=actor_terms,
                concatenate_terms=True,
                enable_corruption=not play,
            ),
            "critic": ObservationGroupCfg(
                terms=critic_terms,
                concatenate_terms=True,
                enable_corruption=False,
            ),
        },
        events=events,
        rewards={},
        terminations={
            "time_out": TerminationTermCfg(func=mdp.time_out, time_out=True),
            "nan_state": TerminationTermCfg(
                func=nan_state,
                params={"asset_cfg": SceneEntityCfg("robot")},
            ),
        },
        curriculum=curricula,
        commands={},
        metrics={},
    )


def make_thingdroid_rl_cfg(
    *,
    experiment_name: str,
    entropy_coef: float = 0.005,
    max_iterations: int = 2000,
    save_interval: int = 200,
    logger: str = "tensorboard",
) -> RslRlOnPolicyRunnerCfg:
    """Create the shared PPO actor-critic runner configuration for ThingDroid tasks."""
    return RslRlOnPolicyRunnerCfg(
        actor=RslRlModelCfg(
            hidden_dims=(512, 256, 128),
            activation="elu",
            obs_normalization=True,
            distribution_cfg={
                "class_name": "GaussianDistribution",
                "init_std": 1.0,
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
            entropy_coef=entropy_coef,
            num_learning_epochs=5,
            num_mini_batches=4,
            learning_rate=1.0e-3,
            schedule="adaptive",
            gamma=0.99,
            lam=0.95,
            desired_kl=0.01,
            max_grad_norm=1.0,
        ),
        experiment_name=experiment_name,
        logger=logger,
        save_interval=save_interval,
        num_steps_per_env=NUM_STEPS_PER_ENV,
        max_iterations=max_iterations,
    )
