"""Shared curricula, observations, events, rewards, terminations, and base env config."""

from thingdroid_rl.tasks.common.curricula import (
    ComRangeStage,
    RewardWeightStage,
    com_range_curriculum,
    resolve_stage,
    reward_weight,
)
from thingdroid_rl.tasks.common.env_cfg import (
    NUM_STEPS_PER_ENV,
    DomainRandomizationCfg,
    make_thingdroid_base_env_cfg,
    make_thingdroid_rl_cfg,
    make_thingdroid_sensors,
)
from thingdroid_rl.tasks.common.events import (
    randomize_bam_friction,
    reset_root_state_world_yaw,
)
from thingdroid_rl.tasks.common.observations import (
    base_ang_vel_imu_misaligned,
    foot_air_time_safe,
    foot_contact_forces_safe,
    foot_height_safe,
    projected_gravity_imu_misaligned,
)
from thingdroid_rl.tasks.common.rewards import dof_torques_l2
from thingdroid_rl.tasks.common.terminations import nan_state
from thingdroid_rl.tasks.common.warm_start import (
    WARM_START_ENV,
    WarmStartOnPolicyRunner,
    WarmStartVelocityOnPolicyRunner,
)

__all__ = [
    "ComRangeStage",
    "DomainRandomizationCfg",
    "NUM_STEPS_PER_ENV",
    "RewardWeightStage",
    "WARM_START_ENV",
    "WarmStartOnPolicyRunner",
    "WarmStartVelocityOnPolicyRunner",
    "base_ang_vel_imu_misaligned",
    "com_range_curriculum",
    "dof_torques_l2",
    "foot_air_time_safe",
    "foot_contact_forces_safe",
    "foot_height_safe",
    "make_thingdroid_base_env_cfg",
    "make_thingdroid_rl_cfg",
    "make_thingdroid_sensors",
    "nan_state",
    "projected_gravity_imu_misaligned",
    "randomize_bam_friction",
    "reset_root_state_world_yaw",
    "resolve_stage",
    "reward_weight",
]
