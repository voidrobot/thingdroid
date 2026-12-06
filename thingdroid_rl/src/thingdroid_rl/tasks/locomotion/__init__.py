"""Locomotion domain package (shared commands, gait clock, rewards, curricula, and patterns)."""

from thingdroid_rl.tasks.locomotion.commands import (
    AxisAlignedVelocityCommand,
    AxisAlignedVelocityCommandCfg,
)
from thingdroid_rl.tasks.locomotion.curricula import (
    DiffDriveCommandStage,
    diff_drive_command_curriculum,
)
from thingdroid_rl.tasks.locomotion.gait_clock import (
    gait_contact_match,
    gait_phase,
    gait_phase_obs,
    gait_swing_height,
    is_moving_cmd,
)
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

__all__ = [
    "AxisAlignedVelocityCommand",
    "AxisAlignedVelocityCommandCfg",
    "DiffDriveCommandStage",
    "ang_progress",
    "base_height_l2",
    "diff_drive_command_curriculum",
    "gait_contact_match",
    "gait_phase",
    "gait_phase_obs",
    "gait_swing_height",
    "is_moving_cmd",
    "min_base_height",
    "non_tip_clearance_penalty",
    "self_collision_penalty",
    "standing_action_rate_l2",
    "standing_joint_vel_l2",
    "standing_stillness",
    "stillness_penalty",
    "undesired_contacts",
    "vel_progress",
    "yaw_drift_penalty",
]
