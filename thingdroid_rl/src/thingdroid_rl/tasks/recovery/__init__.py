"""Fall-recovery domain package."""

from thingdroid_rl.tasks.recovery.constants import (
    HANDOFF_ANG_VEL_MAX,
    HANDOFF_COS_SIM_MIN,
    HANDOFF_DQ_RMS_MAX,
    HANDOFF_JOINT_RMS_MAX,
    HANDOFF_LIN_VEL_MAX,
    HANDOFF_MIN_TIPS,
    HANDOFF_ROOT_Z_MIN,
    RECOVERY_BUCKETS,
    RECOVERY_WAYPOINTS_NPZ,
    SETTLE_Q_OFFSETS,
    RecoveryBucket,
)
from thingdroid_rl.tasks.recovery.curricula import (
    RecoveryDifficultyStage,
    recovery_difficulty_curriculum,
)
from thingdroid_rl.tasks.recovery.env_cfg import (
    ThingDroidRecoveryRlCfg,
    make_recovery_env_cfg,
)
from thingdroid_rl.tasks.recovery.events import (
    RecoveryEpisodeState,
    get_recovery_state,
    reset_recovery_pose,
    sample_bucket_root_pose,
)
from thingdroid_rl.tasks.recovery.rewards import (
    orientation_alignment,
    recovery_height,
    recovery_home_pose,
    recovery_orientation,
    recovery_ref_tracking,
    recovery_stillness,
    recovery_success_bonus,
    recovery_success_mask,
    recovery_tip_support,
    recovery_upright_action_rate,
    recovery_upright_bonus,
    recovery_upright_dq_l2,
    recovery_upright_mask,
)

__all__ = [
    "HANDOFF_ANG_VEL_MAX",
    "HANDOFF_COS_SIM_MIN",
    "HANDOFF_DQ_RMS_MAX",
    "HANDOFF_JOINT_RMS_MAX",
    "HANDOFF_LIN_VEL_MAX",
    "HANDOFF_MIN_TIPS",
    "HANDOFF_ROOT_Z_MIN",
    "RECOVERY_BUCKETS",
    "RECOVERY_WAYPOINTS_NPZ",
    "RecoveryBucket",
    "RecoveryDifficultyStage",
    "RecoveryEpisodeState",
    "SETTLE_Q_OFFSETS",
    "ThingDroidRecoveryRlCfg",
    "get_recovery_state",
    "make_recovery_env_cfg",
    "orientation_alignment",
    "recovery_difficulty_curriculum",
    "recovery_height",
    "recovery_home_pose",
    "recovery_orientation",
    "recovery_ref_tracking",
    "recovery_stillness",
    "recovery_success_bonus",
    "recovery_success_mask",
    "recovery_tip_support",
    "recovery_upright_action_rate",
    "recovery_upright_bonus",
    "recovery_upright_dq_l2",
    "recovery_upright_mask",
    "reset_recovery_pose",
    "sample_bucket_root_pose",
]
