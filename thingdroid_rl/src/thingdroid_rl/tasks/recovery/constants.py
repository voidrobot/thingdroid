"""Fall-recovery domain constants, bucket taxonomy, handoff thresholds, and asset paths."""

from __future__ import annotations

from enum import StrEnum
from pathlib import Path


class RecoveryBucket(StrEnum):
    """Stratified initial collapsed/tilted fall-recovery pose buckets."""

    PALM_COLLAPSE = "palm_collapse"
    PINKY_SIDE = "pinky_side"
    THUMB_SIDE = "thumb_side"
    WRIST_BACK = "wrist_back"
    FINGER_NOSE = "finger_nose"


RECOVERY_BUCKETS: tuple[str, ...] = tuple(b.value for b in RecoveryBucket)

# Handoff success thresholds (SSOT shared between reward shaping and eval_recovery.py)
HANDOFF_COS_SIM_MIN = 0.96
HANDOFF_ROOT_Z_MIN = 0.125
HANDOFF_JOINT_RMS_MAX = 0.35
HANDOFF_LIN_VEL_MAX = 0.15
HANDOFF_ANG_VEL_MAX = 0.50
HANDOFF_DQ_RMS_MAX = 0.35
HANDOFF_MIN_TIPS = 5

# Verified static 5-tip ground-contact offset from HOME_FRAME (HOME_FRAME untouched for locomotion)
SETTLE_Q_OFFSETS: dict[str, float] = {
    "joint21": -0.02,  # middle MCP (-1.1 deg)
    "joint41": -0.05,  # pinky MCP (-2.9 deg)
}

RECOVERY_WAYPOINTS_DIR = Path(__file__).resolve().parent / "waypoints"
RECOVERY_WAYPOINTS_NPZ = RECOVERY_WAYPOINTS_DIR / "hermit_crab.npz"
