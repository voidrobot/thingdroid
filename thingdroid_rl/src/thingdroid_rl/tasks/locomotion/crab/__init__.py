"""Crab (wide 253 mm lateral-spread, thumb-outward omnidirectional 5-finger) locomotion pattern."""

from thingdroid_rl.tasks.locomotion.crab.constants import (
    CRAB_BASE_PITCH_DEG,
    CRAB_BASE_ROLL_DEG,
    CRAB_BASE_Z,
    CRAB_GAIT_FREQ,
    CRAB_HOME_FRAME,
    CRAB_STANCE_TIP_CENTER_XY,
    CRAB_WAVE_DUTY,
    CRAB_WAVE_OFFSETS,
)
from thingdroid_rl.tasks.locomotion.crab.env_cfg import (
    CRAB_PROFILE,
    CrabRlCfg,
    get_crab_reference_gait,
    make_crab_env_cfg,
)

__all__ = [
    "CRAB_BASE_PITCH_DEG",
    "CRAB_BASE_ROLL_DEG",
    "CRAB_BASE_Z",
    "CRAB_GAIT_FREQ",
    "CRAB_HOME_FRAME",
    "CRAB_PROFILE",
    "CRAB_STANCE_TIP_CENTER_XY",
    "CRAB_WAVE_DUTY",
    "CRAB_WAVE_OFFSETS",
    "CrabRlCfg",
    "get_crab_reference_gait",
    "make_crab_env_cfg",
]
