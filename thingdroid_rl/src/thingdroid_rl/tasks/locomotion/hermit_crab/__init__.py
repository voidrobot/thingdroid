"""Hermit-crab (5-finger sequential wave differential-drive) locomotion pattern."""

from thingdroid_rl.tasks.locomotion.hermit_crab.env_cfg import (
    HERMIT_CRAB_GAIT_DUTY,
    HERMIT_CRAB_GAIT_FREQ,
    HERMIT_CRAB_GAIT_OFFSETS,
    HermitCrabRlCfg,
    make_hermit_crab_env_cfg,
)
from thingdroid_rl.tasks.locomotion.hermit_crab.reference_gait import (
    DEFAULT_WAVE_DUTY,
    DEFAULT_WAVE_OFFSETS,
    ReferenceGaitMetrics,
    get_forward_reference_gait,
    get_turn_reference_gait,
)
from thingdroid_rl.tasks.locomotion.hermit_crab.rewards import ref_gait_tracking

__all__ = [
    "DEFAULT_WAVE_DUTY",
    "DEFAULT_WAVE_OFFSETS",
    "HERMIT_CRAB_GAIT_DUTY",
    "HERMIT_CRAB_GAIT_FREQ",
    "HERMIT_CRAB_GAIT_OFFSETS",
    "HermitCrabRlCfg",
    "ReferenceGaitMetrics",
    "get_forward_reference_gait",
    "get_turn_reference_gait",
    "make_hermit_crab_env_cfg",
    "ref_gait_tracking",
]
