"""Spider (compact radial-abduction omnidirectional 5-finger) locomotion pattern."""

from thingdroid_rl.tasks.locomotion.omni import OmniCommandStage, OmniDirection, omni_command_curriculum
from thingdroid_rl.tasks.locomotion.spider.constants import (
    SPIDER_BASE_PITCH_DEG,
    SPIDER_BASE_ROLL_DEG,
    SPIDER_BASE_Z,
    SPIDER_GAIT_FREQ,
    SPIDER_HOME_FRAME,
    SPIDER_STANCE_TIP_CENTER_XY,
    SPIDER_WAVE_DUTY,
    SPIDER_WAVE_OFFSETS,
)
from thingdroid_rl.tasks.locomotion.spider.env_cfg import (
    SPIDER_PROFILE,
    SpiderRlCfg,
    get_spider_reference_gait,
    make_spider_env_cfg,
)

__all__ = [
    "OmniCommandStage",
    "OmniDirection",
    "SPIDER_BASE_PITCH_DEG",
    "SPIDER_BASE_ROLL_DEG",
    "SPIDER_BASE_Z",
    "SPIDER_GAIT_FREQ",
    "SPIDER_HOME_FRAME",
    "SPIDER_PROFILE",
    "SPIDER_STANCE_TIP_CENTER_XY",
    "SPIDER_WAVE_DUTY",
    "SPIDER_WAVE_OFFSETS",
    "SpiderRlCfg",
    "get_spider_reference_gait",
    "make_spider_env_cfg",
    "omni_command_curriculum",
]
