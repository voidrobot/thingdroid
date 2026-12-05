"""Spider (compact radial-abduction omnidirectional 5-finger) locomotion env config."""

from __future__ import annotations

from mjlab.envs import ManagerBasedRlEnvCfg

from thingdroid_rl.tasks.common import make_thingdroid_rl_cfg
from thingdroid_rl.tasks.locomotion.omni import (
    OmniDirection,
    OmniGaitProfile,
    get_omni_reference_gait,
    make_omni_locomotion_env_cfg,
)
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

SPIDER_PROFILE = OmniGaitProfile(
    name="spider",
    home_frame=SPIDER_HOME_FRAME,
    stance_tip_center_xy=SPIDER_STANCE_TIP_CENTER_XY,
    base_pitch_deg=SPIDER_BASE_PITCH_DEG,
    base_roll_deg=SPIDER_BASE_ROLL_DEG,
    base_z=SPIDER_BASE_Z,
    gait_freq=SPIDER_GAIT_FREQ,
    wave_duty=SPIDER_WAVE_DUTY,
    wave_offsets=SPIDER_WAVE_OFFSETS,
    stride=0.028,
    yaw_stride_rad=0.28,
    lift_height=0.025,
    yaw_drift_weight=-8.0,
    swing_height_weight=3.5,
)


def get_spider_reference_gait(
    direction: OmniDirection = "forward",
    *,
    num_phases: int = 64,
    stride: float | None = None,
    yaw_stride_rad: float | None = None,
    lift_height: float | None = None,
):
    """Cached 6-direction reference gait trajectory for the `spider` stance."""
    return get_omni_reference_gait(
        SPIDER_PROFILE,
        direction,
        num_phases=num_phases,
        stride=stride,
        yaw_stride_rad=yaw_stride_rad,
        lift_height=lift_height,
    )


def make_spider_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    """Build the ThingDroid spider omnidirectional locomotion env config."""
    return make_omni_locomotion_env_cfg(SPIDER_PROFILE, play=play)


SpiderRlCfg = make_thingdroid_rl_cfg(
    experiment_name="thingdroid_spider",
    entropy_coef=0.005,
    max_iterations=2000,
    save_interval=200,
)
