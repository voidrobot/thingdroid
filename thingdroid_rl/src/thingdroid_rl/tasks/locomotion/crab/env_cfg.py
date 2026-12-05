"""Crab (wide lateral-spread omnidirectional 5-finger) locomotion env config."""

from __future__ import annotations

from mjlab.envs import ManagerBasedRlEnvCfg

from thingdroid_rl.tasks.common import make_thingdroid_rl_cfg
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
from thingdroid_rl.tasks.locomotion.omni import (
    OmniDirection,
    OmniGaitProfile,
    get_omni_reference_gait,
    make_omni_locomotion_env_cfg,
)

CRAB_PROFILE = OmniGaitProfile(
    name="crab",
    home_frame=CRAB_HOME_FRAME,
    stance_tip_center_xy=CRAB_STANCE_TIP_CENTER_XY,
    base_pitch_deg=CRAB_BASE_PITCH_DEG,
    base_roll_deg=CRAB_BASE_ROLL_DEG,
    base_z=CRAB_BASE_Z,
    gait_freq=CRAB_GAIT_FREQ,
    wave_duty=CRAB_WAVE_DUTY,
    wave_offsets=CRAB_WAVE_OFFSETS,
    stride=0.028,
    yaw_stride_rad=0.28,
    lift_height=0.022,
    yaw_drift_weight=-3.0,
    swing_height_weight=3.0,
)


def get_crab_reference_gait(
    direction: OmniDirection = "forward",
    *,
    num_phases: int = 64,
    stride: float | None = None,
    yaw_stride_rad: float | None = None,
    lift_height: float | None = None,
):
    """Cached 6-direction reference gait trajectory for the wide `crab` stance."""
    return get_omni_reference_gait(
        CRAB_PROFILE,
        direction,
        num_phases=num_phases,
        stride=stride,
        yaw_stride_rad=yaw_stride_rad,
        lift_height=lift_height,
    )


def make_crab_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    """Build the ThingDroid crab wide-spread omnidirectional locomotion env config."""
    return make_omni_locomotion_env_cfg(CRAB_PROFILE, play=play)


CrabRlCfg = make_thingdroid_rl_cfg(
    experiment_name="thingdroid_crab",
    entropy_coef=0.005,
    max_iterations=2000,
    save_interval=200,
)
