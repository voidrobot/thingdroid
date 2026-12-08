"""Declarative locomotion gait profiles bound to each ThingDroid stance (SSOT)."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from types import MappingProxyType

from mjlab.entity import EntityCfg

from thingdroid_rl.tasks.locomotion.constants import (
    CRAB_BASE_PITCH_DEG,
    CRAB_BASE_ROLL_DEG,
    CRAB_BASE_Z,
    CRAB_GAIT_FREQ,
    CRAB_HOME_FRAME,
    CRAB_STANCE_TIP_CENTER_XY,
    CRAB_WAVE_DUTY,
    CRAB_WAVE_OFFSETS,
    HERMIT_CRAB_BASE_PITCH_DEG,
    HERMIT_CRAB_BASE_ROLL_DEG,
    HERMIT_CRAB_BASE_Z,
    HERMIT_CRAB_GAIT_FREQ,
    HERMIT_CRAB_HOME_FRAME,
    HERMIT_CRAB_STANCE_TIP_CENTER_XY,
    HERMIT_CRAB_WAVE_DUTY,
    HERMIT_CRAB_WAVE_OFFSETS,
    LOCOMOTION_REFERENCES_DIR,
    SPIDER_BASE_PITCH_DEG,
    SPIDER_BASE_ROLL_DEG,
    SPIDER_BASE_Z,
    SPIDER_GAIT_FREQ,
    SPIDER_HOME_FRAME,
    SPIDER_STANCE_TIP_CENTER_XY,
    SPIDER_WAVE_DUTY,
    SPIDER_WAVE_OFFSETS,
    THING_BASE_PITCH_DEG,
    THING_BASE_ROLL_DEG,
    THING_BASE_Z,
    THING_GAIT_FREQ,
    THING_HOME_FRAME,
    THING_STANCE_TIP_CENTER_XY,
    THING_WAVE_DUTY,
    THING_WAVE_OFFSETS,
)
from thingdroid_rl.tasks.task_ids import (
    CRAB_TASK_ID,
    HERMIT_CRAB_TASK_ID,
    SPIDER_TASK_ID,
    THING_TASK_ID,
)


@dataclass(frozen=True)
class LocomotionProfile:
    """Immutable, hashable stance and gait profile for a 5-finger ThingDroid locomotion task."""

    name: str
    task_id: str
    experiment_name: str
    home_frame: EntityCfg.InitialStateCfg = field(hash=False)
    stance_tip_center_xy: tuple[tuple[float, float], ...]
    base_pitch_deg: float
    base_roll_deg: float
    base_z: float
    target_height: float
    min_height_termination: float
    non_tip_min_z: float = 0.020
    gait_freq: float = 1.2
    wave_duty: float = 0.78
    wave_offsets: tuple[float, ...] = (0.0, 0.2, 0.4, 0.6, 0.8)
    stride: float = 0.028
    yaw_stride_rad: float = 0.28
    lift_height: float = 0.024
    weight_shift_xy: tuple[float, float] = (0.006, 0.006)

    @property
    def references_npz(self) -> Path:
        """Return canonical CEM locomotion reference artifact path for this profile."""
        return LOCOMOTION_REFERENCES_DIR / f"{self.name}.npz"


HERMIT_CRAB_PROFILE = LocomotionProfile(
    name="hermit_crab",
    task_id=HERMIT_CRAB_TASK_ID,
    experiment_name="thingdroid_hermit_crab",
    home_frame=HERMIT_CRAB_HOME_FRAME,
    stance_tip_center_xy=HERMIT_CRAB_STANCE_TIP_CENTER_XY,
    base_pitch_deg=HERMIT_CRAB_BASE_PITCH_DEG,
    base_roll_deg=HERMIT_CRAB_BASE_ROLL_DEG,
    base_z=HERMIT_CRAB_BASE_Z,
    target_height=HERMIT_CRAB_BASE_Z,
    min_height_termination=0.085,
    non_tip_min_z=0.022,
    gait_freq=HERMIT_CRAB_GAIT_FREQ,
    wave_duty=HERMIT_CRAB_WAVE_DUTY,
    wave_offsets=HERMIT_CRAB_WAVE_OFFSETS,
    stride=0.024,
    yaw_stride_rad=0.24,
    lift_height=0.025,
    weight_shift_xy=(0.008, 0.008),
)

SPIDER_PROFILE = LocomotionProfile(
    name="spider",
    task_id=SPIDER_TASK_ID,
    experiment_name="thingdroid_spider",
    home_frame=SPIDER_HOME_FRAME,
    stance_tip_center_xy=SPIDER_STANCE_TIP_CENTER_XY,
    base_pitch_deg=SPIDER_BASE_PITCH_DEG,
    base_roll_deg=SPIDER_BASE_ROLL_DEG,
    base_z=SPIDER_BASE_Z,
    target_height=SPIDER_BASE_Z,
    min_height_termination=0.080,
    non_tip_min_z=0.020,
    gait_freq=SPIDER_GAIT_FREQ,
    wave_duty=SPIDER_WAVE_DUTY,
    wave_offsets=SPIDER_WAVE_OFFSETS,
    stride=0.028,
    yaw_stride_rad=0.28,
    lift_height=0.025,
    weight_shift_xy=(0.006, 0.006),
)

CRAB_PROFILE = LocomotionProfile(
    name="crab",
    task_id=CRAB_TASK_ID,
    experiment_name="thingdroid_crab",
    home_frame=CRAB_HOME_FRAME,
    stance_tip_center_xy=CRAB_STANCE_TIP_CENTER_XY,
    base_pitch_deg=CRAB_BASE_PITCH_DEG,
    base_roll_deg=CRAB_BASE_ROLL_DEG,
    base_z=CRAB_BASE_Z,
    target_height=CRAB_BASE_Z,
    min_height_termination=0.080,
    non_tip_min_z=0.020,
    gait_freq=CRAB_GAIT_FREQ,
    wave_duty=CRAB_WAVE_DUTY,
    wave_offsets=CRAB_WAVE_OFFSETS,
    stride=0.028,
    yaw_stride_rad=0.28,
    lift_height=0.022,
    weight_shift_xy=(0.006, 0.006),
)

THING_PROFILE = LocomotionProfile(
    name="thing",
    task_id=THING_TASK_ID,
    experiment_name="thingdroid_thing",
    home_frame=THING_HOME_FRAME,
    stance_tip_center_xy=THING_STANCE_TIP_CENTER_XY,
    base_pitch_deg=THING_BASE_PITCH_DEG,
    base_roll_deg=THING_BASE_ROLL_DEG,
    base_z=THING_BASE_Z,
    target_height=THING_BASE_Z,
    min_height_termination=0.095,
    non_tip_min_z=0.022,
    gait_freq=THING_GAIT_FREQ,
    wave_duty=THING_WAVE_DUTY,
    wave_offsets=THING_WAVE_OFFSETS,
    stride=0.044,
    yaw_stride_rad=0.26,
    lift_height=0.048,
    weight_shift_xy=(0.014, 0.022),
)

LOCOMOTION_PROFILES = MappingProxyType(
    {
        HERMIT_CRAB_PROFILE.name: HERMIT_CRAB_PROFILE,
        SPIDER_PROFILE.name: SPIDER_PROFILE,
        CRAB_PROFILE.name: CRAB_PROFILE,
        THING_PROFILE.name: THING_PROFILE,
    }
)

_TASK_ID_TO_PROFILE = MappingProxyType(
    {prof.task_id: prof for prof in LOCOMOTION_PROFILES.values()}
)


def get_locomotion_profile(key: str) -> LocomotionProfile:
    """Resolve a `LocomotionProfile` by short name (`hermit_crab`/`spider`/`crab`) or task ID."""
    if key in LOCOMOTION_PROFILES:
        return LOCOMOTION_PROFILES[key]
    if key in _TASK_ID_TO_PROFILE:
        return _TASK_ID_TO_PROFILE[key]
    valid = sorted(set(LOCOMOTION_PROFILES) | set(_TASK_ID_TO_PROFILE))
    raise KeyError(f"Unknown locomotion profile or task ID {key!r}. Valid keys: {valid}")
