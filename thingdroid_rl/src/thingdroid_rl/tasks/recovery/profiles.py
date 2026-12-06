"""Declarative fall-recovery profiles bound to each ThingDroid locomotion stance (SSOT)."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from mjlab.entity import EntityCfg

from thingdroid_rl.robot import HOME_FRAME
from thingdroid_rl.tasks.locomotion.crab.constants import CRAB_HOME_FRAME
from thingdroid_rl.tasks.locomotion.spider.constants import SPIDER_HOME_FRAME
from thingdroid_rl.tasks.recovery.constants import (
    HANDOFF_ROOT_Z_MIN,
    RECOVERY_WAYPOINTS_DIR,
    SETTLE_Q_OFFSETS,
)

RECOVERY_HERMIT_CRAB_TASK_ID = "Mjlab-Recovery-HermitCrab-ThingDroid"
RECOVERY_SPIDER_TASK_ID = "Mjlab-Recovery-Spider-ThingDroid"
RECOVERY_CRAB_TASK_ID = "Mjlab-Recovery-Crab-ThingDroid"
RECOVERY_LEGACY_TASK_ID = "Mjlab-Recovery-Flat-ThingDroid"


@dataclass(frozen=True)
class RecoveryProfile:
    """Declarative target stance, height thresholds, and waypoint source for fall recovery."""

    name: str
    task_id: str
    experiment_name: str
    target_frame: EntityCfg.InitialStateCfg
    target_height: float
    handoff_root_z_min: float
    stillness_min_z: float
    waypoints_npz: Path
    settle_q_offsets: dict[str, float] = field(default_factory=dict)

    @property
    def target_rot(self) -> tuple[float, float, float, float]:
        """Return target root wxyz quaternion."""
        return tuple(float(v) for v in self.target_frame.rot)  # type: ignore[return-value]

    @property
    def target_z(self) -> float:
        """Return target root nominal standing height (m)."""
        return float(self.target_frame.pos[2])


HERMIT_CRAB_RECOVERY_PROFILE = RecoveryProfile(
    name="hermit_crab",
    task_id=RECOVERY_HERMIT_CRAB_TASK_ID,
    experiment_name="thingdroid_recovery_hermit_crab",
    target_frame=HOME_FRAME,
    target_height=0.138,
    handoff_root_z_min=HANDOFF_ROOT_Z_MIN,
    stillness_min_z=0.120,
    waypoints_npz=RECOVERY_WAYPOINTS_DIR / "hermit_crab.npz",
    settle_q_offsets=dict(SETTLE_Q_OFFSETS),
)

SPIDER_RECOVERY_PROFILE = RecoveryProfile(
    name="spider",
    task_id=RECOVERY_SPIDER_TASK_ID,
    experiment_name="thingdroid_recovery_spider",
    target_frame=SPIDER_HOME_FRAME,
    target_height=0.138,
    handoff_root_z_min=0.125,
    stillness_min_z=0.120,
    waypoints_npz=RECOVERY_WAYPOINTS_DIR / "spider.npz",
    settle_q_offsets={},
)

CRAB_RECOVERY_PROFILE = RecoveryProfile(
    name="crab",
    task_id=RECOVERY_CRAB_TASK_ID,
    experiment_name="thingdroid_recovery_crab",
    target_frame=CRAB_HOME_FRAME,
    target_height=0.130,
    handoff_root_z_min=0.115,
    stillness_min_z=0.110,
    waypoints_npz=RECOVERY_WAYPOINTS_DIR / "crab.npz",
    settle_q_offsets={},
)

RECOVERY_PROFILES: dict[str, RecoveryProfile] = {
    HERMIT_CRAB_RECOVERY_PROFILE.name: HERMIT_CRAB_RECOVERY_PROFILE,
    SPIDER_RECOVERY_PROFILE.name: SPIDER_RECOVERY_PROFILE,
    CRAB_RECOVERY_PROFILE.name: CRAB_RECOVERY_PROFILE,
}

_TASK_ID_TO_PROFILE: dict[str, RecoveryProfile] = {
    RECOVERY_HERMIT_CRAB_TASK_ID: HERMIT_CRAB_RECOVERY_PROFILE,
    RECOVERY_LEGACY_TASK_ID: HERMIT_CRAB_RECOVERY_PROFILE,
    RECOVERY_SPIDER_TASK_ID: SPIDER_RECOVERY_PROFILE,
    RECOVERY_CRAB_TASK_ID: CRAB_RECOVERY_PROFILE,
}


def get_recovery_profile(key: str) -> RecoveryProfile:
    """Resolve a `RecoveryProfile` by short name (`hermit_crab`/`spider`/`crab`) or task ID."""
    if key in RECOVERY_PROFILES:
        return RECOVERY_PROFILES[key]
    if key in _TASK_ID_TO_PROFILE:
        return _TASK_ID_TO_PROFILE[key]
    valid = sorted(set(RECOVERY_PROFILES) | set(_TASK_ID_TO_PROFILE))
    raise KeyError(f"Unknown recovery profile or task ID {key!r}. Valid keys: {valid}")
