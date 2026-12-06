"""Declarative fall-recovery profiles bound to each ThingDroid locomotion stance (SSOT)."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from types import MappingProxyType

from mjlab.entity import EntityCfg

from thingdroid_rl.robot import HOME_FRAME
from thingdroid_rl.tasks.locomotion.crab.constants import CRAB_HOME_FRAME
from thingdroid_rl.tasks.locomotion.spider.constants import SPIDER_HOME_FRAME
from thingdroid_rl.tasks.recovery.constants import (
    HANDOFF_ROOT_Z_MIN,
    RECOVERY_CRAB_TASK_ID,
    RECOVERY_HERMIT_CRAB_TASK_ID,
    RECOVERY_LEGACY_TASK_ID,
    RECOVERY_SPIDER_TASK_ID,
    RECOVERY_WAYPOINTS_DIR,
    SETTLE_Q_OFFSETS,
)


@dataclass(frozen=True)
class RecoveryProfile:
    """Immutable, hashable target stance and threshold profile for fall recovery.

    `target_height` is the wrist height shaped by `recovery_height` (slightly below nominal
    `target_z` so 5 fingertips remain firmly planted under gravity sag), whereas `target_z`
    is the nominal standing root height from `target_frame.pos[2]`.
    """

    name: str
    task_id: str
    experiment_name: str
    target_frame: EntityCfg.InitialStateCfg = field(hash=False)
    target_height: float
    handoff_root_z_min: float
    stillness_min_z: float
    train_bucket_probs: tuple[float, ...] = (0.20, 0.22, 0.20, 0.14, 0.24)
    settle_q_offsets: tuple[tuple[str, float], ...] = ()
    legacy_task_ids: tuple[str, ...] = ()

    @property
    def target_rot(self) -> tuple[float, float, float, float]:
        """Return target root wxyz quaternion as a strict 4-tuple."""
        w, x, y, z = self.target_frame.rot
        return (float(w), float(x), float(y), float(z))

    @property
    def target_z(self) -> float:
        """Return target root nominal standing height (m)."""
        return float(self.target_frame.pos[2])

    @property
    def waypoints_npz(self) -> Path:
        """Return canonical CEM reference waypoints path for this profile."""
        return RECOVERY_WAYPOINTS_DIR / f"{self.name}.npz"


HERMIT_CRAB_RECOVERY_PROFILE = RecoveryProfile(
    name="hermit_crab",
    task_id=RECOVERY_HERMIT_CRAB_TASK_ID,
    experiment_name="thingdroid_recovery_hermit_crab",
    target_frame=HOME_FRAME,
    target_height=0.138,
    handoff_root_z_min=HANDOFF_ROOT_Z_MIN,
    stillness_min_z=0.120,
    settle_q_offsets=tuple(SETTLE_Q_OFFSETS.items()),
    legacy_task_ids=(RECOVERY_LEGACY_TASK_ID,),
)

SPIDER_RECOVERY_PROFILE = RecoveryProfile(
    name="spider",
    task_id=RECOVERY_SPIDER_TASK_ID,
    experiment_name="thingdroid_recovery_spider",
    target_frame=SPIDER_HOME_FRAME,
    target_height=0.138,
    handoff_root_z_min=0.125,
    stillness_min_z=0.120,
    # Upweight finger_nose (0.36) to strengthen forward-pitched recovery on radial stance.
    train_bucket_probs=(0.14, 0.18, 0.18, 0.14, 0.36),
)

CRAB_RECOVERY_PROFILE = RecoveryProfile(
    name="crab",
    task_id=RECOVERY_CRAB_TASK_ID,
    experiment_name="thingdroid_recovery_crab",
    target_frame=CRAB_HOME_FRAME,
    target_height=0.128,
    handoff_root_z_min=0.115,
    stillness_min_z=0.110,
)

RECOVERY_PROFILES = MappingProxyType(
    {
        HERMIT_CRAB_RECOVERY_PROFILE.name: HERMIT_CRAB_RECOVERY_PROFILE,
        SPIDER_RECOVERY_PROFILE.name: SPIDER_RECOVERY_PROFILE,
        CRAB_RECOVERY_PROFILE.name: CRAB_RECOVERY_PROFILE,
    }
)

_TASK_ID_TO_PROFILE = MappingProxyType(
    {
        tid: prof
        for prof in RECOVERY_PROFILES.values()
        for tid in (prof.task_id, *prof.legacy_task_ids)
    }
)


def get_recovery_profile(key: str) -> RecoveryProfile:
    """Resolve a `RecoveryProfile` by short name (`hermit_crab`/`spider`/`crab`) or task ID."""
    if key in RECOVERY_PROFILES:
        return RECOVERY_PROFILES[key]
    if key in _TASK_ID_TO_PROFILE:
        return _TASK_ID_TO_PROFILE[key]
    valid = sorted(set(RECOVERY_PROFILES) | set(_TASK_ID_TO_PROFILE))
    raise KeyError(f"Unknown recovery profile or task ID {key!r}. Valid keys: {valid}")
