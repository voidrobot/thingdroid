"""Canonical mjlab task IDs for ThingDroid (pure leaf module, zero external imports)."""

from __future__ import annotations

HERMIT_CRAB_TASK_ID = "Mjlab-Locomotion-HermitCrab-ThingDroid"
SPIDER_TASK_ID = "Mjlab-Locomotion-Spider-ThingDroid"
CRAB_TASK_ID = "Mjlab-Locomotion-Crab-ThingDroid"
THING_TASK_ID = "Mjlab-Locomotion-Thing-ThingDroid"

RECOVERY_HERMIT_CRAB_TASK_ID = "Mjlab-Recovery-HermitCrab-ThingDroid"
RECOVERY_SPIDER_TASK_ID = "Mjlab-Recovery-Spider-ThingDroid"
RECOVERY_CRAB_TASK_ID = "Mjlab-Recovery-Crab-ThingDroid"
RECOVERY_THING_TASK_ID = "Mjlab-Recovery-Thing-ThingDroid"
# Backward-compatible legacy alias mapped to HermitCrab recovery.
RECOVERY_LEGACY_TASK_ID = "Mjlab-Recovery-Flat-ThingDroid"
RECOVERY_TASK_ID = RECOVERY_LEGACY_TASK_ID
