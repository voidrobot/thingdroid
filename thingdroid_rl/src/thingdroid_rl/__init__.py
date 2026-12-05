"""ThingDroid RL package (mjlab + BAM)."""

from __future__ import annotations

import sys

# Ensure mjlab initializes its task registry before submodules import
# `thingdroid_rl.robot` or `thingdroid_rl.actuator` to prevent circular imports.
# Skip when `bam.mjlab` is already partially initialized (caller imported bam first).
_bam_mjlab = sys.modules.get("bam.mjlab")
if _bam_mjlab is None or hasattr(_bam_mjlab, "BamActuator"):
    import mjlab  # noqa: F401
