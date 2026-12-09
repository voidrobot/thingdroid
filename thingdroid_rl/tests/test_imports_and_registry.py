"""Regression tests for circular-import prevention and mjlab task registry discovery."""

from __future__ import annotations

import subprocess
import sys

import pytest

EXPECTED_TASKS = {
    "Mjlab-Locomotion-HermitCrab-ThingDroid",
    "Mjlab-Locomotion-Spider-ThingDroid",
    "Mjlab-Locomotion-Crab-ThingDroid",
    "Mjlab-Locomotion-Thing-ThingDroid",
    "Mjlab-Recovery-HermitCrab-ThingDroid",
    "Mjlab-Recovery-Spider-ThingDroid",
    "Mjlab-Recovery-Crab-ThingDroid",
    "Mjlab-Recovery-Thing-ThingDroid",
    "Mjlab-Recovery-Flat-ThingDroid",
}


@pytest.mark.parametrize(
    "snippet",
    [
        (
            "import mjlab.tasks.registry as r; "
            "print(','.join(sorted(t for t in r.list_tasks() if 'ThingDroid' in t)))"
        ),
        (
            "import thingdroid_rl.robot; "
            "import mjlab.tasks.registry as r; "
            "print(','.join(sorted(t for t in r.list_tasks() if 'ThingDroid' in t)))"
        ),
        (
            "import thingdroid_rl.actuator; "
            "import mjlab.tasks.registry as r; "
            "print(','.join(sorted(t for t in r.list_tasks() if 'ThingDroid' in t)))"
        ),
        (
            "import bam.mjlab; "
            "from thingdroid_rl.tasks import register_thingdroid_tasks; "
            "register_thingdroid_tasks(); "
            "import mjlab.tasks.registry as r; "
            "print(','.join(sorted(t for t in r.list_tasks() if 'ThingDroid' in t)))"
        ),
    ],
)
def test_cold_import_orders_register_without_warnings(snippet: str) -> None:
    proc = subprocess.run(
        [sys.executable, "-c", snippet],
        capture_output=True,
        text=True,
        check=True,
        timeout=30,
    )
    combined = proc.stdout + proc.stderr
    assert "Failed to load task package" not in combined, combined
    assert "circular import" not in combined.lower(), combined
    registered = set(proc.stdout.strip().splitlines()[-1].split(","))
    assert registered == EXPECTED_TASKS
    assert "Mjlab-Velocity-Flat-ThingDroid" not in registered
