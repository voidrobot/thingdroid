"""Task registry entry point for mjlab plugin discovery."""

from __future__ import annotations

import sys

from thingdroid_rl.tasks.task_ids import (
    CRAB_TASK_ID,
    HERMIT_CRAB_TASK_ID,
    RECOVERY_CRAB_TASK_ID,
    RECOVERY_HERMIT_CRAB_TASK_ID,
    RECOVERY_SPIDER_TASK_ID,
    RECOVERY_TASK_ID,
    RECOVERY_THING_TASK_ID,
    SPIDER_TASK_ID,
    THING_TASK_ID,
)

__all__ = [
    "CRAB_TASK_ID",
    "HERMIT_CRAB_TASK_ID",
    "RECOVERY_CRAB_TASK_ID",
    "RECOVERY_HERMIT_CRAB_TASK_ID",
    "RECOVERY_SPIDER_TASK_ID",
    "RECOVERY_TASK_ID",
    "RECOVERY_THING_TASK_ID",
    "SPIDER_TASK_ID",
    "THING_TASK_ID",
    "register_thingdroid_tasks",
]

_TASKS_REGISTERED = False


def register_thingdroid_tasks() -> None:
    """Register all ThingDroid RL tasks into `mjlab.tasks.registry` (idempotent)."""
    global _TASKS_REGISTERED
    if _TASKS_REGISTERED:
        return

    from mjlab.tasks.registry import list_tasks, register_mjlab_task

    from thingdroid_rl.tasks.common.warm_start import (
        WarmStartOnPolicyRunner,
        WarmStartVelocityOnPolicyRunner,
    )
    from thingdroid_rl.tasks.locomotion.env_cfg import (
        make_locomotion_env_cfg,
        make_locomotion_rl_cfg,
    )
    from thingdroid_rl.tasks.locomotion.profiles import LOCOMOTION_PROFILES
    from thingdroid_rl.tasks.recovery.env_cfg import (
        make_recovery_env_cfg,
        make_recovery_rl_cfg,
    )
    from thingdroid_rl.tasks.recovery.profiles import RECOVERY_PROFILES

    existing = set(list_tasks())
    for profile in LOCOMOTION_PROFILES.values():
        if profile.task_id not in existing:
            register_mjlab_task(
                task_id=profile.task_id,
                env_cfg=make_locomotion_env_cfg(profile=profile, play=False),
                play_env_cfg=make_locomotion_env_cfg(profile=profile, play=True),
                rl_cfg=make_locomotion_rl_cfg(profile),
                runner_cls=WarmStartVelocityOnPolicyRunner,
            )

    for profile in RECOVERY_PROFILES.values():
        rl_cfg = make_recovery_rl_cfg(profile)
        for task_id in (profile.task_id, *profile.legacy_task_ids):
            if task_id not in existing:
                register_mjlab_task(
                    task_id=task_id,
                    env_cfg=make_recovery_env_cfg(profile=profile, play=False),
                    play_env_cfg=make_recovery_env_cfg(profile=profile, play=True),
                    rl_cfg=rl_cfg,
                    runner_cls=WarmStartOnPolicyRunner,
                )
    _TASKS_REGISTERED = True


# Guard against external `import bam.mjlab` before `import mjlab`:
# when `bam.mjlab` is still partially initialized, defer registration without raising
# a circular ImportError inside `mjlab._import_registered_packages()`.
_bam_mjlab = sys.modules.get("bam.mjlab")
if _bam_mjlab is None or hasattr(_bam_mjlab, "BamActuator"):
    register_thingdroid_tasks()
