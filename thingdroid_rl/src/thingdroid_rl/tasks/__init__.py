"""Task registry entry point for mjlab plugin discovery."""

from __future__ import annotations

import sys

HERMIT_CRAB_TASK_ID = "Mjlab-Locomotion-HermitCrab-ThingDroid"
SPIDER_TASK_ID = "Mjlab-Locomotion-Spider-ThingDroid"
CRAB_TASK_ID = "Mjlab-Locomotion-Crab-ThingDroid"
RECOVERY_HERMIT_CRAB_TASK_ID = "Mjlab-Recovery-HermitCrab-ThingDroid"
RECOVERY_SPIDER_TASK_ID = "Mjlab-Recovery-Spider-ThingDroid"
RECOVERY_CRAB_TASK_ID = "Mjlab-Recovery-Crab-ThingDroid"
# Backward-compatible legacy alias mapped to HermitCrab recovery.
RECOVERY_TASK_ID = "Mjlab-Recovery-Flat-ThingDroid"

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
    from thingdroid_rl.tasks.locomotion.crab.env_cfg import (
        CrabRlCfg,
        make_crab_env_cfg,
    )
    from thingdroid_rl.tasks.locomotion.hermit_crab.env_cfg import (
        HermitCrabRlCfg,
        make_hermit_crab_env_cfg,
    )
    from thingdroid_rl.tasks.locomotion.spider.env_cfg import (
        SpiderRlCfg,
        make_spider_env_cfg,
    )
    from thingdroid_rl.tasks.recovery.env_cfg import (
        CrabRecoveryRlCfg,
        HermitCrabRecoveryRlCfg,
        SpiderRecoveryRlCfg,
        make_recovery_env_cfg,
    )
    from thingdroid_rl.tasks.recovery.profiles import (
        CRAB_RECOVERY_PROFILE,
        HERMIT_CRAB_RECOVERY_PROFILE,
        SPIDER_RECOVERY_PROFILE,
    )

    existing = set(list_tasks())
    if HERMIT_CRAB_TASK_ID not in existing:
        register_mjlab_task(
            task_id=HERMIT_CRAB_TASK_ID,
            env_cfg=make_hermit_crab_env_cfg(play=False),
            play_env_cfg=make_hermit_crab_env_cfg(play=True),
            rl_cfg=HermitCrabRlCfg,
            runner_cls=WarmStartVelocityOnPolicyRunner,
        )
    if SPIDER_TASK_ID not in existing:
        register_mjlab_task(
            task_id=SPIDER_TASK_ID,
            env_cfg=make_spider_env_cfg(play=False),
            play_env_cfg=make_spider_env_cfg(play=True),
            rl_cfg=SpiderRlCfg,
            runner_cls=WarmStartVelocityOnPolicyRunner,
        )
    if CRAB_TASK_ID not in existing:
        register_mjlab_task(
            task_id=CRAB_TASK_ID,
            env_cfg=make_crab_env_cfg(play=False),
            play_env_cfg=make_crab_env_cfg(play=True),
            rl_cfg=CrabRlCfg,
            runner_cls=WarmStartVelocityOnPolicyRunner,
        )

    recovery_specs = (
        (RECOVERY_HERMIT_CRAB_TASK_ID, HERMIT_CRAB_RECOVERY_PROFILE, HermitCrabRecoveryRlCfg),
        (RECOVERY_TASK_ID, HERMIT_CRAB_RECOVERY_PROFILE, HermitCrabRecoveryRlCfg),
        (RECOVERY_SPIDER_TASK_ID, SPIDER_RECOVERY_PROFILE, SpiderRecoveryRlCfg),
        (RECOVERY_CRAB_TASK_ID, CRAB_RECOVERY_PROFILE, CrabRecoveryRlCfg),
    )
    for task_id, profile, rl_cfg in recovery_specs:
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
