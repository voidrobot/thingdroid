"""Task registry entry point for mjlab plugin discovery."""

from mjlab.rl import MjlabOnPolicyRunner
from mjlab.tasks.registry import register_mjlab_task
from mjlab.tasks.velocity.rl import VelocityOnPolicyRunner

from thingdroid_rl.tasks.thingdroid_recovery_env_cfg import (
    ThingDroidRecoveryRlCfg,
    make_thingdroid_recovery_env_cfg,
)
from thingdroid_rl.tasks.thingdroid_velocity_env_cfg import (
    ThingDroidRlCfg,
    make_thingdroid_velocity_env_cfg,
)

register_mjlab_task(
    task_id="Mjlab-Velocity-Flat-ThingDroid",
    env_cfg=make_thingdroid_velocity_env_cfg(play=False),
    play_env_cfg=make_thingdroid_velocity_env_cfg(play=True),
    rl_cfg=ThingDroidRlCfg,
    runner_cls=VelocityOnPolicyRunner,
)

register_mjlab_task(
    task_id="Mjlab-Recovery-Flat-ThingDroid",
    env_cfg=make_thingdroid_recovery_env_cfg(play=False),
    play_env_cfg=make_thingdroid_recovery_env_cfg(play=True),
    rl_cfg=ThingDroidRecoveryRlCfg,
    runner_cls=MjlabOnPolicyRunner,
)
