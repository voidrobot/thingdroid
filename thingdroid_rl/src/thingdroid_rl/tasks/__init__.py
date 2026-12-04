"""Task registry entry point for mjlab plugin discovery."""

from mjlab.rl import RslRlModelCfg, RslRlOnPolicyRunnerCfg
from mjlab.tasks.registry import register_mjlab_task
from mjlab.tasks.velocity.rl import VelocityOnPolicyRunner
from mjlab.tasks.velocity.velocity_env_cfg import make_velocity_env_cfg


def _make_placeholder_env_cfg():
    """Return base velocity env cfg until Phase 1-3 ThingDroid cfg lands."""
    return make_velocity_env_cfg()


_PLACEHOLDER_RL_CFG = RslRlOnPolicyRunnerCfg(
    actor=RslRlModelCfg(hidden_dims=(512, 256, 128), activation="elu", obs_normalization=True),
    critic=RslRlModelCfg(hidden_dims=(512, 256, 128), activation="elu", obs_normalization=True),
    experiment_name="thingdroid_velocity",
    run_name="flat",
    num_steps_per_env=24,
    max_iterations=2000,
)

register_mjlab_task(
    task_id="Mjlab-Velocity-Flat-ThingDroid",
    env_cfg=_make_placeholder_env_cfg(),
    play_env_cfg=_make_placeholder_env_cfg(),
    rl_cfg=_PLACEHOLDER_RL_CFG,
    runner_cls=VelocityOnPolicyRunner,
)
