"""Tests for ThingDroid hermit-crab locomotion environment config, dimensions, and rollout stability."""

from __future__ import annotations

import torch
from mjlab.envs import ManagerBasedRlEnv

from thingdroid_rl.tasks.common import NUM_STEPS_PER_ENV, RewardWeightStage
from thingdroid_rl.tasks.locomotion import (
    CRAB_PROFILE,
    HERMIT_CRAB_PROFILE,
    SPIDER_PROFILE,
    LocomotionTuningCfg,
    build_locomotion_env_cfg,
    build_locomotion_rl_cfg,
    make_crab_env_cfg,
    make_crab_rl_cfg,
    make_hermit_crab_env_cfg,
    make_hermit_crab_rl_cfg,
    make_locomotion_env_cfg,
    make_locomotion_rl_cfg,
    make_spider_env_cfg,
    make_spider_rl_cfg,
)


def test_hermit_crab_env_cfg_invariants() -> None:
    cfg = make_hermit_crab_env_cfg(play=False)

    assert cfg.decimation == 4
    assert cfg.sim.mujoco.timestep == 0.005
    assert cfg.sim.nconmax >= 120
    assert cfg.sim.mujoco.iterations >= 20

    # Active reward sign invariants
    assert cfg.rewards["track_linear_velocity"].weight > 0
    assert cfg.rewards["track_angular_velocity"].weight > 0
    assert cfg.rewards["vel_progress"].weight > 0
    assert cfg.rewards["gait_swing_height"].weight > 0
    assert cfg.rewards["ref_gait_tracking"].weight > 0
    assert cfg.rewards["ref_thumb_tracking"].weight > 0
    assert cfg.rewards["standing_pose"].weight > 0
    assert cfg.rewards["standing_contact_all"].weight > 0
    assert "ema_yaw_drift" in cfg.rewards
    assert "ema_ortho_vel" in cfg.rewards
    assert "ema_foot_propulsion" in cfg.rewards
    assert "action_acc_l2" in cfg.rewards
    assert cfg.scene.num_envs == 2048
    assert cfg.rewards["palm_contact"].weight < 0
    assert cfg.rewards["self_collision"].weight < 0
    assert cfg.rewards["base_height"].weight < 0
    assert cfg.rewards["action_rate_l2"].weight < 0
    assert "nan_state" in cfg.terminations
    assert cfg.events["base_com"].mode == "reset"

    play_cfg = make_hermit_crab_env_cfg(play=True)
    assert play_cfg.curriculum == {}
    assert play_cfg.observations["actor"].enable_corruption is False


def test_hermit_crab_rollout_obs_action_dims_and_omni_commands() -> None:
    cfg = make_hermit_crab_env_cfg(play=True)
    cfg.scene.num_envs = 16
    device = "cuda:0" if torch.cuda.is_available() else "cpu"

    env = ManagerBasedRlEnv(cfg=cfg, device=device)
    try:
        obs, _ = env.reset()
        assert obs["actor"].shape == (16, 71), f"Expected actor obs (16, 71), got {obs['actor'].shape}"
        assert obs["critic"].shape == (16, 104), f"Expected critic obs (16, 104), got {obs['critic'].shape}"
        assert env.action_manager.total_action_dim == 20

        # Omnidirectional command invariant in play mode: finite 3D twist command
        cmds = env.command_manager.get_command("twist")
        assert cmds is not None
        assert cmds.shape == (16, 3)
        assert torch.isfinite(cmds).all()

        for _ in range(10):
            actions = torch.zeros((16, 20), device=device)
            obs, rew, terminated, _, _ = env.step(actions)
            assert torch.isfinite(obs["actor"]).all()
            assert torch.isfinite(obs["critic"]).all()
            assert torch.isfinite(rew).all()
            assert not terminated.any(), "Robot fell immediately on zero action at HOME"
    finally:
        env.close()


def test_locomotion_template_equivalence_and_task_tuning_overrides() -> None:
    """Verify all 3 patterns share the same 4-zone reward schema while applying per-task tuning."""
    spider = make_spider_env_cfg(play=False)
    crab = make_crab_env_cfg(play=False)
    hermit = make_hermit_crab_env_cfg(play=False)

    # Identical 4-zone reward schema and curriculum slots across all 3 patterns
    assert set(spider.rewards.keys()) == set(crab.rewards.keys()) == set(hermit.rewards.keys())
    assert set(spider.curriculum.keys()) == set(crab.curriculum.keys()) == set(hermit.curriculum.keys())

    # Router equivalence
    assert set(make_locomotion_env_cfg("spider").rewards.keys()) == set(spider.rewards.keys())
    assert set(make_locomotion_env_cfg("crab").rewards.keys()) == set(crab.rewards.keys())
    assert set(make_locomotion_env_cfg("hermit_crab").rewards.keys()) == set(hermit.rewards.keys())

    # Verified per-task tuning differences
    spider_yaw_stages = spider.curriculum["ema_yaw_drift_ramp"].params["weight_stages"]
    crab_yaw_stages = crab.curriculum["ema_yaw_drift_ramp"].params["weight_stages"]
    hermit_yaw_stages = hermit.curriculum["ema_yaw_drift_ramp"].params["weight_stages"]
    assert [(s.step, s.weight) for s in spider_yaw_stages] == [
        (0, 0.0),
        (600 * NUM_STEPS_PER_ENV, -4.0),
        (1300 * NUM_STEPS_PER_ENV, -8.0),
    ]
    assert spider_yaw_stages == crab_yaw_stages
    assert [(s.step, s.weight) for s in hermit_yaw_stages] == [
        (0, 0.0),
        (600 * NUM_STEPS_PER_ENV, -8.0),
        (1300 * NUM_STEPS_PER_ENV, -16.0),
    ]

    # Per-task PPO runner max_iterations
    assert make_spider_rl_cfg().max_iterations == 2600
    assert make_crab_rl_cfg().max_iterations == 2600
    assert make_hermit_crab_rl_cfg().max_iterations == 3200
    assert make_locomotion_rl_cfg(HERMIT_CRAB_PROFILE).max_iterations == 3200

    # Any shared default field can be overridden per-task via LocomotionTuningCfg
    custom_tuning = LocomotionTuningCfg(
        base_height_weight=-30.0,
        action_rate_stages=(RewardWeightStage(step=0, weight=-0.05),),
        max_iterations=1800,
    )
    custom_env = build_locomotion_env_cfg(CRAB_PROFILE, custom_tuning, play=False)
    custom_rl = build_locomotion_rl_cfg(SPIDER_PROFILE, custom_tuning)
    assert custom_env.rewards["base_height"].weight == -30.0
    assert custom_env.curriculum["action_rate_weight"].params["weight_stages"] == (
        RewardWeightStage(step=0, weight=-0.05),
    )
    assert custom_rl.max_iterations == 1800
