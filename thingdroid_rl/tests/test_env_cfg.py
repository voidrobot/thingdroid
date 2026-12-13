"""Tests for ThingDroid hermit-crab locomotion environment config, dimensions, and rollout stability."""

from __future__ import annotations

import dataclasses

import pytest
import torch
from mjlab.envs import ManagerBasedRlEnv

from thingdroid_rl.tasks.common import NUM_STEPS_PER_ENV, RewardWeightStage
from thingdroid_rl.tasks.locomotion import (
    CRAB_PROFILE,
    HERMIT_CRAB_PROFILE,
    LOCOMOTION_PROFILES,
    SPIDER_PROFILE,
    LocomotionTuningCfg,
    OmniCommandStage,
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
        assert obs["critic"].shape == (16, 114), f"Expected critic obs (16, 114), got {obs['critic'].shape}"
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
    assert make_crab_rl_cfg().max_iterations == 3200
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
    assert custom_env.rewards["action_rate_l2"].weight == -0.05
    assert custom_env.curriculum["action_rate_weight"].params["weight_stages"] == (
        RewardWeightStage(step=0, weight=-0.05),
    )
    assert custom_rl.max_iterations == 1800


@pytest.mark.parametrize("profile_name", ["spider", "crab", "hermit_crab"])
def test_locomotion_train_rollout_and_curriculum_sweep(profile_name: str) -> None:
    """Execute play=False rollout across curriculum stages so all 10 curricula and 0-init rewards run."""
    cfg = make_locomotion_env_cfg(profile_name, play=False)
    cfg.scene.num_envs = 8
    device = "cuda:0" if torch.cuda.is_available() else "cpu"

    env = ManagerBasedRlEnv(cfg=cfg, device=device)
    try:
        env.reset()
        all_ids = torch.arange(env.num_envs, device=device)
        for iter_idx in (0, 600, 1400, 1800):
            env.common_step_counter = iter_idx * NUM_STEPS_PER_ENV
            env.curriculum_manager.compute(all_ids)
            for _ in range(3):
                obs, rew, _, _, _ = env.step(torch.zeros((8, 20), device=device))
                assert torch.isfinite(obs["actor"]).all()
                assert torch.isfinite(obs["critic"]).all()
                assert torch.isfinite(rew).all()

        # At iter 1800, all 5 zero-init rewards must have non-zero curriculum weights
        for term_name in (
            "action_acc_l2",
            "ema_yaw_drift",
            "ema_ortho_vel",
            "ema_foot_propulsion",
            "standing_joint_stillness",
        ):
            term_cfg = env.reward_manager.get_term_cfg(term_name)
            assert term_cfg.weight != 0.0, f"{term_name} weight stayed 0 at iter 1800"
    finally:
        env.close()


def test_omni_command_sampler_nonzero_and_validation() -> None:
    """Verify OmniCommandStage rejects invalid probs and omni mode emits non-zero (vx, vy, wz)."""
    with pytest.raises(ValueError):
        OmniCommandStage(0, -0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1)
    with pytest.raises(ValueError):
        OmniCommandStage(0, 0.3, 0.3, 0.2, 0.2, 0.1, 0.1, 0.1)

    cfg = make_crab_env_cfg(play=True)
    cfg.scene.num_envs = 64
    cmd_cfg = cfg.commands["twist"]
    cmd_cfg.forward_prob = 0.0
    cmd_cfg.backward_prob = 0.0
    cmd_cfg.crab_pos_prob = 0.0
    cmd_cfg.crab_neg_prob = 0.0
    cmd_cfg.turn_pos_prob = 0.0
    cmd_cfg.turn_neg_prob = 0.0
    cmd_cfg.omni_prob = 1.0

    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    env = ManagerBasedRlEnv(cfg=cfg, device=device)
    try:
        env.reset()
        cmds = env.command_manager.get_command("twist")
        assert cmds is not None
        assert (cmds[:, 0].abs() > 1e-4).any()
        assert (cmds[:, 1].abs() > 1e-4).any()
        assert (cmds[:, 2].abs() > 1e-4).any()
    finally:
        env.close()


def test_locomotion_profile_immutability_and_router_preservation() -> None:
    """Verify frozen profiles, immutable registry, router preservation, and home_frame deepcopy."""
    with pytest.raises(TypeError):
        LOCOMOTION_PROFILES["custom"] = CRAB_PROFILE  # type: ignore[index]
    with pytest.raises(dataclasses.FrozenInstanceError):
        CRAB_PROFILE.target_height = 0.99  # type: ignore[misc]

    custom_prof = dataclasses.replace(CRAB_PROFILE, target_height=0.195)
    env_cfg = make_locomotion_env_cfg(custom_prof, play=True)
    assert env_cfg.rewards["base_height"].params["target_height"] == pytest.approx(0.195)

    orig_j00 = CRAB_PROFILE.home_frame.joint_pos["joint00"]
    env_cfg.scene.entities["robot"].init_state.joint_pos["joint00"] = 999.0
    assert CRAB_PROFILE.home_frame.joint_pos["joint00"] == orig_j00


@pytest.mark.parametrize("profile_name", ["spider", "crab", "hermit_crab"])
def test_home_frame_zero_soft_limit_violations_and_linear_curriculum(profile_name: str) -> None:
    """Verify B-4 (0 soft-limit violations at HOME_FRAME) and B-8 (linear curriculum interpolation)."""
    cfg = make_locomotion_env_cfg(profile_name, play=False)
    cfg.scene.num_envs = 4
    device = "cuda:0" if torch.cuda.is_available() else "cpu"

    env = ManagerBasedRlEnv(cfg=cfg, device=device)
    try:
        env.reset()
        robot = env.scene["robot"]
        q = robot.data.default_joint_pos[0]
        limits = robot.data.soft_joint_pos_limits[0]
        below = torch.clamp(limits[:, 0] - q, min=0.0)
        above = torch.clamp(q - limits[:, 1], min=0.0)
        total_viol = float((below + above).sum().item())
        assert total_viol == pytest.approx(0.0, abs=1e-6), (
            f"{profile_name} HOME_FRAME violates soft joint limits by {total_viol:.5f} rad"
        )

        # Verify plateau preserved at iter 300 and smooth ramp midpoint at iter 650 (600 -> 700)
        env.common_step_counter = 300 * NUM_STEPS_PER_ENV
        env.curriculum_manager.compute(torch.arange(env.num_envs, device=device))
        assert env.reward_manager.get_term_cfg("ema_yaw_drift").weight == pytest.approx(0.0)
        env.common_step_counter = 650 * NUM_STEPS_PER_ENV
        env.curriculum_manager.compute(torch.arange(env.num_envs, device=device))
        expected_yaw = -4.0 if profile_name == "hermit_crab" else -2.0
        assert env.reward_manager.get_term_cfg("ema_yaw_drift").weight == pytest.approx(expected_yaw)
    finally:
        env.close()
