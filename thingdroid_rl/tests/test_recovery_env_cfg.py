"""Tests for ThingDroid fall-recovery configs, profile SSOT, cache isolation, and rollouts."""

from __future__ import annotations

import dataclasses

import numpy as np
import pytest
import torch
from mjlab.envs import ManagerBasedRlEnv

from thingdroid_rl.tasks.common import NUM_STEPS_PER_ENV, RewardWeightStage
from thingdroid_rl.tasks.recovery import (
    CRAB_RECOVERY_PROFILE,
    HERMIT_CRAB_RECOVERY_PROFILE,
    RECOVERY_BUCKETS,
    RECOVERY_LEGACY_TASK_ID,
    RECOVERY_PROFILES,
    SPIDER_RECOVERY_PROFILE,
    RecoveryProfile,
    RecoveryTuningCfg,
    build_recovery_env_cfg,
    build_recovery_rl_cfg,
    get_recovery_profile,
    get_recovery_state,
    make_crab_recovery_env_cfg,
    make_hermit_crab_recovery_env_cfg,
    make_recovery_env_cfg,
    make_recovery_rl_cfg,
    make_spider_recovery_env_cfg,
    make_thing_recovery_env_cfg,
    recovery_ref_tracking,
)
from thingdroid_rl.tasks.recovery.rewards import _get_recovery_settle_q


def test_recovery_profile_immutability_and_lookup() -> None:
    assert get_recovery_profile(RECOVERY_LEGACY_TASK_ID) == HERMIT_CRAB_RECOVERY_PROFILE
    for name, profile in RECOVERY_PROFILES.items():
        assert get_recovery_profile(name) == profile
        assert get_recovery_profile(profile.task_id) == profile
        assert isinstance(hash(profile), int)
        assert len(profile.target_rot) == 4
        with pytest.raises(TypeError):
            RECOVERY_PROFILES["injected"] = profile  # type: ignore[index]
    with pytest.raises(KeyError):
        get_recovery_profile("nonexistent_profile")


@pytest.mark.parametrize("profile", list(RECOVERY_PROFILES.values()), ids=list(RECOVERY_PROFILES))
def test_recovery_env_cfg_and_waypoints_invariants(profile: RecoveryProfile) -> None:
    assert profile.waypoints_npz.is_file()
    with np.load(profile.waypoints_npz) as data:
        for bucket in RECOVERY_BUCKETS:
            assert bucket in data.files
            arr = data[bucket]
            assert arr.shape == (4, 20)
            assert np.isfinite(arr).all()

    cfg = make_recovery_env_cfg(profile=profile, play=False)
    assert cfg.decimation == 4
    assert cfg.sim.mujoco.timestep == 0.005
    assert cfg.episode_length_s == 7.0
    assert cfg.events["base_com"].mode == "reset"
    assert "nan_state" in cfg.terminations
    assert "fell_over" not in cfg.terminations
    assert cfg.commands == {}

    assert cfg.rewards["recovery_ref_tracking"].params["waypoints_path"] == str(profile.waypoints_npz)
    assert cfg.rewards["recovery_ref_tracking"].params["settle_q_offsets"] == profile.settle_q_offsets
    assert cfg.rewards["recovery_home_pose"].params["target_rot"] == profile.target_rot
    assert cfg.rewards["recovery_home_pose"].params["settle_q_offsets"] == profile.settle_q_offsets
    assert cfg.rewards["recovery_height"].params["target_height"] == profile.target_height
    assert cfg.rewards["recovery_height"].params["target_rot"] == profile.target_rot
    assert cfg.rewards["recovery_orientation"].params["target_rot"] == profile.target_rot
    assert cfg.rewards["recovery_stillness"].params["min_z"] == profile.stillness_min_z
    assert cfg.rewards["recovery_stillness"].params["target_rot"] == profile.target_rot
    assert cfg.rewards["recovery_upright"].params["target_rot"] == profile.target_rot
    assert cfg.rewards["recovery_upright"].params["handoff_root_z_min"] == profile.handoff_root_z_min
    assert cfg.rewards["recovery_success"].params["target_rot"] == profile.target_rot
    assert cfg.rewards["recovery_success"].params["handoff_root_z_min"] == profile.handoff_root_z_min
    assert cfg.events["reset_recovery"].params["target_rot"] == profile.target_rot
    assert cfg.events["reset_recovery"].params["target_z"] == profile.target_z

    play_cfg = make_recovery_env_cfg(profile=profile, play=True)
    assert play_cfg.curriculum == {}
    assert play_cfg.observations["actor"].enable_corruption is False


@pytest.mark.parametrize("profile", list(RECOVERY_PROFILES.values()), ids=list(RECOVERY_PROFILES))
def test_recovery_rollout_cache_isolation_and_crouch_regression(profile: RecoveryProfile) -> None:
    cfg = make_recovery_env_cfg(profile=profile, play=True)
    cfg.scene.num_envs = 10
    device = "cuda:0" if torch.cuda.is_available() else "cpu"

    env = ManagerBasedRlEnv(cfg=cfg, device=device)
    try:
        obs, _ = env.reset()
        assert obs["actor"].shape == (10, 66)
        assert obs["critic"].shape == (10, 106)
        assert env.action_manager.total_action_dim == 20

        state = get_recovery_state(env)
        assert state is not None
        assert state.bucket_idx.shape == (10,)
        assert (state.bucket_idx >= 0).all() and (state.bucket_idx < len(RECOVERY_BUCKETS)).all()

        # Verify _SETTLE_Q_CACHE isolates differing settle_q_offsets on the same env instance.
        asset_cfg = cfg.rewards["recovery_home_pose"].params["asset_cfg"]
        q_empty = _get_recovery_settle_q(env, asset_cfg, settle_q_offsets=())
        q_shifted = _get_recovery_settle_q(env, asset_cfg, settle_q_offsets=(("joint21", -0.05),))
        assert not torch.allclose(q_empty, q_shifted)

        for _ in range(10):
            obs, rew, _, _, _ = env.step(torch.zeros((10, 20), device=device))
            assert torch.isfinite(obs["actor"]).all()
            assert torch.isfinite(obs["critic"]).all()
            assert torch.isfinite(rew).all()

        # Regression: when crouch_prob=1.0, recovery_ref_tracking must target q_settle, not a fall bucket
        reset_term = env.event_manager.get_term_cfg("reset_recovery")
        reset_term.params["crouch_prob"] = 1.0
        reset_term.params["crouch_depth"] = 0.3
        env.reset()
        state = get_recovery_state(env)
        assert state is not None and state.is_crouch.all()
        ref_r = recovery_ref_tracking(
            env,
            waypoints_path=profile.waypoints_npz,
            settle_q_offsets=profile.settle_q_offsets,
            target_rot=profile.target_rot,
        )
        assert torch.isfinite(ref_r).all() and (ref_r > 0.5).all()
    finally:
        env.close()


def test_recovery_template_equivalence_and_router_preservation() -> None:
    """Verify 4-tier symmetry with locomotion: shared schema, string dispatch, deepcopy, overrides."""
    hc = make_hermit_crab_recovery_env_cfg(play=False)
    sp = make_spider_recovery_env_cfg(play=False)
    cr = make_crab_recovery_env_cfg(play=False)
    th = make_thing_recovery_env_cfg(play=False)
    assert set(hc.rewards.keys()) == set(sp.rewards.keys()) == set(cr.rewards.keys()) == set(th.rewards.keys())
    assert (
        set(hc.curriculum.keys())
        == set(sp.curriculum.keys())
        == set(cr.curriculum.keys())
        == set(th.curriculum.keys())
    )

    # String dispatch works on both env_cfg and rl_cfg routers
    assert set(make_recovery_env_cfg("spider").rewards.keys()) == set(sp.rewards.keys())
    assert make_recovery_rl_cfg("crab").experiment_name == CRAB_RECOVERY_PROFILE.experiment_name

    # Custom profile fields are preserved and target_frame is deep-copied
    custom_prof = dataclasses.replace(CRAB_RECOVERY_PROFILE, target_height=0.145)
    custom_cfg = make_recovery_env_cfg(custom_prof, play=True)
    assert custom_cfg.rewards["recovery_height"].params["target_height"] == pytest.approx(0.145)
    orig_j00 = CRAB_RECOVERY_PROFILE.target_frame.joint_pos["joint00"]
    custom_cfg.scene.entities["robot"].init_state.joint_pos["joint00"] = 999.0
    assert CRAB_RECOVERY_PROFILE.target_frame.joint_pos["joint00"] == orig_j00

    # Custom tuning override
    custom_tuning = RecoveryTuningCfg(
        recovery_orientation_weight=7.5,
        ref_decay_stages=(RewardWeightStage(step=0, weight=6.0),),
        max_iterations=1600,
    )
    t_env = build_recovery_env_cfg(SPIDER_RECOVERY_PROFILE, custom_tuning, play=False)
    t_rl = build_recovery_rl_cfg(SPIDER_RECOVERY_PROFILE, custom_tuning)
    assert t_env.rewards["recovery_orientation"].weight == 7.5
    assert t_env.rewards["recovery_ref_tracking"].weight == 6.0
    assert t_rl.max_iterations == 1600


@pytest.mark.parametrize("profile_name", ["hermit_crab", "spider", "crab", "thing"])
def test_recovery_train_rollout_curriculum_and_live_palm_sensor(profile_name: str) -> None:
    """Run play=False curricula, settling window rewards, and verify palm_ground_contact fires."""
    cfg = make_recovery_env_cfg(profile_name, play=False)
    cfg.scene.num_envs = 4
    device = "cuda:0" if torch.cuda.is_available() else "cpu"

    env = ManagerBasedRlEnv(cfg=cfg, device=device)
    try:
        env.reset()
        all_ids = torch.arange(env.num_envs, device=device)
        for iter_idx in (0, 300, 600, 1000):
            env.common_step_counter = iter_idx * NUM_STEPS_PER_ENV
            env.curriculum_manager.compute(all_ids)
            env.episode_length_buf[:] = 230  # Exercise settling gate rewards
            obs, rew, _, _, _ = env.step(torch.zeros((4, 20), device=device))
            assert torch.isfinite(obs["actor"]).all()
            assert torch.isfinite(obs["critic"]).all()
            assert torch.isfinite(rew).all()

        # Regression guard for C1: palm_ground_contact must report found > 0 when palm touches ground
        robot = env.scene["robot"]
        pos = env.scene.env_origins.clone()
        pos[:, 2] += 0.015
        rot = torch.tensor([[1.0, 0.0, 0.0, 0.0]], device=device).expand(4, -1)
        vel = torch.zeros((4, 6), device=device)
        robot.write_root_state_to_sim(torch.cat([pos, rot, vel], dim=-1), env_ids=all_ids)
        q_zero = torch.zeros((4, 20), device=device)
        robot.write_joint_state_to_sim(q_zero, q_zero, env_ids=all_ids)
        env.sim.forward()
        env.step(torch.zeros((4, 20), device=device))
        palm_sensor = env.scene["palm_ground_contact"]
        assert palm_sensor.data.found is not None
        assert (palm_sensor.data.found > 0).any(), "palm_ground_contact sensor returned all zeros"
    finally:
        env.close()
