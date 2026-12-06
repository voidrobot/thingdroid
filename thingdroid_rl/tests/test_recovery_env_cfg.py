"""Tests for ThingDroid fall-recovery configs, profile SSOT, cache isolation, and rollouts."""

from __future__ import annotations

import numpy as np
import pytest
import torch
from mjlab.envs import ManagerBasedRlEnv

from thingdroid_rl.tasks.recovery import (
    HERMIT_CRAB_RECOVERY_PROFILE,
    RECOVERY_BUCKETS,
    RECOVERY_LEGACY_TASK_ID,
    RECOVERY_PROFILES,
    RecoveryProfile,
    get_recovery_profile,
    get_recovery_state,
    make_recovery_env_cfg,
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
        assert obs["critic"].shape == (10, 99)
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
        )
        assert torch.isfinite(ref_r).all() and (ref_r > 0.5).all()
    finally:
        env.close()
