"""Tests for ThingDroid fall-recovery environment configs, 5-bucket reset, and crouch regression."""

from __future__ import annotations

import pytest
import torch
from mjlab.envs import ManagerBasedRlEnv

from thingdroid_rl.tasks.recovery import (
    HERMIT_CRAB_RECOVERY_PROFILE,
    RECOVERY_BUCKETS,
    RECOVERY_PROFILES,
    RECOVERY_WAYPOINTS_NPZ,
    RecoveryProfile,
    get_recovery_profile,
    get_recovery_state,
    make_recovery_env_cfg,
    recovery_ref_tracking,
)


@pytest.mark.parametrize("profile", list(RECOVERY_PROFILES.values()), ids=list(RECOVERY_PROFILES))
def test_recovery_env_cfg_invariants(profile: RecoveryProfile) -> None:
    assert profile.waypoints_npz.is_file()
    assert get_recovery_profile(profile.name) == profile
    assert get_recovery_profile(profile.task_id) == profile
    cfg = make_recovery_env_cfg(profile=profile, play=False)
    assert cfg.decimation == 4
    assert cfg.sim.mujoco.timestep == 0.005
    assert cfg.episode_length_s == 7.0
    assert cfg.events["base_com"].mode == "reset"
    assert "nan_state" in cfg.terminations
    assert "fell_over" not in cfg.terminations
    assert cfg.commands == {}
    assert cfg.rewards["recovery_height"].params["target_height"] == profile.target_height
    assert cfg.rewards["recovery_stillness"].params["min_z"] == profile.stillness_min_z
    assert (
        cfg.rewards["recovery_upright"].params["handoff_root_z_min"]
        == profile.handoff_root_z_min
    )
    assert cfg.rewards["recovery_orientation"].params["target_rot"] == profile.target_rot
    assert cfg.events["reset_recovery"].params["target_rot"] == profile.target_rot
    assert cfg.events["reset_recovery"].params["target_z"] == profile.target_z

    play_cfg = make_recovery_env_cfg(profile=profile, play=True)
    assert play_cfg.curriculum == {}
    assert play_cfg.observations["actor"].enable_corruption is False


def test_recovery_rollout_and_crouch_ref_tracking_regression() -> None:
    assert RECOVERY_WAYPOINTS_NPZ.is_file()
    cfg = make_recovery_env_cfg(profile=HERMIT_CRAB_RECOVERY_PROFILE, play=True)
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
        ref_r = recovery_ref_tracking(env)
        assert torch.isfinite(ref_r).all() and (ref_r > 0.5).all()
    finally:
        env.close()
