"""Tests for ThingDroid fall-recovery environment config, 5-bucket reset, and crouch regression."""

from __future__ import annotations

import torch
from mjlab.envs import ManagerBasedRlEnv

from thingdroid_rl.tasks.recovery import (
    RECOVERY_BUCKETS,
    RECOVERY_WAYPOINTS_NPZ,
    get_recovery_state,
    make_recovery_env_cfg,
    recovery_ref_tracking,
)


def test_recovery_env_cfg_invariants() -> None:
    assert RECOVERY_WAYPOINTS_NPZ.is_file()
    cfg = make_recovery_env_cfg(play=False)
    assert cfg.decimation == 4
    assert cfg.sim.mujoco.timestep == 0.005
    assert cfg.episode_length_s == 7.0
    assert cfg.events["base_com"].mode == "reset"
    assert "nan_state" in cfg.terminations
    assert "fell_over" not in cfg.terminations
    assert cfg.commands == {}

    play_cfg = make_recovery_env_cfg(play=True)
    assert play_cfg.curriculum == {}
    assert play_cfg.observations["actor"].enable_corruption is False


def test_recovery_rollout_and_crouch_ref_tracking_regression() -> None:
    cfg = make_recovery_env_cfg(play=True)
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
