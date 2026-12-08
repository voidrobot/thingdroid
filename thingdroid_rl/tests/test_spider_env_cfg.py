"""Tests for ThingDroid omnidirectional locomotion patterns (`spider` and `crab`)."""

from __future__ import annotations

import pytest
import torch
from mjlab.envs import ManagerBasedRlEnv

from thingdroid_rl.robot import NOMINAL_TOTAL_MASS_KG
from thingdroid_rl.tasks.locomotion import make_crab_env_cfg, make_spider_env_cfg


@pytest.mark.parametrize(
    "cfg_fn",
    [make_spider_env_cfg, make_crab_env_cfg],
    ids=["spider", "crab"],
)
def test_omni_env_cfg_invariants(cfg_fn) -> None:
    cfg = cfg_fn(play=False)
    assert cfg.decimation == 4
    assert cfg.sim.mujoco.timestep == 0.005
    assert cfg.sim.nconmax >= 120
    assert cfg.sim.njmax == 1500
    assert cfg.events["base_com"].mode == "reset"
    assert "omni_commands" in cfg.curriculum
    assert "yaw_drift" not in cfg.rewards
    assert cfg.rewards["alive"].weight > 0.0
    assert "ema_yaw_drift_ramp" in cfg.curriculum
    assert "ema_ortho_vel_ramp" in cfg.curriculum
    assert "ema_foot_propulsion_ramp" in cfg.curriculum
    assert "action_acc_weight" in cfg.curriculum
    assert cfg.scene.num_envs == 2048

    play_cfg = cfg_fn(play=True)
    assert play_cfg.curriculum == {}
    assert play_cfg.observations["actor"].enable_corruption is False


@pytest.mark.parametrize(
    "cfg_fn",
    [make_spider_env_cfg, make_crab_env_cfg],
    ids=["spider", "crab"],
)
def test_omni_rollout_obs_mass_and_zero_action_stability(cfg_fn) -> None:
    cfg = cfg_fn(play=True)
    cfg.scene.num_envs = 16
    device = "cuda:0" if torch.cuda.is_available() else "cpu"

    env = ManagerBasedRlEnv(cfg=cfg, device=device)
    try:
        obs, _ = env.reset()
        assert obs["actor"].shape == (16, 71)
        assert obs["critic"].shape == (16, 114)
        assert env.action_manager.total_action_dim == 20

        body_mass = env.sim.model.body_mass
        total_masses = body_mass.sum(dim=-1) if body_mass.ndim == 2 else body_mass.sum().unsqueeze(0)
        assert torch.allclose(
            total_masses.cpu(),
            torch.full_like(total_masses.cpu(), NOMINAL_TOTAL_MASS_KG),
            atol=1e-3,
        )

        for _ in range(10):
            obs, rew, terminated, _, _ = env.step(torch.zeros((16, 20), device=device))
            assert torch.isfinite(obs["actor"]).all()
            assert torch.isfinite(obs["critic"]).all()
            assert torch.isfinite(rew).all()
            assert not terminated.any(), "Robot fell immediately on zero action at HOME"
    finally:
        env.close()
