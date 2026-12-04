"""Tests for ThingDroid 5-finger velocity environment config, dimensions, and step stability."""

from __future__ import annotations

import torch
from mjlab.envs import ManagerBasedRlEnv

from thingdroid_rl.tasks.thingdroid_velocity_env_cfg import make_thingdroid_velocity_env_cfg


def test_env_cfg_invariants() -> None:
    cfg = make_thingdroid_velocity_env_cfg(play=False)

    assert cfg.decimation == 4
    assert cfg.sim.mujoco.timestep == 0.005
    assert cfg.sim.nconmax >= 120
    assert cfg.sim.mujoco.iterations >= 20

    # Reward sign invariants
    assert cfg.rewards["track_linear_velocity"].weight > 0
    assert cfg.rewards["track_angular_velocity"].weight > 0
    assert cfg.rewards["upright"].weight > 0
    assert cfg.rewards["air_time"].weight > 0
    assert cfg.rewards["pose"].weight > 0
    assert cfg.rewards["palm_contact"].weight < 0
    assert cfg.rewards["self_collision"].weight < 0
    assert cfg.rewards["base_height"].weight < 0
    assert cfg.rewards["action_rate_l2"].weight < 0
    assert "nan_state" in cfg.terminations


def test_env_gpu_rollout_obs_action_dims_and_axis_aligned_commands() -> None:
    cfg = make_thingdroid_velocity_env_cfg(play=True)
    cfg.scene.num_envs = 16
    cfg.events["reset_robot_joints"].params["position_range"] = (0.0, 0.0)
    cfg.events["reset_base"].params["velocity_range"] = {}
    device = "cuda:0" if torch.cuda.is_available() else "cpu"

    env = ManagerBasedRlEnv(cfg=cfg, device=device)
    try:
        obs, _ = env.reset()
        assert obs["actor"].shape == (16, 69), f"Expected actor obs (16, 69), got {obs['actor'].shape}"
        assert env.action_manager.total_action_dim == 20

        # Verify axis-aligned command invariant: at most 1 non-zero component per env
        cmds = env.command_manager.get_command("twist")
        nonzero_counts = (cmds.abs() > 1e-6).sum(dim=1)
        assert (nonzero_counts <= 1).all(), f"Non-axis-aligned commands found: {cmds}"

        # Step 10 times with small random actions and verify finite outputs
        for _ in range(10):
            actions = torch.zeros((16, 20), device=device)
            obs, rew, terminated, truncated, _ = env.step(actions)
            assert torch.isfinite(obs["actor"]).all()
            assert torch.isfinite(obs["critic"]).all()
            assert torch.isfinite(rew).all()
            assert not terminated.any(), "Robot fell immediately on zero action at HOME"
    finally:
        env.close()
