"""Tests for ThingDroid hermit-crab locomotion environment config, dimensions, and rollout stability."""

from __future__ import annotations

import torch
from mjlab.envs import ManagerBasedRlEnv

from thingdroid_rl.tasks.locomotion import make_hermit_crab_env_cfg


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
    assert cfg.rewards["ang_progress"].weight > 0
    assert cfg.rewards["gait_contact_match"].weight > 0
    assert cfg.rewards["gait_swing_height"].weight > 0
    assert cfg.rewards["ref_gait_tracking"].weight > 0
    assert cfg.rewards["ref_thumb_tracking"].weight > 0
    assert cfg.rewards["standing_pose"].weight > 0
    assert cfg.rewards["standing_contact_all"].weight > 0
    assert "ema_yaw_drift" in cfg.rewards
    assert "ema_ortho_vel" in cfg.rewards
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


def test_hermit_crab_rollout_obs_action_dims_and_diff_drive_commands() -> None:
    cfg = make_hermit_crab_env_cfg(play=True)
    cfg.scene.num_envs = 16
    device = "cuda:0" if torch.cuda.is_available() else "cpu"

    env = ManagerBasedRlEnv(cfg=cfg, device=device)
    try:
        obs, _ = env.reset()
        assert obs["actor"].shape == (16, 71), f"Expected actor obs (16, 71), got {obs['actor'].shape}"
        assert obs["critic"].shape == (16, 104), f"Expected critic obs (16, 104), got {obs['critic'].shape}"
        assert env.action_manager.total_action_dim == 20

        # Differential-drive command invariant in play mode: vx == 0, vy >= 0, curriculum does not clobber
        cmds = env.command_manager.get_command("twist")
        assert cmds is not None
        assert torch.allclose(cmds[:, 0], torch.zeros_like(cmds[:, 0]), atol=1e-6)
        assert (cmds[:, 1] >= -1e-6).all()

        for _ in range(10):
            actions = torch.zeros((16, 20), device=device)
            obs, rew, terminated, _, _ = env.step(actions)
            assert torch.isfinite(obs["actor"]).all()
            assert torch.isfinite(obs["critic"]).all()
            assert torch.isfinite(rew).all()
            assert not terminated.any(), "Robot fell immediately on zero action at HOME"
    finally:
        env.close()
