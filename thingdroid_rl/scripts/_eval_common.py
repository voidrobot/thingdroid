"""Shared evaluation bootstrap helpers for ThingDroid RL checkpoint evaluators."""

from __future__ import annotations

import dataclasses
from pathlib import Path
from typing import Any

import torch
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls

import thingdroid_rl.tasks  # noqa: F401  # Ensure ThingDroid tasks are registered.


def validate_eval_args(checkpoint: str, num_envs: int, steps: int, *, min_steps: int = 1) -> Path:
    """Validate common CLI evaluation arguments before allocating GPU simulation buffers."""
    ckpt_path = Path(checkpoint)
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"Checkpoint file not found: {ckpt_path}")
    if num_envs <= 0:
        raise ValueError(f"--num-envs must be > 0, got {num_envs}")
    if steps < min_steps:
        raise ValueError(f"--steps must be >= {min_steps}, got {steps}")
    return ckpt_path


def load_eval_session(
    task_id: str,
    checkpoint: Path | str,
    *,
    num_envs: int,
    episode_length_s: float,
    device: str | None = None,
) -> tuple[ManagerBasedRlEnv, RslRlVecEnvWrapper, Any, str]:
    """Build a play-mode env + wrapper matching `rl_cfg.clip_actions` and load the policy."""
    resolved_device = device or ("cuda:0" if torch.cuda.is_available() else "cpu")
    env_cfg = load_env_cfg(task_id, play=True)
    env_cfg.scene.num_envs = num_envs
    env_cfg.episode_length_s = episode_length_s

    rl_cfg = load_rl_cfg(task_id)
    env = ManagerBasedRlEnv(cfg=env_cfg, device=resolved_device)
    try:
        vec_env = RslRlVecEnvWrapper(env, clip_actions=rl_cfg.clip_actions)
        train_cfg = dataclasses.asdict(rl_cfg)
        for key in ("actor", "critic"):
            if isinstance(train_cfg.get(key), dict):
                train_cfg[key] = {ak: av for ak, av in train_cfg[key].items() if av is not None}

        runner_cls = load_runner_cls(task_id)
        runner = runner_cls(vec_env, train_cfg, log_dir=None, device=resolved_device)
        runner.load(str(checkpoint))
        policy = runner.get_inference_policy(device=resolved_device)
        return env, vec_env, policy, resolved_device
    except Exception:
        env.close()
        raise
