"""Offline Gate 2 reward margin audit for ThingDroid fall-recovery (zero RL training needed).

Compares exact per-term `RewardManager` step rewards between:
1. Active CEM waypoint recovery rollout vs passive collapsed pose (`q_settle` hold on floor)
   for `palm_collapse` and representative tilted buckets.
2. Clean upright home hold vs upright jitter (`±0.10` alternating action) during the settling window.

Usage:
    uv run --project thingdroid/thingdroid_rl python \
        thingdroid/thingdroid_rl/scripts/audit_recovery_margins.py --profile hermit_crab
"""

from __future__ import annotations

import argparse

import numpy as np
import torch
from mjlab.envs import ManagerBasedRlEnv
from mjlab.managers.scene_entity_config import SceneEntityCfg

from thingdroid_rl.tasks.common import NUM_STEPS_PER_ENV
from thingdroid_rl.tasks.recovery import (
    RECOVERY_BUCKETS,
    get_recovery_profile,
    make_recovery_env_cfg,
    orientation_alignment,
)


def _rollout_bucket_reward(
    env: ManagerBasedRlEnv,
    bucket_idx: int,
    wps: torch.Tensor | None,
    *,
    action_scale: float,
    seg_steps: int = 12,
    steps: int = 120,
    upright_start: bool = False,
    jitter_amp: float = 0.0,
) -> tuple[dict[str, float], dict[str, float]]:
    """Run one deterministic rollout and return `(per-term weighted step rewards, final metrics)`."""
    device = env.device
    robot = env.scene["robot"]
    reset_term = env.event_manager.get_term_cfg("reset_recovery")
    probs = [0.0] * len(RECOVERY_BUCKETS)
    probs[bucket_idx] = 1.0
    reset_term.params["bucket_probs"] = tuple(probs)
    reset_term.params["tilt_scale"] = 0.85
    reset_term.params["joint_noise_scale"] = 0.0

    torch.manual_seed(0)
    env.reset()
    default_q = robot.data.default_joint_pos[0]
    step_dt = float(env.step_dt)

    if upright_start:
        env_ids = torch.arange(env.num_envs, device=device)
        pos = env.scene.env_origins.clone()
        pos[:, 2] += float(reset_term.params["target_z"])
        rot = torch.tensor(reset_term.params["target_rot"], device=device, dtype=torch.float32)
        rot = rot.unsqueeze(0).expand(env.num_envs, -1)
        vel = torch.zeros((env.num_envs, 6), device=device)
        robot.write_root_state_to_sim(torch.cat([pos, rot, vel], dim=-1), env_ids=env_ids)
        q0 = default_q.unsqueeze(0).expand(env.num_envs, -1)
        robot.write_joint_state_to_sim(q0, torch.zeros_like(q0), env_ids=env_ids)
        env.sim.forward()
        # Advance into settling window so settle penalties are active.
        env.episode_length_buf[:] = 220

    init_q = robot.data.joint_pos.clone()
    term_names = list(env.reward_manager.active_terms)
    term_sums = {n: 0.0 for n in term_names}
    total_sum = 0.0

    for t in range(steps):
        if wps is not None:
            num_wps = int(wps.shape[0])
            if t < num_wps * seg_steps:
                seg = t // seg_steps
                alpha = float((t % seg_steps) + 1) / float(seg_steps)
                q_prev = init_q if seg == 0 else wps[seg - 1].unsqueeze(0).expand_as(init_q)
                q_next = wps[seg].unsqueeze(0).expand_as(init_q)
                q_cmd = (1.0 - alpha) * q_prev + alpha * q_next
            else:
                q_cmd = wps[-1].unsqueeze(0).expand_as(init_q)
            act = (q_cmd - default_q.unsqueeze(0)) / action_scale
        elif jitter_amp > 0.0:
            sign = 1.0 if (t % 2 == 0) else -1.0
            act = torch.full((env.num_envs, 20), sign * jitter_amp, device=device)
        else:
            act = torch.zeros((env.num_envs, 20), device=device)

        _, rew, _, _, _ = env.step(act)
        total_sum += float(rew.mean().item())
        step_buf = env.reward_manager._step_reward  # noqa: SLF001
        for idx, name in enumerate(term_names):
            term_sums[name] += float(step_buf[:, idx].mean().item())

    denom = max(steps, 1)
    breakdown = {k: v / denom for k, v in term_sums.items()}
    breakdown["TOTAL"] = (total_sum / denom) / step_dt
    _, cos_sim = orientation_alignment(
        env, SceneEntityCfg("robot"), target_rot=reset_term.params["target_rot"]
    )
    metrics = {
        "z_end": float(robot.data.root_link_pos_w[:, 2].mean().item()),
        "cos_g": float(cos_sim.mean().item()),
    }
    return breakdown, metrics


def _print_comparison(
    title: str,
    good_label: str,
    good_r: dict[str, float],
    good_m: dict[str, float],
    bad_label: str,
    bad_r: dict[str, float],
    bad_m: dict[str, float],
) -> bool:
    print(f"\n=== {title} ===")
    print(
        f"  {good_label}: z={good_m['z_end']:.3f} cos_g={good_m['cos_g']:+.3f} | "
        f"{bad_label}: z={bad_m['z_end']:.3f} cos_g={bad_m['cos_g']:+.3f}"
    )
    print(f"  {'Reward Term':<28} | {good_label:>10} | {bad_label:>10} | {'Diff (G-B)':>10}")
    print("  " + "-" * 67)
    for k in good_r:
        if k == "TOTAL":
            continue
        gv, bv = good_r[k], bad_r[k]
        if abs(gv) < 1e-4 and abs(bv) < 1e-4:
            continue
        print(f"  {k:<28} | {gv:+10.3f} | {bv:+10.3f} | {gv - bv:+10.3f}")
    print("  " + "-" * 67)
    gt, bt = good_r["TOTAL"], bad_r["TOTAL"]
    passed = (gt - bt) > 2.0
    status = "PASS" if passed else "FAIL (conflict!)"
    print(f"  {'TOTAL (per sec)':<28} | {gt:+10.3f} | {bt:+10.3f} | {gt - bt:+10.3f}  <-- {status}")
    return passed


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", default="hermit_crab")
    parser.add_argument("--curriculum-iter", type=int, default=0, help="Curriculum iteration to evaluate.")
    args = parser.parse_args()

    profile = get_recovery_profile(args.profile)
    cfg = make_recovery_env_cfg(profile, play=False)
    cfg.scene.num_envs = 4
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    action_scale = float(cfg.actions["joint_pos"].scale)

    with np.load(profile.waypoints_npz) as data:
        wps_by_bucket = {
            b: torch.as_tensor(data[b], device=device, dtype=torch.float32) for b in RECOVERY_BUCKETS
        }

    env = ManagerBasedRlEnv(cfg=cfg, device=device)
    try:
        env.common_step_counter = args.curriculum_iter * NUM_STEPS_PER_ENV
        env.curriculum_manager.compute(env_ids=torch.arange(env.num_envs, device=device))

        print(f"Recovery Reward Margin Audit: profile={profile.name} | curriculum_iter={args.curriculum_iter}")
        results: list[bool] = []

        # 1. Palm collapse: CEM waypoint recovery vs passive zero-action hold
        g_r, g_m = _rollout_bucket_reward(
            env, 0, wps_by_bucket["palm_collapse"], action_scale=action_scale
        )
        b_r, b_m = _rollout_bucket_reward(env, 0, None, action_scale=action_scale)
        results.append(_print_comparison("palm_collapse", "CEM_recov", g_r, g_m, "Passive_0", b_r, b_m))

        # 2. Upright settle window: Clean home hold vs Jitter 0.10
        g_r, g_m = _rollout_bucket_reward(
            env, 0, None, action_scale=action_scale, steps=80, upright_start=True
        )
        b_r, b_m = _rollout_bucket_reward(
            env, 0, None, action_scale=action_scale, steps=80, upright_start=True, jitter_amp=0.10
        )
        results.append(_print_comparison("Upright Settle", "Clean_hold", g_r, g_m, "Jitter_0.1", b_r, b_m))

        passed_n = sum(results)
        print(f"\nSummary: {passed_n}/{len(results)} PASS")
        if passed_n < len(results):
            raise SystemExit(1)
    finally:
        env.close()


if __name__ == "__main__":
    main()
