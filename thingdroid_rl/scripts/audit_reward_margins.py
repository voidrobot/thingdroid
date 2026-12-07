"""Offline 10-second reward margin audit on real physics trajectories (zero RL training needed).

Compares exact per-term `RewardManager` step rewards between physically valid CEM reference
gaits and failure modes (standing still under moving command, jittering while standing)
at both early (iter 0) and late (iter 1400) curriculum stages.

Usage:
    uv run --project thingdroid/thingdroid_rl python \
        thingdroid/thingdroid_rl/scripts/audit_reward_margins.py --profile spider
"""

from __future__ import annotations

import argparse
import math

import torch
from mjlab.envs import ManagerBasedRlEnv

from thingdroid_rl.tasks.common import NUM_STEPS_PER_ENV
from thingdroid_rl.tasks.locomotion import (
    GaitDirection,
    get_locomotion_profile,
    load_cem_reference_gait,
    make_locomotion_env_cfg,
)


def _rollout_reward_breakdown(
    env: ManagerBasedRlEnv,
    cmd_xyz: tuple[float, float, float],
    q_traj: torch.Tensor | None,
    *,
    gait_freq: float,
    action_scale: float,
    steps: int = 150,
    warmup: int = 50,
    jitter_amp: float = 0.0,
) -> tuple[dict[str, float], dict[str, float]]:
    """Run one deterministic rollout and return (per-term weighted step rewards, kinematics)."""
    device = env.device
    robot = env.scene["robot"]
    cmd_term = env.command_manager.get_term("twist")
    default_q = robot.data.default_joint_pos[0]
    step_dt = float(env.step_dt)

    env.reset()
    for flag_name in ("is_standing_env", "is_heading_env", "is_world_env", "is_forward_env"):
        flag = getattr(cmd_term, flag_name, None)
        if flag is not None:
            flag[:] = False
    cx, cy, cz = cmd_xyz
    cmd_term.vel_command_b[:, 0] = cx
    cmd_term.vel_command_b[:, 1] = cy
    cmd_term.vel_command_b[:, 2] = cz
    cmd_term.time_left[:] = 100.0

    term_names = list(env.reward_manager.active_terms)
    term_sums = {n: 0.0 for n in term_names}
    total_sum = 0.0
    vx_sum = vy_sum = wz_sum = 0.0
    eval_n = 0

    for t in range(steps):
        cmd_term.vel_command_b[:, 0] = cx
        cmd_term.vel_command_b[:, 1] = cy
        cmd_term.vel_command_b[:, 2] = cz
        cmd_term.time_left[:] = 100.0

        if q_traj is not None:
            num_p = q_traj.shape[0]
            phi = (t * step_dt * gait_freq) % 1.0
            fidx = phi * num_p
            i0 = int(math.floor(fidx)) % num_p
            i1 = (i0 + 1) % num_p
            alpha = float(fidx - math.floor(fidx))
            q_cmd = (1.0 - alpha) * q_traj[i0] + alpha * q_traj[i1]
            act = ((q_cmd - default_q) / action_scale).unsqueeze(0).expand(env.num_envs, -1)
        elif jitter_amp > 0.0:
            sign = 1.0 if (t % 2 == 0) else -1.0
            act = torch.full((env.num_envs, 20), sign * jitter_amp, device=device)
        else:
            act = torch.zeros((env.num_envs, 20), device=device)

        _, rew, _, _, _ = env.step(act)
        if t >= warmup:
            eval_n += 1
            total_sum += float(rew.mean().item())
            step_buf = env.reward_manager._step_reward  # noqa: SLF001
            for idx, name in enumerate(term_names):
                term_sums[name] += float(step_buf[:, idx].mean().item())
            lin_b = robot.data.root_link_lin_vel_b
            ang_b = robot.data.root_link_ang_vel_b
            vx_sum += float(lin_b[:, 0].mean().item())
            vy_sum += float(lin_b[:, 1].mean().item())
            wz_sum += float(ang_b[:, 2].mean().item())

    denom = max(eval_n, 1)
    breakdown = {k: v / denom for k, v in term_sums.items()}
    breakdown["TOTAL"] = (total_sum / denom) / step_dt
    kin = {"vx": vx_sum / denom, "vy": vy_sum / denom, "wz": wz_sum / denom}
    return breakdown, kin


def _print_comparison(
    title: str,
    good_label: str,
    good_r: dict[str, float],
    good_k: dict[str, float],
    bad_label: str,
    bad_r: dict[str, float],
    bad_k: dict[str, float],
) -> None:
    print(f"\n=== {title} ===")
    print(
        f"  {good_label}: vx={good_k['vx']:+.3f} vy={good_k['vy']:+.3f} wz={good_k['wz']:+.3f} | "
        f"{bad_label}: vx={bad_k['vx']:+.3f} vy={bad_k['vy']:+.3f} wz={bad_k['wz']:+.3f}"
    )
    print(f"  {'Reward Term':<26} | {good_label:>10} | {bad_label:>10} | {'Diff (G-B)':>10}")
    print("  " + "-" * 65)
    for k in good_r:
        if k == "TOTAL":
            continue
        gv, bv = good_r[k], bad_r[k]
        if abs(gv) < 1e-4 and abs(bv) < 1e-4:
            continue
        print(f"  {k:<26} | {gv:+10.3f} | {bv:+10.3f} | {gv - bv:+10.3f}")
    print("  " + "-" * 65)
    gt, bt = good_r["TOTAL"], bad_r["TOTAL"]
    status = "PASS" if (gt - bt) > 2.0 else "FAIL (conflict!)"
    print(f"  {'TOTAL (per sec)':<26} | {gt:+10.3f} | {bt:+10.3f} | {gt - bt:+10.3f}  <-- {status}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", default="spider")
    parser.add_argument("--curriculum-iter", type=int, default=800, help="Curriculum iteration to evaluate.")
    args = parser.parse_args()

    profile = get_locomotion_profile(args.profile)
    cfg = make_locomotion_env_cfg(profile, play=False)
    cfg.scene.num_envs = 2
    cfg.events.pop("push_robot", None)
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    action_scale = float(cfg.actions["joint_pos"].scale)

    env = ManagerBasedRlEnv(cfg=cfg, device=device)
    try:
        # Advance curriculum manager to requested iteration without running RL.
        env.common_step_counter = args.curriculum_iter * NUM_STEPS_PER_ENV
        env.curriculum_manager.compute(env_ids=torch.arange(env.num_envs, device=device))

        def load_q(d: GaitDirection) -> torch.Tensor:
            q_np, _, _, _ = load_cem_reference_gait(profile, d, source="cmd")
            return torch.as_tensor(q_np, device=device, dtype=torch.float32)

        print(f"Reward Margin Audit: profile={profile.name} | curriculum_iter={args.curriculum_iter}")

        # 1. Forward +Y 0.06: CEM walk vs Stand still
        g_r, g_k = _rollout_reward_breakdown(
            env, (0.0, 0.06, 0.0), load_q("forward"), gait_freq=profile.gait_freq, action_scale=action_scale
        )
        b_r, b_k = _rollout_reward_breakdown(
            env, (0.0, 0.06, 0.0), None, gait_freq=profile.gait_freq, action_scale=action_scale
        )
        _print_comparison("Forward +Y 0.06", "CEM_walk", g_r, g_k, "Stand_still", b_r, b_k)

        # 2. Crab +X 0.06: CEM walk vs Stand still
        g_r, g_k = _rollout_reward_breakdown(
            env, (0.06, 0.0, 0.0), load_q("crab_pos"), gait_freq=profile.gait_freq, action_scale=action_scale
        )
        b_r, b_k = _rollout_reward_breakdown(
            env, (0.06, 0.0, 0.0), None, gait_freq=profile.gait_freq, action_scale=action_scale
        )
        _print_comparison("Crab +X 0.06", "CEM_walk", g_r, g_k, "Stand_still", b_r, b_k)

        # 3. Turn +Z 0.50: CEM turn vs Stand still
        g_r, g_k = _rollout_reward_breakdown(
            env, (0.0, 0.0, 0.50), load_q("turn_pos"), gait_freq=profile.gait_freq, action_scale=action_scale
        )
        b_r, b_k = _rollout_reward_breakdown(
            env, (0.0, 0.0, 0.50), None, gait_freq=profile.gait_freq, action_scale=action_scale
        )
        _print_comparison("Turn +Z 0.50", "CEM_turn", g_r, g_k, "Stand_still", b_r, b_k)

        # 4. Stand (0): Clean home vs Jitter
        g_r, g_k = _rollout_reward_breakdown(
            env, (0.0, 0.0, 0.0), None, gait_freq=profile.gait_freq, action_scale=action_scale
        )
        b_r, b_k = _rollout_reward_breakdown(
            env, (0.0, 0.0, 0.0), None, gait_freq=profile.gait_freq, action_scale=action_scale, jitter_amp=0.10
        )
        _print_comparison("Stand (0)", "Clean_home", g_r, g_k, "Jitter_0.1", b_r, b_k)
    finally:
        env.close()


if __name__ == "__main__":
    main()
