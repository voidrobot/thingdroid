"""Generate CEM-verified 4-waypoint fall-recovery reference trajectories for a RecoveryProfile.

Runs batched GPU/CPU MuJoCo + XC330 OpMode 5 physics rollouts (matching the exact training
actuator and contact model) to optimize 4 joint waypoints `(4, 20)` per fall bucket toward
`profile.target_frame`.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
from mjlab.envs import ManagerBasedRlEnv
from mjlab.managers.scene_entity_config import SceneEntityCfg

from thingdroid_rl.tasks.recovery import (
    HERMIT_CRAB_RECOVERY_PROFILE,
    RECOVERY_BUCKETS,
    get_recovery_profile,
    make_recovery_env_cfg,
    orientation_alignment,
)


def _optimize_bucket_cem(
    env: ManagerBasedRlEnv,
    bucket_idx: int,
    bucket_name: str,
    target_q: torch.Tensor,
    target_rot: tuple[float, float, float, float],
    target_height: float,
    seed_wps: torch.Tensor,
    *,
    num_gens: int,
    elite_k: int,
    seg_steps: int,
    hold_steps: int,
    action_scale: float,
    init_std: float = 0.35,
) -> tuple[np.ndarray, dict[str, float]]:
    """Run elitist CEM over 4 joint waypoints `(4, 20)` for a single fall bucket."""
    device = env.device
    num_envs = env.num_envs
    robot = env.scene["robot"]
    feet_sensor = env.scene["feet_ground_contact"]
    palm_sensor = env.scene["palm_ground_contact"]
    asset_cfg = SceneEntityCfg("robot")

    soft_lim = robot.data.soft_joint_pos_limits[0]
    lo = soft_lim[:, 0]
    hi = soft_lim[:, 1]
    default_q = robot.data.default_joint_pos[0]

    probs = [0.0] * len(RECOVERY_BUCKETS)
    probs[bucket_idx] = 1.0
    reset_term = env.event_manager.get_term_cfg("reset_recovery")
    reset_term.params["bucket_probs"] = tuple(probs)
    reset_term.params["tilt_scale"] = 1.0
    reset_term.params["joint_noise_scale"] = 0.0
    reset_term.params["crouch_prob"] = 0.0

    # Optimize waypoints 0..2 freely and keep waypoint 3 tightly anchored to target_q.
    mean = seed_wps.clone().to(device=device, dtype=torch.float32)  # (4, 20)
    std = torch.full((4, 20), init_std, dtype=torch.float32, device=device)
    std[3, :] = 0.05

    best_score = -1e9
    best_wps = mean.clone()
    best_metrics: dict[str, float] = {}

    total_steps = 4 * seg_steps + hold_steps

    for gen in range(num_gens):
        noise = torch.randn((num_envs, 4, 20), device=device) * std.unsqueeze(0)
        cand = mean.unsqueeze(0) + noise
        cand[0] = best_wps if gen > 0 else mean
        cand[1] = mean
        cand[:, 3, :] = target_q.unsqueeze(0) + 0.15 * (cand[:, 3, :] - target_q.unsqueeze(0))
        cand = torch.clamp(cand, lo.view(1, 1, 20), hi.view(1, 1, 20))

        env.reset()
        init_q = robot.data.joint_pos.clone()  # (N, 20)
        knots = torch.cat([init_q.unsqueeze(1), cand], dim=1)  # (N, 5, 20)

        palm_late = torch.zeros(num_envs, device=device)
        cos_acc = torch.zeros(num_envs, device=device)
        z_acc = torch.zeros(num_envs, device=device)
        tips_acc = torch.zeros(num_envs, device=device)
        q_err_acc = torch.zeros(num_envs, device=device)

        for t in range(total_steps):
            if t < 4 * seg_steps:
                seg = t // seg_steps
                alpha = float(t - seg * seg_steps) / float(seg_steps)
                q_cmd = (1.0 - alpha) * knots[:, seg, :] + alpha * knots[:, seg + 1, :]
            else:
                q_cmd = cand[:, 3, :]
            actions = (q_cmd - default_q.unsqueeze(0)) / action_scale
            env.step(actions)

            if t >= 4 * seg_steps:
                _, cos_sim = orientation_alignment(env, asset_cfg, target_rot=target_rot)
                z = robot.data.root_link_pos_w[:, 2]
                tips = (feet_sensor.data.found > 0).float().sum(dim=-1)
                palm = (palm_sensor.data.found > 0).any(dim=-1).float()
                q_rms = torch.sqrt(torch.mean((robot.data.joint_pos - target_q.unsqueeze(0)) ** 2, dim=-1))
                cos_acc += cos_sim
                z_acc += z
                tips_acc += tips
                palm_late += palm
                q_err_acc += q_rms

        denom = float(max(1, hold_steps))
        cos_mean = cos_acc / denom
        z_mean = z_acc / denom
        tips_mean = tips_acc / denom
        palm_frac = palm_late / denom
        q_rms_mean = q_err_acc / denom

        # Final frame metrics
        _, cos_end = orientation_alignment(env, asset_cfg, target_rot=target_rot)
        z_end = robot.data.root_link_pos_w[:, 2]
        tips_end = (feet_sensor.data.found > 0).float().sum(dim=-1)
        palm_end = (palm_sensor.data.found > 0).any(dim=-1).float()
        q_rms_end = torch.sqrt(torch.mean((robot.data.joint_pos - target_q.unsqueeze(0)) ** 2, dim=-1))
        lin_end = torch.linalg.norm(robot.data.root_com_lin_vel_b, dim=-1)

        z_prog = torch.clamp((z_mean - 0.03) / max(0.05, target_height - 0.03), 0.0, 1.1)
        score = (
            4.0 * cos_mean
            + 3.0 * z_prog
            + 2.5 * (tips_mean / 5.0)
            - 2.5 * q_rms_mean
            - 3.0 * palm_frac
            - 0.5 * lin_end
        )

        top_idx = torch.topk(score, k=min(elite_k, num_envs)).indices
        elites = cand[top_idx]
        mean = 0.65 * elites.mean(dim=0) + 0.35 * mean
        std = torch.clamp(elites.std(dim=0), min=0.04, max=0.45)
        std[3, :] = torch.clamp(std[3, :], min=0.01, max=0.05)

        gen_best_idx = int(top_idx[0].item())
        gen_best_score = float(score[gen_best_idx].item())
        if gen_best_score > best_score:
            best_score = gen_best_score
            best_wps = cand[gen_best_idx].clone()
            best_metrics = {
                "score": gen_best_score,
                "cos_g": float(cos_end[gen_best_idx].item()),
                "z_end": float(z_end[gen_best_idx].item()),
                "q_rms": float(q_rms_end[gen_best_idx].item()),
                "tips": float(tips_end[gen_best_idx].item()),
                "palm": float(palm_end[gen_best_idx].item()),
            }

    # Anchor final waypoint cleanly to target stance for DeepMimic handoff consistency.
    final_wps = best_wps.clone()
    final_wps[3] = target_q
    print(
        f"  [{bucket_name:<14}] score={best_metrics['score']:+.3f} | "
        f"cos_g={best_metrics['cos_g']:.3f} z_end={best_metrics['z_end']:.3f} "
        f"q_rms={best_metrics['q_rms']:.3f} tips={best_metrics['tips']:.1f} palm={best_metrics['palm']:.0f}",
        flush=True,
    )
    return final_wps.detach().cpu().numpy().astype(np.float64), best_metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate CEM recovery reference waypoints.")
    parser.add_argument("--profile", required=True, help="Profile name (`spider`, `crab`, `hermit_crab`).")
    parser.add_argument("--num-envs", type=int, default=192, help="CEM population size per generation.")
    parser.add_argument("--gens", type=int, default=20, help="CEM generations per bucket.")
    parser.add_argument("--elites", type=int, default=20, help="Elite count per generation.")
    parser.add_argument("--seg-steps", type=int, default=12, help="50 Hz steps per waypoint segment.")
    parser.add_argument("--hold-steps", type=int, default=35, help="50 Hz settling steps after wp[3].")
    parser.add_argument("--init-std", type=float, default=0.35, help="Initial CEM sampling std (rad).")
    parser.add_argument(
        "--buckets",
        type=str,
        default="",
        help="Optional comma-separated subset of buckets to re-optimize while preserving others.",
    )
    parser.add_argument("--seed-npz", type=str, default="", help="Optional seed waypoints .npz path.")
    parser.add_argument("--output", type=str, default="", help="Optional override output .npz path.")
    args = parser.parse_args()

    profile = get_recovery_profile(args.profile)
    out_path = Path(args.output) if args.output else profile.waypoints_npz
    out_path.parent.mkdir(parents=True, exist_ok=True)

    target_buckets = (
        {b.strip() for b in args.buckets.split(",") if b.strip()}
        if args.buckets
        else set(RECOVERY_BUCKETS)
    )
    existing = dict(np.load(out_path)) if (args.buckets and out_path.is_file()) else {}

    # Seed from existing waypoints (early push-off) blended into target stance.
    seed_path = Path(args.seed_npz) if args.seed_npz else HERMIT_CRAB_RECOVERY_PROFILE.waypoints_npz
    seed_npz = np.load(seed_path)

    cfg = make_recovery_env_cfg(profile=profile, play=True)
    cfg.rewards = {}
    cfg.scene.num_envs = args.num_envs
    cfg.episode_length_s = 10.0
    device = "cuda:0" if torch.cuda.is_available() else "cpu"

    print(
        f"Generating CEM recovery waypoints for profile={profile.name} "
        f"(pop={args.num_envs}, gens={args.gens}, init_std={args.init_std}, device={device}) -> {out_path}",
        flush=True,
    )
    env = ManagerBasedRlEnv(cfg=cfg, device=device)
    try:
        robot = env.scene["robot"]
        target_q = robot.data.default_joint_pos[0].clone()
        action_scale = float(cfg.actions["joint_pos"].scale)

        out_dict: dict[str, np.ndarray] = dict(existing)
        for b_idx, bucket in enumerate(RECOVERY_BUCKETS):
            if bucket not in target_buckets:
                continue
            base_wps = torch.from_numpy(seed_npz[bucket]).to(device=device, dtype=torch.float32)
            seed_wps = base_wps.clone()
            seed_wps[2] = 0.5 * base_wps[2] + 0.5 * target_q
            seed_wps[3] = target_q
            wps_np, _ = _optimize_bucket_cem(
                env,
                b_idx,
                bucket,
                target_q,
                profile.target_rot,
                profile.target_height,
                seed_wps,
                num_gens=args.gens,
                elite_k=args.elites,
                seg_steps=args.seg_steps,
                hold_steps=args.hold_steps,
                action_scale=action_scale,
                init_std=args.init_std,
            )
            out_dict[bucket] = wps_np

        np.savez(out_path, **out_dict)
        print(f"Saved verified waypoints to {out_path}", flush=True)
    finally:
        env.close()


if __name__ == "__main__":
    main()
