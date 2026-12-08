"""Generate CEM-verified 4-waypoint fall-recovery reference trajectories for a RecoveryProfile.

Evaluates every CEM candidate against a shared deterministic batch of stratified initial poses
(eliminating lucky-spawn bias), anchors waypoint 3 to `q_settle`, and runs a post-optimization
bucket verification rollout before writing the `.npz` artifact.
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np
import torch
from mjlab.envs import ManagerBasedRlEnv
from mjlab.managers.scene_entity_config import SceneEntityCfg

from thingdroid_rl.tasks.recovery import (
    RECOVERY_BUCKETS,
    TILT_BUCKET_SPECS,
    RecoveryBucket,
    get_recovery_profile,
    make_recovery_env_cfg,
    orientation_alignment,
    quat_from_euler_xyz,
)

_DEFAULT_ROBOT_CFG = SceneEntityCfg("robot")


def _canonical_bucket_poses(
    bucket: RecoveryBucket,
    k_poses: int,
    device: str | torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build `k_poses` deterministic stratified `(pos[K,3], quat[K,4])` poses for a bucket."""
    fracs = torch.linspace(0.15, 0.85, k_poses, device=device)
    zeros = torch.zeros(k_poses, device=device)
    pos = torch.zeros((k_poses, 3), device=device)
    if bucket is RecoveryBucket.PALM_COLLAPSE:
        lim = math.radians(20.0)
        angles = (fracs * 2.0 - 1.0) * lim
        pos[:, 2] = 0.085 + 0.020 * fracs
        return pos, quat_from_euler_xyz(angles, -angles * 0.5, zeros)

    spec = TILT_BUCKET_SPECS[bucket]
    lo = math.radians(spec.lo_base_deg + spec.lo_scale_deg)
    hi = math.radians(spec.hi_base_deg + spec.hi_scale_deg)
    primary = spec.sign * (lo + fracs * (hi - lo))
    cross = torch.zeros(k_poses, device=device)
    pos[:, 2] = spec.z_base + spec.z_span * 0.5
    if spec.axis == "pitch":
        return pos, quat_from_euler_xyz(cross, primary, zeros)
    return pos, quat_from_euler_xyz(primary, cross, zeros)


def _rollout_candidates(
    env: ManagerBasedRlEnv,
    cand: torch.Tensor,
    bucket_enum: RecoveryBucket,
    target_q: torch.Tensor,
    target_rot: tuple[float, float, float, float],
    target_height: float,
    *,
    init_pos: torch.Tensor,
    init_quat: torch.Tensor,
    init_q_base: torch.Tensor,
    seg_steps: int,
    hold_steps: int,
    action_scale: float,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Roll out `(N, 4, 20)` candidates from explicit deterministic initial states."""
    device = env.device
    num_envs = env.num_envs
    robot = env.scene["robot"]
    feet_sensor = env.scene["feet_ground_contact"]
    palm_sensor = env.scene["palm_ground_contact"]
    default_q = robot.data.default_joint_pos[0]

    env.reset()
    env_ids = torch.arange(num_envs, device=device)
    root_pos = env.scene.env_origins + init_pos
    root_vel = torch.zeros((num_envs, 6), device=device)
    robot.write_root_state_to_sim(torch.cat([root_pos, init_quat, root_vel], dim=-1), env_ids=env_ids)
    robot.write_joint_state_to_sim(init_q_base, torch.zeros_like(init_q_base), env_ids=env_ids)
    env.sim.forward()

    knots = torch.cat([init_q_base.unsqueeze(1), cand], dim=1)  # (N, 5, 20)
    total_steps = 4 * seg_steps + hold_steps

    palm_late = torch.zeros(num_envs, device=device)
    cos_acc = torch.zeros(num_envs, device=device)
    z_acc = torch.zeros(num_envs, device=device)
    tips_acc = torch.zeros(num_envs, device=device)
    q_err_acc = torch.zeros(num_envs, device=device)
    ever_terminated = torch.zeros(num_envs, dtype=torch.bool, device=device)

    for t in range(total_steps):
        if t < 4 * seg_steps:
            seg = t // seg_steps
            # Match `recovery_ref_tracking` phase (episode_length_buf == t + 1 after step).
            alpha = float((t % seg_steps) + 1) / float(seg_steps)
            q_cmd = (1.0 - alpha) * knots[:, seg, :] + alpha * knots[:, seg + 1, :]
        else:
            q_cmd = cand[:, 3, :]
        actions = (q_cmd - default_q.unsqueeze(0)) / action_scale
        _, _, terminated, _, _ = env.step(actions)
        ever_terminated |= terminated.bool()

        if t >= 4 * seg_steps:
            _, cos_sim = orientation_alignment(env, _DEFAULT_ROBOT_CFG, target_rot=target_rot)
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

    _, cos_end = orientation_alignment(env, _DEFAULT_ROBOT_CFG, target_rot=target_rot)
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
    score = torch.where(ever_terminated, torch.full_like(score, -1e9), score)
    del bucket_enum
    return score, {
        "cos_g": cos_end,
        "z_end": z_end,
        "q_rms": q_rms_end,
        "tips": tips_end,
        "palm": palm_end,
    }


def _optimize_bucket_cem(
    env: ManagerBasedRlEnv,
    bucket_name: str,
    target_q: torch.Tensor,
    target_rot: tuple[float, float, float, float],
    target_height: float,
    seed_wps: torch.Tensor,
    *,
    num_gens: int,
    elite_k: int,
    k_poses: int,
    seg_steps: int,
    hold_steps: int,
    action_scale: float,
    init_std: float,
) -> np.ndarray:
    """Run deterministic stratified elitist CEM over waypoints `0..2` with `wp[3] == target_q`."""
    device = env.device
    num_envs = env.num_envs
    n_cands = num_envs // k_poses
    robot = env.scene["robot"]
    soft_lim = robot.data.soft_joint_pos_limits[0]
    lo, hi = soft_lim[:, 0], soft_lim[:, 1]
    default_q = robot.data.default_joint_pos[0]

    bucket_enum = RecoveryBucket(bucket_name)
    canon_pos, canon_quat = _canonical_bucket_poses(bucket_enum, k_poses, device)
    # Tile K canonical poses identically for every candidate.
    init_pos = canon_pos.repeat(n_cands, 1)
    init_quat = canon_quat.repeat(n_cands, 1)
    neutral_q = torch.clamp(torch.zeros_like(default_q), lo, hi)
    q_base = neutral_q if bucket_enum is RecoveryBucket.PALM_COLLAPSE else 0.35 * default_q
    init_q_base = q_base.unsqueeze(0).expand(num_envs, -1).clone()

    mean = seed_wps.clone().to(device=device, dtype=torch.float32)
    mean[3] = target_q
    std = torch.full((4, 20), init_std, dtype=torch.float32, device=device)
    std[3, :] = 0.0

    best_score = -1e9
    best_wps = mean.clone()

    for gen in range(num_gens):
        noise = torch.randn((n_cands, 4, 20), device=device) * std.unsqueeze(0)
        cands = mean.unsqueeze(0) + noise
        cands[0] = best_wps if gen > 0 else mean
        cands[1] = mean
        cands[:, 3, :] = target_q.unsqueeze(0)
        cands = torch.clamp(cands, lo.view(1, 1, 20), hi.view(1, 1, 20))

        # Expand each candidate across K canonical poses.
        expanded = cands.repeat_interleave(k_poses, dim=0)
        scores_flat, _ = _rollout_candidates(
            env,
            expanded,
            bucket_enum,
            target_q,
            target_rot,
            target_height,
            init_pos=init_pos,
            init_quat=init_quat,
            init_q_base=init_q_base,
            seg_steps=seg_steps,
            hold_steps=hold_steps,
            action_scale=action_scale,
        )
        scores = scores_flat.view(n_cands, k_poses).mean(dim=1)

        k_eff = min(elite_k, n_cands)
        top_idx = torch.topk(scores, k=k_eff).indices
        elites = cands[top_idx]
        mean = 0.65 * elites.mean(dim=0) + 0.35 * mean
        mean[3] = target_q
        std = torch.clamp(elites.std(dim=0, unbiased=False), min=0.04, max=0.45)
        std[3, :] = 0.0

        gen_best_idx = int(top_idx[0].item())
        gen_best_score = float(scores[gen_best_idx].item())
        if gen_best_score > best_score:
            best_score = gen_best_score
            best_wps = cands[gen_best_idx].clone()

    # Post-optimization verification rollout of the final anchored waypoints across all K poses.
    verify_batch = best_wps.unsqueeze(0).expand(num_envs, -1, -1)
    v_scores, v_metrics = _rollout_candidates(
        env,
        verify_batch,
        bucket_enum,
        target_q,
        target_rot,
        target_height,
        init_pos=init_pos,
        init_quat=init_quat,
        init_q_base=init_q_base,
        seg_steps=seg_steps,
        hold_steps=hold_steps,
        action_scale=action_scale,
    )
    print(
        f"  [{bucket_name:<14}] score={v_scores.mean().item():+.3f} | "
        f"cos_g={v_metrics['cos_g'].mean().item():.3f} z_end={v_metrics['z_end'].mean().item():.3f} "
        f"q_rms={v_metrics['q_rms'].mean().item():.3f} tips={v_metrics['tips'].mean().item():.2f} "
        f"palm={v_metrics['palm'].mean().item():.2f}",
        flush=True,
    )
    return best_wps.detach().cpu().numpy().astype(np.float64)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate CEM recovery reference waypoints.")
    parser.add_argument("--profile", required=True, help="Profile name (`spider`, `crab`, `hermit_crab`).")
    parser.add_argument("--num-cands", type=int, default=128, help="CEM candidate count per generation.")
    parser.add_argument("--k-poses", type=int, default=4, help="Stratified canonical poses per candidate.")
    parser.add_argument("--gens", type=int, default=30, help="CEM generations per bucket.")
    parser.add_argument("--elites", type=int, default=16, help="Elite count per generation.")
    parser.add_argument("--seg-steps", type=int, default=12, help="50 Hz steps per waypoint segment.")
    parser.add_argument("--hold-steps", type=int, default=35, help="50 Hz settling steps after wp[3].")
    parser.add_argument("--init-std", type=float, default=0.50, help="Initial CEM sampling std (rad).")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for reproducibility.")
    parser.add_argument(
        "--buckets",
        type=str,
        default="",
        help="Optional comma-separated subset of buckets to re-optimize while preserving others.",
    )
    parser.add_argument("--seed-npz", type=str, default="", help="Optional seed waypoints .npz path.")
    parser.add_argument("--output", type=str, default="", help="Optional override output .npz path.")
    args = parser.parse_args()

    if args.num_cands < 2:
        raise ValueError(f"--num-cands must be >= 2 (got {args.num_cands}).")
    if args.k_poses < 1:
        raise ValueError(f"--k-poses must be >= 1 (got {args.k_poses}).")
    if args.elites < 2:
        raise ValueError(f"--elites must be >= 2 (got {args.elites}).")
    if args.gens < 1:
        raise ValueError(f"--gens must be >= 1 (got {args.gens}).")

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    profile = get_recovery_profile(args.profile)
    out_path = Path(args.output) if args.output else profile.waypoints_npz
    out_path.parent.mkdir(parents=True, exist_ok=True)

    if args.buckets:
        target_buckets = {b.strip() for b in args.buckets.split(",") if b.strip()}
        unknown = target_buckets - set(RECOVERY_BUCKETS)
        if unknown:
            raise ValueError(f"Unknown --buckets entries: {sorted(unknown)}. Valid: {RECOVERY_BUCKETS}")
    else:
        target_buckets = set(RECOVERY_BUCKETS)

    existing: dict[str, np.ndarray] = {}
    if args.buckets and out_path.is_file():
        with np.load(out_path) as prev:
            existing = {k: prev[k].copy() for k in prev.files}

    seed_data: dict[str, np.ndarray] | None = None
    if args.seed_npz:
        with np.load(Path(args.seed_npz)) as seed_file:
            seed_data = {b: seed_file[b].copy() for b in RECOVERY_BUCKETS}

    num_envs = args.num_cands * args.k_poses
    cfg = make_recovery_env_cfg(profile=profile, play=True)
    cfg.rewards = {}
    cfg.scene.num_envs = num_envs
    step_dt = float(cfg.decimation) * float(cfg.sim.mujoco.timestep)
    total_steps = 4 * args.seg_steps + args.hold_steps
    cfg.episode_length_s = max(10.0, (total_steps + 10) * step_dt)
    device = "cuda:0" if torch.cuda.is_available() else "cpu"

    print(
        f"Generating CEM recovery waypoints for profile={profile.name} "
        f"(cands={args.num_cands}x{args.k_poses}={num_envs}, gens={args.gens}, "
        f"seed={args.seed}, device={device}) -> {out_path}",
        flush=True,
    )
    env = ManagerBasedRlEnv(cfg=cfg, device=device)
    try:
        robot = env.scene["robot"]
        target_q = robot.data.default_joint_pos[0].clone()
        for jname, delta in profile.settle_q_offsets:
            jidx = int(robot.find_joints(jname)[0][0])
            target_q[jidx] += delta
        action_scale = float(cfg.actions["joint_pos"].scale)

        out_dict: dict[str, np.ndarray] = dict(existing)
        for bucket in RECOVERY_BUCKETS:
            if bucket not in target_buckets:
                continue
            if seed_data is not None:
                base_wps = torch.from_numpy(seed_data[bucket]).to(device=device, dtype=torch.float32)
                seed_wps = base_wps.clone()
                seed_wps[2] = 0.5 * base_wps[2] + 0.5 * target_q
                seed_wps[3] = target_q
            else:
                # Thumb-lever push-up seed: swing thumb (joint01=+1.1) underneath the palm as a
                # kickstand while curling finger PIP/DIP joints so all 5 tips dig in and lift the palm.
                q_push = target_q.clone()
                q_push[0] = 0.5
                q_push[1] = 1.15
                q_push[2] = 1.05
                q_push[3] = 0.95
                for f_idx in range(1, 5):
                    q_push[4 * f_idx + 1] = max(float(target_q[4 * f_idx + 1].item()), 0.45)
                    q_push[4 * f_idx + 2] = 0.95
                    q_push[4 * f_idx + 3] = 0.85
                q_lift = 0.5 * q_push + 0.5 * target_q
                q_lift[1] = 1.25
                seed_wps = torch.stack(
                    [
                        q_push,
                        q_lift,
                        0.25 * q_push + 0.75 * target_q,
                        target_q,
                    ],
                    dim=0,
                )
            out_dict[bucket] = _optimize_bucket_cem(
                env,
                bucket,
                target_q,
                profile.target_rot,
                profile.target_height,
                seed_wps,
                num_gens=args.gens,
                elite_k=args.elites,
                k_poses=args.k_poses,
                seg_steps=args.seg_steps,
                hold_steps=args.hold_steps,
                action_scale=action_scale,
                init_std=args.init_std,
            )

        missing = [b for b in RECOVERY_BUCKETS if b not in out_dict]
        if missing:
            raise ValueError(
                f"Cannot write incomplete waypoints archive {out_path}; missing buckets: {missing}"
            )
        np.savez(out_path, **out_dict)
        print(f"Saved verified waypoints to {out_path}", flush=True)
    finally:
        env.close()


if __name__ == "__main__":
    main()
