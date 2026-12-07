"""Generate physics-consistent 5-finger CEM locomotion reference gaits for all 3 ThingDroid profiles.

Reuses the canonical 3-profile DLS-IK engine (`tasks/locomotion/reference_gait.py`) as the
kinematic backbone and optimizes a low-dimensional 22D per-finger foot-trajectory correction
vector via Cross-Entropy Method (CEM) directly under GPU MuJoCo + BAM OpMode 5 dynamics.

Usage:
    uv run --project thingdroid/thingdroid_rl python \\
        thingdroid/thingdroid_rl/scripts/generate_gait_reference.py --profile spider --seed 42
"""

from __future__ import annotations

import argparse
import hashlib
import math
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import mujoco
import numpy as np
import torch
from mjlab.envs import ManagerBasedRlEnv
from mjlab.utils.lab_api.math import quat_apply

from thingdroid_rl.robot import FINGER_TIP_RADIUS_M, FINGER_TIP_SITES, THINGDROID_RIGHT_XML
from thingdroid_rl.tasks.locomotion import (
    CEM_PARAM_DIM,
    GAIT_DIRECTIONS,
    LOCOMOTION_PROFILES,
    GaitDirection,
    LocomotionProfile,
    get_locomotion_profile,
    make_locomotion_env_cfg,
    solve_parameterized_wave_ik,
)

# 22D search bounds: [Δsx(5), Δsy(5), Δlift(5), Δphase(5), Δpitch_deg(1), Δroll_deg(1)]
_THETA_LO = np.array(
    [-0.035] * 5 + [-0.035] * 5 + [-0.008] * 5 + [-0.08] * 5 + [-6.0, -6.0],
    dtype=np.float64,
)
_THETA_HI = np.array(
    [+0.035] * 5 + [+0.035] * 5 + [+0.016] * 5 + [+0.08] * 5 + [+6.0, +6.0],
    dtype=np.float64,
)
_INIT_STD = np.array(
    [0.016] * 5 + [0.016] * 5 + [0.006] * 5 + [0.04] * 5 + [2.5, 2.5],
    dtype=np.float64,
)
_MIN_STD = np.array(
    [0.0015] * 5 + [0.0015] * 5 + [0.001] * 5 + [0.005] * 5 + [0.3, 0.3],
    dtype=np.float64,
)

# Per-worker MuJoCo model cache (initialized once per CPU worker process).
_WORKER_MJ_MODEL: mujoco.MjModel | None = None


def _init_ik_worker() -> None:
    global _WORKER_MJ_MODEL
    _WORKER_MJ_MODEL = mujoco.MjModel.from_xml_path(str(THINGDROID_RIGHT_XML))


def _solve_ik_worker(
    args: tuple[str, GaitDirection, np.ndarray, int, float, float, float],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    profile_name, direction, theta, num_phases, stride, yaw_stride, lift_height = args
    profile = get_locomotion_profile(profile_name)
    q_traj, init_pos, init_quat, _ = solve_parameterized_wave_ik(
        profile,
        direction,
        theta,
        num_phases=num_phases,
        stride=stride,
        yaw_stride_rad=yaw_stride,
        lift_height=lift_height,
        mj_model=_WORKER_MJ_MODEL,
    )
    return q_traj, init_pos, init_quat


def _bam_profile_sha256() -> str:
    bam_json = (
        Path(__file__).resolve().parents[1]
        / "src/thingdroid_rl/actuator/params/xc330_provisional.json"
    )
    if not bam_json.is_file():
        return "unknown"
    return hashlib.sha256(bam_json.read_bytes()).hexdigest()[:16]


def _yaw_from_quat_batch(q: torch.Tensor) -> torch.Tensor:
    w, x, y, z = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    return torch.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


def _wrap_pi(angle: torch.Tensor) -> torch.Tensor:
    return torch.atan2(torch.sin(angle), torch.cos(angle))


def _directions_for_profile(profile: LocomotionProfile) -> tuple[GaitDirection, ...]:
    if profile.steering_mode == "diff_drive":
        return ("forward", "turn_pos", "turn_neg")
    return GAIT_DIRECTIONS


def _rollout_candidates(
    env: ManagerBasedRlEnv,
    q_trajs_np: np.ndarray,
    init_pos_np: np.ndarray,
    init_quat_np: np.ndarray,
    direction: GaitDirection,
    *,
    gait_freq: float,
    cycles: int,
    warmup_cycles: int,
    action_scale: float,
    tip_site_ids: list[int],
    min_up_z_thresh: float = 0.88,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Evaluate `N` candidate trajectories in parallel on GPU MuJoCo + BAM OpMode 5."""
    device = env.device
    num_envs = env.num_envs
    robot = env.scene["robot"]
    feet_sensor = env.scene["feet_ground_contact"]
    palm_sensor = env.scene["palm_ground_contact"]
    default_q = robot.data.default_joint_pos[0]
    step_dt = float(env.step_dt)

    q_trajs = torch.as_tensor(q_trajs_np, device=device, dtype=torch.float32)  # (N, P, 20)
    init_pos = torch.as_tensor(init_pos_np, device=device, dtype=torch.float32)  # (N, 3)
    init_quat = torch.as_tensor(init_quat_np, device=device, dtype=torch.float32)  # (N, 4)
    num_phases = q_trajs.shape[1]

    env.reset()
    env_ids = torch.arange(num_envs, device=device)
    root_pos = env.scene.env_origins + init_pos
    root_vel = torch.zeros((num_envs, 6), device=device)
    robot.write_root_state_to_sim(torch.cat([root_pos, init_quat, root_vel], dim=-1), env_ids=env_ids)
    robot.write_joint_state_to_sim(q_trajs[:, 0, :], torch.zeros_like(q_trajs[:, 0, :]), env_ids=env_ids)

    total_steps = max(1, round(float(cycles) / (gait_freq * step_dt)))
    warmup_steps = max(1, round(float(warmup_cycles) / (gait_freq * step_dt)))

    vx_acc = torch.zeros(num_envs, device=device)
    vy_acc = torch.zeros(num_envs, device=device)
    wz_acc = torch.zeros(num_envs, device=device)
    peak_h = torch.zeros((num_envs, 5), device=device)
    fprop_acc = torch.zeros((num_envs, 5), device=device)
    min_up_z = torch.ones(num_envs, device=device)
    ever_fell = torch.zeros(num_envs, dtype=torch.bool, device=device)
    ever_palm = torch.zeros(num_envs, dtype=torch.bool, device=device)
    prev_yaw = _yaw_from_quat_batch(robot.data.root_link_quat_w)
    cum_yaw = torch.zeros(num_envs, device=device)
    alive_eval_steps = torch.zeros(num_envs, device=device)
    q_obs_acc = torch.zeros((num_envs, num_phases, 20), device=device)
    q_obs_cnt = torch.zeros((num_envs, num_phases), device=device)

    cmd_vec_b = torch.zeros((num_envs, 3), device=device)
    if direction == "forward":
        cmd_vec_b[:, 1] = 1.0
    elif direction == "backward":
        cmd_vec_b[:, 1] = -1.0
    elif direction == "crab_pos":
        cmd_vec_b[:, 0] = 1.0
    elif direction == "crab_neg":
        cmd_vec_b[:, 0] = -1.0
    is_linear_dir = direction in ("forward", "backward", "crab_pos", "crab_neg")

    for t in range(total_steps):
        phi = (t * step_dt * gait_freq) % 1.0
        fidx = phi * num_phases
        i0 = int(math.floor(fidx)) % num_phases
        i1 = (i0 + 1) % num_phases
        alpha = float(fidx - math.floor(fidx))
        q_cmd = (1.0 - alpha) * q_trajs[:, i0, :] + alpha * q_trajs[:, i1, :]

        actions = (q_cmd - default_q.unsqueeze(0)) / action_scale
        _, _, terminated, _, _ = env.step(actions)
        ever_fell |= terminated.bool()

        if t == warmup_steps - 1:
            prev_yaw = _yaw_from_quat_batch(robot.data.root_link_quat_w)

        if t >= warmup_steps:
            alive = ~ever_fell
            alive_f = alive.float()
            alive_eval_steps += alive_f
            lin_b = robot.data.root_link_lin_vel_b
            ang_b = robot.data.root_link_ang_vel_b
            vx_acc += lin_b[:, 0] * alive_f
            vy_acc += lin_b[:, 1] * alive_f
            wz_acc += ang_b[:, 2] * alive_f
            cur_yaw = _yaw_from_quat_batch(robot.data.root_link_quat_w)
            cum_yaw += _wrap_pi(cur_yaw - prev_yaw) * alive_f
            prev_yaw = cur_yaw
            tip_h = torch.clamp(robot.data.site_pos_w[:, tip_site_ids, 2] - FINGER_TIP_RADIUS_M, min=0.0)
            peak_h = torch.where(alive.unsqueeze(-1), torch.maximum(peak_h, tip_h), peak_h)
            up_z = -robot.data.projected_gravity_b[:, 2]
            min_up_z = torch.where(alive, torch.minimum(min_up_z, up_z), min_up_z)
            if palm_sensor.data.found is not None:
                ever_palm |= (palm_sensor.data.found > 0).any(dim=-1) & alive
            if is_linear_dir and feet_sensor.data.force is not None and feet_sensor.data.found is not None:
                f_w = (
                    -torch.nan_to_num(feet_sensor.data.force, nan=0.0, posinf=0.0, neginf=0.0)
                    * (feet_sensor.data.found > 0).float().unsqueeze(-1)
                )
                cmd_dir_w = quat_apply(robot.data.root_link_quat_w, cmd_vec_b)[:, :2]
                cmd_dir_w = cmd_dir_w / torch.clamp(torch.norm(cmd_dir_w, dim=-1, keepdim=True), min=1e-6)
                fprop_acc += (
                    torch.clamp((f_w[:, :, :2] * cmd_dir_w.unsqueeze(1)).sum(dim=-1), min=0.0)
                    * alive_f.unsqueeze(-1)
                )
            # Align recorded q_obs with post-step phase phi(t+1) matching RL reward evaluation,
            # using linear splatting to eliminate floor-binning phase bias.
            phi_post = ((t + 1) * step_dt * gait_freq) % 1.0
            fidx_p = phi_post * num_phases
            p0 = int(math.floor(fidx_p)) % num_phases
            p1 = (p0 + 1) % num_phases
            ap = float(fidx_p - math.floor(fidx_p))
            w0 = (1.0 - ap) * alive_f
            w1 = ap * alive_f
            q_obs_acc[:, p0, :] += robot.data.joint_pos * w0.unsqueeze(-1)
            q_obs_acc[:, p1, :] += robot.data.joint_pos * w1.unsqueeze(-1)
            q_obs_cnt[:, p0] += w0
            q_obs_cnt[:, p1] += w1

    # Build phase-aligned observed joint trajectory (eliminates BAM OpMode 5 phase lag in RL imitation).
    q_obs = torch.zeros_like(q_obs_acc)
    populated = q_obs_cnt > 1e-6
    q_obs = torch.where(
        populated.unsqueeze(-1),
        q_obs_acc / torch.clamp(q_obs_cnt, min=1e-6).unsqueeze(-1),
        q_obs,
    )
    if not bool(populated.all()):
        for e in range(num_envs):
            pop_e = populated[e]
            if bool(pop_e.all()) or not bool(pop_e.any()):
                continue
            pop_idx = torch.nonzero(pop_e, as_tuple=False).squeeze(-1).cpu().numpy()
            for p in range(num_phases):
                if not bool(pop_e[p]):
                    dist_prev = (p - pop_idx) % num_phases
                    dist_next = (pop_idx - p) % num_phases
                    prev_b = int(pop_idx[int(np.argmin(dist_prev))])
                    next_b = int(pop_idx[int(np.argmin(dist_next))])
                    span = float((next_b - prev_b) % num_phases)
                    w = float((p - prev_b) % num_phases) / max(span, 1.0)
                    q_obs[e, p, :] = (1.0 - w) * q_obs[e, prev_b, :] + w * q_obs[e, next_b, :]

    delta_yaw = cum_yaw
    denom_eval = torch.clamp(alive_eval_steps, min=1.0)
    vx_mean = vx_acc / denom_eval
    vy_mean = vy_acc / denom_eval
    wz_mean = wz_acc / denom_eval
    fprop_mean = fprop_acc / denom_eval.unsqueeze(-1)
    min_peak_ratio = torch.clamp(peak_h.min(dim=-1).values / 0.020, 0.0, 1.0)
    overswing_pen = torch.clamp(peak_h - 0.024, min=0.0).sum(dim=-1) / 0.010
    tilt_pen = torch.clamp(min_up_z_thresh - min_up_z, min=0.0)
    fprop_share = torch.clamp(fprop_mean / 0.12, 0.0, 1.0).mean(dim=-1)
    bad = (ever_fell | ever_palm).float()

    if direction == "forward":
        v_par, v_perp = vy_mean, vx_mean
        score = 160.0 * v_par - 60.0 * v_perp.abs() - 15.0 * wz_mean.abs() - 6.0 * delta_yaw.abs() + 4.0 * fprop_share
    elif direction == "backward":
        v_par, v_perp = -vy_mean, vx_mean
        score = 160.0 * v_par - 60.0 * v_perp.abs() - 15.0 * wz_mean.abs() - 6.0 * delta_yaw.abs() + 4.0 * fprop_share
    elif direction == "crab_pos":
        v_par, v_perp = vx_mean, vy_mean
        score = 160.0 * v_par - 60.0 * v_perp.abs() - 15.0 * wz_mean.abs() - 6.0 * delta_yaw.abs() + 4.0 * fprop_share
    elif direction == "crab_neg":
        v_par, v_perp = -vx_mean, vy_mean
        score = 160.0 * v_par - 60.0 * v_perp.abs() - 15.0 * wz_mean.abs() - 6.0 * delta_yaw.abs() + 4.0 * fprop_share
    elif direction == "turn_pos":
        v_par = torch.zeros_like(vx_mean)
        v_perp = torch.hypot(vx_mean, vy_mean)
        score = 15.0 * torch.clamp(wz_mean, max=0.55) - 40.0 * v_perp
    else:  # turn_neg
        v_par = torch.zeros_like(vx_mean)
        v_perp = torch.hypot(vx_mean, vy_mean)
        score = 15.0 * torch.clamp(-wz_mean, max=0.55) - 40.0 * v_perp

    score = score + 8.0 * min_peak_ratio - 4.0 * overswing_pen - 40.0 * tilt_pen - 100.0 * bad
    metrics = {
        "v_par": v_par,
        "v_perp": v_perp,
        "wz_mean": wz_mean,
        "yaw_deg": torch.rad2deg(delta_yaw),
        "peak_h_mm": peak_h * 1000.0,
        "f_prop_pos": fprop_mean,
        "fall": ever_fell,
        "palm": ever_palm,
        "score": score,
        "q_obs": q_obs,
    }
    return score, metrics


def _optimize_direction(
    env: ManagerBasedRlEnv,
    pool: ProcessPoolExecutor,
    profile: LocomotionProfile,
    direction: GaitDirection,
    *,
    rng: np.random.Generator,
    pop_size: int,
    elites: int,
    iters: int,
    num_phases: int,
    stride: float,
    yaw_stride: float,
    lift_height: float,
    gait_freq: float,
    cycles: int,
    warmup_cycles: int,
    action_scale: float,
    tip_site_ids: list[int],
) -> dict[str, object]:
    """Run CEM over 22D foot-trajectory correction parameters for one `(profile, direction)`."""
    mean = np.zeros(CEM_PARAM_DIM, dtype=np.float64)
    std = _INIT_STD.copy()

    best_score = -1e9
    best_theta = mean.copy()
    best_q: np.ndarray | None = None
    best_q_obs: np.ndarray | None = None
    best_pos: np.ndarray | None = None
    best_quat: np.ndarray | None = None
    best_metrics: dict[str, object] = {}
    base_metrics: dict[str, object] = {}

    home_up_z = math.cos(math.radians(profile.base_pitch_deg)) * math.cos(
        math.radians(profile.base_roll_deg)
    )
    min_up_z_thresh = round(home_up_z - 0.0566, 4)
    t0 = time.perf_counter()
    for it in range(iters):
        thetas = rng.normal(loc=mean, scale=std, size=(pop_size, CEM_PARAM_DIM))
        thetas[0] = mean
        if it > 0:
            thetas[1] = best_theta
        thetas = np.clip(thetas, _THETA_LO, _THETA_HI)

        worker_args = [
            (profile.name, direction, thetas[i], num_phases, stride, yaw_stride, lift_height)
            for i in range(pop_size)
        ]
        ik_results = list(pool.map(_solve_ik_worker, worker_args))
        q_trajs_np = np.stack([r[0] for r in ik_results], axis=0)
        init_pos_np = np.stack([r[1] for r in ik_results], axis=0)
        init_quat_np = np.stack([r[2] for r in ik_results], axis=0)

        scores_t, metrics_t = _rollout_candidates(
            env,
            q_trajs_np,
            init_pos_np,
            init_quat_np,
            direction,
            gait_freq=gait_freq,
            cycles=cycles,
            warmup_cycles=warmup_cycles,
            action_scale=action_scale,
            tip_site_ids=tip_site_ids,
            min_up_z_thresh=min_up_z_thresh,
        )
        scores = scores_t.cpu().numpy()

        if it == 0:
            base_metrics = {
                "v_par": float(metrics_t["v_par"][0].item()),
                "v_perp": float(metrics_t["v_perp"][0].item()),
                "wz_mean": float(metrics_t["wz_mean"][0].item()),
                "yaw_deg": float(metrics_t["yaw_deg"][0].item()),
                "peak_h_mm": metrics_t["peak_h_mm"][0].cpu().numpy(),
                "fall": bool(metrics_t["fall"][0].item()),
                "palm": bool(metrics_t["palm"][0].item()),
                "score": float(scores[0]),
            }

        top_idx = np.argsort(scores)[::-1]
        if float(scores[top_idx[0]]) > best_score:
            b = int(top_idx[0])
            best_score = float(scores[b])
            best_theta = thetas[b].copy()
            best_q = q_trajs_np[b].copy()
            best_q_obs = metrics_t["q_obs"][b].cpu().numpy().astype(np.float32)
            best_pos = init_pos_np[b].copy()
            best_quat = init_quat_np[b].copy()
            best_metrics = {
                "v_par": float(metrics_t["v_par"][b].item()),
                "v_perp": float(metrics_t["v_perp"][b].item()),
                "wz_mean": float(metrics_t["wz_mean"][b].item()),
                "yaw_deg": float(metrics_t["yaw_deg"][b].item()),
                "peak_h_mm": metrics_t["peak_h_mm"][b].cpu().numpy(),
                "f_prop_pos": metrics_t["f_prop_pos"][b].cpu().numpy(),
                "fall": bool(metrics_t["fall"][b].item()),
                "palm": bool(metrics_t["palm"][b].item()),
                "score": best_score,
            }

        elite_thetas = thetas[top_idx[:elites]]
        mean = 0.7 * elite_thetas.mean(axis=0) + 0.3 * mean
        std = np.maximum(0.7 * elite_thetas.std(axis=0) + 0.3 * std, _MIN_STD)

    elapsed = time.perf_counter() - t0
    b_ph = [round(float(x), 1) for x in base_metrics["peak_h_mm"]]
    o_ph = [round(float(x), 1) for x in best_metrics["peak_h_mm"]]
    o_fp = [round(float(x), 2) for x in best_metrics["f_prop_pos"]]
    print(
        f"[{profile.name}:{direction:8s}] ({elapsed:4.1f}s) "
        f"IK(0): v_par={base_metrics['v_par']:+.3f} v_perp={base_metrics['v_perp']:+.3f} "
        f"wz={base_metrics['wz_mean']:+.3f} yaw={base_metrics['yaw_deg']:+5.1f}deg "
        f"h={b_ph} fall={int(base_metrics['fall'])} score={base_metrics['score']:+6.2f}\n"
        f"                  CEM  : v_par={best_metrics['v_par']:+.3f} v_perp={best_metrics['v_perp']:+.3f} "
        f"wz={best_metrics['wz_mean']:+.3f} yaw={best_metrics['yaw_deg']:+5.1f}deg "
        f"h={o_ph} f_prop+={o_fp} fall={int(best_metrics['fall'])} score={best_metrics['score']:+6.2f}",
        flush=True,
    )
    assert best_q is not None and best_q_obs is not None and best_pos is not None and best_quat is not None
    return {
        "q_traj": best_q,
        "q_obs_traj": best_q_obs,
        "init_pos": best_pos,
        "init_quat": best_quat,
        "theta": best_theta,
        **best_metrics,
    }


def generate_for_profile(
    profile: LocomotionProfile,
    *,
    seed: int,
    pop_size: int,
    elites: int,
    iters: int,
    num_phases: int,
    gait_freq: float | None,
    stride_scale: float,
    cycles: int,
    warmup_cycles: int,
    directions_filter: list[str] | None,
    dry_run: bool,
    workers: int,
) -> Path:
    freq = profile.gait_freq if gait_freq is None else gait_freq
    stride = profile.stride * stride_scale
    yaw_stride = profile.yaw_stride_rad * min(stride_scale, 1.15)
    lift_height = profile.lift_height

    directions = _directions_for_profile(profile)
    if directions_filter:
        directions = tuple(d for d in directions if d in directions_filter)
        if not directions:
            raise ValueError(f"No matching directions in {directions_filter} for {profile.name}")

    cfg = make_locomotion_env_cfg(profile, play=True)
    cfg.scene.num_envs = pop_size
    cfg.episode_length_s = max(10.0, float(cycles + 2) / freq)
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    action_scale = float(cfg.actions["joint_pos"].scale)

    print(
        f"\n=== CEM Locomotion Reference: profile={profile.name} ({profile.steering_mode}) "
        f"freq={freq:.2f}Hz stride={stride:.4f}m pop={pop_size} iters={iters} device={device} ===",
        flush=True,
    )

    env = ManagerBasedRlEnv(cfg=cfg, device=device)
    try:
        robot = env.scene["robot"]
        tip_site_ids = [robot.find_sites(s)[0][0] for s in FINGER_TIP_SITES]
        rng = np.random.default_rng(seed)

        results: list[dict[str, object]] = []
        with ProcessPoolExecutor(max_workers=workers, initializer=_init_ik_worker) as pool:
            for direction in directions:
                res = _optimize_direction(
                    env,
                    pool,
                    profile,
                    direction,
                    rng=rng,
                    pop_size=pop_size,
                    elites=elites,
                    iters=iters,
                    num_phases=num_phases,
                    stride=stride,
                    yaw_stride=yaw_stride,
                    lift_height=lift_height,
                    gait_freq=freq,
                    cycles=cycles,
                    warmup_cycles=warmup_cycles,
                    action_scale=action_scale,
                    tip_site_ids=tip_site_ids,
                )
                results.append(res)
    finally:
        env.close()

    out_path = profile.references_npz
    if not dry_run:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        if directions_filter and out_path.is_file():
            existing = dict(np.load(out_path, allow_pickle=False))
            existing_freq = float(existing["gait_freq"])
            existing_phases = int(existing["q_trajs"].shape[1])
            if not math.isclose(existing_freq, freq, abs_tol=1e-2) or existing_phases != num_phases:
                raise ValueError(
                    f"Partial merge mismatch: existing (freq={existing_freq}, phases={existing_phases}) "
                    f"!= new (freq={freq}, phases={num_phases})."
                )
            all_dirs = [str(d) for d in existing["directions"].tolist()]
            for d, r in zip(directions, results, strict=True):
                idx = all_dirs.index(d)
                existing["q_trajs"][idx] = np.asarray(r["q_traj"], dtype=np.float32)
                existing["q_obs_trajs"][idx] = np.asarray(r["q_obs_traj"], dtype=np.float32)
                existing["init_pos"][idx] = np.asarray(r["init_pos"], dtype=np.float64)
                existing["init_quat"][idx] = np.asarray(r["init_quat"], dtype=np.float64)
                existing["thetas"][idx] = np.asarray(r["theta"], dtype=np.float64)
                existing["v_par"][idx] = float(r["v_par"])
                existing["v_perp"][idx] = float(r["v_perp"])
                existing["wz_mean"][idx] = float(r["wz_mean"])
                existing["yaw_deg"][idx] = float(r["yaw_deg"])
                existing["peak_h_mm"][idx] = np.asarray(r["peak_h_mm"], dtype=np.float32)
                existing["fall"][idx] = bool(r["fall"])
                existing["palm"][idx] = bool(r["palm"])
                existing["score"][idx] = float(r["score"])
            existing["bam_profile_sha256"] = np.array(_bam_profile_sha256())
            np.savez_compressed(out_path, **existing)
            print(f"Updated directions {list(directions)} in CEM artifact: {out_path}", flush=True)
        else:
            np.savez_compressed(
                out_path,
                profile_name=np.array(profile.name),
                steering_mode=np.array(profile.steering_mode),
                directions=np.array(directions),
                q_trajs=np.stack([r["q_traj"] for r in results], axis=0).astype(np.float32),
                q_obs_trajs=np.stack([r["q_obs_traj"] for r in results], axis=0).astype(np.float32),
                init_pos=np.stack([r["init_pos"] for r in results], axis=0).astype(np.float64),
                init_quat=np.stack([r["init_quat"] for r in results], axis=0).astype(np.float64),
                thetas=np.stack([r["theta"] for r in results], axis=0).astype(np.float64),
                v_par=np.array([r["v_par"] for r in results], dtype=np.float32),
                v_perp=np.array([r["v_perp"] for r in results], dtype=np.float32),
                wz_mean=np.array([r["wz_mean"] for r in results], dtype=np.float32),
                yaw_deg=np.array([r["yaw_deg"] for r in results], dtype=np.float32),
                peak_h_mm=np.stack([r["peak_h_mm"] for r in results], axis=0).astype(np.float32),
                fall=np.array([r["fall"] for r in results], dtype=bool),
                palm=np.array([r["palm"] for r in results], dtype=bool),
                score=np.array([r["score"] for r in results], dtype=np.float32),
                gait_freq=np.array(freq, dtype=np.float32),
                wave_duty=np.array(profile.wave_duty, dtype=np.float32),
                stride_base=np.array(stride, dtype=np.float32),
                seed=np.array(seed, dtype=np.int64),
                bam_profile_sha256=np.array(_bam_profile_sha256()),
            )
            print(f"Saved CEM locomotion reference artifact: {out_path}", flush=True)
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--profile",
        choices=(*LOCOMOTION_PROFILES.keys(), "all"),
        default="spider",
        help="Locomotion profile to optimize (or 'all' for all 3 profiles).",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--pop-size", type=int, default=64)
    parser.add_argument("--elites", type=int, default=12)
    parser.add_argument("--iters", type=int, default=15)
    parser.add_argument("--num-phases", type=int, default=64)
    parser.add_argument("--freq", type=float, default=None, help="Override gait frequency (Hz).")
    parser.add_argument("--stride-scale", type=float, default=1.0, help="Scale base IK stride.")
    parser.add_argument("--cycles", type=int, default=4, help="Total gait cycles per rollout.")
    parser.add_argument("--warmup-cycles", type=int, default=1, help="Warmup cycles excluded from scoring.")
    parser.add_argument("--directions", nargs="+", default=None, help="Optional subset of directions.")
    parser.add_argument("--workers", type=int, default=min(12, os.cpu_count() or 4))
    parser.add_argument("--dry-run", action="store_true", help="Do not write .npz artifact.")
    args = parser.parse_args()

    targets = (
        list(LOCOMOTION_PROFILES.values())
        if args.profile == "all"
        else [get_locomotion_profile(args.profile)]
    )
    for prof in targets:
        generate_for_profile(
            prof,
            seed=args.seed,
            pop_size=args.pop_size,
            elites=args.elites,
            iters=args.iters,
            num_phases=args.num_phases,
            gait_freq=args.freq,
            stride_scale=args.stride_scale,
            cycles=args.cycles,
            warmup_cycles=args.warmup_cycles,
            directions_filter=args.directions,
            dry_run=args.dry_run,
            workers=args.workers,
        )


if __name__ == "__main__":
    main()
