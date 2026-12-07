"""Headless quantitative evaluation of a ThingDroid locomotion checkpoint."""

from __future__ import annotations

import argparse

import torch
from mjlab.utils.lab_api.math import quat_apply

from _eval_common import load_eval_session, validate_eval_args
from thingdroid_rl.robot import FINGER_TIP_RADIUS_M, FINGER_TIP_SITES
from thingdroid_rl.tasks import HERMIT_CRAB_TASK_ID

# Commands in root_body == real BNO055 IMU frame (+X=pinky, +Y=middle/forward, +Z=up).
COMMAND_SETS: dict[str, list[tuple[str, tuple[float, float, float]]]] = {
    "forward": [
        ("Stand (0)", (0.0, 0.0, 0.0)),
        ("Forward +Y 0.12", (0.0, 0.12, 0.0)),
        ("Forward +Y 0.18", (0.0, 0.18, 0.0)),
    ],
    "diff_drive": [
        ("Stand (0)", (0.0, 0.0, 0.0)),
        ("Forward +Y 0.12", (0.0, 0.12, 0.0)),
        ("Turn +Z 0.50", (0.0, 0.0, 0.50)),
        ("Turn -Z 0.35", (0.0, 0.0, -0.35)),
        ("Curve +Y/+Z", (0.0, 0.10, 0.30)),
        ("Curve +Y/-Z", (0.0, 0.10, -0.30)),
    ],
    "all": [
        ("Stand (0)", (0.0, 0.0, 0.0)),
        ("Forward +Y 0.12", (0.0, 0.12, 0.0)),
        ("Backward -Y 0.10", (0.0, -0.10, 0.0)),
        ("Crab +X 0.10", (0.10, 0.0, 0.0)),
        ("Crab -X 0.10", (-0.10, 0.0, 0.0)),
        ("Turn +Z 0.50", (0.0, 0.0, 0.50)),
        ("Turn -Z 0.35", (0.0, 0.0, -0.35)),
        ("Curve +Y/+Z", (0.0, 0.10, 0.30)),
        ("Curve +Y/-Z", (0.0, 0.10, -0.30)),
    ],
}


def _get_yaw(quat_wxyz: torch.Tensor) -> torch.Tensor:
    w, x, y, z = quat_wxyz[:, 0], quat_wxyz[:, 1], quat_wxyz[:, 2], quat_wxyz[:, 3]
    return torch.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate a ThingDroid locomotion checkpoint.")
    parser.add_argument("--checkpoint", required=True, help="Path to model_*.pt checkpoint.")
    parser.add_argument("--task", default=HERMIT_CRAB_TASK_ID, help="Registered mjlab task ID.")
    parser.add_argument(
        "--target",
        choices=tuple(COMMAND_SETS.keys()),
        default="diff_drive",
        help="Command subset to evaluate.",
    )
    parser.add_argument("--num-envs", type=int, default=16)
    parser.add_argument("--steps", type=int, default=250, help="Rollout steps at 50 Hz (250 = 5.0 s).")
    args = parser.parse_args()

    warmup_steps = min(50, max(0, args.steps - 1))
    ckpt_path = validate_eval_args(args.checkpoint, args.num_envs, args.steps, min_steps=2)
    env, vec_env, policy, device = load_eval_session(
        args.task,
        ckpt_path,
        num_envs=args.num_envs,
        episode_length_s=max(20.0, args.steps / 50.0 + 5.0),
    )

    try:
        cmd_term = env.command_manager.get_term("twist")
        robot = env.scene["robot"]
        feet_sensor = env.scene["feet_ground_contact"]
        palm_sensor = env.scene["palm_ground_contact"]
        knuckle_ids = [i for i, n in enumerate(robot.body_names) if n.endswith(("_1", "_2", "_3"))]
        tip_site_ids = [robot.site_names.index(n) for n in FINGER_TIP_SITES]

        print(f"\nTask: {args.task} | Checkpoint: {ckpt_path}")
        print(
            f"{'Command':<20} | {'vx':>7} {'vy':>7} {'wz':>7} | "
            f"{'disp(m)':>7} {'yaw(rad)':>8} | {'z_min':>6} {'knk_z':>6} {'palm':>5} {'fall':>5} | "
            f"{'contact_duty [T,I,M,R,P]':<28} | {'peak_h_mm [T,I,M,R,P]':<28} | {'f_prop+ [T,I,M,R,P]'}"
        )
        print("-" * 190)

        for name, (cx, cy, cz) in COMMAND_SETS[args.target]:
            vec_env.reset()
            # Clear play-mode command flags so ~10% of envs are not silently forced to stand.
            for flag_name in ("is_standing_env", "is_heading_env", "is_world_env", "is_forward_env"):
                flag = getattr(cmd_term, flag_name, None)
                if flag is not None:
                    flag[:] = False
            cmd_term.vel_command_b[:, 0] = cx
            cmd_term.vel_command_b[:, 1] = cy
            cmd_term.vel_command_b[:, 2] = cz
            cmd_term.time_left[:] = 100.0
            # Recompute observations after overriding command so step 0 sees the target command.
            env.observation_manager.compute()
            obs_dict = vec_env.get_observations()

            start_xy = robot.data.root_link_pos_w[:, :2].clone()
            last_alive_xy = start_xy.clone()
            prev_yaw = _get_yaw(robot.data.root_link_quat_w)
            cum_yaw = torch.zeros(env.num_envs, device=device)

            vx_sum = torch.zeros(env.num_envs, device=device)
            vy_sum = torch.zeros(env.num_envs, device=device)
            wz_sum = torch.zeros(env.num_envs, device=device)
            vel_steps = torch.zeros(env.num_envs, device=device)
            z_min = torch.full((env.num_envs,), 999.0, device=device)
            knk_z_min = torch.full((env.num_envs,), 999.0, device=device)
            palm_hits = torch.zeros(env.num_envs, dtype=torch.bool, device=device)
            falls = torch.zeros(env.num_envs, dtype=torch.bool, device=device)
            contact_sum = torch.zeros((env.num_envs, 5), device=device)
            fprop_sum = torch.zeros((env.num_envs, 5), device=device)
            alive_steps = torch.zeros(env.num_envs, device=device)
            peak_h = torch.zeros((env.num_envs, 5), device=device)
            has_lin_cmd = (cx * cx + cy * cy) > (0.02 * 0.02)
            cmd_vec_b = torch.zeros((env.num_envs, 3), device=device)
            cmd_vec_b[:, 0] = cx
            cmd_vec_b[:, 1] = cy

            for t in range(args.steps):
                cmd_term.vel_command_b[:, 0] = cx
                cmd_term.vel_command_b[:, 1] = cy
                cmd_term.vel_command_b[:, 2] = cz
                cmd_term.time_left[:] = 100.0
                with torch.no_grad():
                    actions = policy(obs_dict)
                obs_dict, _, dones, _ = vec_env.step(actions)
                falls |= dones.bool()
                alive = ~falls
                alive_f = alive.float()

                if alive.any():
                    vel_b = robot.data.root_link_lin_vel_b
                    ang_b = robot.data.root_link_ang_vel_b
                    if t >= warmup_steps:
                        vx_sum += vel_b[:, 0] * alive_f
                        vy_sum += vel_b[:, 1] * alive_f
                        wz_sum += ang_b[:, 2] * alive_f
                        vel_steps += alive_f
                        tip_clear = torch.clamp(
                            robot.data.site_pos_w[:, tip_site_ids, 2] - FINGER_TIP_RADIUS_M, min=0.0
                        )
                        peak_h = torch.where(alive.unsqueeze(-1), torch.maximum(peak_h, tip_clear), peak_h)
                        if has_lin_cmd and feet_sensor.data.force is not None and feet_sensor.data.found is not None:
                            f_w = (
                                -torch.nan_to_num(feet_sensor.data.force, nan=0.0, posinf=0.0, neginf=0.0)
                                * (feet_sensor.data.found > 0).float().unsqueeze(-1)
                            )
                            cmd_dir_w = quat_apply(robot.data.root_link_quat_w, cmd_vec_b)[:, :2]
                            cmd_dir_w = cmd_dir_w / torch.clamp(
                                torch.norm(cmd_dir_w, dim=-1, keepdim=True), min=1e-6
                            )
                            fprop_pos = torch.clamp(
                                (f_w[:, :, :2] * cmd_dir_w.unsqueeze(1)).sum(dim=-1), min=0.0
                            )
                            fprop_sum += fprop_pos * alive_f.unsqueeze(-1)

                    z_min = torch.where(alive, torch.minimum(z_min, robot.data.root_link_pos_w[:, 2]), z_min)
                    knk_z = robot.data.body_link_pos_w[:, knuckle_ids, 2].min(dim=-1).values
                    knk_z_min = torch.where(alive, torch.minimum(knk_z_min, knk_z), knk_z_min)
                    last_alive_xy = torch.where(
                        alive.unsqueeze(-1), robot.data.root_link_pos_w[:, :2], last_alive_xy
                    )

                    cur_yaw = _get_yaw(robot.data.root_link_quat_w)
                    dyaw = torch.atan2(torch.sin(cur_yaw - prev_yaw), torch.cos(cur_yaw - prev_yaw))
                    cum_yaw += dyaw * alive_f
                    prev_yaw = cur_yaw

                    if palm_sensor.data.found is not None:
                        palm_hits |= (palm_sensor.data.found > 0).any(dim=-1) & alive
                    if feet_sensor.data.found is not None:
                        contact_sum += (feet_sensor.data.found > 0).float() * alive_f.unsqueeze(-1)
                    alive_steps += alive_f

            disp = torch.linalg.norm(last_alive_xy - start_xy, dim=-1).mean().item()
            yaw_total = cum_yaw.mean().item()
            denom_v = torch.clamp(vel_steps, min=1.0)
            vx_m = (vx_sum / denom_v).mean().item()
            vy_m = (vy_sum / denom_v).mean().item()
            wz_m = (wz_sum / denom_v).mean().item()
            duty = (contact_sum / torch.clamp(alive_steps, min=1.0).unsqueeze(-1)).mean(dim=0).tolist()
            duty_str = "[" + ", ".join(f"{d:.2f}" for d in duty) + "]"
            peak_mm = (peak_h.mean(dim=0) * 1000.0).tolist()
            peak_str = "[" + ", ".join(f"{p:4.1f}" for p in peak_mm) + "]"
            fprop_mean = (fprop_sum / denom_v.unsqueeze(-1)).mean(dim=0).tolist()
            fprop_str = "[" + ", ".join(f"{f:4.2f}" for f in fprop_mean) + "]"
            z_min_disp = torch.where(z_min < 900.0, z_min, torch.zeros_like(z_min)).mean().item()
            knk_disp = torch.where(knk_z_min < 900.0, knk_z_min, torch.zeros_like(knk_z_min)).mean().item()
            print(
                f"{name:<20} | {vx_m:+7.3f} {vy_m:+7.3f} {wz_m:+7.3f} | "
                f"{disp:7.3f} {yaw_total:+8.3f} | {z_min_disp:6.3f} {knk_disp:6.3f} "
                f"{palm_hits.float().mean().item():5.2f} {falls.float().mean().item():5.2f} | "
                f"{duty_str:<28} | {peak_str:<28} | {fprop_str}"
            )
    finally:
        env.close()


if __name__ == "__main__":
    main()
