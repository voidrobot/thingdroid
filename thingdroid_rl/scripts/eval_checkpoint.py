"""Evaluate a ThingDroid RL checkpoint on deterministic directional velocity commands."""

from __future__ import annotations

import argparse
import dataclasses
import torch
import thingdroid_rl.tasks  # noqa: F401
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls

COMMAND_SETS: dict[str, list[tuple[str, tuple[float, float, float]]]] = {
    "forward": [
        ("Forward +Y (+0.15)", (0.0, 0.15, 0.0)),
        ("Stand      (0,0,0)", (0.0, 0.0, 0.0)),
    ],
    "backward": [
        ("Backward -Y (-0.10)", (0.0, -0.10, 0.0)),
        ("Stand       (0,0,0)", (0.0, 0.0, 0.0)),
    ],
    "crab_pos": [
        ("Crab +X    (+0.10)", (0.10, 0.0, 0.0)),
        ("Stand      (0,0,0)", (0.0, 0.0, 0.0)),
    ],
    "crab_neg": [
        ("Crab -X    (-0.10)", (-0.10, 0.0, 0.0)),
        ("Stand      (0,0,0)", (0.0, 0.0, 0.0)),
    ],
    "turn_pos": [
        ("Turn +Z    (+0.70)", (0.0, 0.0, 0.70)),
        ("Stand      (0,0,0)", (0.0, 0.0, 0.0)),
    ],
    "turn_neg": [
        ("Turn -Z    (-0.70)", (0.0, 0.0, -0.70)),
        ("Stand      (0,0,0)", (0.0, 0.0, 0.0)),
    ],
    "diff_drive": [
        ("Forward +Y (+0.12)", (0.0, 0.12, 0.0)),
        ("Turn +Z    (+0.50)", (0.0, 0.0, 0.50)),
        ("Turn -Z    (-0.40)", (0.0, 0.0, -0.40)),
        ("Curve +Y/+Z       ", (0.0, 0.10, 0.35)),
        ("Curve +Y/-Z       ", (0.0, 0.10, -0.35)),
        ("Stand      (0,0,0)", (0.0, 0.0, 0.0)),
    ],
    "all": [
        ("Forward +Y (+0.15)", (0.0, 0.15, 0.0)),
        ("Backward -Y (-0.10)", (0.0, -0.10, 0.0)),
        ("Crab +X    (+0.10)", (0.10, 0.0, 0.0)),
        ("Crab -X    (-0.10)", (-0.10, 0.0, 0.0)),
        ("Turn +Z    (+0.70)", (0.0, 0.0, 0.70)),
        ("Turn -Z    (-0.70)", (0.0, 0.0, -0.70)),
        ("Stand      (0,0,0)", (0.0, 0.0, 0.0)),
    ],
}


def _get_yaw(q: torch.Tensor) -> torch.Tensor:
    w, x, y, z = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    return torch.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate a ThingDroid checkpoint.")
    parser.add_argument("--checkpoint", required=True, help="Path to model_*.pt checkpoint.")
    parser.add_argument(
        "--target",
        choices=tuple(COMMAND_SETS.keys()),
        default="all",
        help="Command subset to evaluate.",
    )
    parser.add_argument("--num-envs", type=int, default=16)
    parser.add_argument("--steps", type=int, default=250, help="Rollout steps at 50 Hz (250 = 5.0 s).")
    args = parser.parse_args()

    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    env_cfg = load_env_cfg("Mjlab-Velocity-Flat-ThingDroid", play=True)
    env_cfg.scene.num_envs = args.num_envs
    env_cfg.episode_length_s = max(20.0, args.steps / 50.0 + 5.0)
    env = ManagerBasedRlEnv(cfg=env_cfg, device=device)
    vec_env = RslRlVecEnvWrapper(env, clip_actions=1.0)

    rl_cfg = load_rl_cfg("Mjlab-Velocity-Flat-ThingDroid")
    train_cfg = dataclasses.asdict(rl_cfg)
    for k in ("actor", "critic"):
        if isinstance(train_cfg.get(k), dict):
            train_cfg[k] = {ak: av for ak, av in train_cfg[k].items() if av is not None}

    runner_cls = load_runner_cls("Mjlab-Velocity-Flat-ThingDroid")
    runner = runner_cls(vec_env, train_cfg, log_dir=None, device=device)
    runner.load(args.checkpoint)
    policy = runner.get_inference_policy(device=device)

    cmd_term = env.command_manager.get_term("twist")
    robot = env.scene["robot"]
    feet_sensor = env.scene["feet_ground_contact"]
    palm_sensor = env.scene["palm_ground_contact"]
    knuckle_ids = [
        i
        for i, n in enumerate(robot.body_names)
        if n.endswith(("_1", "_2", "_3"))
    ]
    tip_site_ids = [
        robot.site_names.index(n)
        for n in ("thumb_tip", "index_tip", "middle_tip", "ring_tip", "pinky_tip")
    ]

    print(f"\nCheckpoint: {args.checkpoint}")
    print(
        f"{'Command':<20} | {'vx':>7} {'vy':>7} {'wz':>7} | "
        f"{'disp(m)':>7} {'yaw(rad)':>8} | {'z_min':>6} {'knk_z':>6} {'palm':>5} {'fall':>5} | "
        f"{'contact_duty [T,I,M,R,P]':<28} | {'peak_h_mm [T,I,M,R,P]'}"
    )
    print("-" * 155)

    for name, (cx, cy, cz) in COMMAND_SETS[args.target]:
        obs = vec_env.reset()
        obs_dict = obs[0] if isinstance(obs, tuple) else obs
        cmd_term.vel_command_b[:, 0] = cx
        cmd_term.vel_command_b[:, 1] = cy
        cmd_term.vel_command_b[:, 2] = cz
        cmd_term.time_left[:] = 100.0

        start_xy = robot.data.root_link_pos_w[:, :2].clone()
        prev_yaw = _get_yaw(robot.data.root_link_quat_w)
        cum_yaw = torch.zeros(env.num_envs, device=device)

        vx_list, vy_list, wz_list = [], [], []
        z_min = torch.full((env.num_envs,), 999.0, device=device)
        knk_z_min = torch.full((env.num_envs,), 999.0, device=device)
        palm_hits = torch.zeros(env.num_envs, dtype=torch.bool, device=device)
        falls = torch.zeros(env.num_envs, dtype=torch.bool, device=device)
        contact_sum = torch.zeros((env.num_envs, 5), device=device)
        peak_h = torch.zeros((env.num_envs, 5), device=device)

        for t in range(args.steps):
            cmd_term.vel_command_b[:, 0] = cx
            cmd_term.vel_command_b[:, 1] = cy
            cmd_term.vel_command_b[:, 2] = cz
            cmd_term.time_left[:] = 100.0
            with torch.no_grad():
                actions = policy(obs_dict)
            obs_dict, _, dones, _ = vec_env.step(actions)

            vel_b = robot.data.root_com_lin_vel_b
            ang_b = robot.data.root_com_ang_vel_b
            if t >= 50:
                vx_list.append(vel_b[:, 0].mean().item())
                vy_list.append(vel_b[:, 1].mean().item())
                wz_list.append(ang_b[:, 2].mean().item())
                tip_clear = torch.clamp(robot.data.site_pos_w[:, tip_site_ids, 2] - 0.011, min=0.0)
                peak_h = torch.maximum(peak_h, tip_clear)

            z_min = torch.minimum(z_min, robot.data.root_link_pos_w[:, 2])
            knk_z_min = torch.minimum(
                knk_z_min, robot.data.body_link_pos_w[:, knuckle_ids, 2].min(dim=-1).values
            )
            cur_yaw = _get_yaw(robot.data.root_link_quat_w)
            dyaw = torch.atan2(torch.sin(cur_yaw - prev_yaw), torch.cos(cur_yaw - prev_yaw))
            cum_yaw += dyaw * (~dones).float()
            prev_yaw = cur_yaw

            if palm_sensor.data.found is not None:
                palm_hits |= (palm_sensor.data.found > 0).any(dim=-1)
            falls |= dones.bool()
            if feet_sensor.data.found is not None:
                contact_sum += (feet_sensor.data.found > 0).float()

        end_xy = robot.data.root_link_pos_w[:, :2]
        disp = torch.linalg.norm(end_xy - start_xy, dim=-1).mean().item()
        yaw_total = cum_yaw.mean().item()
        vx_m = sum(vx_list) / len(vx_list)
        vy_m = sum(vy_list) / len(vy_list)
        wz_m = sum(wz_list) / len(wz_list)
        duty = (contact_sum / args.steps).mean(dim=0).tolist()
        duty_str = "[" + ", ".join(f"{d:.2f}" for d in duty) + "]"
        peak_mm = (peak_h.mean(dim=0) * 1000.0).tolist()
        peak_str = "[" + ", ".join(f"{p:4.1f}" for p in peak_mm) + "]"
        print(
            f"{name:<20} | {vx_m:+7.3f} {vy_m:+7.3f} {wz_m:+7.3f} | "
            f"{disp:7.3f} {yaw_total:+8.3f} | {z_min.mean().item():6.3f} {knk_z_min.mean().item():6.3f} "
            f"{palm_hits.float().mean().item():5.2f} {falls.float().mean().item():5.2f} | {duty_str:<28} | {peak_str}"
        )

    env.close()


if __name__ == "__main__":
    main()
