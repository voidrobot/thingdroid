"""Evaluate a ThingDroid fall-recovery RL checkpoint across all 5 recovery buckets."""

from __future__ import annotations

import argparse
import dataclasses

import torch
import thingdroid_rl.tasks  # noqa: F401
from mjlab.envs import ManagerBasedRlEnv
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls

from thingdroid_rl.tasks.recovery_mdp import (
    HANDOFF_MIN_TIPS,
    RECOVERY_BUCKETS,
    _orientation_alignment,
    recovery_success_mask,
    recovery_upright_mask,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate a ThingDroid recovery checkpoint.")
    parser.add_argument("--checkpoint", required=True, help="Path to model_*.pt checkpoint.")
    parser.add_argument("--num-envs", type=int, default=32)
    parser.add_argument("--steps", type=int, default=300, help="Rollout steps at 50 Hz (300 = 6.0 s).")
    args = parser.parse_args()

    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    env_cfg = load_env_cfg("Mjlab-Recovery-Flat-ThingDroid", play=True)
    env_cfg.scene.num_envs = args.num_envs
    env_cfg.episode_length_s = max(10.0, args.steps / 50.0 + 2.0)
    env = ManagerBasedRlEnv(cfg=env_cfg, device=device)
    vec_env = RslRlVecEnvWrapper(env, clip_actions=1.0)

    rl_cfg = load_rl_cfg("Mjlab-Recovery-Flat-ThingDroid")
    train_cfg = dataclasses.asdict(rl_cfg)
    for k in ("actor", "critic"):
        if isinstance(train_cfg.get(k), dict):
            train_cfg[k] = {ak: av for ak, av in train_cfg[k].items() if av is not None}

    runner_cls = load_runner_cls("Mjlab-Recovery-Flat-ThingDroid")
    runner = runner_cls(vec_env, train_cfg, log_dir=None, device=device)
    runner.load(args.checkpoint)
    policy = runner.get_inference_policy(device=device)

    robot = env.scene["robot"]
    palm_sensor = env.scene["palm_ground_contact"]
    feet_sensor = env.scene["feet_ground_contact"]
    reset_term = env.event_manager.get_term_cfg("reset_recovery")
    asset_cfg = SceneEntityCfg("robot")

    print(f"\nCheckpoint: {args.checkpoint}")
    print(
        f"{'Bucket':<16} | {'up%':>6} {'succ%':>6} {'hold%':>6} {'t_succ(s)':>9} | "
        f"{'z_end':>6} {'cos_g':>6} {'q_rms':>6} {'tips':>5} {'palm':>5} | "
        f"{'v_lin':>6} {'v_ang':>6} {'dq_rms':>6} {'dq_max':>6}"
    )
    print("-" * 127)

    all_succ = []
    for b_idx, bucket in enumerate(RECOVERY_BUCKETS):
        probs = [0.0] * len(RECOVERY_BUCKETS)
        probs[b_idx] = 1.0
        reset_term.params["bucket_probs"] = tuple(probs)
        reset_term.params["tilt_scale"] = 1.0
        reset_term.params["joint_noise_scale"] = 0.6

        obs = vec_env.reset()
        obs_dict = obs[0] if isinstance(obs, tuple) else obs

        first_succ_step = torch.full((env.num_envs,), -1, dtype=torch.long, device=device)
        hold_steps = torch.zeros(env.num_envs, dtype=torch.long, device=device)
        ever_held = torch.zeros(env.num_envs, dtype=torch.bool, device=device)

        for t in range(args.steps):
            with torch.no_grad():
                actions = policy(obs_dict)
            obs_dict, _, _, _ = vec_env.step(actions)
            ok = recovery_success_mask(
                env,
                palm_sensor_name="palm_ground_contact",
                feet_sensor_name="feet_ground_contact",
                min_tips=HANDOFF_MIN_TIPS,
                asset_cfg=asset_cfg,
            )
            hold_steps = torch.where(ok, hold_steps + 1, torch.zeros_like(hold_steps))
            newly_held = (hold_steps >= 25) & (~ever_held)
            first_succ_step = torch.where(
                newly_held, torch.full_like(first_succ_step, t + 1), first_succ_step
            )
            ever_held |= newly_held

        final_up = recovery_upright_mask(
            env,
            palm_sensor_name="palm_ground_contact",
            asset_cfg=asset_cfg,
        )
        final_ok = recovery_success_mask(
            env,
            palm_sensor_name="palm_ground_contact",
            feet_sensor_name="feet_ground_contact",
            min_tips=HANDOFF_MIN_TIPS,
            asset_cfg=asset_cfg,
        )
        _, cos_sim = _orientation_alignment(env, asset_cfg)
        z_end = robot.data.root_link_pos_w[:, 2]
        q_rms = torch.sqrt(torch.mean((robot.data.joint_pos - robot.data.default_joint_pos) ** 2, dim=-1))
        tips_end = (feet_sensor.data.found > 0).float().sum(dim=-1)
        palm_end = (palm_sensor.data.found > 0).any(dim=-1).float()
        lin_spd = torch.linalg.norm(robot.data.root_com_lin_vel_b, dim=-1)
        ang_spd = torch.linalg.norm(robot.data.root_com_ang_vel_b, dim=-1)
        dq_rms = torch.sqrt(torch.mean(robot.data.joint_vel**2, dim=-1))
        dq_max = torch.max(torch.abs(robot.data.joint_vel), dim=-1).values

        up_pct = final_up.float().mean().item() * 100.0
        succ_pct = final_ok.float().mean().item() * 100.0
        hold_pct = ever_held.float().mean().item() * 100.0
        all_succ.append(succ_pct)
        valid_t = first_succ_step[ever_held]
        t_str = f"{(valid_t.float().mean().item() / 50.0):7.2f}s" if valid_t.numel() > 0 else "     N/A"
        print(
            f"{bucket:<16} | {up_pct:5.1f}% {succ_pct:5.1f}% {hold_pct:5.1f}% {t_str:>9} | "
            f"{z_end.mean().item():6.3f} {cos_sim.mean().item():6.3f} {q_rms.mean().item():6.3f} "
            f"{tips_end.mean().item():5.2f} {palm_end.mean().item():5.2f} | "
            f"{lin_spd.mean().item():6.3f} {ang_spd.mean().item():6.3f} "
            f"{dq_rms.mean().item():6.3f} {dq_max.mean().item():6.3f}"
        )

    print("-" * 127)
    print(f"Overall mean final success: {sum(all_succ) / len(all_succ):.1f}%")
    env.close()


if __name__ == "__main__":
    main()
