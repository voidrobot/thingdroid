"""Headless quantitative evaluation of a ThingDroid fall-recovery checkpoint across all 5 buckets."""

from __future__ import annotations

import argparse

import torch
from mjlab.managers.scene_entity_config import SceneEntityCfg

from _eval_common import load_eval_session, validate_eval_args
from thingdroid_rl.tasks import RECOVERY_HERMIT_CRAB_TASK_ID
from thingdroid_rl.tasks.recovery import (
    HANDOFF_MIN_TIPS,
    RECOVERY_BUCKETS,
    get_recovery_profile,
    orientation_alignment,
    recovery_success_mask,
    recovery_upright_mask,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate a ThingDroid fall-recovery checkpoint.")
    parser.add_argument(
        "--task",
        default=RECOVERY_HERMIT_CRAB_TASK_ID,
        help="Recovery task ID or profile name (default: Mjlab-Recovery-HermitCrab-ThingDroid).",
    )
    parser.add_argument("--checkpoint", required=True, help="Path to model_*.pt checkpoint.")
    parser.add_argument("--num-envs", type=int, default=32)
    parser.add_argument("--steps", type=int, default=300, help="Rollout steps at 50 Hz (300 = 6.0 s).")
    parser.add_argument("--seed", type=int, default=0, help="Deterministic RNG seed for bucket sampling.")
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    profile = get_recovery_profile(args.task)
    task_id = profile.task_id
    ckpt_path = validate_eval_args(args.checkpoint, args.num_envs, args.steps, min_steps=1)
    env, vec_env, policy, device = load_eval_session(
        task_id,
        ckpt_path,
        num_envs=args.num_envs,
        episode_length_s=max(10.0, args.steps * 0.02 + 2.0),
    )

    try:
        robot = env.scene["robot"]
        palm_sensor = env.scene["palm_ground_contact"]
        feet_sensor = env.scene["feet_ground_contact"]
        reset_term = env.event_manager.get_term_cfg("reset_recovery")
        orig_reset_params = dict(reset_term.params)
        asset_cfg = SceneEntityCfg("robot")
        step_dt = float(env.step_dt)
        hold_target_steps = max(1, round(0.5 / step_dt))

        print(f"\nTask: {task_id} (profile={profile.name}, seed={args.seed}) | Checkpoint: {ckpt_path}")
        print(
            f"{'Bucket':<16} | {'up%':>6} {'succ%':>6} {'hold%':>6} {'nan%':>6} {'t_succ(s)':>9} | "
            f"{'z_end':>6} {'cos_g':>6} {'q_rms':>6} {'tips':>5} {'palm':>5} | "
            f"{'v_lin':>6} {'v_ang':>6} {'dq_rms':>6} {'dq_max':>6}"
        )
        print("-" * 134)

        all_succ: list[float] = []
        try:
            for b_idx, bucket in enumerate(RECOVERY_BUCKETS):
                probs = [0.0] * len(RECOVERY_BUCKETS)
                probs[b_idx] = 1.0
                reset_term.params["bucket_probs"] = tuple(probs)
                reset_term.params["tilt_scale"] = 1.0
                reset_term.params["joint_noise_scale"] = 0.6
                reset_term.params["crouch_prob"] = 0.0
                reset_term.params["crouch_depth"] = 0.0

                obs = vec_env.reset()
                obs_dict = obs[0] if isinstance(obs, tuple) else obs

                first_succ_step = torch.full((env.num_envs,), -1, dtype=torch.long, device=device)
                hold_steps = torch.zeros(env.num_envs, dtype=torch.long, device=device)
                ever_held = torch.zeros(env.num_envs, dtype=torch.bool, device=device)
                ever_terminated = torch.zeros(env.num_envs, dtype=torch.bool, device=device)

                for t in range(args.steps):
                    with torch.no_grad():
                        actions = policy(obs_dict)
                    obs_dict, _, dones, _ = vec_env.step(actions)
                    ever_terminated |= dones.bool()
                    alive = ~ever_terminated
                    ok = (
                        recovery_success_mask(
                            env,
                            palm_sensor_name="palm_ground_contact",
                            feet_sensor_name="feet_ground_contact",
                            min_tips=HANDOFF_MIN_TIPS,
                            target_rot=profile.target_rot,
                            handoff_root_z_min=profile.handoff_root_z_min,
                            asset_cfg=asset_cfg,
                        )
                        & alive
                    )
                    hold_steps = torch.where(
                        ever_terminated,
                        torch.zeros_like(hold_steps),
                        torch.where(ok, hold_steps + 1, torch.zeros_like(hold_steps)),
                    )
                    newly_held = (hold_steps >= hold_target_steps) & (~ever_held) & alive
                    first_succ_step = torch.where(
                        newly_held, torch.full_like(first_succ_step, t + 1), first_succ_step
                    )
                    ever_held |= newly_held

                alive_end = ~ever_terminated
                final_up = (
                    recovery_upright_mask(
                        env,
                        palm_sensor_name="palm_ground_contact",
                        target_rot=profile.target_rot,
                        handoff_root_z_min=profile.handoff_root_z_min,
                        asset_cfg=asset_cfg,
                    )
                    & alive_end
                )
                final_ok = (
                    recovery_success_mask(
                        env,
                        palm_sensor_name="palm_ground_contact",
                        feet_sensor_name="feet_ground_contact",
                        min_tips=HANDOFF_MIN_TIPS,
                        target_rot=profile.target_rot,
                        handoff_root_z_min=profile.handoff_root_z_min,
                        asset_cfg=asset_cfg,
                    )
                    & alive_end
                )
                _, cos_sim = orientation_alignment(env, asset_cfg, target_rot=profile.target_rot)
                z_end = robot.data.root_link_pos_w[:, 2]
                q_rms = torch.sqrt(
                    torch.mean((robot.data.joint_pos - robot.data.default_joint_pos) ** 2, dim=-1)
                )
                tips_end = (
                    (feet_sensor.data.found > 0).float().sum(dim=-1)
                    if feet_sensor.data.found is not None
                    else torch.zeros(env.num_envs, device=device)
                )
                palm_end = (
                    (palm_sensor.data.found > 0).any(dim=-1).float()
                    if palm_sensor.data.found is not None
                    else torch.zeros(env.num_envs, device=device)
                )
                lin_spd = torch.linalg.norm(robot.data.root_com_lin_vel_b, dim=-1)
                ang_spd = torch.linalg.norm(robot.data.root_com_ang_vel_b, dim=-1)
                dq_rms = torch.sqrt(torch.mean(robot.data.joint_vel**2, dim=-1))
                dq_max = torch.max(torch.abs(robot.data.joint_vel), dim=-1).values

                up_pct = final_up.float().mean().item() * 100.0
                succ_pct = final_ok.float().mean().item() * 100.0
                hold_pct = ever_held.float().mean().item() * 100.0
                nan_pct = ever_terminated.float().mean().item() * 100.0
                all_succ.append(succ_pct)
                valid_t = first_succ_step[ever_held]
                t_str = (
                    f"{(valid_t.float().mean().item() * step_dt):7.2f}s"
                    if valid_t.numel() > 0
                    else "     N/A"
                )
                print(
                    f"{bucket:<16} | {up_pct:5.1f}% {succ_pct:5.1f}% {hold_pct:5.1f}% {nan_pct:5.1f}% {t_str:>9} | "
                    f"{z_end.mean().item():6.3f} {cos_sim.mean().item():6.3f} {q_rms.mean().item():6.3f} "
                    f"{tips_end.mean().item():5.2f} {palm_end.mean().item():5.2f} | "
                    f"{lin_spd.mean().item():6.3f} {ang_spd.mean().item():6.3f} "
                    f"{dq_rms.mean().item():6.3f} {dq_max.mean().item():6.3f}"
                )
        finally:
            reset_term.params.clear()
            reset_term.params.update(orig_reset_params)

        print("-" * 134)
        print(f"Overall mean final success: {sum(all_succ) / len(all_succ):.1f}%")
    finally:
        env.close()


if __name__ == "__main__":
    main()
