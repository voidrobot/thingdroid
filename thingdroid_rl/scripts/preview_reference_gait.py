"""Interactive & headless MuJoCo preview of the hermit-crab 5-finger reference gait."""

from __future__ import annotations

import argparse
import time

import mujoco
import numpy as np

from thingdroid_rl.robot import FINGER_TIP_RADIUS_M, FINGER_TIP_SITES, THINGDROID_SCENE_XML
from thingdroid_rl.tasks.locomotion.crab import get_crab_reference_gait
from thingdroid_rl.tasks.locomotion.hermit_crab.env_cfg import HERMIT_CRAB_GAIT_FREQ
from thingdroid_rl.tasks.locomotion.hermit_crab.reference_gait import (
    get_forward_reference_gait,
    get_turn_reference_gait,
)
from thingdroid_rl.tasks.locomotion.spider import get_spider_reference_gait

CONTROL_DT = 0.02  # 50 Hz policy control rate
SIM_DT = 0.005  # Matches ManagerBasedRlEnvCfg sim.mujoco.timestep


def _yaw_from_quat(q: np.ndarray) -> float:
    w, x, y, z = q
    return float(np.arctan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z)))


def _resolve_joint_and_actuator_maps(m: mujoco.MjModel) -> tuple[list[int], list[int]]:
    joint_names = [f"joint{f}{j}" for f in range(5) for j in range(4)]
    qpos_adrs = [
        int(m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n)]) for n in joint_names
    ]
    act_ids: list[int] = []
    for n in joint_names:
        aid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_ACTUATOR, f"{n}_act")
        if aid < 0:
            raise RuntimeError(f"Expected actuator '{n}_act' in scene model.")
        act_ids.append(int(aid))
    return qpos_adrs, act_ids


def _run_open_loop_physics_check(
    m: mujoco.MjModel,
    q_traj: np.ndarray,
    init_pos: np.ndarray,
    init_quat: np.ndarray,
    freq: float,
    duration_s: float = 5.0,
) -> dict[str, object]:
    """Run open-loop PD tracking on the floor at true physics time base."""
    m.opt.timestep = SIM_DT
    substeps = max(1, round(CONTROL_DT / m.opt.timestep))
    ctrl_dt = substeps * m.opt.timestep

    d = mujoco.MjData(m)
    qpos_adrs, act_ids = _resolve_joint_and_actuator_maps(m)
    tip_ids = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, s) for s in FINGER_TIP_SITES]
    knk_ids = [
        i
        for i in range(m.nbody)
        if (mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, i) or "").endswith(("_1", "_2", "_3"))
    ]

    d.qpos[:3] = init_pos
    d.qpos[3:7] = init_quat
    for i, adr in enumerate(qpos_adrs):
        d.qpos[adr] = q_traj[0, i]
    for i, aid in enumerate(act_ids):
        d.ctrl[aid] = q_traj[0, i]
    mujoco.mj_forward(m, d)

    start_xy = d.qpos[:2].copy()
    prev_yaw = _yaw_from_quat(d.qpos[3:7])
    cum_yaw = 0.0
    num_phases = q_traj.shape[0]
    steps = int(round(duration_s / ctrl_dt))
    z_min = 999.0
    knk_min = 999.0
    peak_h = np.zeros(5, dtype=np.float64)
    min_up_z = 1.0

    for step in range(steps):
        sim_t = step * ctrl_dt
        phase = (sim_t * freq) % 1.0
        fidx = phase * num_phases
        i0 = int(fidx) % num_phases
        i1 = (i0 + 1) % num_phases
        alpha = fidx - int(fidx)
        q_des = (1.0 - alpha) * q_traj[i0] + alpha * q_traj[i1]
        for i, aid in enumerate(act_ids):
            d.ctrl[aid] = q_des[i]
        for _ in range(substeps):
            mujoco.mj_step(m, d)
        z_min = min(z_min, float(d.qpos[2]))
        cur_yaw = _yaw_from_quat(d.qpos[3:7])
        cum_yaw += float(np.arctan2(np.sin(cur_yaw - prev_yaw), np.cos(cur_yaw - prev_yaw)))
        prev_yaw = cur_yaw
        for bid in knk_ids:
            knk_min = min(knk_min, float(d.xpos[bid, 2]))
        if step >= 25:
            for f, sid in enumerate(tip_ids):
                peak_h[f] = max(peak_h[f], max(0.0, float(d.site_xpos[sid, 2] - FINGER_TIP_RADIUS_M)))
        _, x, y, _ = d.qpos[3:7]
        min_up_z = min(min_up_z, float(1.0 - 2.0 * (x * x + y * y)))

    disp_xy = d.qpos[:2] - start_xy
    return {
        "duration_s": round(steps * ctrl_dt, 3),
        "sim_dt": m.opt.timestep,
        "substeps": substeps,
        "disp_x_m": round(float(disp_xy[0]), 4),
        "disp_y_m": round(float(disp_xy[1]), 4),
        "yaw_rad": round(cum_yaw, 3),
        "base_z_min_m": round(z_min, 4),
        "knuckle_z_min_m": round(knk_min, 4),
        "min_up_z": round(min_up_z, 3),
        "peak_h_mm": [round(float(x * 1000.0), 1) for x in peak_h],
        "fell": bool(min_up_z < 0.5 or z_min < 0.08),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Preview ThingDroid 5-finger reference gait.")
    parser.add_argument("--pattern", choices=("hermit_crab", "spider", "crab"), default="hermit_crab")
    parser.add_argument(
        "--gait",
        choices=("forward", "backward", "crab_pos", "crab_neg", "turn_pos", "turn_neg"),
        default="forward",
    )
    parser.add_argument("--freq", type=float, default=HERMIT_CRAB_GAIT_FREQ, help="Gait cycle frequency (Hz).")
    parser.add_argument("--stride", type=float, default=0.028, help="Linear stride length (m).")
    parser.add_argument("--yaw-stride", type=float, default=0.28, help="Yaw turn stride magnitude (rad).")
    parser.add_argument("--lift", type=float, default=0.025, help="Swing tip lift height (m).")
    parser.add_argument(
        "--mode",
        choices=("kinematic", "physics"),
        default="physics",
        help="'kinematic' fixes root; 'physics' runs open-loop PD on floor.",
    )
    parser.add_argument("--headless-check", action="store_true", help="Print kinematic + 5s physics metrics and exit.")
    args = parser.parse_args()

    if args.pattern == "spider":
        q_traj, init_pos, init_quat, metrics = get_spider_reference_gait(
            args.gait,
            stride=args.stride,
            yaw_stride_rad=args.yaw_stride,
            lift_height=args.lift,
        )
    elif args.pattern == "crab":
        q_traj, init_pos, init_quat, metrics = get_crab_reference_gait(
            args.gait,
            stride=args.stride,
            yaw_stride_rad=args.yaw_stride,
            lift_height=args.lift,
        )
    elif args.gait == "forward":
        q_traj, init_pos, init_quat, metrics = get_forward_reference_gait(
            stride_y=args.stride, lift_height=args.lift
        )
    elif args.gait == "turn_pos":
        q_traj, init_pos, init_quat, metrics = get_turn_reference_gait(
            yaw_stride_rad=abs(args.yaw_stride), lift_height=args.lift
        )
    elif args.gait == "turn_neg":
        q_traj, init_pos, init_quat, metrics = get_turn_reference_gait(
            yaw_stride_rad=-abs(args.yaw_stride), lift_height=args.lift
        )
    else:
        parser.error(f"--gait {args.gait!r} is only supported with --pattern spider.")
    print(f"Kinematic metrics: {metrics}")

    m = mujoco.MjModel.from_xml_path(str(THINGDROID_SCENE_XML))
    phys = _run_open_loop_physics_check(m, q_traj, init_pos, init_quat, freq=args.freq, duration_s=5.0)
    print(f"Open-loop 5s physics: {phys}")
    if args.headless_check:
        return

    from mujoco import viewer as mj_viewer

    m.opt.timestep = SIM_DT
    substeps = max(1, round(CONTROL_DT / m.opt.timestep))
    ctrl_dt = substeps * m.opt.timestep

    d = mujoco.MjData(m)
    qpos_adrs, act_ids = _resolve_joint_and_actuator_maps(m)

    d.qpos[:3] = init_pos
    d.qpos[3:7] = init_quat
    for i, adr in enumerate(qpos_adrs):
        d.qpos[adr] = q_traj[0, i]
    for i, aid in enumerate(act_ids):
        d.ctrl[aid] = q_traj[0, i]
    mujoco.mj_forward(m, d)

    num_phases = q_traj.shape[0]
    with mj_viewer.launch_passive(m, d) as viewer:
        sim_t = 0.0
        while viewer.is_running():
            t_loop = time.perf_counter()
            phase = (sim_t * args.freq) % 1.0
            fidx = phase * num_phases
            i0 = int(fidx) % num_phases
            i1 = (i0 + 1) % num_phases
            alpha = fidx - int(fidx)
            q_des = (1.0 - alpha) * q_traj[i0] + alpha * q_traj[i1]

            if args.mode == "kinematic":
                d.qpos[:3] = init_pos
                d.qpos[3:7] = init_quat
                d.qvel[:] = 0.0
                for i, adr in enumerate(qpos_adrs):
                    d.qpos[adr] = q_des[i]
                mujoco.mj_forward(m, d)
            else:
                for i, aid in enumerate(act_ids):
                    d.ctrl[aid] = q_des[i]
                for _ in range(substeps):
                    mujoco.mj_step(m, d)
            sim_t += ctrl_dt
            viewer.sync()
            elapsed = time.perf_counter() - t_loop
            time.sleep(max(0.0, ctrl_dt - elapsed))


if __name__ == "__main__":
    main()
