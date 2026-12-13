"""Interactive & headless MuJoCo preview of the hermit-crab 5-finger reference gait."""

from __future__ import annotations

import argparse
import json
import math
import time

import mujoco
import numpy as np

from thingdroid_rl.actuator.xc330_bam import (
    XC330_DEFAULT_ERROR_GAIN,
    XC330_DEFAULT_KD_GAIN,
    XC330_IN_SITU_JSON,
)
from thingdroid_rl.robot import FINGER_TIP_RADIUS_M, FINGER_TIP_SITES, THINGDROID_SCENE_XML
from thingdroid_rl.tasks.locomotion import (
    LOCOMOTION_PROFILES,
    get_locomotion_profile,
    get_reference_gait,
    load_cem_reference_gait,
)

CONTROL_DT = 0.02  # 50 Hz policy control rate
SIM_DT = 0.005  # Matches ManagerBasedRlEnvCfg sim.mujoco.timestep
BAM_VIN = 11.1
BAM_KP_FW = 320.0
BAM_KD_FW = 950.0
BAM_MAX_CURRENT_A = 0.80


def _configure_bam_opmode5_model(m: mujoco.MjModel) -> dict[str, float]:
    """Configure CPU MuJoCo model to match BAM OpMode 5 PD (`xc330_in_situ.json`) physics."""
    raw = json.loads(XC330_IN_SITU_JSON.read_text(encoding="utf-8"))
    kt = float(raw["kt"])
    r_ohm = float(raw["R"])
    force_limit = BAM_VIN * kt / r_ohm

    m.actuator_gaintype[:] = mujoco.mjtGain.mjGAIN_FIXED
    m.actuator_gainprm[:, 0] = 1.0
    m.actuator_biastype[:] = mujoco.mjtBias.mjBIAS_NONE
    m.actuator_biasprm[:] = 0.0
    m.actuator_ctrllimited[:] = 0
    m.actuator_ctrlrange[:, 0] = -force_limit
    m.actuator_ctrlrange[:, 1] = force_limit
    m.actuator_forcerange[:, 0] = -force_limit
    m.actuator_forcerange[:, 1] = force_limit
    m.jnt_actfrclimited[1:] = 0

    m.dof_armature[6:] = float(raw["armature"])
    m.dof_frictionloss[6:] = float(raw["friction_base"]) + float(raw.get("friction_stribeck", 0.0))
    m.dof_damping[6:] = float(raw["friction_viscous"])
    m.dof_solref[6:] = [-5e4, -2e2]
    m.dof_solimp[6:] = [0.99, 0.9999, 0.001, 0.5, 2.0]
    for g_id in range(m.ngeom):
        gname = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g_id) or ""
        if gname.endswith("_tip_collision"):
            m.geom_condim[g_id] = 3
            m.geom_friction[g_id, 0] = 1.0
        elif gname.endswith("_collision"):
            m.geom_condim[g_id] = 1

    return {
        "kt": kt,
        "r_ohm": r_ohm,
        "force_limit": force_limit,
        "friction_base": float(raw["friction_base"]),
        "friction_stribeck": float(raw.get("friction_stribeck", 0.0)),
        "dtheta_stribeck": float(raw.get("dtheta_stribeck", 0.25)),
        "alpha": float(raw.get("alpha", 2.0)),
        "load_friction_motor": float(raw["load_friction_motor"]),
        "delay_substeps": float(max(1, round(float(raw.get("command_delay", 0.015)) / SIM_DT))),
    }


def _compute_bam_opmode5_torque(
    m: mujoco.MjModel,
    q_target: np.ndarray,
    q: np.ndarray,
    dq: np.ndarray,
    bam_p: dict[str, float],
) -> np.ndarray:
    u_pd = (q_target - q) * BAM_KP_FW * XC330_DEFAULT_ERROR_GAIN - dq * BAM_KD_FW * XC330_DEFAULT_KD_GAIN
    back_emf = bam_p["kt"] * dq
    i_cmd = np.clip((BAM_VIN / bam_p["r_ohm"]) * u_pd, -BAM_MAX_CURRENT_A, BAM_MAX_CURRENT_A)
    v_applied = np.clip(back_emf + bam_p["r_ohm"] * i_cmd, -BAM_VIN, BAM_VIN)
    tau = np.clip(
        bam_p["kt"] * (v_applied - back_emf) / bam_p["r_ohm"],
        -bam_p["force_limit"],
        bam_p["force_limit"],
    )
    stribeck = bam_p["friction_stribeck"] * np.exp(
        -((np.abs(dq) / bam_p["dtheta_stribeck"]) ** bam_p["alpha"])
    )
    m.dof_frictionloss[6:] = (
        bam_p["friction_base"] + stribeck + bam_p["load_friction_motor"] * np.abs(tau)
    )
    return tau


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
    bam_p: dict[str, float],
    q_traj: np.ndarray,
    init_pos: np.ndarray,
    init_quat: np.ndarray,
    freq: float,
    min_height_term: float,
    duration_s: float = 5.0,
) -> dict[str, object]:
    """Run open-loop BAM OpMode 5 tracking on the floor at true physics time base."""
    m.opt.timestep = SIM_DT
    substeps = max(1, round(CONTROL_DT / m.opt.timestep))
    ctrl_dt = substeps * m.opt.timestep
    warmup_steps = max(1, round(1.0 / (freq * ctrl_dt)))
    delay_n = int(bam_p["delay_substeps"])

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
    d.ctrl[:] = 0.0
    mujoco.mj_forward(m, d)

    delay_buf = [q_traj[0].copy() for _ in range(delay_n)]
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
        for _ in range(substeps):
            delay_buf.append(q_des)
            q_delayed = delay_buf.pop(0)
            q_cur = np.array([d.qpos[adr] for adr in qpos_adrs], dtype=np.float64)
            dq_cur = d.qvel[6:26]
            tau = _compute_bam_opmode5_torque(m, q_delayed, q_cur, dq_cur, bam_p)
            for i, aid in enumerate(act_ids):
                d.ctrl[aid] = tau[i]
            mujoco.mj_step(m, d)
        z_min = min(z_min, float(d.qpos[2]))
        cur_yaw = _yaw_from_quat(d.qpos[3:7])
        cum_yaw += math.atan2(math.sin(cur_yaw - prev_yaw), math.cos(cur_yaw - prev_yaw))
        prev_yaw = cur_yaw
        for bid in knk_ids:
            knk_min = min(knk_min, float(d.xpos[bid, 2]))
        if step >= warmup_steps:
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
        "fell": bool(min_up_z < 0.5 or z_min < min_height_term),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Preview ThingDroid 5-finger reference gait.")
    parser.add_argument(
        "--pattern",
        choices=tuple(LOCOMOTION_PROFILES.keys()),
        default="hermit_crab",
    )
    parser.add_argument(
        "--gait",
        choices=("forward", "backward", "crab_pos", "crab_neg", "turn_pos", "turn_neg"),
        default="forward",
    )
    parser.add_argument("--freq", type=float, default=None, help="Gait cycle frequency (Hz, defaults to profile).")
    parser.add_argument("--stride", type=float, default=None, help="Linear stride length (m, defaults to profile).")
    parser.add_argument("--yaw-stride", type=float, default=None, help="Yaw turn stride magnitude (rad).")
    parser.add_argument("--lift", type=float, default=None, help="Swing tip lift height (m, defaults to profile).")
    parser.add_argument(
        "--mode",
        choices=("kinematic", "physics"),
        default="physics",
        help="'kinematic' fixes root; 'physics' runs open-loop PD on floor.",
    )
    parser.add_argument("--use-cem", action="store_true", help="Load CEM-optimized trajectory from references/*.npz.")
    parser.add_argument("--hide-ui", action="store_true", help="Hide MuJoCo left/right GUI sidebars.")
    parser.add_argument("--headless-check", action="store_true", help="Print kinematic + 5s physics metrics and exit.")
    args = parser.parse_args()

    profile = get_locomotion_profile(args.pattern)
    if args.use_cem:
        q_traj, init_pos, init_quat, meta = load_cem_reference_gait(profile, args.gait)
        freq = float(meta["gait_freq"])
        print(f"CEM artifact metrics: {meta}")
    else:
        q_traj, init_pos, init_quat, metrics = get_reference_gait(
            profile,
            args.gait,
            stride=args.stride,
            yaw_stride_rad=args.yaw_stride,
            lift_height=args.lift,
        )
        freq = float(profile.gait_freq if args.freq is None else args.freq)
        print(f"Kinematic metrics: {metrics}")

    m = mujoco.MjModel.from_xml_path(str(THINGDROID_SCENE_XML))
    bam_p = _configure_bam_opmode5_model(m)
    phys = _run_open_loop_physics_check(
        m,
        bam_p,
        q_traj,
        init_pos,
        init_quat,
        freq=freq,
        min_height_term=profile.min_height_termination,
        duration_s=5.0,
    )
    print(f"Open-loop 5s BAM OpMode 5 physics: {phys}")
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
    d.ctrl[:] = 0.0
    mujoco.mj_forward(m, d)

    delay_buf = [q_traj[0].copy() for _ in range(int(bam_p["delay_substeps"]))]
    num_phases = q_traj.shape[0]
    with mj_viewer.launch_passive(
        m,
        d,
        show_left_ui=not args.hide_ui,
        show_right_ui=not args.hide_ui,
    ) as viewer:
        sim_t = 0.0
        while viewer.is_running():
            t_loop = time.perf_counter()
            phase = (sim_t * freq) % 1.0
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
                for _ in range(substeps):
                    delay_buf.append(q_des)
                    q_delayed = delay_buf.pop(0)
                    q_cur = np.array([d.qpos[adr] for adr in qpos_adrs], dtype=np.float64)
                    dq_cur = d.qvel[6:26]
                    tau = _compute_bam_opmode5_torque(m, q_delayed, q_cur, dq_cur, bam_p)
                    for i, aid in enumerate(act_ids):
                        d.ctrl[aid] = tau[i]
                    mujoco.mj_step(m, d)
            sim_t += ctrl_dt
            viewer.sync()
            elapsed = time.perf_counter() - t_loop
            time.sleep(max(0.0, ctrl_dt - elapsed))


if __name__ == "__main__":
    main()
