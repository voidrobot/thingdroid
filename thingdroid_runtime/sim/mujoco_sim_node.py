#!/usr/bin/env python3
"""MuJoCo Simulator Node for `thingdroid_runtime` (Zenoh HAL RPC backend).

Implements `td/hal/hello` and `td/hal/step` (50 Hz = 4 x 0.005s substeps) using
ThingDroid's canonical `scene.xml` and XC330-T288-T OpMode 5 PD electromechanical model
loaded directly from `xc330_in_situ.json` (SSOT).
Spawns in the canonical flat palm-down pose (all fingers spread at q = 0, z = 0.055 m).
"""

from __future__ import annotations

import argparse
import json
import math
import signal
import threading
import time
from dataclasses import dataclass
from pathlib import Path

import mujoco
import mujoco.viewer
import numpy as np
import zenoh

from zenoh_common import (
    KEY_HAL_HELLO,
    KEY_HAL_STEP,
    KEY_SIM_DISTURB,
    default_socket_path,
    open_zenoh_client,
)

VIN = 11.1
# Matches `XC330_DEFAULT_ERROR_GAIN` & `XC330_DEFAULT_KD_GAIN` in `thingdroid_rl/actuator/xc330_bam.py`:
# - K_PP = P_gain / 128 (`XL330_PWM_LIMIT = 885`)
# - K_PD = D_gain / 16 at 1000 Hz internal loop (`dt_fw = 0.001 s`)
ERROR_GAIN = (4096.0 / (2.0 * math.pi)) / (128.0 * 885.0)
KD_GAIN = (128.0 / 16.0) * 0.001 * ERROR_GAIN
SIM_DT = 0.005
DECIMATION = 4


@dataclass(frozen=True)
class BamParams:
    kt: float
    r_ohm: float
    armature: float
    friction_base: float
    friction_stribeck: float
    dtheta_stribeck: float
    friction_viscous: float
    load_friction_motor: float
    load_friction_motor_quad: float
    delay_substeps: int

    @property
    def force_limit_nm(self) -> float:
        return VIN * self.kt / self.r_ohm

    @classmethod
    def from_json(cls, path: Path) -> BamParams:
        raw = json.loads(path.read_text(encoding="utf-8"))
        delay_s = float(raw.get("command_delay", 0.010))
        return cls(
            kt=float(raw["kt"]),
            r_ohm=float(raw["R"]),
            armature=float(raw["armature"]),
            friction_base=float(raw["friction_base"]),
            friction_stribeck=float(raw.get("friction_stribeck", 0.0)),
            dtheta_stribeck=max(1e-3, float(raw.get("dtheta_stribeck", 0.25))),
            friction_viscous=float(raw["friction_viscous"]),
            load_friction_motor=float(raw["load_friction_motor"]),
            load_friction_motor_quad=float(raw.get("load_friction_motor_quad", 0.0)),
            delay_substeps=max(1, round(delay_s / SIM_DT)),
        )


def _quat_from_roll_pitch(roll_rad: float, pitch_rad: float) -> np.ndarray:
    cr, sr = math.cos(0.5 * roll_rad), math.sin(0.5 * roll_rad)
    cp, sp = math.cos(0.5 * pitch_rad), math.sin(0.5 * pitch_rad)
    return np.array([cr * cp, sr * cp, cr * sp, -sr * sp], dtype=np.float64)


class MuJoCoSimNode:
    """Thread-safe CPU MuJoCo physics server with optional passive GUI viewer."""

    def __init__(self, scene_xml: Path, bam: BamParams) -> None:
        self.bam = bam
        self.model = mujoco.MjModel.from_xml_path(str(scene_xml))
        self.model.opt.timestep = SIM_DT
        self.model.opt.iterations = 20
        self.model.opt.ls_iterations = 30

        # Convert scene.xml `<position>` actuators into direct-torque `<motor>` actuators
        # and clear position-domain ctrlrange / joint force clipping so negative torques
        # are never silently clipped to joint rad limits (e.g. -0.0349 N·m).
        self.model.actuator_gaintype[:] = mujoco.mjtGain.mjGAIN_FIXED
        self.model.actuator_gainprm[:, 0] = 1.0
        self.model.actuator_biastype[:] = mujoco.mjtBias.mjBIAS_NONE
        self.model.actuator_biasprm[:] = 0.0
        force_limit = bam.force_limit_nm
        self.model.actuator_ctrllimited[:] = 0
        self.model.actuator_ctrlrange[:, 0] = -force_limit
        self.model.actuator_ctrlrange[:, 1] = force_limit
        self.model.actuator_forcerange[:, 0] = -force_limit
        self.model.actuator_forcerange[:, 1] = force_limit
        self.model.jnt_actfrclimited[1:] = 0

        # Apply BAM gearbox inertia/friction, stiff frictionloss solver params, and contact friction.
        self.model.dof_armature[6:] = bam.armature
        self.model.dof_frictionloss[6:] = bam.friction_base
        self.model.dof_damping[6:] = bam.friction_viscous
        self.model.dof_solref[6:] = [-5e4, -2e2]
        self.model.dof_solimp[6:] = [0.99, 0.9999, 0.001, 0.5, 2.0]
        for g_id in range(self.model.ngeom):
            name = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_GEOM, g_id) or ""
            if name.endswith("_tip_collision"):
                self.model.geom_condim[g_id] = 3
                self.model.geom_friction[g_id, 0] = 1.0
            elif name.endswith("_collision"):
                self.model.geom_condim[g_id] = 3
                self.model.geom_friction[g_id, 0] = 0.5

        self.data = mujoco.MjData(self.model)
        self.root_body_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "root_body")
        self.gyro_sensor_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SENSOR, "imu_ang_vel")
        self.lock = threading.Lock()
        self._cmd_delay_buf: list[np.ndarray] = []
        # 1-step joint velocity lag matching `thingdroid_rl` (`delay_min_lag=1, delay_max_lag=1`).
        self._prev_velocities = np.zeros(20, dtype=np.float64)
        self.reset_flat_palm()

    def reset_flat_palm(self) -> None:
        """Spawn flat palm-down on floor with all 20 joints spread at q = 0."""
        with self.lock:
            mujoco.mj_resetData(self.model, self.data)
            self.data.qpos[0:3] = [0.0, 0.0, 0.055]
            self.data.qpos[3:7] = [1.0, 0.0, 0.0, 0.0]
            q_lo = self.model.jnt_range[1:, 0]
            q_hi = self.model.jnt_range[1:, 1]
            self.data.qpos[7:27] = np.clip(0.0, q_lo, q_hi)
            self.data.qvel[:] = 0.0
            self.data.ctrl[:] = 0.0
            self._cmd_delay_buf = [
                self.data.qpos[7:27].copy() for _ in range(self.bam.delay_substeps)
            ]
            self._prev_velocities = np.zeros(20, dtype=np.float64)
            mujoco.mj_forward(self.model, self.data)

    def knock_over(self, roll_deg: float, pitch_deg: float) -> None:
        """Inject a clean fall disturbance onto the robot body."""
        with self.lock:
            self.data.qpos[2] = 0.140
            self.data.qpos[3:7] = _quat_from_roll_pitch(
                math.radians(roll_deg), math.radians(pitch_deg)
            )
            self.data.qvel[0:6] = [0.0, 0.0, -0.2, 0.5, 0.5, 0.0]
            self.data.qvel[6:] = 0.0
            self._cmd_delay_buf = [
                self.data.qpos[7:27].copy() for _ in range(self.bam.delay_substeps)
            ]
            self._prev_velocities = np.zeros(20, dtype=np.float64)
            mujoco.mj_forward(self.model, self.data)

    def _compute_opmode5_torque(
        self,
        q_target: np.ndarray,
        q: np.ndarray,
        dq: np.ndarray,
        kp: float,
        kd: float,
        max_current_a: float,
    ) -> np.ndarray:
        u_pd = (q_target - q) * kp * ERROR_GAIN - dq * kd * KD_GAIN
        back_emf = self.bam.kt * dq
        i_cmd = np.clip((VIN / self.bam.r_ohm) * u_pd, -max_current_a, max_current_a)
        v_applied = np.clip(back_emf + self.bam.r_ohm * i_cmd, -VIN, VIN)
        force_limit = self.bam.force_limit_nm
        raw_torque = np.clip(
            self.bam.kt * (v_applied - back_emf) / self.bam.r_ohm,
            -force_limit,
            force_limit,
        )
        # Match BAM `stiff_frictionloss=True` with Stribeck + quadratic motor load friction.
        stribeck = np.exp(-np.square(dq / self.bam.dtheta_stribeck))
        abs_tau = np.abs(raw_torque)
        self.model.dof_frictionloss[6:] = (
            self.bam.friction_base
            + self.bam.friction_stribeck * stribeck
            + self.bam.load_friction_motor * abs_tau
            + self.bam.load_friction_motor_quad * (abs_tau * abs_tau)
        )
        return raw_torque

    def step(
        self,
        targets: list[float],
        kp: int,
        kd: int,
        max_current_a: float,
        torque_enabled: bool,
    ) -> dict:
        q_target = np.asarray(targets, dtype=np.float64)
        with self.lock:
            for _ in range(DECIMATION):
                self._cmd_delay_buf.append(q_target)
                delayed_target = self._cmd_delay_buf.pop(0)
                if torque_enabled:
                    q = self.data.qpos[7:27]
                    dq = self.data.qvel[6:26]
                    self.data.ctrl[:] = self._compute_opmode5_torque(
                        delayed_target, q, dq, float(kp), float(kd), float(max_current_a)
                    )
                else:
                    self.model.dof_frictionloss[6:] = self.bam.friction_base
                    self.data.ctrl[:] = 0.0
                mujoco.mj_step(self.model, self.data)

            # Refresh kinematics & IMU sensors to the post-integration state (fixes 5 ms staleness).
            mujoco.mj_forward(self.model, self.data)
            positions = self.data.qpos[7:27].copy()
            # Return 1-step lagged velocities (dq[t-1]) to match training contract.
            lagged_velocities = self._prev_velocities.copy()
            self._prev_velocities = self.data.qvel[6:26].copy()

            rot = self.data.xmat[self.root_body_id].reshape(3, 3)
            projected_gravity = rot.T @ np.array([0.0, 0.0, -1.0], dtype=np.float64)
            if self.gyro_sensor_id >= 0:
                adr = int(self.model.sensor_adr[self.gyro_sensor_id])
                gyro = self.data.sensordata[adr : adr + 3].copy()
            else:
                gyro = self.data.qvel[3:6].copy()

        return {
            "joint_positions_rad": positions.tolist(),
            "joint_velocities_rad_s": lagged_velocities.tolist(),
            "imu_ang_vel_rad_s": gyro.tolist(),
            "projected_gravity_body": projected_gravity.tolist(),
            "fault_flags": 0,
        }


def main() -> None:
    repo_root = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(description="ThingDroid MuJoCo HAL simulator node.")
    parser.add_argument("--socket", default=default_socket_path())
    parser.add_argument("--headless", action="store_true", help="Disable MuJoCo GUI viewer.")
    parser.add_argument(
        "--scene-xml",
        default=str(repo_root / "thingdroid_rl/src/thingdroid_rl/robot/allegro_v6/scene.xml"),
    )
    parser.add_argument(
        "--bam-json",
        default=str(repo_root / "thingdroid_rl/src/thingdroid_rl/actuator/params/xc330_in_situ.json"),
    )
    args = parser.parse_args()

    scene_path = Path(args.scene_xml).resolve()
    bam_path = Path(args.bam_json).resolve()
    if not scene_path.is_file():
        raise FileNotFoundError(f"Missing scene XML: {scene_path}")
    if not bam_path.is_file():
        raise FileNotFoundError(f"Missing BAM params JSON: {bam_path}")

    bam = BamParams.from_json(bam_path)
    sim = MuJoCoSimNode(scene_path, bam)
    print(
        f"[mujoco_sim_node] loaded {scene_path.name} + {bam_path.name} "
        f"(armature={bam.armature:.5f}, delay={bam.delay_substeps} substeps)",
        flush=True,
    )

    session = open_zenoh_client(args.socket, "mujoco_sim_node")
    print(f"[mujoco_sim_node] connected to thingdroid-ipcd at {args.socket}", flush=True)

    def _on_hello(query: zenoh.Query) -> None:
        resp = {"protocol": 1, "joints": 20}
        query.reply(KEY_HAL_HELLO, json.dumps(resp).encode("utf-8"))

    def _on_step(query: zenoh.Query) -> None:
        try:
            req = json.loads(bytes(query.payload).decode("utf-8"))
            resp = sim.step(
                req["target_positions_rad"],
                int(req.get("position_p_gain", 250)),
                int(req.get("position_d_gain", 950)),
                float(req.get("max_current_a", 0.80)),
                bool(req.get("torque_enabled", False)),
            )
            query.reply(KEY_HAL_STEP, json.dumps(resp).encode("utf-8"))
        except Exception as exc:
            query.reply_err(str(exc).encode("utf-8"))

    def _on_disturb(sample: zenoh.Sample) -> None:
        try:
            cmd = json.loads(bytes(sample.payload).decode("utf-8"))
            kind = cmd.get("kind")
            if kind == "knock_over":
                sim.knock_over(float(cmd.get("roll_deg", 80.0)), float(cmd.get("pitch_deg", 10.0)))
                print(f"[mujoco_sim_node] injected knock_over: {cmd}", flush=True)
            elif kind == "reset_flat_palm":
                sim.reset_flat_palm()
                print("[mujoco_sim_node] reset to flat palm q=0", flush=True)
        except Exception as exc:
            print(f"[mujoco_sim_node] disturb error: {exc}", flush=True)

    q_hello = session.declare_queryable(KEY_HAL_HELLO, _on_hello)
    q_step = session.declare_queryable(KEY_HAL_STEP, _on_step)
    sub_disturb = session.declare_subscriber(KEY_SIM_DISTURB, _on_disturb)

    stop_event = threading.Event()
    signal.signal(signal.SIGINT, lambda *_: stop_event.set())
    signal.signal(signal.SIGTERM, lambda *_: stop_event.set())

    try:
        if args.headless:
            print("[mujoco_sim_node] running in headless mode", flush=True)
            while not stop_event.is_set():
                time.sleep(0.1)
        else:
            print("[mujoco_sim_node] launching passive MuJoCo GUI viewer", flush=True)
            with mujoco.viewer.launch_passive(
                sim.model, sim.data, show_left_ui=False, show_right_ui=False
            ) as viewer:
                viewer.cam.lookat[:] = [0.0, 0.05, 0.10]
                viewer.cam.distance = 0.55
                viewer.cam.elevation = -25.0
                viewer.cam.azimuth = 135.0
                while viewer.is_running() and not stop_event.is_set():
                    with sim.lock:
                        viewer.sync()
                    time.sleep(1.0 / 60.0)
    finally:
        q_hello.undeclare()
        q_step.undeclare()
        sub_disturb.undeclare()
        session.close()
        print("[mujoco_sim_node] shut down cleanly", flush=True)


if __name__ == "__main__":
    main()
