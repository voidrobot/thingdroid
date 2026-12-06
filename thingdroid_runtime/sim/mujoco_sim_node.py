#!/usr/bin/env python3
"""MuJoCo Simulator Node for `thingdroid_runtime` (Zenoh HAL RPC backend).

Implements `td/hal/hello` and `td/hal/step` (50 Hz = 4 x 0.005s substeps) using
ThingDroid's canonical `scene.xml` and XC330-T288-T OpMode 5 electromechanical model.
Spawns in the canonical flat palm-down pose (all fingers spread at q = 0, z = 0.055 m).
"""

from __future__ import annotations

import argparse
import json
import math
import signal
import sys
import threading
import time
from pathlib import Path

import mujoco
import mujoco.viewer
import numpy as np
import zenoh

# XC330-T288-T Stage 1 BAM OpMode 5 parameters (matching `thingdroid_rl/actuator/xc330_bam.py`)
VIN = 11.1
KT = 1.520
R_OHM = 13.875
ERROR_GAIN = (4096.0 / (2.0 * math.pi)) / (128.0 * 885.0)
LOAD_FRICTION_MOTOR = 0.228
ARMATURE = 0.0018
FRICTION_BASE = 0.0119
FRICTION_VISCOUS = 0.0058
SIM_DT = 0.005
DECIMATION = 4

KEY_HAL_HELLO = "td/hal/hello"
KEY_HAL_STEP = "td/hal/step"
KEY_SIM_DISTURB = "td/sim/disturb"
DEFAULT_ENDPOINT = "tcp/127.0.0.1:7447"


def _quat_from_roll_pitch(roll_rad: float, pitch_rad: float) -> np.ndarray:
    cr, sr = math.cos(0.5 * roll_rad), math.sin(0.5 * roll_rad)
    cp, sp = math.cos(0.5 * pitch_rad), math.sin(0.5 * pitch_rad)
    return np.array([cr * cp, sr * cp, cr * sp, -sr * sp], dtype=np.float64)


class MuJoCoSimNode:
    """Thread-safe CPU MuJoCo physics server with optional passive GUI viewer."""

    def __init__(self, scene_xml: Path) -> None:
        self.model = mujoco.MjModel.from_xml_path(str(scene_xml))
        self.model.opt.timestep = SIM_DT
        # Convert scene.xml `<position>` actuators into direct-torque `<motor>` actuators
        # so `_compute_opmode5_torque` drives the exact Stage 1 BAM electromechanical model.
        self.model.actuator_gaintype[:] = mujoco.mjtGain.mjGAIN_FIXED
        self.model.actuator_gainprm[:, 0] = 1.0
        self.model.actuator_biastype[:] = mujoco.mjtBias.mjBIAS_NONE
        self.model.actuator_biasprm[:] = 0.0
        self.model.actuator_forcerange[:, 0] = -1.22
        self.model.actuator_forcerange[:, 1] = 1.22
        # Apply Stage 1 BAM gearbox inertia/friction and full tangential contact friction.
        self.model.dof_armature[6:] = ARMATURE
        self.model.dof_frictionloss[6:] = FRICTION_BASE
        self.model.dof_damping[6:] = FRICTION_VISCOUS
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
        self._cmd_delay_buf: list[np.ndarray] = [np.zeros(20, dtype=np.float64) for _ in range(2)]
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
            self._cmd_delay_buf = [self.data.qpos[7:27].copy() for _ in range(2)]
            mujoco.mj_forward(self.model, self.data)

    def knock_over(self, roll_deg: float, pitch_deg: float) -> None:
        """Inject a clean fall disturbance onto the robot body."""
        with self.lock:
            self.data.qpos[2] = 0.140
            self.data.qpos[3:7] = _quat_from_roll_pitch(
                math.radians(roll_deg), math.radians(pitch_deg)
            )
            self.data.qvel[0:6] = [0.0, 0.0, -0.2, 0.5, 0.5, 0.0]
            mujoco.mj_forward(self.model, self.data)

    def _compute_opmode5_torque(
        self, q_target: np.ndarray, q: np.ndarray, dq: np.ndarray, kp: float, max_current_a: float
    ) -> np.ndarray:
        duty = (q_target - q) * kp * ERROR_GAIN
        back_emf = KT * dq
        i_drop = R_OHM * max_current_a
        duty = np.clip(duty, (back_emf - i_drop) / VIN, (back_emf + i_drop) / VIN)
        duty = np.clip(duty, -1.0, 1.0)
        raw_torque = KT * (VIN * duty - back_emf) / R_OHM
        # Load-dependent Coulomb friction opposing dq (BAM m6 gearbox damping).
        eff_torque = raw_torque - np.tanh(dq / 0.05) * LOAD_FRICTION_MOTOR * np.abs(raw_torque)
        return np.clip(eff_torque, -1.22, 1.22)

    def step(self, targets: list[float], kp: int, max_current_a: float, torque_enabled: bool) -> dict:
        q_target = np.asarray(targets, dtype=np.float64)
        with self.lock:
            for _ in range(DECIMATION):
                self._cmd_delay_buf.append(q_target)
                delayed_target = self._cmd_delay_buf.pop(0)
                if torque_enabled:
                    q = self.data.qpos[7:27]
                    dq = self.data.qvel[6:26]
                    self.data.ctrl[:] = self._compute_opmode5_torque(
                        delayed_target, q, dq, float(kp), float(max_current_a)
                    )
                else:
                    self.data.ctrl[:] = 0.0
                mujoco.mj_step(self.model, self.data)

            positions = self.data.qpos[7:27].copy()
            velocities = self.data.qvel[6:26].copy()
            rot = self.data.xmat[self.root_body_id].reshape(3, 3)
            projected_gravity = rot.T @ np.array([0.0, 0.0, -1.0], dtype=np.float64)
            if self.gyro_sensor_id >= 0:
                adr = int(self.model.sensor_adr[self.gyro_sensor_id])
                gyro = self.data.sensordata[adr : adr + 3].copy()
            else:
                gyro = rot.T @ self.data.qvel[3:6]

        return {
            "positions": positions.tolist(),
            "velocities": velocities.tolist(),
            "gyro": gyro.tolist(),
            "projected_gravity": projected_gravity.tolist(),
            "fault_flags": 0,
        }


def _open_zenoh_client(endpoint: str) -> zenoh.Session:
    cfg = zenoh.Config()
    cfg.insert_json5("mode", '"client"')
    cfg.insert_json5("scouting/multicast/enabled", "false")
    cfg.insert_json5("connect/endpoints", json.dumps([endpoint]))
    while True:
        try:
            return zenoh.open(cfg)
        except Exception as exc:
            print(f"[mujoco_sim_node] waiting for zenoh hub at {endpoint}: {exc}", flush=True)
            time.sleep(0.3)


def main() -> None:
    parser = argparse.ArgumentParser(description="ThingDroid MuJoCo HAL simulator node.")
    parser.add_argument("--zenoh-endpoint", default=DEFAULT_ENDPOINT)
    parser.add_argument("--headless", action="store_true", help="Disable MuJoCo GUI viewer.")
    parser.add_argument(
        "--scene-xml",
        default="thingdroid/thingdroid_rl/src/thingdroid_rl/robot/allegro_v6/scene.xml",
    )
    args = parser.parse_args()

    scene_path = Path(args.scene_xml).resolve()
    if not scene_path.is_file():
        raise FileNotFoundError(f"Missing scene XML: {scene_path}")

    sim = MuJoCoSimNode(scene_path)
    print(f"[mujoco_sim_node] loaded {scene_path} (flat palm q=0, z=0.055)", flush=True)

    session = _open_zenoh_client(args.zenoh_endpoint)
    print(f"[mujoco_sim_node] connected to zenoh hub {args.zenoh_endpoint}", flush=True)

    def _on_hello(query: zenoh.Query) -> None:
        resp = {"protocol": 1, "joints": 20}
        query.reply(KEY_HAL_HELLO, json.dumps(resp).encode("utf-8"))

    def _on_step(query: zenoh.Query) -> None:
        try:
            req = json.loads(bytes(query.payload).decode("utf-8"))
            resp = sim.step(
                req["targets"],
                int(req.get("kp", 600)),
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
            with mujoco.viewer.launch_passive(sim.model, sim.data) as viewer:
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
