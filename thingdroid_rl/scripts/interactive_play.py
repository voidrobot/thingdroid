#!/usr/bin/env python3
"""Interactive CPU MuJoCo + BAM + ONNX continuous `cmd_vel` tester for ThingDroid locomotion policies.

Supports:
  1. MuJoCo viewer keyboard control with smooth first-order joystick-like ramping
     (W/S=vy, A/D=vx, Q/E=wz, X/0=stop, T=toggle profile/sweep, R=reset, 1-4=mode).
  2. Native Linux joystick/gamepad (`/dev/input/js0`, zero extra dependencies) when connected.
  3. External JSON `cmd_vel` profile replay (`--profile path/to/profile.json`) in GUI or `--headless` mode.
  4. Full 50 Hz telemetry CSV + deterministic per-segment `summary.json` export (`--log-out <dir>`).

Uses ThingDroid SSOT assets (`scene.xml`, `xc330_provisional.json`, `LOCOMOTION_PROFILES`,
`checkpoints/locomotion_<mode>/policy.onnx`) with exact 71D observation & OpMode 5 BAM parity.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import struct
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import mujoco
import mujoco.viewer
import numpy as np
import onnxruntime as ort

from thingdroid_rl.actuator.xc330_bam import XC330_DEFAULT_ERROR_GAIN, XC330_PROVISIONAL_JSON
from thingdroid_rl.robot import FINGER_TIP_SITES, ROOT_BODY_NAME, THINGDROID_SCENE_XML
from thingdroid_rl.tasks.locomotion.profiles import LOCOMOTION_PROFILES, LocomotionProfile

CHECKPOINTS_DIR = Path(__file__).resolve().parents[1] / "checkpoints"
MODES_ORDER = ("hermit_crab", "spider", "crab", "thing")

VIN = 11.1
KP_DEFAULT = 400.0
MAX_CURRENT_A = 0.80
SIM_DT = 0.005
DECIMATION = 4
CTRL_DT = SIM_DT * DECIMATION  # 0.02 s = 50 Hz
ACTION_SCALE = 0.5
STANDING_LIN_THRESH = 0.02
STANDING_ANG_THRESH = 0.15
TIP_AIR_THRESH_Z = 0.016  # finger tip site z > 16 mm (radius 11 mm + 5 mm clearance)

# Linux joystick event format: (__u32 time, __s16 value, __u8 type, __u8 number)
_JS_EVENT_FMT = "IhBB"
_JS_EVENT_SIZE = struct.calcsize(_JS_EVENT_FMT)
_JS_EVENT_AXIS = 0x02
_JS_EVENT_BUTTON = 0x01
_JS_EVENT_INIT = 0x80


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


@dataclass(frozen=True)
class CmdLimits:
    vx_min: float
    vx_max: float
    vy_min: float
    vy_max: float
    wz_min: float
    wz_max: float

    def denormalize(self, u: tuple[float, float, float]) -> tuple[float, float, float]:
        ux, uy, uw = u
        vx = ux * (self.vx_max if ux >= 0.0 else -self.vx_min)
        vy = uy * (self.vy_max if uy >= 0.0 else -self.vy_min)
        wz = uw * (self.wz_max if uw >= 0.0 else -self.wz_min)
        return (vx, vy, wz)


@dataclass(frozen=True)
class ProfileSegment:
    name: str
    duration: float
    start: tuple[float, float, float]
    end: tuple[float, float, float]


@dataclass(frozen=True)
class CmdProfile:
    name: str
    normalized: bool
    segments: tuple[ProfileSegment, ...]

    @property
    def total_duration(self) -> float:
        return sum(seg.duration for seg in self.segments)

    @classmethod
    def from_json(cls, path: Path) -> CmdProfile:
        raw = json.loads(path.read_text(encoding="utf-8"))
        segs = tuple(
            ProfileSegment(
                name=str(s["name"]),
                duration=float(s["duration"]),
                start=(float(s["start"][0]), float(s["start"][1]), float(s["start"][2])),
                end=(float(s["end"][0]), float(s["end"][1]), float(s["end"][2])),
            )
            for s in raw["segments"]
        )
        if not segs or any(s.duration <= 0.0 for s in segs):
            raise ValueError(f"Profile {path} must have non-empty positive-duration segments.")
        return cls(
            name=str(raw.get("name", path.stem)),
            normalized=bool(raw.get("normalized", True)),
            segments=segs,
        )

    def sample(self, t: float, limits: CmdLimits, *, loop: bool = False) -> tuple[str, tuple[float, float, float]]:
        total = self.total_duration
        u = (t % total) if loop else min(max(0.0, t), total)
        acc = 0.0
        for seg in self.segments:
            if u <= acc + seg.duration or seg is self.segments[-1]:
                frac = min(1.0, max(0.0, (u - acc) / seg.duration))
                raw_cmd = (
                    seg.start[0] + frac * (seg.end[0] - seg.start[0]),
                    seg.start[1] + frac * (seg.end[1] - seg.start[1]),
                    seg.start[2] + frac * (seg.end[2] - seg.start[2]),
                )
                cmd = limits.denormalize(raw_cmd) if self.normalized else raw_cmd
                return seg.name, cmd
            acc += seg.duration
        last = self.segments[-1]
        return last.name, (limits.denormalize(last.end) if self.normalized else last.end)


def load_profile_cmd_limits(profile: LocomotionProfile) -> CmdLimits:
    """Load trained CEM velocity envelope for `profile`, falling back to canonical defaults."""
    fwd_max, bwd_max = 0.10, 0.08
    cpos_max, cneg_max = 0.08, 0.10
    wz_max = 0.60
    if profile.references_npz.is_file():
        data = np.load(profile.references_npz, allow_pickle=False)
        if "directions" in data and "speeds" in data:
            dirs = [str(d) for d in data["directions"].tolist()]
            speeds = data["speeds"].astype(np.float64)
            speed_map = dict(zip(dirs, speeds, strict=True))
            if "forward" in speed_map and speed_map["forward"] > 0.01:
                fwd_max = float(np.clip(speed_map["forward"] * 1.15, 0.06, 0.25))
            if "backward" in speed_map and speed_map["backward"] > 0.01:
                bwd_max = float(np.clip(speed_map["backward"] * 1.15, 0.05, 0.22))
            if "crab_pos" in speed_map and speed_map["crab_pos"] > 0.01:
                cpos_max = float(np.clip(speed_map["crab_pos"] * 1.15, 0.05, 0.22))
            if "crab_neg" in speed_map and speed_map["crab_neg"] > 0.01:
                cneg_max = float(np.clip(speed_map["crab_neg"] * 1.15, 0.05, 0.22))
            w_cand = [abs(speed_map[k]) for k in ("turn_pos", "turn_neg") if k in speed_map]
            if w_cand:
                wz_max = float(np.clip(max(w_cand) * 1.15, 0.35, 1.0))
    return CmdLimits(
        vx_min=-cneg_max,
        vx_max=cpos_max,
        vy_min=-bwd_max,
        vy_max=fwd_max,
        wz_min=-wz_max,
        wz_max=wz_max,
    )


def _profile_default_q(model: mujoco.MjModel, profile: LocomotionProfile) -> np.ndarray:
    """Extract 20-DOF default joint positions in MuJoCo joint order from `profile.home_frame`."""
    q = np.zeros(20, dtype=np.float64)
    joint_map = profile.home_frame.joint_pos
    for j in range(1, model.njnt):
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, j)
        if name in joint_map:
            q[j - 1] = float(joint_map[name])
    return q


def _rotmat_to_roll_pitch_deg(rot: np.ndarray) -> tuple[float, float]:
    """Compute intrinsic XYZ roll/pitch in degrees from 3x3 rotation matrix."""
    pitch = math.asin(max(-1.0, min(1.0, -float(rot[2, 0]))))
    roll = math.atan2(float(rot[2, 1]), float(rot[2, 2]))
    return (math.degrees(roll), math.degrees(pitch))


class LinuxJoystickReader:
    """Non-blocking reader for Linux `/dev/input/js*` gamepads (no third-party deps)."""

    def __init__(self, device: str, deadzone: float = 0.10) -> None:
        self.device = device
        self.deadzone = deadzone
        self.fd: int | None = None
        self.axes: dict[int, float] = {}
        self.reset_requested = False
        self.mode_delta = 0
        if os.path.exists(device):
            try:
                self.fd = os.open(device, os.O_RDONLY | os.O_NONBLOCK)
            except OSError:
                self.fd = None

    @property
    def connected(self) -> bool:
        return self.fd is not None

    def _dz(self, val: float) -> float:
        return 0.0 if abs(val) < self.deadzone else val

    def poll(self, limits: CmdLimits) -> tuple[float, float, float] | None:
        if self.fd is None:
            return None
        try:
            while True:
                raw = os.read(self.fd, _JS_EVENT_SIZE)
                if len(raw) < _JS_EVENT_SIZE:
                    break
                _, value, ev_type, number = struct.unpack(_JS_EVENT_FMT, raw)
                ev_kind = ev_type & ~_JS_EVENT_INIT
                if ev_kind == _JS_EVENT_AXIS:
                    self.axes[number] = max(-1.0, min(1.0, value / 32767.0))
                elif ev_kind == _JS_EVENT_BUTTON and value == 1:
                    if number == 1:
                        self.reset_requested = True
                    elif number == 4:
                        self.mode_delta -= 1
                    elif number == 5:
                        self.mode_delta += 1
        except BlockingIOError:
            pass
        except OSError:
            self.close()
            return None

        lx = self._dz(self.axes.get(0, 0.0))
        ly = -self._dz(self.axes.get(1, 0.0))
        rx = -self._dz(self.axes.get(3, 0.0))
        return limits.denormalize((lx, ly, rx))

    def close(self) -> None:
        if self.fd is not None:
            try:
                os.close(self.fd)
            except OSError:
                pass
            self.fd = None


def auto_sweep_cmd(t: float, limits: CmdLimits) -> tuple[str, tuple[float, float, float]]:
    """Built-in 24 s continuous joystick-like sweep trajectory."""
    u = t % 24.0
    if u < 2.0:
        return ("stand_init", (0.0, 0.0, 0.0))
    if u < 6.0:
        s = min(1.0, (u - 2.0) / 1.5)
        return ("fwd_ramp", (0.0, 0.85 * limits.vy_max * s, 0.0))
    if u < 10.0:
        p = (u - 6.0) / 4.0
        w = math.sin(math.pi * p)
        return ("omni_curve", (0.65 * limits.vx_max * w, 0.70 * limits.vy_max, 0.55 * limits.wz_max * w))
    if u < 14.0:
        p = (u - 10.0) / 4.0
        s = math.sin(2.0 * math.pi * p)
        vx = s * (limits.vx_max if s >= 0 else -limits.vx_min) * 0.80
        return ("crab_osc", (vx, 0.0, 0.0))
    if u < 18.0:
        p = (u - 14.0) / 4.0
        s = math.sin(2.0 * math.pi * p)
        return ("yaw_osc", (0.0, 0.0, 0.75 * limits.wz_max * s))
    if u < 22.0:
        p = (u - 18.0) / 4.0
        w = math.sin(math.pi * p)
        return ("rev_omni", (0.55 * limits.vx_min * w, 0.75 * limits.vy_min * w, -0.50 * limits.wz_max * w))
    return ("stand_end", (0.0, 0.0, 0.0))


class InteractiveSim:
    """CPU MuJoCo + XC330 OpMode 5 BAM + ONNX 50 Hz locomotion runner."""

    def __init__(self, scene_xml: Path, bam: BamParams, mode: str) -> None:
        self.bam = bam
        self.model = mujoco.MjModel.from_xml_path(str(scene_xml))
        self.model.opt.timestep = SIM_DT
        self.model.opt.iterations = 20
        self.model.opt.ls_iterations = 30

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

        self.model.dof_armature[6:] = bam.armature
        self.model.dof_frictionloss[6:] = bam.friction_base
        self.model.dof_damping[6:] = bam.friction_viscous
        self.model.dof_solref[6:] = [-5e4, -2e2]
        self.model.dof_solimp[6:] = [0.99, 0.9999, 0.001, 0.5, 2.0]
        self._palm_geom_ids: set[int] = set()
        for g_id in range(self.model.ngeom):
            name = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_GEOM, g_id) or ""
            if name.endswith("_tip_collision"):
                self.model.geom_condim[g_id] = 3
                self.model.geom_friction[g_id, 0] = 1.0
            elif name.endswith("_collision"):
                self.model.geom_condim[g_id] = 3
                self.model.geom_friction[g_id, 0] = 0.5
                if name.startswith("palm"):
                    self._palm_geom_ids.add(g_id)
        self._floor_geom_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "floor")

        self.data = mujoco.MjData(self.model)
        self.root_body_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, ROOT_BODY_NAME)
        self.gyro_sensor_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SENSOR, "imu_ang_vel")
        self.tip_site_ids = tuple(
            mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, s) for s in FINGER_TIP_SITES
        )
        self.q_lo = self.model.jnt_range[1:, 0].copy()
        self.q_hi = self.model.jnt_range[1:, 1].copy()

        self._sessions: dict[str, ort.InferenceSession] = {}
        self.mode = mode
        self.profile: LocomotionProfile = LOCOMOTION_PROFILES[mode]
        self.limits: CmdLimits = load_profile_cmd_limits(self.profile)
        self.default_q = _profile_default_q(self.model, self.profile)
        self._cmd_delay_buf: list[np.ndarray] = []
        self._prev_velocities = np.zeros(20, dtype=np.float64)
        self._last_action = np.zeros(20, dtype=np.float64)
        self._phase_rad = 0.0
        self.set_mode(mode)

    def _get_session(self, mode: str) -> ort.InferenceSession:
        sess = self._sessions.get(mode)
        if sess is None:
            onnx_path = CHECKPOINTS_DIR / f"locomotion_{mode}" / "policy.onnx"
            if not onnx_path.is_file():
                raise FileNotFoundError(f"Missing ONNX policy: {onnx_path}")
            sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
            self._sessions[mode] = sess
        return sess

    def set_mode(self, mode: str) -> None:
        self.mode = mode
        self.profile = LOCOMOTION_PROFILES[mode]
        self.limits = load_profile_cmd_limits(self.profile)
        self.default_q = _profile_default_q(self.model, self.profile)
        self._get_session(mode)
        self.reset()

    def reset(self) -> None:
        mujoco.mj_resetData(self.model, self.data)
        self.data.qpos[0:3] = self.profile.home_frame.pos
        self.data.qpos[3:7] = self.profile.home_frame.rot
        self.data.qpos[7:27] = np.clip(self.default_q, self.q_lo, self.q_hi)
        self.data.qvel[:] = 0.0
        self.data.ctrl[:] = 0.0
        self._cmd_delay_buf = [self.data.qpos[7:27].copy() for _ in range(self.bam.delay_substeps)]
        self._prev_velocities = np.zeros(20, dtype=np.float64)
        self._last_action = np.zeros(20, dtype=np.float64)
        self._phase_rad = 0.0
        mujoco.mj_forward(self.model, self.data)

    def _compute_opmode5_torque(self, q_target: np.ndarray, q: np.ndarray, dq: np.ndarray) -> tuple[np.ndarray, float]:
        duty_raw = (q_target - q) * KP_DEFAULT * XC330_DEFAULT_ERROR_GAIN
        back_emf = self.bam.kt * dq
        i_drop = self.bam.r_ohm * MAX_CURRENT_A
        lo = (back_emf - i_drop) / VIN
        hi = (back_emf + i_drop) / VIN
        saturated = (duty_raw <= lo) | (duty_raw >= hi) | (np.abs(duty_raw) >= 1.0)
        duty = np.clip(np.clip(duty_raw, lo, hi), -1.0, 1.0)
        force_limit = self.bam.force_limit_nm
        raw_torque = np.clip(
            self.bam.kt * (VIN * duty - back_emf) / self.bam.r_ohm,
            -force_limit,
            force_limit,
        )
        stribeck = np.exp(-np.square(dq / self.bam.dtheta_stribeck))
        abs_tau = np.abs(raw_torque)
        self.model.dof_frictionloss[6:] = (
            self.bam.friction_base
            + self.bam.friction_stribeck * stribeck
            + self.bam.load_friction_motor * abs_tau
            + self.bam.load_friction_motor_quad * (abs_tau * abs_tau)
        )
        return raw_torque, float(np.mean(saturated))

    def _build_obs(self, cmd: tuple[float, float, float]) -> np.ndarray:
        vx, vy, wz = cmd
        rot = self.data.xmat[self.root_body_id].reshape(3, 3)
        proj_g = rot.T @ np.array([0.0, 0.0, -1.0], dtype=np.float64)
        if self.gyro_sensor_id >= 0:
            adr = int(self.model.sensor_adr[self.gyro_sensor_id])
            gyro = self.data.sensordata[adr : adr + 3]
        else:
            gyro = self.data.qvel[3:6]

        is_moving = math.hypot(vx, vy) > STANDING_LIN_THRESH or abs(wz) > STANDING_ANG_THRESH
        if is_moving:
            self._phase_rad = (self._phase_rad + 2.0 * math.pi * self.profile.gait_freq * CTRL_DT) % (
                2.0 * math.pi
            )
            phase_sin, phase_cos = math.sin(self._phase_rad), math.cos(self._phase_rad)
        else:
            self._phase_rad = 0.0
            phase_sin, phase_cos = 0.0, 1.0

        obs = np.empty(71, dtype=np.float32)
        obs[0:3] = gyro
        obs[3:6] = proj_g
        obs[6:26] = self.data.qpos[7:27] - self.default_q
        obs[26:46] = self._prev_velocities
        obs[46:66] = self._last_action
        obs[66:69] = (vx, vy, wz)
        obs[69:71] = (phase_sin, phase_cos)
        return obs

    def step(self, cmd: tuple[float, float, float]) -> dict[str, Any]:
        obs = self._build_obs(cmd)
        sess = self._get_session(self.mode)
        input_name = sess.get_inputs()[0].name
        action = np.asarray(sess.run(None, {input_name: obs[None, :]})[0][0], dtype=np.float64)
        self._last_action = action
        q_target = np.clip(self.default_q + ACTION_SCALE * action, self.q_lo, self.q_hi)

        sat_acc = 0.0
        for _ in range(DECIMATION):
            self._cmd_delay_buf.append(q_target)
            delayed_target = self._cmd_delay_buf.pop(0)
            q = self.data.qpos[7:27]
            dq = self.data.qvel[6:26]
            tau, sat_frac = self._compute_opmode5_torque(delayed_target, q, dq)
            self.data.ctrl[:] = tau
            sat_acc += sat_frac
            mujoco.mj_step(self.model, self.data)

        mujoco.mj_forward(self.model, self.data)
        self._prev_velocities = self.data.qvel[6:26].copy()

        rot = self.data.xmat[self.root_body_id].reshape(3, 3)
        v_body = rot.T @ self.data.qvel[0:3]
        w_body = rot.T @ self.data.qvel[3:6]
        roll_deg, pitch_deg = _rotmat_to_roll_pitch_deg(rot)
        tip_z = [float(self.data.site_xpos[sid][2]) for sid in self.tip_site_ids]
        palm_hit = False
        for i in range(self.data.ncon):
            c = self.data.contact[i]
            if (c.geom1 in self._palm_geom_ids and c.geom2 == self._floor_geom_id) or (
                c.geom2 in self._palm_geom_ids and c.geom1 == self._floor_geom_id
            ):
                palm_hit = True
                break
        return {
            "vx": float(v_body[0]),
            "vy": float(v_body[1]),
            "wz": float(w_body[2]),
            "z": float(self.data.qpos[2]),
            "roll_deg": roll_deg,
            "pitch_deg": pitch_deg,
            "palm": palm_hit,
            "tip_z": tip_z,
            "torque_sat_frac": sat_acc / DECIMATION,
        }


def summarize_telemetry(
    rows: list[dict[str, Any]],
    *,
    mode: str,
    profile_name: str,
    gait_freq: float,
    limits: CmdLimits,
    min_height_termination: float,
) -> dict[str, Any]:
    """Deterministically summarize 50 Hz telemetry overall and per named segment."""
    if not rows:
        return {"mode": mode, "profile": profile_name, "error": "no telemetry rows"}

    def _arr(key: str, subset: list[dict[str, Any]]) -> np.ndarray:
        return np.asarray([float(r[key]) for r in subset], dtype=np.float64)

    def _agg(subset: list[dict[str, Any]]) -> dict[str, Any]:
        cvx, cvy, cwz = _arr("cmd_vx", subset), _arr("cmd_vy", subset), _arr("cmd_wz", subset)
        avx, avy, awz = _arr("act_vx", subset), _arr("act_vy", subset), _arr("act_wz", subset)
        zs = _arr("z", subset)
        rolls = _arr("roll_deg", subset)
        pitches = _arr("pitch_deg", subset)
        palms = _arr("palm", subset)
        sats = _arr("torque_sat_frac", subset)

        # Steady-state tracking ratio on the second half of the segment when commanded velocity is non-zero
        half = max(0, len(subset) // 2)
        c_lin = np.stack([cvx[half:], cvy[half:]], axis=-1)
        a_lin = np.stack([avx[half:], avy[half:]], axis=-1)
        c_lin_norm = np.linalg.norm(c_lin, axis=-1)
        lin_mask = c_lin_norm > STANDING_LIN_THRESH
        lin_track_ratio: float | None = None
        ortho_drift_mps: float | None = None
        if np.any(lin_mask):
            c_unit = c_lin[lin_mask] / c_lin_norm[lin_mask, None]
            proj = np.sum(a_lin[lin_mask] * c_unit, axis=-1)
            lin_track_ratio = float(np.mean(proj / c_lin_norm[lin_mask]))
            ortho = a_lin[lin_mask] - proj[:, None] * c_unit
            ortho_drift_mps = float(np.mean(np.linalg.norm(ortho, axis=-1)))

        w_mask = np.abs(cwz[half:]) > STANDING_ANG_THRESH
        yaw_track_ratio: float | None = None
        if np.any(w_mask):
            yaw_track_ratio = float(np.mean(awz[half:][w_mask] / cwz[half:][w_mask]))

        # Unintended yaw drift during pure translation
        pure_lin = (c_lin_norm > STANDING_LIN_THRESH) & (np.abs(cwz[half:]) <= 1e-3)
        yaw_drift_rps: float | None = float(np.mean(np.abs(awz[half:][pure_lin]))) if np.any(pure_lin) else None

        # Settle speed in standing segments
        stand_mask = (np.hypot(cvx, cvy) <= STANDING_LIN_THRESH) & (np.abs(cwz) <= STANDING_ANG_THRESH)
        stand_residual_lin: float | None = (
            float(np.mean(np.hypot(avx[stand_mask], avy[stand_mask]))) if np.any(stand_mask) else None
        )

        tip_air = [
            round(float(np.mean([1.0 if float(r[f"tip{i}_z"]) > TIP_AIR_THRESH_Z else 0.0 for r in subset])), 3)
            for i in range(5)
        ]

        return {
            "duration_s": round(len(subset) * CTRL_DT, 2),
            "cmd_mean": [round(float(np.mean(cvx)), 4), round(float(np.mean(cvy)), 4), round(float(np.mean(cwz)), 3)],
            "act_mean": [round(float(np.mean(avx)), 4), round(float(np.mean(avy)), 4), round(float(np.mean(awz)), 3)],
            "mae_vx": round(float(np.mean(np.abs(avx - cvx))), 4),
            "mae_vy": round(float(np.mean(np.abs(avy - cvy))), 4),
            "mae_wz": round(float(np.mean(np.abs(awz - cwz))), 3),
            "lin_track_ratio": round(lin_track_ratio, 3) if lin_track_ratio is not None else None,
            "yaw_track_ratio": round(yaw_track_ratio, 3) if yaw_track_ratio is not None else None,
            "ortho_drift_mps": round(ortho_drift_mps, 4) if ortho_drift_mps is not None else None,
            "yaw_drift_rps": round(yaw_drift_rps, 3) if yaw_drift_rps is not None else None,
            "stand_residual_lin_mps": round(stand_residual_lin, 4) if stand_residual_lin is not None else None,
            "z_mean": round(float(np.mean(zs)), 4),
            "z_min": round(float(np.min(zs)), 4),
            "roll_std_deg": round(float(np.std(rolls)), 2),
            "pitch_std_deg": round(float(np.std(pitches)), 2),
            "palm_ratio": round(float(np.mean(palms)), 4),
            "torque_sat_ratio": round(float(np.mean(sats)), 4),
            "tip_air_ratios": tip_air,
        }

    # Preserve chronological segment ordering
    seg_buckets: dict[str, list[dict[str, Any]]] = {}
    for r in rows:
        seg_buckets.setdefault(str(r["segment"]), []).append(r)

    overall = _agg(rows)
    overall["fallen"] = bool(overall["z_min"] < min_height_termination)
    return {
        "mode": mode,
        "profile": profile_name,
        "gait_freq_hz": gait_freq,
        "cmd_limits": {
            "vx": [round(limits.vx_min, 4), round(limits.vx_max, 4)],
            "vy": [round(limits.vy_min, 4), round(limits.vy_max, 4)],
            "wz": [round(limits.wz_min, 3), round(limits.wz_max, 3)],
        },
        "overall": overall,
        "segments": {name: _agg(bucket) for name, bucket in seg_buckets.items()},
    }


def write_telemetry_logs(out_dir: Path, rows: list[dict[str, Any]], summary: dict[str, Any]) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / "telemetry.csv"
    if rows:
        fieldnames = list(rows[0].keys())
        with csv_path.open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")


def _make_row(t: float, segment: str, cmd: tuple[float, float, float], st: dict[str, Any]) -> dict[str, Any]:
    row: dict[str, Any] = {
        "t": round(t, 4),
        "segment": segment,
        "cmd_vx": round(cmd[0], 5),
        "cmd_vy": round(cmd[1], 5),
        "cmd_wz": round(cmd[2], 5),
        "act_vx": round(float(st["vx"]), 5),
        "act_vy": round(float(st["vy"]), 5),
        "act_wz": round(float(st["wz"]), 5),
        "z": round(float(st["z"]), 5),
        "roll_deg": round(float(st["roll_deg"]), 3),
        "pitch_deg": round(float(st["pitch_deg"]), 3),
        "palm": int(bool(st["palm"])),
        "torque_sat_frac": round(float(st["torque_sat_frac"]), 4),
    }
    for i, tz in enumerate(st["tip_z"]):
        row[f"tip{i}_z"] = round(float(tz), 5)
    return row


def _draw_vel_arrows(
    viewer: mujoco.viewer.Handle,
    sim: InteractiveSim,
    cmd: tuple[float, float, float],
) -> None:
    """Render commanded (green) and actual (cyan) body-frame XY velocity arrows above root_body."""
    scn = viewer.user_scn
    scn.ngeom = 0
    rot = sim.data.xmat[sim.root_body_id].reshape(3, 3)
    origin = sim.data.xpos[sim.root_body_id].copy()
    origin[2] += 0.08

    cmd_w = rot @ np.array([cmd[0], cmd[1], 0.0], dtype=np.float64)
    cmd_w[2] = 0.0
    if np.linalg.norm(cmd_w) > 1e-3:
        end_cmd = origin + cmd_w * 1.2
        mujoco.mjv_initGeom(
            scn.geoms[scn.ngeom],
            mujoco.mjtGeom.mjGEOM_ARROW,
            np.zeros(3),
            np.zeros(3),
            np.eye(3).ravel(),
            np.array([0.1, 0.9, 0.2, 0.9], dtype=np.float32),
        )
        mujoco.mjv_connector(scn.geoms[scn.ngeom], mujoco.mjtGeom.mjGEOM_ARROW, 0.006, origin, end_cmd)
        scn.ngeom += 1

    act_w = sim.data.qvel[0:3].copy()
    act_w[2] = 0.0
    if np.linalg.norm(act_w) > 1e-3:
        end_act = origin + act_w * 1.2
        mujoco.mjv_initGeom(
            scn.geoms[scn.ngeom],
            mujoco.mjtGeom.mjGEOM_ARROW,
            np.zeros(3),
            np.zeros(3),
            np.eye(3).ravel(),
            np.array([0.1, 0.75, 0.95, 0.85], dtype=np.float32),
        )
        mujoco.mjv_connector(scn.geoms[scn.ngeom], mujoco.mjtGeom.mjGEOM_ARROW, 0.004, origin, end_act)
        scn.ngeom += 1


def main() -> None:
    parser = argparse.ArgumentParser(description="Interactive MuJoCo ONNX cmd_vel tester for ThingDroid.")
    parser.add_argument("--mode", choices=MODES_ORDER, default="thing", help="Initial locomotion policy.")
    parser.add_argument("--bam-json", type=Path, default=XC330_PROVISIONAL_JSON)
    parser.add_argument("--joy-dev", default="/dev/input/js0", help="Linux joystick device path.")
    parser.add_argument("--ramp-tau", type=float, default=0.35, help="First-order cmd_vel smoothing tau [s].")
    parser.add_argument("--profile", type=Path, default=None, help="JSON cmd_vel profile to replay.")
    parser.add_argument("--auto-sweep", action="store_true", help="Run built-in 24 s continuous sweep.")
    parser.add_argument("--headless", action="store_true", help="Run headless and print tracking summary.")
    parser.add_argument("--duration", type=float, default=None, help="Headless duration [s] (default: profile length or 24 s).")
    parser.add_argument("--log-out", type=Path, default=None, help="Directory to write telemetry.csv and summary.json.")
    parser.add_argument("--hide-ui", action="store_true", help="Hide MuJoCo left/right GUI panels.")
    args = parser.parse_args()

    bam = BamParams.from_json(args.bam_json)
    sim = InteractiveSim(THINGDROID_SCENE_XML, bam, args.mode)
    cmd_profile = CmdProfile.from_json(args.profile) if args.profile is not None else None

    if args.headless:
        duration = args.duration
        if duration is None:
            duration = cmd_profile.total_duration if cmd_profile is not None else 24.0
        steps = int(round(duration / CTRL_DT))
        rows: list[dict[str, Any]] = []
        for k in range(steps):
            t = k * CTRL_DT
            if cmd_profile is not None:
                seg_name, cmd = cmd_profile.sample(t, sim.limits, loop=False)
            elif args.auto_sweep:
                seg_name, cmd = auto_sweep_cmd(t, sim.limits)
            else:
                seg_name, cmd = ("fwd_const", (0.0, 0.8 * sim.limits.vy_max, 0.0))
            st = sim.step(cmd)
            rows.append(_make_row(t, seg_name, cmd, st))

        prof_name = cmd_profile.name if cmd_profile is not None else ("auto_sweep" if args.auto_sweep else "fwd_const")
        summary = summarize_telemetry(
            rows,
            mode=sim.mode,
            profile_name=prof_name,
            gait_freq=sim.profile.gait_freq,
            limits=sim.limits,
            min_height_termination=sim.profile.min_height_termination,
        )
        if args.log_out is not None:
            write_telemetry_logs(args.log_out, rows, summary)
        ov = summary["overall"]
        print(
            f"[headless mode={sim.mode} profile={prof_name} freq={sim.profile.gait_freq:.2f}Hz T={duration:.1f}s] "
            f"mae=({ov['mae_vx']:.4f},{ov['mae_vy']:.4f},{ov['mae_wz']:.3f}) "
            f"track_lin={ov['lin_track_ratio']} track_yaw={ov['yaw_track_ratio']} "
            f"z={ov['z_mean']:.4f}(min={ov['z_min']:.4f}) palm={ov['palm_ratio']:.3f} "
            f"sat={ov['torque_sat_ratio']:.3f} fallen={ov['fallen']}"
        )
        return

    joy = LinuxJoystickReader(args.joy_dev)
    lock = threading.Lock()
    state: dict[str, Any] = {
        "target": [0.0, 0.0, 0.0],
        "replay": bool(args.auto_sweep or cmd_profile is not None),
        "reset": False,
        "next_mode": None,
    }

    def _on_key(keycode: int) -> None:
        ch = chr(keycode).lower() if 0 <= keycode < 128 else ""
        with lock:
            lim = sim.limits
            dvx = 0.25 * max(lim.vx_max, -lim.vx_min)
            dvy = 0.25 * max(lim.vy_max, -lim.vy_min)
            dwz = 0.25 * lim.wz_max
            if ch == "w":
                state["replay"] = False
                state["target"][1] = min(lim.vy_max, state["target"][1] + dvy)
            elif ch == "s":
                state["replay"] = False
                state["target"][1] = max(lim.vy_min, state["target"][1] - dvy)
            elif ch == "d":
                state["replay"] = False
                state["target"][0] = min(lim.vx_max, state["target"][0] + dvx)
            elif ch == "a":
                state["replay"] = False
                state["target"][0] = max(lim.vx_min, state["target"][0] - dvx)
            elif ch == "q":
                state["replay"] = False
                state["target"][2] = min(lim.wz_max, state["target"][2] + dwz)
            elif ch == "e":
                state["replay"] = False
                state["target"][2] = max(lim.wz_min, state["target"][2] - dwz)
            elif ch in ("x", "0"):
                state["replay"] = False
                state["target"] = [0.0, 0.0, 0.0]
            elif ch == "r":
                state["reset"] = True
            elif ch == "t":
                state["replay"] = not state["replay"]
            elif ch in ("1", "2", "3", "4"):
                state["next_mode"] = MODES_ORDER[int(ch) - 1]
                state["target"] = [0.0, 0.0, 0.0]

    print(
        f"[interactive_play] mode={sim.mode} (gait_freq={sim.profile.gait_freq:.2f} Hz, "
        f"vx=[{sim.limits.vx_min:+.3f},{sim.limits.vx_max:+.3f}], "
        f"vy=[{sim.limits.vy_min:+.3f},{sim.limits.vy_max:+.3f}], "
        f"wz=[{sim.limits.wz_min:+.2f},{sim.limits.wz_max:+.2f}])\n"
        f"  Profile: {cmd_profile.name if cmd_profile else ('auto_sweep' if args.auto_sweep else 'manual')} | "
        f"Joystick ({args.joy_dev}): {'CONNECTED' if joy.connected else 'not detected'}\n"
        "  Keys (in MuJoCo window): W/S=vy, A/D=vx, Q/E=wz, X/0=stop, "
        "T=toggle profile/sweep, R=reset, 1=hermit_crab 2=spider 3=crab 4=thing (Space=MuJoCo pause)",
        flush=True,
    )

    cmd = np.zeros(3, dtype=np.float64)
    alpha = 1.0 - math.exp(-CTRL_DT / max(1e-3, args.ramp_tau))
    t_sim = 0.0
    step_idx = 0
    gui_rows: list[dict[str, Any]] = []

    try:
        with mujoco.viewer.launch_passive(
            sim.model,
            sim.data,
            key_callback=_on_key,
            show_left_ui=not args.hide_ui,
            show_right_ui=not args.hide_ui,
        ) as viewer:
            viewer.cam.distance = 0.65
            viewer.cam.elevation = -24.0
            viewer.cam.azimuth = 135.0
            while viewer.is_running():
                t0 = time.perf_counter()
                with lock:
                    next_mode = state["next_mode"]
                    state["next_mode"] = None
                    do_reset = state["reset"]
                    state["reset"] = False
                    replay = state["replay"]
                    kb_target = tuple(state["target"])

                joy_cmd = joy.poll(sim.limits)
                if joy.reset_requested:
                    do_reset = True
                    joy.reset_requested = False
                if joy.mode_delta != 0:
                    idx = (MODES_ORDER.index(sim.mode) + joy.mode_delta) % len(MODES_ORDER)
                    next_mode = MODES_ORDER[idx]
                    joy.mode_delta = 0

                if next_mode is not None and next_mode != sim.mode:
                    sim.set_mode(next_mode)
                    cmd[:] = 0.0
                    t_sim = 0.0
                    print(
                        f"\n[interactive_play] switched -> {sim.mode} "
                        f"(gait_freq={sim.profile.gait_freq:.2f} Hz)",
                        flush=True,
                    )
                elif do_reset:
                    sim.reset()
                    cmd[:] = 0.0
                    t_sim = 0.0

                if replay:
                    if cmd_profile is not None:
                        seg_name, raw_target = cmd_profile.sample(t_sim, sim.limits, loop=True)
                    else:
                        seg_name, raw_target = auto_sweep_cmd(t_sim, sim.limits)
                    cmd[:] = raw_target
                elif joy_cmd is not None:
                    seg_name = "joystick"
                    target = np.asarray(joy_cmd, dtype=np.float64)
                    cmd += alpha * (target - cmd)
                else:
                    seg_name = "keyboard"
                    target = np.asarray(kb_target, dtype=np.float64)
                    cmd += alpha * (target - cmd)

                cmd_tuple = (float(cmd[0]), float(cmd[1]), float(cmd[2]))
                st = sim.step(cmd_tuple)
                if args.log_out is not None:
                    gui_rows.append(_make_row(t_sim, seg_name, cmd_tuple, st))
                t_sim += CTRL_DT
                step_idx += 1

                viewer.cam.lookat[0] = sim.data.qpos[0]
                viewer.cam.lookat[1] = sim.data.qpos[1]
                viewer.cam.lookat[2] = 0.10
                _draw_vel_arrows(viewer, sim, cmd_tuple)
                viewer.sync()

                if step_idx % 10 == 0:
                    print(
                        f"\r[{sim.mode:11s}|{seg_name:19s}] "
                        f"cmd=({cmd[0]:+.3f},{cmd[1]:+.3f},{cmd[2]:+.2f}) "
                        f"act=({st['vx']:+.3f},{st['vy']:+.3f},{st['wz']:+.2f}) "
                        f"z={st['z']:.3f}m palm={int(bool(st['palm']))}   ",
                        end="",
                        flush=True,
                    )

                elapsed = time.perf_counter() - t0
                if elapsed < CTRL_DT:
                    time.sleep(CTRL_DT - elapsed)
    finally:
        joy.close()
        if args.log_out is not None and gui_rows:
            prof_name = cmd_profile.name if cmd_profile is not None else "interactive"
            summary = summarize_telemetry(
                gui_rows,
                mode=sim.mode,
                profile_name=prof_name,
                gait_freq=sim.profile.gait_freq,
                limits=sim.limits,
                min_height_termination=sim.profile.min_height_termination,
            )
            write_telemetry_logs(args.log_out, gui_rows, summary)
        print("", flush=True)


if __name__ == "__main__":
    main()
