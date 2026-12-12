"""Custom BAM actuator for ROBOTIS DYNAMIXEL XC330-T288-T (11.1 V, 0.92 N*m).

Implements ROBOTIS Bridge OpMode 5 (Current-Based Position Control, P-only)
phase-current limiting ``|I_phase| <= I_lim`` on top of BAM's ``XL330Actuator``.

Registers ``xc330_t288_t`` into ``bam.actuators.actuators`` so external JSON
parameter profiles (``xc330_provisional.json`` in Stage 1, ``xc330_t288_t.json``
in Stage 2 SysID) load cleanly through ``bam.model.load_model()`` and
``bam.mjlab.BamActuator``.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import bam.actuators
import numpy as np
import torch
from bam.dynamixel.actuator import (
    XL330_ENCODER_COUNTS_PER_REV,
    XL330_PWM_LIMIT,
    XL330Actuator,
)
from bam.mjlab import BamActuator, BamActuatorCfg
from bam.parameter import Parameter
from bam.testbench import Pendulum, Testbench

XC330_PARAMS_DIR = Path(__file__).resolve().parent / "params"
# Stage 1 provisional profile calibrated to datasheet 2-point spec (0.92 N*m @ 0.80 A, 65 RPM @ 11.1 V)
# using XL330 m6 gearbox friction structure.
XC330_PROVISIONAL_JSON = XC330_PARAMS_DIR / "xc330_provisional.json"
# Stage 2 in-situ 200 Hz SysID profile fitted against real Allegro Hand V6 (20 joints, kd=0..2000, 0.40/0.80 A).
XC330_IN_SITU_JSON = XC330_PARAMS_DIR / "xc330_in_situ.json"

# XC330-T288-T Control Table formulas (confirmed by ROBOTIS e-Manual and 200 Hz In-Situ SysID):
# - Address 84: K_PP = P_gain / 128
# - Address 80: K_PD = D_gain / 16 at 1000 Hz internal loop (dt_fw = 0.001 s)
XC330_KP_DIVISOR = 128
XC330_KD_DIVISOR = 16
XC330_FW_LOOP_DT = 0.001
XC330_DEFAULT_ERROR_GAIN = (XL330_ENCODER_COUNTS_PER_REV / (2.0 * np.pi)) / (
    XC330_KP_DIVISOR * XL330_PWM_LIMIT
)
XC330_DEFAULT_KD_GAIN = (XC330_KP_DIVISOR / XC330_KD_DIVISOR) * XC330_FW_LOOP_DT * XC330_DEFAULT_ERROR_GAIN


class XC330T288Actuator(XL330Actuator):
    """DYNAMIXEL XC330-T288-T (11.1 V, 0.92 N*m, 0.80 A stall, 65 RPM, 288.35:1) in OpMode 5.

    Models OpMode 5 (Current-Based Position Control, PD: ``Ki=0``, explicit ``kp``, ``kd``)
    where the inner current loop cancels motor back-EMF up to the supply voltage rail
    ``|V_applied| <= V_in * max_pwm`` while clamping phase current ``|I_cmd| <= I_lim``:

    .. math::

        I_{\\text{cmd}} = \\text{clamp}\\!\\left(
            \\frac{V_{\\text{in}}}{R}\\bigl(k_p g_p (q_{\\text{tgt}} - q) - k_d g_d \\dot{q}\\bigr),
            -I_{\\text{lim}}, I_{\\text{lim}}
        \\right)

        V_{\\text{applied}} = \\text{clamp}\\!\\left(
            k_t \\dot{q} + R I_{\\text{cmd}},\\;
            -V_{\\text{in}} \\text{max\\_pwm},\\; +V_{\\text{in}} \\text{max\\_pwm}
        \\right)
    """

    def __init__(self, testbench_class: type[Testbench] = Pendulum) -> None:
        super().__init__(testbench_class)
        self.vin = 11.1
        self.kp = 250.0
        self.kd = 800.0
        self.error_gain = XC330_DEFAULT_ERROR_GAIN
        self.kd_gain = XC330_DEFAULT_KD_GAIN
        self.max_pwm = 1.0
        self.current_limit: Any = None

    def initialize(self) -> None:
        super().initialize()
        # Electromechanical ranges covering Stage 1 provisional & Stage 2 SysID fitting.
        # Nominal: kt=1.520 (effective pre-gearbox constant matching 0.92 N*m & 65 RPM
        # under m6 load_friction_motor=0.228), R=11.1/0.80=13.875 Ohm, I_lim=0.80 A.
        self.model.kt = Parameter(1.520, 0.5, 2.5)
        self.model.R = Parameter(13.875, 5.0, 25.0)
        self.model.armature = Parameter(0.0018, 0.0001, 0.05)
        self.model.current_limit = Parameter(0.80, 0.2, 1.5)

    def compute_control(self, q_target: Any, q: Any, dq: Any, dt: float) -> Any:
        u_pd = (q_target - q) * self.kp * self.error_gain - dq * self.kd * self.kd_gain

        kt = self.model.kt.value
        R = self.model.R.value
        back_emf = kt * dq
        i_lim = self.current_limit if self.current_limit is not None else self.model.current_limit.value
        i_cmd = self.backend.clamp((self.vin / R) * u_pd, -i_lim, i_lim)
        v_rail = self.vin * self.max_pwm
        v_applied = self.backend.clamp(back_emf + R * i_cmd, -v_rail, v_rail)
        self.duty_cycle = v_applied / self.vin
        return v_applied


def register_xc330_actuator() -> None:
    """Register `xc330_t288_t` in BAM's global actuator registry (idempotent)."""
    bam.actuators.actuators["xc330_t288_t"] = lambda: XC330T288Actuator(Pendulum)


# Register immediately upon package import so `bam.model.load_model()` resolves the key.
register_xc330_actuator()


class XC330BamActuator(BamActuator):
    """BAM actuator with explicit `max_current`, `error_gain`, and per-env friction DR."""

    def __init__(
        self,
        cfg: XC330BamActuatorCfg,
        entity: Any,
        target_ids: Any,
        target_names: Any,
    ) -> None:
        register_xc330_actuator()
        self.friction_scale: torch.Tensor | None = None
        self.default_friction_scale: torch.Tensor | None = None
        self.current_limit_scale: torch.Tensor | None = None
        self.default_current_limit_scale: torch.Tensor | None = None
        self._opmode5_kd_scale: torch.Tensor | None = None
        self._default_opmode5_kd_scale: torch.Tensor | None = None
        self._base_current_limit: float = 0.80
        self._base_kd: float = 950.0
        super().__init__(cfg, entity, target_ids, target_names)
        if cfg.max_current is not None:
            if not hasattr(self._bam_model, "current_limit"):
                raise AttributeError(
                    f"Loaded BAM model ({type(self._bam_model).__name__}) has no `current_limit` "
                    f"parameter; cannot apply max_current={cfg.max_current}."
                )
            self._bam_model.current_limit.value = float(cfg.max_current)
        self._base_current_limit = float(self._bam_model.current_limit.value)
        if cfg.error_gain is not None:
            self._bam_model.actuator.error_gain = float(cfg.error_gain)
        if cfg.kd_fw is not None:
            self._bam_model.actuator.kd = float(cfg.kd_fw)
        self._base_kd = float(self._bam_model.actuator.kd)
        if cfg.kd_gain is not None:
            self._bam_model.actuator.kd_gain = float(cfg.kd_gain)

    def edit_spec(self, spec: Any, joint_names: list[str]) -> None:
        """Convert XML position actuators to BAM torque actuators without stale rad/0.92 clipping."""
        super().edit_spec(spec, joint_names)
        joint_set = set(joint_names)
        for act in spec.actuators:
            if act.target in joint_set:
                act.ctrllimited = False
                act.ctrlrange = act.forcerange
        for jnt in spec.joints:
            if jnt.name in joint_set:
                jnt.actfrclimited = False

    def initialize(self, mj_model: Any, model: Any, data: Any, device: str) -> None:
        super().initialize(mj_model, model, data, device)
        num_joints = len(self._dof_ids)
        self.friction_scale = torch.ones((self._num_envs, num_joints), dtype=torch.float32, device=device)
        self.default_friction_scale = self.friction_scale.clone()
        self.current_limit_scale = torch.ones((self._num_envs, 1), dtype=torch.float32, device=device)
        self.default_current_limit_scale = self.current_limit_scale.clone()
        self._opmode5_kd_scale = torch.ones((self._num_envs, 1), dtype=torch.float32, device=device)
        self._default_opmode5_kd_scale = self._opmode5_kd_scale.clone()

    def set_gains(
        self,
        env_ids: torch.Tensor | slice,
        kp_scale: torch.Tensor | None = None,
        kd_scale: torch.Tensor | None = None,
    ) -> None:
        """Scale OpMode 5 PD `kp` and `kd` independently without distorting back-EMF velocity."""
        super().set_gains(env_ids, kp_scale=kp_scale, kd_scale=None)
        if kd_scale is not None:
            if self._opmode5_kd_scale is None:
                raise RuntimeError("XC330BamActuator.initialize() must be called before set_gains().")
            self._opmode5_kd_scale[env_ids] = kd_scale

    def compute(self, cmd: Any) -> torch.Tensor:
        if self._opmode5_kd_scale is not None:
            self._bam_model.actuator.kd = self._base_kd * self._opmode5_kd_scale
        if self.current_limit_scale is not None:
            self._bam_model.actuator.current_limit = self._base_current_limit * self.current_limit_scale
        return super().compute(cmd)

    def _compute_friction_budget(
        self,
        motor_torque: torch.Tensor,
        external_torque: torch.Tensor,
        stribeck_coeff: torch.Tensor,
    ) -> torch.Tensor:
        base = super()._compute_friction_budget(motor_torque, external_torque, stribeck_coeff)
        return base if self.friction_scale is None else base * self.friction_scale

    def set_friction_scale(self, env_ids: torch.Tensor, friction_scale: torch.Tensor) -> None:
        if self.friction_scale is None:
            raise RuntimeError("XC330BamActuator.initialize() must be called before set_friction_scale().")
        self.friction_scale[env_ids] = friction_scale

    def reset_friction_scale(self, env_ids: torch.Tensor) -> None:
        if self.friction_scale is None or self.default_friction_scale is None:
            return
        self.friction_scale[env_ids] = self.default_friction_scale[env_ids]

    def set_current_limit_scale(self, env_ids: torch.Tensor, scale: torch.Tensor) -> None:
        if self.current_limit_scale is None:
            raise RuntimeError("XC330BamActuator.initialize() must be called before set_current_limit_scale().")
        self.current_limit_scale[env_ids] = scale

    def reset_current_limit_scale(self, env_ids: torch.Tensor) -> None:
        if self.current_limit_scale is None or self.default_current_limit_scale is None:
            return
        self.current_limit_scale[env_ids] = self.default_current_limit_scale[env_ids]


@dataclass(kw_only=True)
class XC330BamActuatorCfg(BamActuatorCfg):
    """Configuration for `XC330BamActuator` with explicit OpMode 5 PD (`kd_fw`, `max_current`)."""

    max_current: float | None = None
    error_gain: float | None = None
    kd_fw: float | None = None
    kd_gain: float | None = None

    def build(self, entity: Any, target_ids: Any, target_names: Any) -> XC330BamActuator:
        return XC330BamActuator(self, entity, target_ids, target_names)
