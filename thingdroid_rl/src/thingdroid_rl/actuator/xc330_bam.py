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
    XL330_KP_DIVISOR,
    XL330_PWM_LIMIT,
    XL330Actuator,
)
from bam.mjlab import BamActuator, BamActuatorCfg
from bam.parameter import Parameter
from bam.testbench import Pendulum, Testbench

XC330_PARAMS_DIR = Path(__file__).resolve().parent / "params"
# Stage 1 provisional profile calibrated to datasheet 2-point spec (0.92 N*m @ 0.80 A, 65 RPM @ 11.1 V)
# using XL330 m6 gearbox friction structure until Stage 2 Rhoban BAM pendulum SysID (`xc330_t288_t.json`).
XC330_PROVISIONAL_JSON = XC330_PARAMS_DIR / "xc330_provisional.json"

XC330_DEFAULT_ERROR_GAIN = (XL330_ENCODER_COUNTS_PER_REV / (2.0 * np.pi)) / (
    XL330_KP_DIVISOR * XL330_PWM_LIMIT
)


class XC330T288Actuator(XL330Actuator):
    """DYNAMIXEL XC330-T288-T (11.1 V, 0.92 N*m, 0.80 A stall, 65 RPM, 288.35:1) in OpMode 5.

    Enforces phase-current limiting ``|I_phase| <= I_lim`` (OpMode 5 Current-Based
    Position Control, P-only ``Ki=0, Kd=0``):

    .. math::

        \\frac{k_t \\dot{q} - R I_{\\text{lim}}}{v_{\\text{in}}}
        \\le \\text{duty} \\le
        \\frac{k_t \\dot{q} + R I_{\\text{lim}}}{v_{\\text{in}}}
    """

    def __init__(self, testbench_class: type[Testbench] = Pendulum) -> None:
        super().__init__(testbench_class)
        self.vin = 11.1
        self.kp = 400.0
        self.error_gain = XC330_DEFAULT_ERROR_GAIN
        self.max_pwm = 1.0

    def initialize(self) -> None:
        super().initialize()
        # Electromechanical ranges covering Stage 1 provisional & Stage 2 SysID fitting.
        # Stage 1 nominal: kt=1.520 (effective pre-gearbox constant matching 0.92 N*m & 65 RPM
        # under m6 load_friction_motor=0.228), R=11.1/0.80=13.875 Ohm, I_lim=0.80 A.
        self.model.kt = Parameter(1.520, 0.5, 2.5)
        self.model.R = Parameter(13.875, 5.0, 25.0)
        self.model.armature = Parameter(0.0018, 0.0001, 0.05)
        self.model.current_limit = Parameter(0.80, 0.2, 1.5)

    def compute_control(self, q_target: Any, q: Any, dq: Any, dt: float) -> Any:
        duty_cycle = (q_target - q) * self.kp * self.error_gain

        kt = self.model.kt.value
        R = self.model.R.value
        back_emf = kt * dq
        i_drop = R * self.model.current_limit.value
        duty_cycle = self.backend.clamp(
            duty_cycle,
            (back_emf - i_drop) / self.vin,
            (back_emf + i_drop) / self.vin,
        )
        duty_cycle = self.backend.clamp(duty_cycle, -self.max_pwm, self.max_pwm)
        self.duty_cycle = duty_cycle
        return self.vin * duty_cycle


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
        super().__init__(cfg, entity, target_ids, target_names)
        if cfg.max_current is not None:
            if not hasattr(self._bam_model, "current_limit"):
                raise AttributeError(
                    f"Loaded BAM model ({type(self._bam_model).__name__}) has no `current_limit` "
                    f"parameter; cannot apply max_current={cfg.max_current}."
                )
            self._bam_model.current_limit.value = float(cfg.max_current)
        if cfg.error_gain is not None:
            self._bam_model.actuator.error_gain = float(cfg.error_gain)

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
        self.friction_scale = torch.ones_like(self.kp_scale)
        self.default_friction_scale = self.friction_scale.clone()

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


@dataclass(kw_only=True)
class XC330BamActuatorCfg(BamActuatorCfg):
    """Configuration for `XC330BamActuator` with explicit `max_current` and `error_gain`."""

    max_current: float | None = None
    error_gain: float | None = None

    def build(self, entity: Any, target_ids: Any, target_names: Any) -> XC330BamActuator:
        return XC330BamActuator(self, entity, target_ids, target_names)
