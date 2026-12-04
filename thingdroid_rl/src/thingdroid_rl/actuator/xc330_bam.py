"""Custom BAM actuator for ROBOTIS DYNAMIXEL XC330-T288-T (11.1 V, 0.92 N*m).

Registers `xc330_t288_t` into `bam.actuators.actuators` so external JSON parameter
profiles (`xc330_provisional.json` in Stage 1, `xc330_t288_t.json` in Stage 2) load
cleanly through `bam.model.load_model()` and `bam.mjlab.BamActuator`.

Extends `BamActuatorCfg` with explicit `max_current` and `error_gain` overrides plus
per-env `friction_scale` domain randomization.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import bam.actuators
import numpy as np
import torch
from bam.dynamixel.actuator import (
    XL330_ENCODER_COUNTS_PER_REV,
    XL330_KP_DIVISOR,
    XL330_PWM_LIMIT,
    XL330SupplyCurrentLimitedActuator,
)
from bam.mjlab import BamActuator, BamActuatorCfg
from bam.parameter import Parameter
from bam.testbench import Pendulum, Testbench

XC330_PARAMS_DIR = Path(__file__).resolve().parent / "params"
XC330_PROVISIONAL_JSON = XC330_PARAMS_DIR / "xc330_provisional.json"

XC330_DEFAULT_ERROR_GAIN = (XL330_ENCODER_COUNTS_PER_REV / (2.0 * np.pi)) / (
    XL330_KP_DIVISOR * XL330_PWM_LIMIT
)


class XC330T288Actuator(XL330SupplyCurrentLimitedActuator):
    """DYNAMIXEL XC330-T288-T (11.1 V, 0.92 N*m, 0.80 A stall, 65 RPM, 288.35:1)."""

    def __init__(self, testbench_class: type[Testbench] = Pendulum) -> None:
        super().__init__(testbench_class)
        self.vin = 11.1
        self.kp = 400.0
        self.error_gain = XC330_DEFAULT_ERROR_GAIN
        self.max_pwm = 1.0

    def initialize(self) -> None:
        super().initialize()
        # Electromechanical ranges covering XC330-T288-T (11.1 V / 0.80 A = 13.875 Ohm)
        self.model.kt = Parameter(1.150, 0.5, 2.0)
        self.model.R = Parameter(13.875, 5.0, 25.0)
        self.model.armature = Parameter(0.0018, 0.0001, 0.05)
        self.model.current_limit = Parameter(0.80, 0.2, 1.5)


def register_xc330_actuator() -> None:
    """Register `xc330_t288_t` in BAM's global actuator registry (idempotent)."""
    bam.actuators.actuators["xc330_t288_t"] = lambda: XC330T288Actuator(Pendulum)


# Register immediately upon package import so `bam.model.load_model()` resolves the key.
register_xc330_actuator()


class XC330BamActuator(BamActuator):
    """BAM actuator with explicit `max_current`, `error_gain`, and per-env friction DR."""

    def __init__(self, cfg: XC330BamActuatorCfg, entity, target_ids, target_names) -> None:
        register_xc330_actuator()
        super().__init__(cfg, entity, target_ids, target_names)
        if cfg.max_current is not None and hasattr(self._bam_model, "current_limit"):
            self._bam_model.current_limit.value = float(cfg.max_current)
        if cfg.error_gain is not None:
            self._bam_model.actuator.error_gain = float(cfg.error_gain)

    def initialize(self, mj_model, model, data, device) -> None:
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
        fs = getattr(self, "friction_scale", None)
        return base if fs is None else base * fs

    def set_friction_scale(self, env_ids, friction_scale: torch.Tensor) -> None:
        self.friction_scale[env_ids] = friction_scale

    def reset_friction_scale(self, env_ids) -> None:
        self.friction_scale[env_ids] = self.default_friction_scale[env_ids]


@dataclass(kw_only=True)
class XC330BamActuatorCfg(BamActuatorCfg):
    """Configuration for `XC330BamActuator` with explicit `max_current` and `error_gain`."""

    max_current: float | None = None
    error_gain: float | None = None

    def build(self, entity, target_ids, target_names) -> XC330BamActuator:
        return XC330BamActuator(self, entity, target_ids, target_names)
