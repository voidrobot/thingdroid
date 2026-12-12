"""Tests for XC330-T288-T OpMode 5 BAM actuator registration, calibration, and overrides."""

from __future__ import annotations

import dataclasses
import math

import bam.actuators
from bam.mjlab import BamActuatorCfg
from bam.model import load_model

from thingdroid_rl.actuator import (
    XC330_PROVISIONAL_JSON,
    XC330BamActuator,
    XC330BamActuatorCfg,
    XC330T288Actuator,
)


def test_xc330_registered_and_provisional_json_loads() -> None:
    assert "xc330_t288_t" in bam.actuators.actuators
    assert XC330_PROVISIONAL_JSON.exists()

    model = load_model(str(XC330_PROVISIONAL_JSON))
    assert isinstance(model.actuator, XC330T288Actuator)
    assert abs(float(model.kt.value) - 1.520) < 1e-6
    assert abs(float(model.R.value) - 13.875) < 1e-6
    assert abs(float(model.current_limit.value) - 0.80) < 1e-6
    assert model.R.min <= 13.875 <= model.R.max
    assert model.kt.min <= 1.520 <= model.kt.max


def test_xc330_opmode5_phase_current_limit_and_datasheet_2point_alignment() -> None:
    model = load_model(str(XC330_PROVISIONAL_JSON))
    act = model.actuator
    kt = float(model.kt.value)
    R = float(model.R.value)

    # 1. OpMode 5 phase-current clamping: |I_phase| <= I_lim regardless of vin
    for vin, i_lim in ((11.1, 0.80), (11.1, 0.40), (11.8, 0.80), (11.8, 0.35)):
        act.vin = vin
        model.current_limit.value = i_lim
        v_pos = float(act.compute_control(1.0, 0.0, 0.0, 0.005))
        v_neg = float(act.compute_control(-1.0, 0.0, 0.0, 0.005))
        assert abs(v_pos / R - i_lim) < 1e-6
        assert abs(v_neg / R + i_lim) < 1e-6

    # 2. Provisional Stage 1 2-point datasheet alignment (0.92 N*m @ 0.80 A, 65 RPM @ 11.1 V)
    fb = float(model.friction_base.value)
    lfm = float(model.load_friction_motor.value)
    fv = float(model.friction_viscous.value)
    tau_motor_stall = kt * 0.80
    net_stall_tau = tau_motor_stall * (1.0 - lfm) - fb
    assert abs(net_stall_tau - 0.92) / 0.92 <= 0.03, f"Net stall torque {net_stall_tau:.4f} N*m"

    c = (1.0 - lfm) * kt / R
    w_nl = (c * 11.1 - fb) / (c * kt + fv)
    rpm_nl = w_nl * 60.0 / (2.0 * math.pi)
    assert abs(rpm_nl - 65.0) / 65.0 <= 0.03, f"No-load speed {rpm_nl:.2f} RPM"


def test_bam_cfg_api_and_explicit_overrides() -> None:
    field_names = {f.name for f in dataclasses.fields(BamActuatorCfg)}
    assert "vin_drop_gain_range" in field_names

    cfg = XC330BamActuatorCfg(
        json_path=str(XC330_PROVISIONAL_JSON),
        target_names_expr=(r"^joint.*",),
        vin=11.1,
        kp_fw=350.0,
        max_current=0.65,
        error_gain=0.0042,
    )
    act = XC330BamActuator(cfg, entity=None, target_ids=[0], target_names=["joint00"])
    assert abs(act._bam_model.actuator.vin - 11.1) < 1e-6
    assert abs(act._bam_model.actuator.kp - 350.0) < 1e-6
    assert abs(float(act._bam_model.current_limit.value) - 0.65) < 1e-6
    assert abs(act._bam_model.actuator.error_gain - 0.0042) < 1e-6


def test_compiled_entity_clears_xml_rad_ctrlrange_and_joint_actfrc_clipping() -> None:
    """Regression guard for Critical #1 & #2: XML rad ctrlrange and ±0.92 joint force clipping."""
    import mujoco
    import numpy as np
    from mjlab.entity import Entity

    from thingdroid_rl.robot import make_thingdroid_robot_cfg, make_xc330_actuator_cfg

    play_act = make_xc330_actuator_cfg(play=True)
    assert play_act.delay_min_lag == 3 and play_act.delay_max_lag == 3

    entity = Entity(make_thingdroid_robot_cfg(play=True))
    m = entity.spec.compile()
    assert m.nu == 20
    assert not np.any(m.actuator_ctrllimited), "XML ctrllimited must be cleared after BAM edit_spec"
    assert not np.any(m.jnt_actfrclimited[1:]), "XML jnt_actfrclimited must be cleared for pre-friction BAM torque"

    d = mujoco.MjData(m)
    for torque in (-1.2, +1.2):
        d.ctrl[:] = torque
        mujoco.mj_forward(m, d)
        np.testing.assert_allclose(d.qfrc_actuator[6:], torque, atol=1e-5)
