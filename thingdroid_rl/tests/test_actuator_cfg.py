"""Tests for XC330-T288-T BAM actuator registration, JSON loading, and explicit overrides."""

from __future__ import annotations

import dataclasses

import bam.actuators
from bam.mjlab import BamActuatorCfg
from bam.model import load_model

from thingdroid_rl.actuator import (
    XC330BamActuator,
    XC330BamActuatorCfg,
    XC330T288Actuator,
    XC330_PROVISIONAL_JSON,
)


def test_xc330_registered_and_provisional_json_loads() -> None:
    assert "xc330_t288_t" in bam.actuators.actuators
    assert XC330_PROVISIONAL_JSON.exists()

    model = load_model(str(XC330_PROVISIONAL_JSON))
    assert isinstance(model.actuator, XC330T288Actuator)
    assert abs(float(model.kt.value) - 1.150) < 1e-6
    assert abs(float(model.R.value) - 13.875) < 1e-6
    assert abs(float(model.current_limit.value) - 0.80) < 1e-6
    # Verify R range permits XC330-T288-T fitting (13.875 Ohm)
    assert model.R.min <= 13.875 <= model.R.max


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
