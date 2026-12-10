"""Cross-task contract tests: obs prefix parity, play mass/DR, CoM DR, gait IK, and ONNX parity."""

from __future__ import annotations

import math
import re
from pathlib import Path

import numpy as np
import onnxruntime as ort
import pytest
import torch
from mjlab.envs import ManagerBasedRlEnv

from thingdroid_rl.robot import NOMINAL_TOTAL_MASS_KG
from thingdroid_rl.tasks.locomotion import (
    CRAB_PROFILE,
    GAIT_DIRECTIONS,
    HERMIT_CRAB_PROFILE,
    SPIDER_PROFILE,
    THING_PROFILE,
    get_hermit_crab_reference_gait,
    load_cem_reference_gait,
    make_hermit_crab_env_cfg,
)
from thingdroid_rl.tasks.recovery import make_recovery_env_cfg

CHECKPOINTS_DIR = Path(__file__).resolve().parents[1] / "checkpoints"


def test_actor_observation_66d_prefix_contract() -> None:
    hc_terms = list(make_hermit_crab_env_cfg(play=False).observations["actor"].terms.keys())
    rec_terms = list(make_recovery_env_cfg(play=False).observations["actor"].terms.keys())
    assert rec_terms == ["base_ang_vel", "projected_gravity", "joint_pos", "joint_vel", "actions"]
    assert hc_terms[: len(rec_terms)] == rec_terms
    assert hc_terms[len(rec_terms) :] == ["command", "gait_phase"]


@pytest.mark.parametrize(
    "cfg_fn",
    [make_hermit_crab_env_cfg, make_recovery_env_cfg],
    ids=["hermit_crab", "recovery"],
)
def test_play_mode_nominal_mass_and_no_dr(cfg_fn) -> None:
    cfg = cfg_fn(play=True)
    cfg.scene.num_envs = 4
    for dr_event in (
        "base_com",
        "randomize_mass_inertia",
        "foot_friction",
        "randomize_bam_friction",
        "randomize_armature",
        "encoder_bias",
        "push_robot",
    ):
        assert dr_event not in cfg.events, f"DR event {dr_event!r} must be disabled in play=True"
    assert cfg.curriculum == {}

    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    env = ManagerBasedRlEnv(cfg=cfg, device=device)
    try:
        env.reset()
        # Verify nominal total mass == 1.2072 kg across all envs
        body_mass = env.sim.model.body_mass
        total_masses = body_mass.sum(dim=-1) if body_mass.ndim == 2 else body_mass.sum().unsqueeze(0)
        assert torch.allclose(
            total_masses.cpu(),
            torch.full_like(total_masses.cpu(), NOMINAL_TOTAL_MASS_KG),
            atol=1e-3,
        ), f"Unexpected play=True mass: {total_masses}"
    finally:
        env.close()


def test_com_dr_and_curriculum_actually_modify_body_ipos() -> None:
    cfg = make_recovery_env_cfg(play=False)
    cfg.scene.num_envs = 16
    device = "cuda:0" if torch.cuda.is_available() else "cpu"

    env = ManagerBasedRlEnv(cfg=cfg, device=device)
    try:
        default_ipos = env.sim.get_default_field("body_ipos").clone()
        env.reset()
        ipos_stage0 = env.sim.model.body_ipos.clone()
        diff0 = (ipos_stage0 - default_ipos).abs().max().item()
        assert diff0 > 1e-4, f"base_com DR was wiped out (max diff={diff0})"

        # Advance common_step_counter past stage 2 (800 * 24 = 19200) and reset
        env.common_step_counter = 20000
        env.reset()
        ipos_stage2 = env.sim.model.body_ipos.clone()
        diff2 = (ipos_stage2 - default_ipos).abs().max().item()
        assert diff2 > 0.0035, f"com_range_curriculum did not expand beyond 3 mm (max diff={diff2})"
    finally:
        env.close()


def test_reference_gait_trajectories_finite() -> None:
    q_fwd, pos, quat, metrics_fwd = get_hermit_crab_reference_gait("forward")
    q_turn, _, _, metrics_turn = get_hermit_crab_reference_gait("turn_pos", yaw_stride_rad=0.24)
    assert q_fwd.shape == (64, 20)
    assert q_turn.shape == (64, 20)
    assert not q_fwd.flags.writeable
    assert not pos.flags.writeable
    assert not quat.flags.writeable
    assert np.isfinite(q_fwd).all() and np.isfinite(q_turn).all()
    assert pos.shape == (3,) and quat.shape == (4,)
    assert metrics_fwd.max_tip_pos_err_mm < 15.0
    assert metrics_turn.max_tip_pos_err_mm < 15.0


@pytest.mark.parametrize(
    "profile",
    [HERMIT_CRAB_PROFILE, SPIDER_PROFILE, CRAB_PROFILE],
    ids=["hermit_crab", "spider", "crab"],
)
def test_cem_reference_gaits_all_profiles_and_directions(profile) -> None:
    if not profile.references_npz.is_file():
        pytest.skip(f"CEM reference npz not present: {profile.references_npz}")
    for direction in GAIT_DIRECTIONS:
        q_obs, init_pos, init_quat, meta = load_cem_reference_gait(profile, direction, source="obs")
        assert q_obs.shape == (64, 20)
        assert init_pos.shape == (3,)
        assert init_quat.shape == (4,)
        assert np.isfinite(q_obs).all()
        assert math.isclose(float(meta["gait_freq"]), profile.gait_freq, abs_tol=1e-2)


def test_python_rust_runtime_stance_and_policy_parity() -> None:
    """Verify key Python RL constants match Rust `thingdroid_runtime` (`stance.rs` & `policy.rs`)."""
    runtime_crates = (
        Path(__file__).resolve().parents[2]
        / "thingdroid_runtime"
        / "crates"
    )
    stance_rs = runtime_crates / "thingdroid-core" / "src" / "stance.rs"
    policy_rs = runtime_crates / "thingdroid-control" / "src" / "policy.rs"
    if not stance_rs.is_file() or not policy_rs.is_file():
        pytest.skip("thingdroid_runtime not present alongside thingdroid_rl")

    stance_text = stance_rs.read_text(encoding="utf-8")
    policy_text = policy_rs.read_text(encoding="utf-8")

    def _const_float(text: str, name: str) -> float:
        m = re.search(rf"const\s+{name}\s*:\s*f64\s*=\s*([0-9eE.+\-]+)\s*;", text)
        assert m is not None, f"Missing Rust f64 const {name}"
        return float(m.group(1))

    def _const_usize(text: str, name: str) -> int:
        m = re.search(rf"const\s+{name}\s*:\s*usize\s*=\s*(\d+)\s*;", text)
        assert m is not None, f"Missing Rust usize const {name}"
        return int(m.group(1))

    def _const_array20(text: str, name: str) -> list[float]:
        m = re.search(rf"pub\s+const\s+{name}\s*:\s*\[f64;\s*NUM_JOINTS\]\s*=\s*\[([^\]]+)\]", text)
        assert m is not None, f"Missing Rust array const {name}"
        return [float(tok.strip()) for tok in m.group(1).split(",") if tok.strip()]

    assert _const_float(stance_text, "LOCOMOTION_ACTION_SCALE") == pytest.approx(0.5)
    assert _const_float(stance_text, "GAIT_FREQ_HZ") == pytest.approx(SPIDER_PROFILE.gait_freq)
    assert _const_float(stance_text, "THING_GAIT_FREQ_HZ") == pytest.approx(THING_PROFILE.gait_freq)
    assert _const_usize(policy_text, "LOCOMOTION_OBS_DIM") == 71
    assert _const_usize(policy_text, "RECOVERY_OBS_DIM") == 66
    assert _const_float(policy_text, "STANDING_LIN_THRESH") == pytest.approx(0.02)
    assert _const_float(policy_text, "STANDING_ANG_THRESH") == pytest.approx(0.15)

    joint_names = [f"joint{f}{j}" for f in range(5) for j in range(4)]
    for rust_name, prof in (
        ("HERMIT_CRAB_Q", HERMIT_CRAB_PROFILE),
        ("SPIDER_Q", SPIDER_PROFILE),
        ("CRAB_Q", CRAB_PROFILE),
        ("THING_Q", THING_PROFILE),
    ):
        rust_q = _const_array20(stance_text, rust_name)
        py_q = [float(prof.home_frame.joint_pos[jn]) for jn in joint_names]
        assert np.allclose(rust_q, py_q, atol=1e-4), f"Joint parity mismatch for {rust_name}"


@pytest.mark.parametrize(
    ("rel_path", "obs_dim"),
    [
        ("locomotion_hermit_crab/policy.onnx", 71),
        ("locomotion_spider/policy.onnx", 71),
        ("locomotion_crab/policy.onnx", 71),
        ("locomotion_thing/policy.onnx", 71),
        ("recovery_hermit_crab/policy.onnx", 66),
        ("recovery_spider/policy.onnx", 66),
        ("recovery_crab/policy.onnx", 66),
        ("recovery_thing/policy.onnx", 66),
    ],
)
def test_archived_onnx_policies_infer_cleanly(rel_path: str, obs_dim: int) -> None:
    onnx_path = CHECKPOINTS_DIR / rel_path
    if not onnx_path.is_file():
        pytest.skip(f"Archived ONNX not present: {onnx_path}")
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    in_name = sess.get_inputs()[0].name
    dummy = np.zeros((1, obs_dim), dtype=np.float32)
    out = sess.run(None, {in_name: dummy})[0]
    assert out.shape == (1, 20)
    assert np.isfinite(out).all()
