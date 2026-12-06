#!/usr/bin/env python3
"""Full 9-scenario MuJoCo GUI E2E test for `thingdroid_runtime`.

Launches:
  1. `thingdroid-robotd --backend sim` (embedded Zenoh hub + 50 Hz FSM + 6 ONNX policies)
  2. `sim/mujoco_sim_node.py` (MuJoCo GUI active by default, flat palm q=0 spawn)
  3. `thingdroid-falld` (independent fall/landing detector node)

Then publishes scripted fake teleop commands over Zenoh (`td/cmd/vel`, `td/cmd/mode`,
`td/sim/disturb`) and asserts every state transition and Fail-Safe watchdog invariant.
"""

from __future__ import annotations

import argparse
import json
import os
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

import zenoh

ENDPOINT = "tcp/127.0.0.1:7448"
KEY_CMD_VEL = "td/cmd/vel"
KEY_CMD_MODE = "td/cmd/mode"
KEY_STATE = "td/state"
KEY_SIM_DISTURB = "td/sim/disturb"


def _spawn_group(cmd: list[str], env: dict[str, str]) -> subprocess.Popen:
    return subprocess.Popen(
        cmd,
        env=env,
        start_new_session=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )


def _kill_group(proc: subprocess.Popen | None) -> None:
    if proc is None or proc.poll() is not None:
        return
    try:
        os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
    except ProcessLookupError:
        pass
    try:
        proc.wait(timeout=3)
    except subprocess.TimeoutExpired:
        pass


def main() -> None:
    parser = argparse.ArgumentParser(description="Run full E2E scenario test with MuJoCo GUI.")
    parser.add_argument("--headless", action="store_true", help="Run MuJoCo without GUI.")
    args = parser.parse_args()

    ws = Path("/home/void/workspace/thingdroid_workspace")
    rt_bin = ws / "thingdroid/thingdroid_runtime/target/debug"
    robotd_bin = rt_bin / "thingdroid-robotd"
    falld_bin = rt_bin / "thingdroid-falld"
    sim_script = ws / "thingdroid/thingdroid_runtime/sim/mujoco_sim_node.py"
    cfg_path = ws / "thingdroid/thingdroid_runtime/config/default.toml"

    env = os.environ.copy()
    env.setdefault("RUST_LOG", "info")

    robotd = None
    sim_proc = None
    falld = None
    session = None

    try:
        print("[E2E] 1/9 Launching thingdroid-robotd, mujoco_sim_node, and thingdroid-falld...", flush=True)
        robotd = _spawn_group(
            [
                str(robotd_bin),
                "--backend",
                "sim",
                "--config",
                str(cfg_path),
                "--zenoh-endpoint",
                ENDPOINT,
            ],
            env,
        )
        time.sleep(0.8)

        sim_cmd = [
            "uv",
            "run",
            "--project",
            "thingdroid/thingdroid_rl",
            "--with",
            "eclipse-zenoh",
            "python",
            str(sim_script),
            "--zenoh-endpoint",
            ENDPOINT,
        ]
        if args.headless:
            sim_cmd.append("--headless")
        sim_proc = _spawn_group(sim_cmd, env)

        falld = _spawn_group([str(falld_bin), "--zenoh-endpoint", ENDPOINT], env)

        # Connect E2E controller as Zenoh client
        zcfg = zenoh.Config()
        zcfg.insert_json5("mode", '"client"')
        zcfg.insert_json5("scouting/multicast/enabled", "false")
        zcfg.insert_json5("connect/endpoints", json.dumps([ENDPOINT]))
        for _ in range(30):
            try:
                session = zenoh.open(zcfg)
                break
            except Exception:
                time.sleep(0.3)
        if session is None:
            raise RuntimeError("Failed to connect E2E zenoh client")

        latest_state: dict = {}
        state_lock = threading.Lock()

        def _on_state(sample: zenoh.Sample) -> None:
            nonlocal latest_state
            data = json.loads(bytes(sample.payload).decode("utf-8"))
            with state_lock:
                latest_state = data

        sub = session.declare_subscriber(KEY_STATE, _on_state)
        pub_vel = session.declare_publisher(KEY_CMD_VEL)
        pub_mode = session.declare_publisher(KEY_CMD_MODE)
        pub_disturb = session.declare_publisher(KEY_SIM_DISTURB)

        def get_state() -> dict:
            with state_lock:
                return dict(latest_state)

        def wait_for(pred, timeout_s: float, label: str) -> dict:
            t0 = time.monotonic()
            while time.monotonic() - t0 < timeout_s:
                st = get_state()
                if st and pred(st):
                    print(
                        f"  [PASS] {label} -> state={st.get('state')} gait={st.get('gait')} fault={st.get('fault')}",
                        flush=True,
                    )
                    return st
                time.sleep(0.05)
            raise AssertionError(f"Timeout waiting for {label}; last_state={get_state()}")

        def send_mode(payload: dict) -> None:
            pub_mode.put(json.dumps(payload).encode("utf-8"))

        def drive(vx: float, vy: float, wz: float, duration_s: float, label: str) -> None:
            print(f"  [DRIVE] {label}: vx={vx:+.2f}, vy={vy:+.2f}, wz={wz:+.2f} ({duration_s:.1f}s)", flush=True)
            t0 = time.monotonic()
            seq = 0
            while time.monotonic() - t0 < duration_s:
                seq += 1
                pub_vel.put(json.dumps({"vx": vx, "vy": vy, "wz": wz, "seq": seq}).encode("utf-8"))
                time.sleep(0.05)

        # Scenario 1: Initial IdleLimp + default Spider gait (flat palm q=0)
        wait_for(
            lambda s: s.get("state") == "idle_limp" and s.get("gait") == "spider",
            timeout_s=20.0,
            label="Scenario 1: Boot IdleLimp (Spider default, flat palm)",
        )
        time.sleep(0.8)

        # Scenario 2: Stand from flat palm -> Recovering(Spider) -> Walking(Spider)
        send_mode({"type": "stand"})
        wait_for(lambda s: s.get("state") == "recovering", timeout_s=4.0, label="Scenario 2a: Flat-palm Stand -> Recovering(Spider)")
        wait_for(
            lambda s: s.get("state") == "walking" and s.get("gait") == "spider",
            timeout_s=10.0,
            label="Scenario 2b: Autonomous stand-up -> Walking(Spider)",
        )

        # Scenario 3: Spider omnidirectional driving
        drive(0.0, 0.12, 0.0, 2.0, "Spider Forward +Y")
        drive(0.0, -0.10, 0.0, 1.5, "Spider Backward -Y")
        drive(0.10, 0.0, 0.0, 1.5, "Spider Crab +X")
        drive(-0.10, 0.0, 0.0, 1.5, "Spider Crab -X")
        drive(0.0, 0.0, 0.45, 1.5, "Spider Turn +Z")
        drive(0.0, 0.0, 0.0, 0.8, "Spider Stop")

        # Scenario 4: Gait mode switch Spider -> Crab
        send_mode({"type": "set_gait", "gait": "crab"})
        wait_for(
            lambda s: s.get("state") in ("transitioning", "walking") and s.get("gait") == "crab",
            timeout_s=4.0,
            label="Scenario 4a: Mode switch Spider -> Crab",
        )
        wait_for(
            lambda s: s.get("state") == "walking" and s.get("gait") == "crab",
            timeout_s=5.0,
            label="Scenario 4b: Walking(Crab) active",
        )
        drive(0.10, 0.0, 0.0, 1.8, "Crab +X")
        drive(-0.10, 0.0, 0.0, 1.8, "Crab -X")

        # Scenario 5: Gait mode switch Crab -> HermitCrab
        send_mode({"type": "set_gait", "gait": "hermit_crab"})
        wait_for(
            lambda s: s.get("state") == "walking" and s.get("gait") == "hermit_crab",
            timeout_s=5.0,
            label="Scenario 5: Mode switch Crab -> HermitCrab",
        )
        drive(0.0, 0.12, 0.0, 1.8, "HermitCrab Forward +Y")
        drive(0.0, 0.0, 0.40, 1.2, "HermitCrab Turn +Z")

        # Switch back to Spider before knock-over test
        send_mode({"type": "set_gait", "gait": "spider"})
        wait_for(
            lambda s: s.get("state") == "walking" and s.get("gait") == "spider",
            timeout_s=5.0,
            label="Switch back to Walking(Spider)",
        )

        # Scenario 6: Knock-over -> falld detects -> FallenLimp -> Landing -> Recovering -> Walking
        print("[E2E] Scenario 6: Injecting knock-over disturbance...", flush=True)
        pub_disturb.put(json.dumps({"kind": "knock_over", "roll_deg": 82.0, "pitch_deg": 10.0}).encode("utf-8"))
        wait_for(
            lambda s: s.get("state") in ("fallen_limp", "recovering"),
            timeout_s=4.0,
            label="Scenario 6a: falld detected fall -> FallenLimp/Recovering",
        )
        wait_for(
            lambda s: s.get("state") == "walking" and s.get("gait") == "spider",
            timeout_s=12.0,
            label="Scenario 6b: Auto-recovered back to Walking(Spider)",
        )

        # Scenario 7: E-Stop -> Fault latch -> Stand ignored -> ResetFault -> IdleLimp
        send_mode({"type": "e_stop"})
        wait_for(
            lambda s: s.get("state") == "fault" and s.get("fault") == "e_stop",
            timeout_s=3.0,
            label="Scenario 7a: E-Stop -> Fault(e_stop)",
        )
        send_mode({"type": "stand"})
        time.sleep(0.4)
        assert get_state().get("state") == "fault", "Fault state must ignore Stand!"
        send_mode({"type": "reset_fault"})
        wait_for(lambda s: s.get("state") == "idle_limp", timeout_s=3.0, label="Scenario 7b: ResetFault -> IdleLimp")

        # Scenario 8: Kill `thingdroid-falld` -> 0.5s Fail-Safe watchdog -> Fault(fall_detector_timeout)
        print("[E2E] Scenario 8: Killing thingdroid-falld to verify 0.5s Fail-Safe watchdog...", flush=True)
        _kill_group(falld)
        falld = None
        wait_for(
            lambda s: s.get("state") == "fault" and s.get("fault") == "fall_detector_timeout",
            timeout_s=3.0,
            label="Scenario 8a: falld killed -> Fault(fall_detector_timeout)",
        )
        # Restart falld and reset fault
        falld = _spawn_group([str(falld_bin), "--zenoh-endpoint", ENDPOINT], env)
        time.sleep(1.0)
        send_mode({"type": "reset_fault"})
        wait_for(lambda s: s.get("state") == "idle_limp", timeout_s=3.0, label="Scenario 8b: falld restarted + ResetFault -> IdleLimp")

        # Scenario 9: Manual Limp check
        send_mode({"type": "limp"})
        wait_for(lambda s: s.get("state") == "idle_limp", timeout_s=2.0, label="Scenario 9: Manual Limp confirmed")

        sub.undeclare()
        print("\n=== ALL 9 E2E SCENARIOS PASSED ===", flush=True)
    finally:
        if session is not None:
            session.close()
        _kill_group(falld)
        _kill_group(sim_proc)
        _kill_group(robotd)


if __name__ == "__main__":
    main()
