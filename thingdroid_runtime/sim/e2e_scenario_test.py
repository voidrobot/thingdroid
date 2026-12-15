#!/usr/bin/env python3
"""Full 10-scenario MuJoCo GUI E2E test for `thingdroid_runtime`.

Launches:
  1. `thingdroid-robotd --backend sim` (embedded Zenoh hub + 50 Hz FSM + 8 ONNX policies)
  2. `sim/mujoco_sim_node.py` (MuJoCo GUI active by default, flat palm q=0 spawn)
  3. `thingdroid-falld` (independent fall/landing detector node)

Then publishes scripted fake teleop commands over Zenoh (`td/cmd/vel`, `td/cmd/mode`,
`td/sim/disturb`) and asserts every state transition, continuous walking stability
across all 4 gaits (`thing` default, `spider`, `crab`, `hermit_crab`),
intermediate transition/fall states, and Fail-Safe watchdog invariants.
"""

from __future__ import annotations

import argparse
import collections
import json
import os
import signal
import subprocess
import threading
import time
from pathlib import Path

import zenoh

from zenoh_common import (
    KEY_CMD_MODE,
    KEY_CMD_VEL,
    KEY_SAFETY_FALL,
    KEY_SIM_DISTURB,
    KEY_STATE,
    open_zenoh_client,
)

ENDPOINT = "tcp/127.0.0.1:7448"


class ManagedProcess:
    """Subprocess in its own OS session group with a background pipe-draining thread."""

    def __init__(self, name: str, cmd: list[str], env: dict[str, str]) -> None:
        self.name = name
        self.tail: collections.deque[str] = collections.deque(maxlen=40)
        self.proc = subprocess.Popen(
            cmd,
            env=env,
            start_new_session=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
        self._reader = threading.Thread(target=self._drain, daemon=True)
        self._reader.start()

    def _drain(self) -> None:
        assert self.proc.stdout is not None
        for line in self.proc.stdout:
            self.tail.append(line.rstrip())

    def assert_alive(self) -> None:
        rc = self.proc.poll()
        if rc is not None:
            logs = "\n".join(self.tail)
            raise RuntimeError(f"Child '{self.name}' exited early with code {rc}:\n{logs}")

    def kill(self) -> None:
        if self.proc.poll() is not None:
            return
        try:
            os.killpg(os.getpgid(self.proc.pid), signal.SIGKILL)
        except ProcessLookupError:
            pass
        try:
            self.proc.wait(timeout=3)
        except subprocess.TimeoutExpired:
            pass


def main() -> None:
    parser = argparse.ArgumentParser(description="Run full E2E scenario test with MuJoCo GUI.")
    parser.add_argument("--headless", action="store_true", help="Run MuJoCo without GUI.")
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parents[2]
    rt_bin = repo_root / "thingdroid_runtime/target/debug"
    ipcd_bin = rt_bin / "thingdroid-ipcd"
    robotd_bin = rt_bin / "thingdroid-robotd"
    falld_bin = rt_bin / "thingdroid-falld"
    sim_script = repo_root / "thingdroid_runtime/sim/mujoco_sim_node.py"
    cfg_path = repo_root / "thingdroid_runtime/config/default.toml"
    rl_project = repo_root / "thingdroid_rl"
    socket_path = f"/tmp/thingdroid_e2e_{os.getpid()}.sock"

    env = os.environ.copy()
    env.setdefault("RUST_LOG", "info")

    ipcd: ManagedProcess | None = None
    robotd: ManagedProcess | None = None
    sim_proc: ManagedProcess | None = None
    falld: ManagedProcess | None = None
    session: zenoh.Session | None = None

    def _handle_sigterm(signum, _frame) -> None:
        raise KeyboardInterrupt(f"Received signal {signum}")

    signal.signal(signal.SIGTERM, _handle_sigterm)

    try:
        print(
            "[E2E] 1/10 Launching thingdroid-ipcd (UDS+SHM), thingdroid-robotd, mujoco_sim_node, and thingdroid-falld...",
            flush=True,
        )
        ipcd = ManagedProcess("ipcd", [str(ipcd_bin), "--socket", socket_path], env)
        time.sleep(0.4)

        robotd = ManagedProcess(
            "robotd",
            [
                str(robotd_bin),
                "--backend",
                "sim",
                "--config",
                str(cfg_path),
                "--socket",
                socket_path,
            ],
            env,
        )
        time.sleep(0.3)

        sim_cmd = [
            "uv",
            "run",
            "--project",
            str(rl_project),
            "--with",
            "eclipse-zenoh",
            "python",
            str(sim_script),
            "--socket",
            socket_path,
        ]
        if args.headless:
            sim_cmd.append("--headless")
        sim_proc = ManagedProcess("mujoco_sim_node", sim_cmd, env)
        falld = ManagedProcess("falld", [str(falld_bin), "--socket", socket_path], env)

        session = open_zenoh_client(socket_path, "e2e", max_attempts=30)

        latest_state: dict = {}
        state_history: list[tuple[str, str]] = []
        last_fall_at: float = 0.0
        state_lock = threading.Lock()

        def _on_state(sample: zenoh.Sample) -> None:
            nonlocal latest_state
            data = json.loads(bytes(sample.payload).decode("utf-8"))
            with state_lock:
                latest_state = data
                pair = (str(data.get("state")), str(data.get("locomotion_mode")))
                if not state_history or state_history[-1] != pair:
                    state_history.append(pair)

        def _on_fall(_sample: zenoh.Sample) -> None:
            nonlocal last_fall_at
            with state_lock:
                last_fall_at = time.monotonic()

        sub_state = session.declare_subscriber(KEY_STATE, _on_state)
        sub_fall = session.declare_subscriber(KEY_SAFETY_FALL, _on_fall)
        pub_vel = session.declare_publisher(KEY_CMD_VEL)
        pub_mode = session.declare_publisher(KEY_CMD_MODE)
        pub_disturb = session.declare_publisher(KEY_SIM_DISTURB)

        def get_state() -> dict:
            with state_lock:
                return dict(latest_state)

        def check_children(expect_falld: bool = True) -> None:
            assert ipcd is not None and robotd is not None and sim_proc is not None
            ipcd.assert_alive()
            robotd.assert_alive()
            sim_proc.assert_alive()
            if expect_falld and falld is not None:
                falld.assert_alive()

        def wait_for(pred, timeout_s: float, label: str, expect_falld: bool = True) -> dict:
            t0 = time.monotonic()
            while time.monotonic() - t0 < timeout_s:
                check_children(expect_falld=expect_falld)
                st = get_state()
                if st and pred(st):
                    print(
                        f"  [PASS] {label} -> state={st.get('state')} mode={st.get('locomotion_mode')} fault={st.get('fault')}",
                        flush=True,
                    )
                    return st
                time.sleep(0.05)
            raise AssertionError(f"Timeout waiting for {label}; last_state={get_state()}")

        def wait_falld_ready(after_t: float, timeout_s: float = 5.0) -> None:
            t0 = time.monotonic()
            while time.monotonic() - t0 < timeout_s:
                check_children(expect_falld=True)
                with state_lock:
                    if last_fall_at > after_t:
                        return
                time.sleep(0.05)
            raise AssertionError("Timeout waiting for thingdroid-falld heartbeat")

        def send_mode(payload: dict) -> None:
            pub_mode.put(json.dumps(payload).encode("utf-8"))

        def drive(vx: float, vy: float, wz: float, duration_s: float, expected_mode: str, label: str) -> None:
            print(f"  [DRIVE] {label}: vx={vx:+.2f}, vy={vy:+.2f}, wz={wz:+.2f} ({duration_s:.1f}s)", flush=True)
            t0 = time.monotonic()
            seq = 0
            while time.monotonic() - t0 < duration_s:
                check_children(expect_falld=True)
                st = get_state()
                if st.get("state") != "walking" or st.get("locomotion_mode") != expected_mode:
                    raise AssertionError(
                        f"Robot left Walking({expected_mode}) during '{label}': {st}"
                    )
                seq += 1
                pub_vel.put(json.dumps({"vx": vx, "vy": vy, "wz": wz, "seq": seq}).encode("utf-8"))
                time.sleep(0.05)

        # Scenario 1: Initial IdleLimp + default Thing gait (flat palm q=0)
        wait_for(
            lambda s: s.get("state") == "idle_limp" and s.get("locomotion_mode") == "thing",
            timeout_s=20.0,
            label="Scenario 1: Boot IdleLimp (Thing default, flat palm)",
        )
        wait_falld_ready(0.0)
        time.sleep(0.5)

        # Scenario 2: Stand from flat palm -> Recovering(Thing) -> Walking(Thing)
        send_mode({"type": "stand"})
        wait_for(lambda s: s.get("state") == "recovering", timeout_s=4.0, label="Scenario 2a: Flat-palm Stand -> Recovering(Thing)")
        wait_for(
            lambda s: s.get("state") == "walking" and s.get("locomotion_mode") == "thing",
            timeout_s=10.0,
            label="Scenario 2b: Autonomous stand-up -> Walking(Thing)",
        )

        # Scenario 3: Thing omnidirectional + diagonal/3-axis omni driving
        drive(0.0, 0.10, 0.0, 2.0, "thing", "Thing Forward +Y")
        drive(0.0, 0.0, 0.0, 0.3, "thing", "Thing Neutral")
        drive(0.0, -0.08, 0.0, 1.5, "thing", "Thing Backward -Y")
        drive(0.0, 0.0, 0.0, 0.3, "thing", "Thing Neutral")
        drive(0.06, 0.07, 0.35, 2.0, "thing", "Thing 3-axis Omni Curve")
        drive(0.0, 0.0, 0.0, 0.5, "thing", "Thing Stop")

        # Scenario 4: Gait mode switch Thing -> Spider (verify intermediate Transitioning)
        send_mode({"type": "set_locomotion_mode", "mode": "spider"})
        wait_for(
            lambda s: s.get("state") == "transitioning" and s.get("locomotion_mode") == "spider",
            timeout_s=4.0,
            label="Scenario 4a: Mode switch Thing -> Transitioning(Spider)",
        )
        wait_for(
            lambda s: s.get("state") == "walking" and s.get("locomotion_mode") == "spider",
            timeout_s=5.0,
            label="Scenario 4b: Walking(Spider) active",
        )
        drive(0.0, 0.10, 0.0, 1.5, "spider", "Spider Forward +Y")
        drive(0.0, 0.0, 0.0, 0.3, "spider", "Spider Neutral")
        drive(0.08, 0.0, 0.0, 1.5, "spider", "Spider Crab +X")
        drive(0.0, 0.0, 0.0, 0.3, "spider", "Spider Neutral")
        drive(0.0, 0.0, 0.45, 1.5, "spider", "Spider Turn +Z")
        drive(0.0, 0.0, 0.0, 0.5, "spider", "Spider Stop")

        # Scenario 5: Gait mode switch Spider -> Crab
        send_mode({"type": "set_locomotion_mode", "mode": "crab"})
        wait_for(
            lambda s: s.get("state") == "transitioning" and s.get("locomotion_mode") == "crab",
            timeout_s=4.0,
            label="Scenario 5a: Mode switch Spider -> Transitioning(Crab)",
        )
        wait_for(
            lambda s: s.get("state") == "walking" and s.get("locomotion_mode") == "crab",
            timeout_s=5.0,
            label="Scenario 5b: Walking(Crab) active",
        )
        drive(0.10, 0.0, 0.0, 1.8, "crab", "Crab +X")
        drive(0.0, 0.0, 0.0, 0.3, "crab", "Crab Neutral")
        drive(-0.10, 0.0, 0.0, 1.8, "crab", "Crab -X")
        drive(0.0, 0.0, 0.0, 0.4, "crab", "Crab Stop")

        # Scenario 6: Gait mode switch Crab -> HermitCrab
        send_mode({"type": "set_locomotion_mode", "mode": "hermit_crab"})
        wait_for(
            lambda s: s.get("state") == "transitioning" and s.get("locomotion_mode") == "hermit_crab",
            timeout_s=4.0,
            label="Scenario 6a: Mode switch Crab -> Transitioning(HermitCrab)",
        )
        wait_for(
            lambda s: s.get("state") == "walking" and s.get("locomotion_mode") == "hermit_crab",
            timeout_s=10.0,
            label="Scenario 6b: Walking(HermitCrab) active",
        )
        drive(0.0, 0.0, 0.0, 0.4, "hermit_crab", "HermitCrab Settle")
        drive(0.0, 0.10, 0.0, 1.8, "hermit_crab", "HermitCrab Forward +Y")
        drive(0.0, 0.0, 0.0, 0.3, "hermit_crab", "HermitCrab Neutral")
        drive(0.0, 0.0, 0.40, 1.2, "hermit_crab", "HermitCrab Turn +Z")
        drive(0.0, 0.0, 0.0, 0.4, "hermit_crab", "HermitCrab Stop")

        # Scenario 7: Switch back to Thing -> Knock-over -> falld -> FallenLimp -> Recovering(Thing) -> Walking(Thing)
        send_mode({"type": "set_locomotion_mode", "mode": "thing"})
        wait_for(
            lambda s: s.get("state") == "walking" and s.get("locomotion_mode") == "thing",
            timeout_s=10.0,
            label="Scenario 7a: Switch back to Walking(Thing)",
        )
        print("[E2E] Scenario 7: Injecting knock-over disturbance in Thing mode...", flush=True)
        hist_before_fall = len(state_history)
        pub_disturb.put(json.dumps({"kind": "knock_over", "roll_deg": 82.0, "pitch_deg": 10.0}).encode("utf-8"))
        wait_for(
            lambda s: s.get("state") == "fallen_limp",
            timeout_s=4.0,
            label="Scenario 7b: falld detected fall -> FallenLimp",
        )
        wait_for(
            lambda s: s.get("state") == "walking" and s.get("locomotion_mode") == "thing",
            timeout_s=12.0,
            label="Scenario 7c: Auto-recovered back to Walking(Thing)",
        )
        with state_lock:
            seen_states = {st for st, _ in state_history[hist_before_fall:]}
        assert "fallen_limp" in seen_states and "recovering" in seen_states, (
            f"Expected fallen_limp + recovering in history, got {seen_states}"
        )

        # Scenario 8: E-Stop -> Fault latch -> Stand ignored -> ResetFault -> IdleLimp
        send_mode({"type": "e_stop"})
        wait_for(
            lambda s: s.get("state") == "fault" and s.get("fault") == "e_stop",
            timeout_s=3.0,
            label="Scenario 8a: E-Stop -> Fault(e_stop)",
        )
        send_mode({"type": "stand"})
        time.sleep(0.4)
        assert get_state().get("state") == "fault", "Fault state must ignore Stand!"
        send_mode({"type": "reset_fault"})
        wait_for(lambda s: s.get("state") == "idle_limp", timeout_s=3.0, label="Scenario 8b: ResetFault -> IdleLimp")

        # Scenario 9: Kill `thingdroid-falld` -> 0.5s Fail-Safe watchdog -> Fault(fall_detector_timeout)
        print("[E2E] Scenario 9: Killing thingdroid-falld to verify 0.5s Fail-Safe watchdog...", flush=True)
        falld.kill()
        falld = None
        wait_for(
            lambda s: s.get("state") == "fault" and s.get("fault") == "fall_detector_timeout",
            timeout_s=3.0,
            label="Scenario 9a: falld killed -> Fault(fall_detector_timeout)",
            expect_falld=False,
        )
        restart_t = time.monotonic()
        falld = ManagedProcess("falld", [str(falld_bin), "--socket", socket_path], env)
        wait_falld_ready(restart_t)
        send_mode({"type": "reset_fault"})
        wait_for(lambda s: s.get("state") == "idle_limp", timeout_s=3.0, label="Scenario 9b: falld restarted + ResetFault -> IdleLimp")

        # Scenario 10: Stand back up -> Walking(Thing) -> Manual Limp -> IdleLimp
        send_mode({"type": "stand"})
        wait_for(
            lambda s: s.get("state") == "walking" and s.get("locomotion_mode") == "thing",
            timeout_s=10.0,
            label="Scenario 10a: Stand back up to Walking(Thing)",
        )
        send_mode({"type": "limp"})
        wait_for(
            lambda s: s.get("state") == "idle_limp",
            timeout_s=3.0,
            label="Scenario 10b: Manual Limp from Walking -> IdleLimp",
        )

        sub_state.undeclare()
        sub_fall.undeclare()
        print("\n=== ALL 10 E2E SCENARIOS PASSED ===", flush=True)
    finally:
        if session is not None:
            session.close()
        if falld is not None:
            falld.kill()
        if sim_proc is not None:
            sim_proc.kill()
        if robotd is not None:
            robotd.kill()
        if ipcd is not None:
            ipcd.kill()
        for path in (socket_path, f"{socket_path}.lock"):
            if os.path.exists(path):
                os.remove(path)


if __name__ == "__main__":
    main()
