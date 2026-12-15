# ThingDroid Runtime (`thingdroid_runtime`)

Rust 50 Hz control runtime for the Allegro Hand V6 Force right hand (`20 DOF`). Uses Zenoh IPC (no ROS) and a `RobotHal` abstraction to run the same control loop against MuJoCo (`SimHal`) and physical hardware (`RealHandHal`, `ah_v6_core` UDP `300 Hz`, `OpMode 5` PD).

## Architecture

```text
thingdroid-ipcd (Zenoh UDS + Shared Memory router daemon)
   ▲
   ├── thingdroid-teleop (Xbox gilrs / Keyboard crossterm) ──► td/cmd/vel, td/cmd/mode
   ├── thingdroid-falld  (Fall & landing detector)         ◄── td/sensors (50 Hz) / ──► td/safety/fall
   └── thingdroid-robotd (50 Hz FSM + ONNX ort, OpMode 5 PD kp=250/320 kd=950 0.80A)
          └── RobotHal ──► SimHal (HalHello/HalStep RPC) ──► sim/mujoco_sim_node.py (MuJoCo + xc330_in_situ.json)
                       └── RealHandHal (ah_v6_core UDP 300 Hz, #[cfg(has_ah_v6_core)])
```

- **Startup State**: Boots in `IdleLimp` with fingers extended (`q = 0`) and palm flat on the ground. Default locomotion mode is `Thing`. Preloads all 8 ONNX policies (4 locomotion + 4 recovery).
- **FSM (`thingdroid-control/src/fsm.rs`)**: Manages 7 states: `IdleLimp`, `StandingUp`, `Walking`, `Transitioning`, `FallenLimp`, `Recovering`, and `Fault`.
- **Fail-Safe Watchdog**: Enters `Fault` (torque off) if `td/safety/fall` times out (`0.5 s`), or on `EStop`, HAL error, or `NaN`. Clears only via explicit `ResetFault`.

## Build & Test

Run from the workspace root:

```bash
cargo fmt --manifest-path thingdroid/thingdroid_runtime/Cargo.toml --all -- --check
cargo clippy --manifest-path thingdroid/thingdroid_runtime/Cargo.toml --workspace --all-targets -- -D warnings
cargo test --manifest-path thingdroid/thingdroid_runtime/Cargo.toml --workspace
cargo build --manifest-path thingdroid/thingdroid_runtime/Cargo.toml --workspace --bins
```

## Simulation Mode

```bash
# Terminal 0: Zenoh UDS + Shared Memory router
thingdroid/thingdroid_runtime/target/debug/thingdroid-ipcd

# Terminal 1: 50 Hz FSM + ONNX controller
thingdroid/thingdroid_runtime/target/debug/thingdroid-robotd \
  --backend sim --config thingdroid/thingdroid_runtime/config/default.toml

# Terminal 2: MuJoCo simulator node (GUI)
uv run --project thingdroid/thingdroid_rl --with eclipse-zenoh \
  python thingdroid/thingdroid_runtime/sim/mujoco_sim_node.py

# Terminal 3: Fall detector
thingdroid/thingdroid_runtime/target/debug/thingdroid-falld

# Terminal 4: Teleop (auto-selects Xbox if Xbox 360 Wireless Receiver is present, else keyboard)
thingdroid/thingdroid_runtime/target/debug/thingdroid-teleop
```

## Real Hardware Mode

Requires the `ah_v6_core` SDK at build time (`#[cfg(has_ah_v6_core)]`). Verify hardware before running `thingdroid-robotd --backend real`:

```bash
# Torque-off check for 20-DOF encoders, BNO055 IMU, and UDP RTT (`passive`, `imu`, `jog`, `sysid`, `imu-log`)
thingdroid/thingdroid_runtime/target/debug/thingdroid-hal-check passive \
  --config thingdroid/thingdroid_runtime/config/default.toml

# Run controller on physical hardware (with ipcd, falld, teleop active)
thingdroid/thingdroid_runtime/target/debug/thingdroid-robotd \
  --backend real --config thingdroid/thingdroid_runtime/config/default.toml
```

## Teleoperation Keymap

| Action | Xbox Controller | Keyboard |
| :--- | :--- | :--- |
| Linear velocity (`vx, vy`) | Left stick | `W/S` (`±Y`), `A/D` (`±X`) |
| Yaw rate (`wz`) | Right stick X | `Q/E` (`±Z`), `Space` (stop) |
| Stand | `D-Pad Up` | `Enter` |
| Switch mode | `A` (Thing) / `B` (Spider) / `X` (Crab) / `Y` (HermitCrab) | `1` (HermitCrab) / `2` (Spider) / `3` (Crab) / `4` (Thing) |
| Recover / Limp | `D-Pad Left` / `D-Pad Down` | `R` / `L` |
| E-Stop / ResetFault | `LB + RB` / `Start` | `Esc` / `Backspace` |

## E2E Verification

```bash
# With GUI
uv run --project thingdroid/thingdroid_rl --with eclipse-zenoh \
  python thingdroid/thingdroid_runtime/sim/e2e_scenario_test.py

# Headless (CI / SSH)
uv run --project thingdroid/thingdroid_rl --with eclipse-zenoh \
  python thingdroid/thingdroid_runtime/sim/e2e_scenario_test.py --headless
```
