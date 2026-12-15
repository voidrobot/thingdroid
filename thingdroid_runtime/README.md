# thingdroid_runtime

Rust 50 Hz control runtime for the Allegro Hand V6 Force right hand (`20 DOF`). Uses Zenoh IPC without ROS and runs the same control loop over MuJoCo (`SimHal`) and physical hardware (`RealHandHal`, `ah_v6_core` UDP `300 Hz`, `OpMode 5` PD).

## Build

Run from the workspace root.

```bash
cargo build --manifest-path thingdroid/thingdroid_runtime/Cargo.toml --workspace --bins
```

## Run (Simulation)

Start each process in its own terminal:

```bash
# Zenoh UDS + Shared Memory router
thingdroid/thingdroid_runtime/target/debug/thingdroid-ipcd

# 50 Hz FSM + ONNX controller
thingdroid/thingdroid_runtime/target/debug/thingdroid-robotd \
  --backend sim --config thingdroid/thingdroid_runtime/config/default.toml

# MuJoCo simulator
uv run --project thingdroid/thingdroid_rl --with eclipse-zenoh \
  python thingdroid/thingdroid_runtime/sim/mujoco_sim_node.py

# Fall detector
thingdroid/thingdroid_runtime/target/debug/thingdroid-falld

# Teleop (auto-selects Xbox 360 Wireless Receiver if present, else keyboard)
thingdroid/thingdroid_runtime/target/debug/thingdroid-teleop
```

## Run (Hardware)

Requires `ah_v6_core` at build time (`#[cfg(has_ah_v6_core)]`).

```bash
# Passive check: encoders, BNO055 IMU, and UDP RTT (`passive`, `imu`, `jog`, `sysid`, `imu-log`)
thingdroid/thingdroid_runtime/target/debug/thingdroid-hal-check passive \
  --config thingdroid/thingdroid_runtime/config/default.toml

# Controller on physical hardware (with ipcd, falld, teleop running)
thingdroid/thingdroid_runtime/target/debug/thingdroid-robotd \
  --backend real --config thingdroid/thingdroid_runtime/config/default.toml
```

## Controls

| Action | Xbox | Keyboard |
| :--- | :--- | :--- |
| Velocity (`vx, vy`) | Left stick | `W/S` (`±Y`), `A/D` (`±X`) |
| Yaw (`wz`) | Right stick X | `Q/E` (`±Z`), `Space` (stop) |
| Stand | `D-Pad Up` | `Enter` |
| Mode | `A` Thing / `B` Spider / `X` Crab / `Y` HermitCrab | `1` HermitCrab / `2` Spider / `3` Crab / `4` Thing |
| Recover / Limp | `D-Pad Left` / `D-Pad Down` | `R` / `L` |
| E-Stop / ResetFault | `LB + RB` / `Start` | `Esc` / `Backspace` |

## Runtime Behavior

- **Nodes**: `thingdroid-ipcd` (Zenoh router), `thingdroid-robotd` (50 Hz FSM + ONNX `ort`), `thingdroid-falld` (fall/landing detector), `thingdroid-teleop` (Xbox `gilrs` / keyboard `crossterm`).
- **FSM (`thingdroid-control/src/fsm.rs`)**: `IdleLimp`, `StandingUp`, `Walking`, `Transitioning`, `FallenLimp`, `Recovering`, `Fault`. Boots in `IdleLimp` (`q = 0`, palm flat) with default mode `Thing` and all 8 ONNX policies preloaded.
- **Safety**: Enters `Fault` (torque off) on `0.5 s` `td/safety/fall` timeout, `EStop`, HAL error, or `NaN`. Clears only via `ResetFault`.

## Tests & E2E

```bash
cargo fmt --manifest-path thingdroid/thingdroid_runtime/Cargo.toml --all -- --check
cargo clippy --manifest-path thingdroid/thingdroid_runtime/Cargo.toml --workspace --all-targets -- -D warnings
cargo test --manifest-path thingdroid/thingdroid_runtime/Cargo.toml --workspace

# MuJoCo E2E (add --headless for CI/SSH)
uv run --project thingdroid/thingdroid_rl --with eclipse-zenoh \
  python thingdroid/thingdroid_runtime/sim/e2e_scenario_test.py --headless
```
