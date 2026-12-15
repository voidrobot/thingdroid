# thingdroid_runtime

Control runtime for the Allegro Hand. Abstracts input devices, orchestrates locomotion and recovery policies through a 50 Hz FSM, and targets both simulation and physical hardware through a shared HAL.

```mermaid
flowchart LR
    subgraph Input["Input Abstraction"]
        dev["Xbox / Keyboard"] --> teleop["thingdroid-teleop"]
    end

    subgraph Core["Control Core (Zenoh IPC)"]
        teleop -->|"cmd_vel / mode"| fsm["thingdroid-robotd\n(50 Hz FSM)"]
        policies["8 ONNX Policies\n(4 Locomotion + 4 Recovery)"] <--> fsm
        falld["thingdroid-falld\n(Fall Watchdog)"] -->|"fall status"| fsm
        fsm -->|"sensors"| falld
    end

    subgraph HAL["Hardware Abstraction"]
        fsm <--> hal["RobotHal"]
        hal <--> sim["SimHal\n(MuJoCo)"]
        hal <--> real["RealHandHal\n(Allegro Hand V6)"]
    end
```

## Build

Run all commands below from the `thingdroid/` repository root. Sync `thingdroid_rl` first (provides `libonnxruntime.so` for `thingdroid-robotd` and MuJoCo for simulation), or set `ORT_DYLIB_PATH`:

```bash
uv sync --project thingdroid_rl
cargo build --manifest-path thingdroid_runtime/Cargo.toml --workspace --bins
```

## Run (Simulation)

Start each process in its own terminal:

```bash
# Zenoh UDS + Shared Memory router
thingdroid_runtime/target/debug/thingdroid-ipcd

# 50 Hz FSM + ONNX controller
thingdroid_runtime/target/debug/thingdroid-robotd \
  --backend sim --config thingdroid_runtime/config/default.toml

# MuJoCo simulator
uv run --project thingdroid_rl --with eclipse-zenoh \
  python thingdroid_runtime/sim/mujoco_sim_node.py

# Fall detector
thingdroid_runtime/target/debug/thingdroid-falld

# Teleop (auto-selects Xbox 360 Wireless Receiver if present, else keyboard)
thingdroid_runtime/target/debug/thingdroid-teleop
```

## Run (Hardware)

Requires `ah_v6_core` at build time.

```bash
# Passive check: encoders, BNO055 IMU, and UDP RTT (`passive`, `imu`, `jog`, `sysid`, `imu-log`)
thingdroid_runtime/target/debug/thingdroid-hal-check passive \
  --config thingdroid_runtime/config/default.toml

# Controller on physical hardware (with ipcd, falld, teleop running)
thingdroid_runtime/target/debug/thingdroid-robotd \
  --backend real --config thingdroid_runtime/config/default.toml
```

## Controls

| Action | Xbox Controller | Keyboard |
| :--- | :--- | :--- |
| Velocity (`vx, vy`) | Left stick | `W/S` (`±Y`), `A/D` (`±X`) |
| Yaw (`wz`) | Right stick X | `Q/E` (`±Z`), `Space` (stop) |
| Stand | `D-Pad Up` | `Enter` |
| Mode | `A` Thing / `B` Spider / `X` Crab / `Y` HermitCrab | `1` HermitCrab / `2` Spider / `3` Crab / `4` Thing |
| Recover / Limp | `D-Pad Left` / `D-Pad Down` | `R` / `L` |
| E-Stop / ResetFault | `LB + RB` / `Start` | `Esc` / `Backspace` |


