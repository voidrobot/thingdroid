# ThingDroid

<p align="center">
  <img src="assets/thingdroid.jpeg" alt="ThingDroid" width="300" />
</p>

Autonomous 5-finger locomotion and fall recovery on an Allegro Hand, inspired by Thing from *The Addams Family*. Policies are trained in MuJoCo (`mjlab` + `BAM`) and deployed zero-shot to physical hardware through a Rust 50 Hz runtime.

## Demos

| Real-World (#1) | Real-World (#2) | Simulation |
| :---: | :---: | :---: |
| [![Real-World #1](https://img.youtube.com/vi/olhqNwK3A5k/hqdefault.jpg)](https://youtu.be/olhqNwK3A5k) | [![Real-World #2](https://img.youtube.com/vi/lsx4_muodtw/hqdefault.jpg)](https://youtu.be/lsx4_muodtw) | [![Simulation](https://img.youtube.com/vi/1dQzkrol9ag/hqdefault.jpg)](https://youtu.be/1dQzkrol9ag) |

## Gait Modes

| Mode | Description | Status |
| :--- | :--- | :--- |
| `Thing` | Upright arch omnidirectional locomotion & fall recovery | Simulation + Real Hardware |
| `Crab` | Wide lateral-open omnidirectional locomotion & fall recovery | Simulation + Real Hardware |
| `Spider` | Radial symmetric omnidirectional locomotion & fall recovery | Simulation only (WIP) |
| `HermitCrab` | Narrow high-arch omnidirectional locomotion & fall recovery | Simulation only (WIP) |

## Packages

- [`thingdroid_rl`](thingdroid_rl/README.md) — Reference trajectory generation (DLS-IK + CEM), reference-guided PPO training (`mjlab` + `BAM`), and ONNX export.
- [`thingdroid_runtime`](thingdroid_runtime/README.md) — Rust 50 Hz control runtime over Zenoh IPC for MuJoCo simulation and physical Allegro Hand hardware.
