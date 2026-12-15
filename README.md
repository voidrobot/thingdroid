# ThingDroid

<p align="center">
  <img src="assets/thingdroid.jpeg" alt="ThingDroid" width="280" />
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.12-3776AB?style=flat-square&logo=python&logoColor=white" alt="Python 3.12" />
  <img src="https://img.shields.io/badge/Rust-2024-000000?style=flat-square&logo=rust&logoColor=white" alt="Rust 2024" />
  <img src="https://img.shields.io/badge/Sim-MuJoCo%20%2F%20mjlab-2F6F4E?style=flat-square" alt="MuJoCo / mjlab" />
  <img src="https://img.shields.io/badge/Inference-ONNX%20Runtime-005CED?style=flat-square&logo=onnx&logoColor=white" alt="ONNX Runtime" />
  <img src="https://img.shields.io/badge/IPC-Zenoh-4B5563?style=flat-square" alt="Zenoh" />
</p>

5-finger omnidirectional locomotion and autonomous fall recovery on an Allegro Hand. Trained via reference-guided RL in MuJoCo and deployed zero-shot to hardware with a 50 Hz Rust runtime.

| Simulation | Real-World |
| :---: | :---: |
| [![Simulation](https://img.youtube.com/vi/1dQzkrol9ag/hqdefault.jpg)](https://youtu.be/1dQzkrol9ag) | [![Real-World](https://img.youtube.com/vi/lsx4_muodtw/hqdefault.jpg)](https://youtu.be/lsx4_muodtw) |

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
