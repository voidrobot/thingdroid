# thingdroid

<p align="center">
  <img src="assets/thingdroid.jpeg" alt="ThingDroid" width="160" />
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Hardware-Allegro%20Hand%20V6%20(20--DOF)-1F2937?style=flat-square" alt="Allegro Hand V6" />
  <img src="https://img.shields.io/badge/Sim2Real-Zero--Shot-2F6F4E?style=flat-square" alt="Zero-Shot Sim2Real" />
  <img src="https://img.shields.io/badge/Control-50%20Hz%20%C2%B7%20No%20ROS-0F766E?style=flat-square" alt="50 Hz No ROS" />
  <img src="https://img.shields.io/badge/RL-mjlab%20%C2%B7%20PPO-3776AB?style=flat-square" alt="mjlab PPO" />
  <img src="https://img.shields.io/badge/Runtime-Rust%20%C2%B7%20ONNX-005CED?style=flat-square" alt="Rust ONNX" />
</p>

5-finger omnidirectional locomotion and autonomous fall recovery on an Allegro Hand. Trained via reference-guided RL in MuJoCo and deployed zero-shot to hardware.

Started as a side project for fun: I was developing firmware for the Allegro Hand V6 and needed an application to test it on.

| Simulation | Real-World |
| :---: | :---: |
| [![Simulation](assets/thumb_sim.jpg)](https://youtu.be/1dQzkrol9ag) | [![Real-World](assets/thumb_real.jpg)](https://youtu.be/lsx4_muodtw) |

## Locomotion Modes

Each mode pairs an omnidirectional locomotion policy with a matching fall-recovery policy and supports live mode switching.

- **`Thing`** (`Sim + Hardware`) — Inspired by the signature pose of Thing from *The Addams Family*.
- **`Crab`** (`Sim + Hardware`) — Modeled after a crab's wide lateral posture.
- **`Spider`** (`Sim only, WIP`) — Modeled after a spider's radial posture.
- **`HermitCrab`** (`Sim only, WIP`) — Modeled after a hermit crab's compact, arched posture.

## Packages

- [`thingdroid_rl`](thingdroid_rl/README.md) — Reference trajectory generation (DLS-IK + CEM), reference-guided PPO training (`mjlab` + `BAM`), and ONNX export.
- [`thingdroid_runtime`](thingdroid_runtime/README.md) — Rust 50 Hz control runtime over Zenoh IPC for MuJoCo simulation and physical Allegro Hand hardware.
