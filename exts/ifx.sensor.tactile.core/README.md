# IFX Tactile Sensor Core

The base of the Infineon tactile sensor simulation for NVIDIA Isaac Sim with the Newton physics backend: the sensor
model (`ifx_tactile_core`), the test scene, the sensor window and the Franka demo (`ifx_tactile_kit`). It is enabled
automatically with an Infineon tactile sensor extension and has no window of its own.

## Requirements

| | |
|---|---|
| Isaac Sim | 6.1.0, with the Newton physics backend (`isaacsim.physics.newton`); use its bundled Python packages unchanged |
| Operating system | Linux x86_64 or aarch64 (Ubuntu 22.04 or 24.04), Windows x64 |
| GPU | NVIDIA RTX with at least 10 GB of memory: Ampere RTX (GeForce RTX 30, RTX A-series), Ada (GeForce RTX 40, RTX Ada, L40), Blackwell RTX (GeForce RTX 50, RTX PRO Blackwell) or GB10 |
| Driver | NVIDIA 535.161 or newer |
| Memory | 32 GB of RAM |

Other GPUs, such as A100, H100, B200 or Turing, are not supported. With another Isaac Sim release the sensor model
does not load and names the version it needs.

Tested on Isaac Sim 6.1.0, Ubuntu 24.04.5, GeForce RTX 5080 (16 GB), driver 595.99.02, 32 GB of RAM.

No network is needed at run time, except for the test scene's nuts and bolts and the Franka, which load from the
Isaac Sim assets root. Isaac Sim's first start compiles shaders and can take several minutes.

## License

Infineon End User License Agreement (revision J), in `LICENSE`. The contact model adapted from Newton is
third-party software under the Apache License 2.0; its notice is in `THIRD_PARTY_NOTICES.md`.
