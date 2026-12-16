# Changelog

## [0.1.0] - 2026-12-16

First public release.

### Added

- Sensor model (`ifx_tactile_core`) for Isaac Sim 6.1.0 with the Newton physics backend: the pressure field and the
  contact forces on a sensor's hydroelastic pad every physics step, and their conversion into taxel counts, with
  creep, the controller's scans, noise and filtering.
- Contact forces that follow the pressure field.
- Test scene, USD authoring and sensor window (`ifx_tactile_kit`).
- Franka demo (`ifx_tactile_kit.franka`, `ifx_tactile_kit.franka_window`, `ifx_tactile_kit.franka_objects`): a
  Franka Panda with a sensor on each finger picks up an object at a set grip force and carries it back and forth.
- Precompiled for Linux x86_64 and aarch64 and Windows x64, and for GPUs of compute capability 8.6, 8.9, 12.0 and
  12.1.
