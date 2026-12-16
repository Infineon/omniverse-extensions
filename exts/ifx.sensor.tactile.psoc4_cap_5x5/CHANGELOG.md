# Changelog

## [0.1.0] - 2026-12-16

First public release.

### Added

- The Infineon PSOC4-Cap-5x5 fingertip tactile sensor for Isaac Sim 6.1.0 (Newton): its asset with a hydroelastic
  sensing face, 5 x 5 taxels and readout, and a window (IFX > Infineon PSOC4-Cap-5x5) with a test scene, the pressure
  map, contact forces and taxel counts.
- Franka demo (IFX > Franka Demo (Infineon PSOC4-Cap-5x5)): a Franka Panda with a sensor on each finger picks up an
  object at a set grip force and carries it back and forth. Depends on Isaac Sim's robot motion extensions.
- Python API to add the sensor to a scene or mount it on a robot link, and to read it every physics step.
