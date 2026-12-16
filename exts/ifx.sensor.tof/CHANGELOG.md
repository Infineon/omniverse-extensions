# Changelog

## [0.1.0] - 2026-12-16

First public release.

### Added

- Simulated Infineon indirect Time-of-Flight (iToF) cameras (OZT805 / IRS2976C) for NVIDIA Isaac Sim 6.2 (Warp 1.17): add up to 8 cameras to a live scene from the **IFX iToF Sensors** window or through the `SensorManager` Python API.
- Full GPU sensor model with optics, VCSEL illumination (`.ies` profile), photon and shot noise, dual-frequency demodulation, and camera-matched `640 × 240` row-binned readout upscaling (`row_binning=True` by default), precompiled for Ampere, Ada, and Blackwell RTX GPUs (compute capabilities 8.6, 8.9, 12.0, 12.1).
- Two render modes: real-time **RTX** mode (with per-camera illumination separated from ambient light via scene partitioning) and offline **path-traced transient** mode with multipath interference.
- Five reference camera use cases (`Long_Range_5FPS` default, `Long_Range_30FPS`, `Mid_Range_5FPS`, `Mid_Range_30FPS`, `Short_Range_60FPS`) and optional camera-matched auto-exposure (`ToFSensorConfig(auto_exposure=True)`).
- Outputs: depth (iToF), depth (ground truth), amplitude, grayscale, per-frequency phase, and in RTX mode the HDR composite and ambient frames.
- Enabled-by-default depth post-processing (temporal smoothing, edge-preserving filter, z-depth projection, invalid-pixel flags) and live preview window with dual AOV selectors.
- Camera housing asset (`camera_housing.usdz`), validation summary (`KIT_IRS2976C_OZT805.md`), and opt-in crash tracing (`IFX_ITOF_TRACE=1`).
