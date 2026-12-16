# OZT805 iToF Camera (Infineon IRS2976C)

Simulation model of the OFilm OZT805 camera module with the Infineon IRS2976C
iToF sensor: 640 × 480 px, FOV 63.5° × 49.8°, 940 nm VCSEL, dual-frequency
modulation. Calibrated on and validated against a real OZT805.

| | |
|---|---|
| **Validation range** | Indoor, static scenes, 0.3–5 m. Noise and amplitude within ±10 % up to 2 m; unwrapping behaviour matches up to 5 m |
| **Operating range** | `Long_Range_5FPS`: up to 3 m raw, about 5 m with post-processing |
| **Render modes** | `rtx`: real time, no MPI. `transient`: path traced with MPI, offline |
| **Outputs** | Radial depth, amplitude, grayscale, phase per frequency; optional post-processed z depth with validity mask |

## Supported

| Function | Remark |
|---|---|
| Unambiguity range | Distance wrapping for high-reflectance objects; unwrapping errors slightly more frequent than on the camera |
| Post-processing artefacts and improvements | |
| Sensor noise | Shot and read noise, within ±10 % |
| Background light noise | `rtx` only |
| Active light noise | Within ±10 % |
| Light source optical power and distribution | Within ±10 % |
| Lens distortion | |
| Object corner effects (flying pixels) | |
| ADC quantization | |
| Exposure time / use case variation | |
| Saturation effects | Clipping at ADC full scale, flagged invalid by post-processing |
| Auto-exposure | Saturation prevention like the camera; off by default (`ToFSensorConfig(auto_exposure=True)`) |
| Auto-correlation function approximation | |

## Unsupported

| Function | Remark |
|---|---|
| Multi-path interference (MPI) | Not supported by the NVIDIA RTX renderer (rounded-corner iToF effect); approximated offline in `transient` mode only |
| Motion artefacts | Processing time limitation |
| HDR frames | Increased motion artefacts |
| Spot illumination and processing | Long-range SLAM applications and increased background light robustness |
| Multi-camera interference | Only the incoherent part is approximated, as extra ambient light in `rtx` |
| Temperature effects | |
| Lifetime effects | |

Material reflectance uses visible-band albedo as a 940 nm proxy. Transparent
objects and sunlight are not validated.
