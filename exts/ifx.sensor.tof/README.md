# IFX ToF Sensor

Simulated Infineon indirect Time-of-Flight (iToF) cameras for NVIDIA Isaac Sim.
Add up to eight virtual cameras to a live scene and get depth, amplitude,
grayscale and per-frequency phase in real time. Each camera runs a full GPU
sensor model (optics, VCSEL illumination, photon and shot noise, dual-frequency
demodulation), including the extra ambient light cameras add to each other's
view.

The simulated camera is the OZT805 module with the Infineon IRS2976C sensor.
[KIT_IRS2976C_OZT805.md](KIT_IRS2976C_OZT805.md) summarises what the model reproduces and what it does
not.

## Requirements

- Linux with NVIDIA Isaac Sim 6.2 (other operating systems are untested). The sensor model is precompiled for its Warp version and
  does not load in another Isaac Sim release.
- An NVIDIA RTX GPU of the Ampere (RTX 30, A-series), Ada (RTX 40) or Blackwell
  (RTX 50, RTX PRO, DGX Spark) generation.
- No internet access is needed.

## Install

### Option 1: From the Infineon Extension Registry (Recommended)

1. Start Isaac Sim with RTX scene partitioning enabled (required for RTX render mode):

```bash
isaacsim --/renderer/scenePartitioning/enabled=true
# Or with the workstation launcher:
# isaac-sim.sh --/renderer/scenePartitioning/enabled=true
```

2. Open **Window -> Extensions**, click the **Hamburger Menu (☰)** (top-right of the left pane) -> **Settings**.
3. Scroll to **Extension Registries**, click **`+`**, and add:
   - **Name:** `ifx`
   - **URL:** `https://infineon.github.io/omniverse-extensions`
4. Clear the **`@feature`** filter chip in the search bar if active and search for `ifx.sensor.tof` (custom registries appear under the **NVIDIA** tab -> **Sample**, or **Third Party** depending on Isaac Sim version), click **Install**, and toggle **Enable**.

### Option 2: From a Standalone Archive (Offline)

1. Download `ifx.sensor.tof-<version>.zip` from [GitHub Releases](https://github.com/Infineon/omniverse-extensions/releases).
2. Either import it via **Window -> Extensions -> Hamburger Menu (☰) -> Import Extension**, or unzip it into `extensions/ifx.sensor.tof-<version>/` and launch Isaac Sim:

```bash
isaacsim --ext-folder <path to extensions> --enable ifx.sensor.tof \
    --/renderer/scenePartitioning/enabled=true
```

Alternatively, add the `extensions` folder under **Window -> Extensions -> Hamburger Menu (☰) -> Settings -> Extension Search Paths** and enable **IFX ToF Sensor** in the Extension Manager.

From the Isaac Sim App Selector, put the flags in *Extra Command Line
Arguments*. In a standalone Python script, append the
flag before creating the `SimulationApp`:

```python
import sys
sys.argv.append("--/renderer/scenePartitioning/enabled=true")
```

**RTX scene partitioning must be enabled at startup.** It is off by default and
cannot be switched on later; setting it at runtime crashes the renderer. RTX
mode needs it to separate each camera's own illumination from the ambient
light. Path-traced mode does not. Without it, the **IFX iToF Sensors** window
shows an orange warning, and pressing Play with an RTX camera logs an error
instead of producing wrong depth.

## Use

1. Open or create a stage with some geometry. The **IFX iToF Sensors** window
   opens docked to the left of the viewport; reopen it from the menu bar.
2. Press **Add Camera**. The rig appears under `/World/ToF/Camera_0` at the
   origin. Move and rotate it like any prim. With zero rotation it looks level
   along the horizon: along -Z on a Y-up stage, along +Y on a Z-up stage
   (Isaac Sim's default).
3. Press **Play** on the timeline. Cameras capture only while it plays.
4. Choose what to see with the two **AOV** drop-downs in *Output*: depth (iToF),
   depth (ground truth), amplitude, grayscale, phase per frequency, and in RTX
   mode the HDR composite and ambient frames.

**Remove Camera** deletes the selected rig. Opening or creating a scene removes
all cameras. Up to 8 cameras run at once.

### Settings

- **Use case** sets modulation frequencies, exposure and frame rate. New
  cameras start in `Long_Range_5FPS`: it covers the full 12.44 m, and its
  depth exposure is six times that of the 30 FPS modes, so its depth is much
  less noisy.

  | Use case | Modulation | Unambiguous range | Depth exposure | Frame rate |
  |---|---|---|---|---|
  | `Long_Range_30FPS` | 60.24 / 48.192 MHz | 12.44 m | 0.2 ms | 30 Hz |
  | `Long_Range_5FPS` (default) | 60.24 / 48.192 MHz | 12.44 m | 1.2 ms | 5 Hz |
  | `Mid_Range_30FPS` | 60.24 / 80.32 MHz | 7.47 m | 0.2 ms | 30 Hz |
  | `Mid_Range_5FPS` | 60.24 / 80.32 MHz | 7.47 m | 1.2 ms | 5 Hz |
  | `Short_Range_60FPS` | 48.192 MHz | 3.11 m | 0.2 ms | 60 Hz |

  `Short_Range_60FPS` uses one frequency, so targets beyond 3.11 m alias. The
  frame rate is the real camera's; the simulated camera still captures a frame
  on every rendered frame.
- **Supersample** renders 1, 2 or 4 pixels per sensor pixel per axis.
- **Render mode** switches between RTX (real time, one light path per pixel)
  and path tracing (slower, includes multi-path interference). Changing
  supersample or render mode re-creates the camera where it is, with its
  settings.
- **Post-Processing** is on by default and filters the *Depth (iToF)* preview
  (temporal smoothing, edge-preserving filter, invalid-pixel flags). Invalid
  pixels are drawn black. Filtered depth is z depth along the camera's optical
  axis, so a wall facing the camera reads one constant value. Untick **Enable**
  under *Post-Processing* to see the raw depth, the range along each pixel's
  ray.

In path-traced mode, reflectance comes from the bound `UsdPreviewSurface` or MDL
material. To set it explicitly, add a token attribute `ifx:tofMaterial` to a
prim with a preset name: `matte_white`, `matte_black`, `plaster`, `cardboard`,
`plastic_glossy`, `brushed_metal`, `polished_metal` or `mirror`. After editing
the scene, press **Rebuild scene**.

In RTX mode every camera lights the whole stage, so cameras see each other's
light as extra ambient light. Path-traced cameras do not.

## Scripting

```python
from ifx_sensor_tof import SensorManager

manager = SensorManager()
# metres; zero rotation looks along -Z (Y-up stage) or +Y (Z-up stage)
sensor = manager.add("Front", position=(0.0, 1.0, 0.0))
manager.enable_timeline_control()

# later, e.g. from an update callback:
sensor.synchronize()
depth = sensor.outputs()["DepthIToF"].numpy()   # metres, 480 x 640
```

Outputs are Warp arrays on the GPU; call `sensor.synchronize()` before reading
them on the host. A manager created in a script is separate from the window's.
`DepthIToF` is the raw range along each pixel's ray. For the filtered z depth
the window shows by default, call
`sensor.outputs_postprocessed(PostProcessParams())` (from `itof_core.postproc`),
which returns `(depth, valid)`. Scripted cameras also start in
`Long_Range_5FPS`; to switch, call
`manager.reconfigure(sensor.name, USE_CASES["Long_Range_30FPS"].apply(sensor.config))`
with `USE_CASES` imported from `ifx_sensor_tof`.

## Troubleshooting

| Symptom | Fix |
|---|---|
| Status "stopped", previews empty | Press **Play** |
| Depth is NaN everywhere while playing | The camera sees nothing; check where it faces (see [Use](#use), step 2) |
| Orange scene-partitioning warning, or an error when pressing Play | Restart Isaac Sim with `--/renderer/scenePartitioning/enabled=true`, or use path-traced mode |
| "no kernel binary for this GPU" or "built for Warp ..." | This package does not match your GPU or Isaac Sim release; request a matching build |
| "at most 8 sensors" | Remove a camera |
| Path-traced image ignores scene edits | Press **Rebuild scene** |
| Path-traced image is noisy | Raise *Samples/px* |
