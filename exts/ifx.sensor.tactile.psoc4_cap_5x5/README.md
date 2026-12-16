# Infineon PSOC4-Cap-5x5

Simulated Infineon PSOC4-Cap-5x5 fingertip tactile sensor for NVIDIA Isaac Sim. Every physics step it gives the
pressure map on the sensing face, the normal and shear forces, and the counts of its 5 x 5 capacitive taxels. Press
objects onto it in a test scene, or mount it on a robot, as in the included Franka demo.

![The sensor's model, exploded, and what the digital twin simulates](data/preview.png)

## Requirements

- NVIDIA Isaac Sim 6.1.0 with the Newton physics backend, on Linux (x86_64 or aarch64) or Windows (x64). PhysX is not supported.
- An NVIDIA RTX GPU (Ampere RTX, Ada, Blackwell RTX or GB10) with at least 10 GB of memory, and 32 GB of RAM.
- Full requirements are in the README of `ifx.sensor.tactile.core`, which is installed with this extension.

## Install

In **Window > Extensions**, install and enable **Infineon PSOC4-Cap-5x5**.

From release archives: unzip `ifx.sensor.tactile.psoc4_cap_5x5` and `ifx.sensor.tactile.core` into folders named
`<extension>-<version>` under one `extensions` folder, then:

```bash
isaac-sim.sh --ext-folder <path to extensions> --enable ifx.sensor.tactile.psoc4_cap_5x5
```

## Test scene

Open **IFX > Infineon PSOC4-Cap-5x5** and click *Load*, then *Start*. Add simple shapes or nuts and bolts onto the
sensor, push or shear them, and watch the pressure map, the forces and the taxel counts. The maps and the full frame
can be exported (PNG, `.npz`).

![An M4 nut on the sensor](data/readme/scene.png)

## Sensor

- 5 x 5 taxels on a 2.5 mm pitch under a 14.9 x 14.9 mm sensing pad (neoprene under a metallized cloth).
- Frame: origin at the PCB centre, Z out of the sensing face, Y along the case away from the cables.
- Each taxel reports counts that grow with the load above it; the readout includes creep, a 100 Hz scan, noise and
  filtering. Counts are reported raw and filtered; "diff counts" are counts minus the unloaded value.

Four objects pushed into the pad with 0.6 N: pressure (top) and taxel diff counts (bottom).

![Pressure maps and taxel counts of a sphere, a cube, a capsule and an M4 nut](data/readme/shapes.png)

## Franka demo

**IFX > Franka Demo (Infineon PSOC4-Cap-5x5)**: a Franka Panda with a sensor on each finger grips an object at a set
force, lifts it and sets it down, back and forth. The window shows both sensors and the grip force.

![The Franka's gripper with a sensor on each finger, holding two objects](data/readme/franka_grasp.png)

## Python API

```python
from ifx_tactile_core import HydroelasticTactileSensor, TactileGrid, install
from ifx_sensor_tactile_psoc4_cap_5x5 import PROFILE, SENSOR_ASSET_PATH, add_sensor, mount_sensor, pad_path

add_sensor(stage, "/World/Sensor", str(SENSOR_ASSET_PATH))  # or mount_sensor(...) under a robot link
pad = pad_path("/World/Sensor")

# Once the simulation is playing:
grid = TactileGrid.from_pad_points(pad_points, cell_size=1.0e-4)
sensor = HydroelasticTactileSensor(
    newton_model, [pad_shape_index], grid, taxels=PROFILE.taxels, readout=PROFILE.readout
)

# Every physics step:
install(newton_stage)
sensor.update(newton_stage.state_0, newton_stage.contacts, contact_surface, dt)
frame = sensor.read()  # pressure map, forces, contact area, center of pressure, taxel counts
counts = sensor.read_filtered_counts()  # (sensors, 5, 5)
```

`contact_surface` is Newton's hydroelastic contact surface
(`collision_pipeline.narrow_phase.hydroelastic_sdf.get_contact_surface()`, enabled with
`HydroelasticConfig(output_contact_surface=True)`). The Franka demo can also be scripted: `ifx_tactile_kit.franka`.

## Settings

Under `/exts/ifx.sensor.tactile.psoc4_cap_5x5`, for example `previewMaxCounts` (taxel color scale), `tactileCellSize`
(pressure map resolution) and the test objects' size, mass and friction; see `config/extension.toml`.

## Limitations

- Newton only; the sensor gives no output under PhysX.
- Taxels sense normal load only; shear is reported as the total force on the pad.
- The simulation runs below real time.

## License

Infineon End User License Agreement (revision J), in `LICENSE`. The contact model adapted from Newton is
third-party software under the Apache License 2.0; its notice is in `THIRD_PARTY_NOTICES.md`.
