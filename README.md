# Infineon Omniverse Extensions

Physics-accurate digital twins of Infineon sensors and actuators for **NVIDIA Isaac Sim** and **Omniverse Kit**.

Drop Infineon hardware models directly into your robotics and physical-AI simulations — each extension is self-contained with its runtime assets, precompiled native/GPU models, and an interactive example scene to get you started in minutes.

---

## Available Extensions

> **Note:** Platform, GPU, physics backend (PhysX vs. Newton), and Isaac Sim version requirements vary per extension. Click an extension below to view its requirements and usage guide.

| Extension | Category | Isaac Sim / Backend | Overview |
|-----------|----------|---------------------|----------|
| [`ifx.sensor.tof`](exts/ifx.sensor.tof/README.md) | Simulation | 6.2 / RTX & Path-traced | GPU-simulated indirect Time-of-Flight (iToF) cameras (OZT805 / IRS2976C) with depth, amplitude, grayscale, and phase outputs |
| [`ifx.sensor.tactile.psoc4_cap_5x5`](exts/ifx.sensor.tactile.psoc4_cap_5x5/README.md) | Simulation | 6.1 / Newton | Infineon PSOC4-Cap-5x5 fingertip tactile sensor: pressure map, contact forces and 5 x 5 taxel counts from hydroelastic contact, with a Franka grasp demo |
| [`ifx.sensor.tactile.core`](exts/ifx.sensor.tactile.core/README.md) | Simulation | 6.1 / Newton | Tactile sensor model, test scene and window used by the PSOC4-Cap-5x5 extension |

---

## Quick Start

### 1. Install from the Extension Registry (Recommended)

No repository clone required — add the Infineon registry once and install or update extensions directly inside Isaac Sim.

**Via Isaac Sim GUI:**
1. Open **Window -> Extensions**, click the **Hamburger Menu (☰)** (top-right of the left pane) -> **Settings**.
2. Scroll to **Extension Registries**, click **`+`**, and add a new registry:
   - **Name:** `ifx`
   - **URL:** `https://infineon.github.io/omniverse-extensions` *(enter this exact URL, without `/v2`)*
3. Clear the **`@feature`** filter chip in the search bar if active and search for `ifx` *(custom registries appear under the **NVIDIA** tab → **Sample**, or **Third Party** depending on Isaac Sim version; wait for `Registry Synced` in the bottom-left, or click **☰ -> Resync Registry**)*.
4. Click **Install** and toggle **Enable** on the extension you want to use.

**Via CLI (Isaac Sim `>= 6.0.0`):**
```bash
isaacsim --enable <extension-id> \
  --/persistent/exts/omni.kit.registry.nucleus/userRegistries/0/name=ifx \
  --/persistent/exts/omni.kit.registry.nucleus/userRegistries/0/url="https://infineon.github.io/omniverse-extensions"
# Or with the standalone/workstation launcher:
# ./isaac-sim.sh ...    (Linux)
# isaac-sim.bat ...     (Windows)
```

*(For persistent headless/container setups without touching GUI user registries, append the entry in `${shared_documents}/user.toml` under `[exts."omni.kit.registry.nucleus".registries]` using `"++" = [{ name = "ifx", url = "https://infineon.github.io/omniverse-extensions" }]`.)*

### 2. Offline / Standalone Archive (GitHub Releases)

For air-gapped or firewalled setups, download `<extension-id>-<version>.zip` from [GitHub Releases](https://github.com/Infineon/omniverse-extensions/releases):
- **Interactive GUI:** Open **Window -> Extensions -> Hamburger Menu (☰) -> Import Extension** and select the downloaded archive.
- **CLI / Standalone Python (`SimulationApp`):** Unzip into `<exts-dir>/<extension-id>-<version>/` and pass `--ext-folder <exts-dir>`.

### 3. Local Clone (`--ext-folder`)

```bash
git clone https://github.com/Infineon/omniverse-extensions.git
isaacsim --ext-folder /path/to/omniverse-extensions/exts --enable <extension-id>
```

---

## Support & Feedback

Found a bug, missing feature, or have a question about a model? Open an issue on [GitHub Issues](https://github.com/Infineon/omniverse-extensions/issues) and include:
- Extension ID and version
- NVIDIA Isaac Sim version
- OS and GPU model / driver version

## License

This software is provided under the **Infineon End User License Agreement** — see [LICENSE](LICENSE) for full terms. Individual extensions may include additional third-party notices in their `THIRD_PARTY_NOTICES.md`.
