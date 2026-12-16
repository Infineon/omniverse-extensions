# Copyright(c) 2026, Infineon Technologies AG, or an affiliate of Infineon Technologies AG. All rights reserved.
# SPDX-License-Identifier: LicenseRef-InfineonProprietary

"""Taxel layout and readout of the Infineon PSOC4-Cap-5x5 fingertip sensor.

This module needs only ``ifx_tactile_core``, not Kit.
"""

from __future__ import annotations

from ifx_tactile_core import CapacitiveReadout, Creep, TaxelLayout

LAYOUT = TaxelLayout(
    rows=5,
    cols=5,
    pitch=(2.5e-3, 2.5e-3),
    cell_size=(2.5e-3, 2.5e-3),
    center=(0.0, 0.0),
    depth=0.73e-3,
)
"""Taxels in the sensor frame (PCB centre, Z out of the sensing face): the 5 x 5 crossings of the interleaved row and
column electrodes on a 2.5 mm pitch, each taking the whole cell around its crossing. ``depth`` sets how far a load
spreads to the neighbouring taxels."""

READOUT = CapacitiveReadout(
    # The 2 mm neoprene between the electrodes and the cloth is the dielectric.
    dielectric_thickness=2.0e-3,
    relative_permittivity=5.0,
    dielectric_modulus=1.0e6,
    # Puts the idle counts near the middle of the 16-bit range.
    counts_per_farad=2.0e17,
    max_strain=0.5,
    # Foamed rubber: about 1% more signal, settled within two minutes.
    creep=(Creep(0.01, 40.0),),
    full_scale=65535,
    # Raw (unfiltered) readout noise [counts, 1 sigma].
    noise=10.0,
    scan_rate=100.0,
    filter_coefficient=0.25,
)
"""Readout of the sensor: the neoprene as the dielectric, creep, the controller's scans, noise and filter. The counts
stay inside the 16-bit range (about 27 700 unloaded)."""
