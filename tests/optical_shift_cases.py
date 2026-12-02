"""A silicon-like core in oxide with a sheet below it, and its rises.

The optical window of the thermo-optic shift and of the route phase on a
cross-section: a core (a `gfem.MaterialField`, so its permittivity may be
traced per element) in a cladding, and a sheet conductor under the core whose
per-face fill moves the mode. The section's rise is the steady one of a core
heater on a fixed-temperature bottom; the route phase reads the rise of a small
3D block heated evenly and sunk on its face x = 0.
"""

from pathlib import Path

import numpy as np
import scipy.constants
import thermal_cases as tc

import gfem

FREQUENCY = 1.934e14
CORE_EPS = 12.1
DN_CORE = 1.86e-4
#: The route through the block, in the window's coordinates (m).
ROUTE = {"r": np.array([[2.0, 0.5, 1.5], [2.0, 2.5, 1.5]]) * 1e-6}
#: The sheet: a copper-like conductor 0.3 um under the core.
SHEET = (5.8e7, 1e-7)


def build(directory: Path) -> dict:
    """The window mesh, the section's rise and the block's, in ``directory``."""
    rects = [
        (-1.25, -0.6, 1.25, -0.3, "clad", None),
        (-1.25, -0.3, 1.25, 0.82, "clad", None),
        (-0.25, 0.0, 0.25, 0.22, "core", 0.05),
    ]
    edges = [
        (lambda p: abs(p[1] + 0.6) < 1e-9, "bottom"),
        (lambda p: abs(p[1] + 0.3) < 1e-9, "sheet"),
    ]
    mesh = tc.section(directory / "window.msh", rects, 0.3, edges)
    thermal = gfem.Model(
        mesh,
        materials={
            "clad": gfem.Material(thermal_conductivity=1.38),
            "core": gfem.Material(thermal_conductivity=90.0),
        },
        boundaries=[gfem.FixedTemperature("bottom", temperature=300.0)],
    )
    heat = gfem.HeatSource.uniform("core", power_per_length=1.0)
    section_rise = gfem.solve(thermal, gfem.SteadyThermal(heat)).rise
    sink = [(lambda p: abs(p[0]) < 1e-9, "sink")]
    block = tc.brick(directory / "block.msh", (4.0, 3.0), [("block", 3.0)], 1.0, sink)
    block_model = gfem.Model(
        block,
        materials={"block": gfem.Material(thermal_conductivity=1.38)},
        boundaries=[gfem.FixedTemperature("sink", temperature=300.0)],
    )
    source = gfem.HeatSource.uniform("block", power_density=1e12)
    block_rise = gfem.solve(block_model, gfem.SteadyThermal(source)).rise
    return {"mesh": mesh, "section_rise": section_rise, "block_rise": block_rise}


#: The core's conductivity of the lossy window, S/m: Im eps = -0.12 at FREQUENCY
#: (sigma / (omega eps_0)), a loss far above the solver's round-off and far from
#: a leaky mode.
CORE_SIGMA = 0.12 * 2 * np.pi * FREQUENCY * scipy.constants.epsilon_0


def window(mesh, eps=None, fill=None, sigma=None) -> gfem.Model:
    """The optical window with the core's ``eps_r`` and the sheet's ``fill``.

    ``sigma``, a multiplier per core element of `CORE_SIGMA`, makes the core
    conductive (lossy); without it the window is lossless.
    """
    n = len(mesh.elements("core"))
    loss = {} if sigma is None else {"conductivity": CORE_SIGMA * sigma}
    core = gfem.MaterialField(
        eps_r=CORE_EPS * (np.ones(n) if eps is None else eps),
        thermo_optic_coefficient=np.full(n, DN_CORE),
        **loss,
    )
    clad = gfem.Material(eps_r=2.085, thermo_optic_coefficient=1e-5)
    sheet_fill = np.full(len(mesh.elements("sheet")), 0.5) if fill is None else fill
    return gfem.Model(
        mesh,
        materials={"clad": clad, "core": core},
        boundaries=[
            gfem.Conductor("sheet", *SHEET, fill=gfem.SheetField(fill=sheet_fill))
        ],
        ports=[gfem.WavePort("p", "front")],
    )


def phase(kind: str, model: gfem.Model, rises: dict):
    """The thermo-optic shift's or the route phase's phase per length."""
    if kind == "thermo_optic_shift":
        shift = gfem.thermo_optic_shift(
            model, rises["section_rise"], port="p", frequency=FREQUENCY
        )
        return shift.phase_per_length
    result = gfem.route_phase(
        model, rises["block_rise"], routes=ROUTE, port="p", frequency=FREQUENCY
    )
    return result.phase["r"]
