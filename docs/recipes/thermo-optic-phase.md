# Thermo-optic phase shift

Find how much a heater shifts the phase of the light in a waveguide: the
phase per watt, the power for a $\pi$ shift ($P_\pi$), how much of it a neighbouring
waveguide picks up, and the phase along a guide through a 3D temperature
map. {py:obj}`gfem.thermo_optic_shift` turns a temperature ({doc}`heater-temperature`) into a phase on a cross-section,
and {py:obj}`gfem.route_phase` along a route through a 3D device.

The device is the {doc}`heater tutorial <../tutorials/heater>`'s section at
$\lambda$ = 1.55 µm.

## The phase per watt on a cross-section

The optical solve keeps the core and its oxide, the
{term}`optical window`; `excluded={"em": [...]}` leaves the rest out.

```python
import numpy as np

import gfem

gfem.data.fetch("heater_w2.msh")
section = gfem.Mesh.from_gmsh_cross_section("heater_w2.msh", length_unit="um")

oxide = gfem.Material(
    eps_r=1.444**2, thermal_conductivity=1.38, thermo_optic_coefficient=1e-5
)
silicon = gfem.Material(
    eps_r=3.4777**2, thermal_conductivity=90.0, thermo_optic_coefficient=1.86e-4
)
materials = {
    "substrate": gfem.Material(thermal_conductivity=148.0),
    "box": oxide,
    "cladding": oxide,
    "window": oxide,
    "neighbour_window": oxide,
    "core": silicon,
    "neighbour": silicon,
    "heater": gfem.Material(thermal_conductivity=28.0, conductivity=2.3e6),
}
boundaries = [
    gfem.FixedTemperature("bottom", temperature=300.0),
    gfem.Convection("top", coefficient=10.0, ambient=300.0),
]
thermal_only = ["substrate", "box", "cladding", "heater"]
core = gfem.Model(
    section,
    materials=materials,
    boundaries=boundaries,
    ports=[gfem.WavePort("core", "front")],
    excluded={"em": [*thermal_only, "neighbour", "neighbour_window"]},
)

frequency = 299_792_458.0 / 1.55e-6  # Hz
dc = gfem.solve(core, gfem.DCConduction({"heater": "front"}, ground="back"))
heat = gfem.joule_heating(dc, power_per_length=1.0)  # W/m
unit = gfem.solve(core, gfem.SteadyThermal(heat))
shift = gfem.thermo_optic_shift(core, unit.rise, port="core", frequency=frequency)
p_pi = np.pi * unit.power_per_length / shift.phase_per_length  # W
print(shift)
per_watt = shift.phase_per_length / unit.power_per_length  # rad/W
print(f"phase per watt: {float(per_watt):.1f} rad/W")
print(f"P_pi = {1e3 * float(p_pi):.2f} mW")
```

```text
ThermoOpticShift(port 'core', mode 1, 1.93414e+14 Hz, n_eff 2.447236, delta_n_eff 3.4375e-05, phase_per_length 139.345 rad/m)
phase per watt: 139.3 rad/W
P_pi = 22.55 mW
```

:::{recipe-figure} thermo-optic-phase
```python
section_rise = gfem.sample(
    unit.rise,  # K for 1 W/m in the heater
    x=np.linspace(-4e-6, 14e-6, 361),  # the heater and core, the neighbour at 10 um
    y=np.linspace(-3e-6, 2.8e-6, 117),  # under the core to just under the oxide's top
    z=section.section_thickness / 2,
)
```

```python
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

import gfem.plot

plt.style.use("gfem.plot.light")
fig, ax = plt.subplots(layout="constrained")
image = gfem.plot.field(section_rise, ax=ax)
image.colorbar.set_label("rise (K m/W)")
for x0, y0, width, height in (
    (-0.25e-6, 0, 0.5e-6, 0.22e-6),  # core
    (9.75e-6, 0, 0.5e-6, 0.22e-6),  # neighbour
    (-1e-6, 2.22e-6, 2e-6, 0.14e-6),  # heater
):
    ax.add_patch(Rectangle((x0, y0), width, height, fill=False, lw=0.8))
ax.set_aspect("equal")
plt.show()
```
:::

- The {term}`thermo-optic phase` is a delay ({doc}`../conventions`,
  "Temperature and thermo-optic phase").
- A heater of length $L$ dissipating $P$ gives $P' = P / L$ and the phase
  $\varphi = \varphi' L$, with $\varphi'$ = `shift.phase_per_length`. So
  $P_\pi = \pi P' / \varphi'$ for every length, and one solve at 1 W/m serves every drive.
- `shift.delta_n_eff` is the change of the effective index and `shift.n_eff`
  the index without heat; $\varphi' = k_0 \Delta n_\mathrm{eff}$.
- A lossy section (a metal heater near the mode, a lossy cladding) is allowed:
  the shift and `n_eff` are complex there.
- With $e^{+i\omega t}$, a negative $\mathrm{Im}\,\delta n_\mathrm{eff}$ is added
  loss: the field attenuates by $-k_0\,\mathrm{Im}\,\delta n_\mathrm{eff}$ Np/m.
- The region carrying the thermal coupling may be lossy: its complex index
  $\sqrt{\tilde\varepsilon}$ sets the shift.
- On a lossy section the node-coordinate and `mu_r` gradients raise, and a
  transient trace records the real part only.
- `mode=` picks another mode of the port, numbered as in {py:obj}`gfem.PortMode`.

## Thermal crosstalk on a second waveguide

A second core 10 µm away warms up too. Read the same rise through its own
window; the ratio of the two phases is the {term}`thermal crosstalk`, the same
at every power:

```python
neighbour = core.replace(
    ports=[gfem.WavePort("neighbour", "front")],
    excluded={"em": [*thermal_only, "core", "window"]},
)
far = gfem.thermo_optic_shift(
    neighbour, unit.rise, port="neighbour", frequency=frequency
)
print(f"crosstalk: {float(far.phase_per_length / shift.phase_per_length):.4f}")
```

```text
crosstalk: 0.0787
```

The window may be a mesh of its own around one core, in the thermal mesh's
coordinates; it must still hold the mode's whole field.

## Along a route through a 3D heater

{py:obj}`gfem.route_phase` sweeps the window's weights along a {term}`route`, a
polyline through a 3D rise, and sums the phase over its length: one mode solve,
however long the route. The 3D mesh here is the same section extruded 20 µm
along z, so the route phase must equal the section's phase per length times
20 µm:

```python
gfem.data.fetch("heater_straight.msh")
straight = gfem.Model(
    gfem.Mesh.from_gmsh("heater_straight.msh", length_unit="um"),
    materials=materials,
    boundaries=boundaries,
)
length = 20e-6  # m
dc_3d = gfem.solve(straight, gfem.DCConduction({"heater": "front"}, ground="back"))
heat_3d = gfem.joule_heating(dc_3d, power=1e-3)  # W
heated = gfem.solve(straight, gfem.SteadyThermal(heat_3d))
route = gfem.route_phase(
    core,
    heated.rise,
    routes={"core": np.array([[0.0, 0.0, 0.0], [0.0, 0.0, length]])},
    port="core",
    frequency=frequency,
    up=(0.0, 1.0, 0.0),
)
r_section = float(dc.resistance_per_length[0, 0]) * length
print(f"R: {float(dc_3d.resistance[0, 0]):.3f} ohm, R' L: {r_section:.3f} ohm")
print(f"route phase at 1 mW: {float(route.phase['core']):.5f} rad")
per_metre = shift.phase_per_length * 1e-3 / length  # rad/m, the section at 1 mW / L
print(f"section phase x L:   {float(per_metre) * length:.5f} rad")
print(f"P_pi = {1e3 * float(np.pi * heated.power / route.phase['core']):.2f} mW")
```

```text
R: 31.056 ohm, R' L: 31.056 ohm
route phase at 1 mW: 0.13932 rad
section phase x L:   0.13934 rad
P_pi = 22.55 mW
```

:::{recipe-figure} thermo-optic-phase-route
```python
# The route runs along the core's bottom centre: read the 3D rise there, and the
# section's rise at the same point for the same power per length (1 mW / L).
along = gfem.sample(heated.rise, x=0.0, y=0.0, z=np.linspace(0.0, length, 81))
centre = np.array([[0.0, 0.0, section.section_thickness / 2]])
section_k = float(np.asarray(unit.rise.at(centre))[0]) * 1e-3 / length
```

```python
import matplotlib.pyplot as plt

plt.style.use("gfem.plot.light")
fig, ax = plt.subplots(layout="constrained")
ax.plot(along.z * 1e6, along.values, label="3D heater")
ax.axhline(
    section_k,
    ls="--",
    color="#262626",
    lw=0.9,
    label="section at the same point, same power per length",
)
ax.set(
    xlabel="position along the route $z$ (µm)",
    ylabel="temperature rise (K)",
    ylim=(0.0, 1.25 * section_k),  # from 0: the two agree
)
ax.legend(loc="lower right")
plt.show()
```
:::

The two agree to 2 × 10⁻⁴, the difference between the 3D mesh, coarser
across the section, and the section's own.

- A route is an (N, 3) array in metres. Name several to read each part of a
  guide (a {term}`pass` under the heater, the one beside it) from the same rise.
- At each {term}`station` the window's origin sits on the route, its $x$ points
  to the left of travel (`up` × tangent) and its $y$ along `up`, the wafer
  normal. Here the core's bottom centre is the origin.
- Stations are at most `spacing` apart (0.5 µm by default); the phase is the
  trapezoid sum. `route.phase_per_length[name]` gives it at each station, at
  `route.arc_length[name]`.
- $P_\pi = \pi P / \varphi$, with $P$ the heater's total power (`heated.power`).
- The window's own `thermo_optic_coefficient` weighs the rise; the 3D model's is not read.

## Check your results

- **The sanity limit.** If only the core's index moved, $\pi$ over a length $L$
  would need a core rise of $\lambda / (2 L\, \mathrm{d}n/\mathrm{d}T)$. $P_\pi$
  should sit within a few tens of percent of the power that gives that rise.
- **First order.** {py:meth}`gfem.Model.with_temperature_rise` gives each
  element the index $n_0 + (\mathrm{d}n/\mathrm{d}T)\, \Delta T$. Solve a
  {py:obj}`gfem.PortMode` on it and compare the change of `n_eff` with
  `delta_n_eff`; the difference is the second-order term.
- **Convergence.** Refine the thermal mesh near the core and raise
  `gfem.SolverOptions(order=...)` for both solves.

## Limits

- First order in the rise: the mode is the unperturbed one, and its own change
  with temperature is left out.
- Metal or `tan_delta` in the optical section, the coupling region included,
  gives a complex shift.
- The coefficient is constant per material: no temperature-dependent $dn/dT$, no
  strain-optic effect.
- The window is a straight guide's section: the route phase does not see the
  mode shifting outwards in a tight bend.

## Next

- {doc}`heater-temperature`: the materials, boundaries and drives behind the
  rise.
- {doc}`thermal-step-response`: the phase over time, as a trace.
- {doc}`thermal-gradient`: the gradient of the phase with respect to the
  materials and the drive.
- {doc}`../tutorials/heater` and {doc}`../tutorials/heater3d`: a phase
  shifter in section, and a spiral heater in 3D.
