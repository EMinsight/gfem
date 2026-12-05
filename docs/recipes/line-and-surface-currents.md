# Line and surface currents

A {term}`current source` is the extended cousin of a
{term}`point dipole` ({doc}`point-dipoles`): a
{py:obj}`gfem.LineCurrent` carries a uniform current $I$ (A) along a straight
segment from `start` to `end`, a {py:obj}`gfem.SurfaceCurrent` a uniform
tangent density $K$ (A/m) over a parallelogram (`corner`, `sides`), both in
model coordinates (m) and peak phasors. Give them to `Driven(sources=...)`
beside or instead of dipoles; each is one more column and takes the same
outputs (`gfem.conventions`, Line and surface currents).

The layer's TEM line of {doc}`point-dipoles`, at 1 µm:

```python
import numpy as np
import scipy.constants as sc

import gfem

gfem.data.fetch("pml_line.msh")
mesh = gfem.Mesh.from_gmsh("pml_line.msh", length_unit="um")

air = gfem.Material()
model = gfem.Model(
    mesh,
    materials={"air": air, "pml": air},
    boundaries=[gfem.PEC("plates")],
    ports=[gfem.WavePort("p1", "port")],
    pml=gfem.PML("pml"),
)
f0 = sc.c / 1e-6  # Hz, a wavelength of 1 um
```

A feed across the gap at 0.74 µm (a current along $y$ from $y = 0.04$ µm to
$0.16$ µm, 1 mA) and a sheet current of 1 mA/m over the whole cross-section at
the same plane:

```python
um = 1e-6
wire = gfem.LineCurrent(
    "wire",
    start=(0.07 * um, 0.04 * um, 0.74 * um),
    end=(0.07 * um, 0.16 * um, 0.74 * um),
    current=1e-3,
)  # A
sheet = gfem.SurfaceCurrent(
    "sheet",
    corner=(0, 0, 0.74 * um),
    sides=((0.2 * um, 0, 0), (0, 0.2 * um, 0)),
    density=(0, 1e-3, 0),
)  # A/m
currents = gfem.solve(
    model,
    gfem.Driven(f0, excite=(), sources=(wire, sheet), keep_fields=True),
    options=gfem.SolverOptions(order=3),
)

P = currents.emitted_power["wire"][0]
beta = abs(currents.port_wave("p1", "wire")[0]) ** 2 / P
print(
    f"wire: P = {P:.4e} W, R = 2P/|I|^2 = {2 * P / 1e-3**2:.2f} ohm, beta = {beta:.4f}"
)
eta = sc.mu_0 * sc.c  # ohm, the wave impedance of vacuum
P = currents.emitted_power["sheet"][0]
print(
    f"sheet: P = {P:.4e} W, eta |K|^2 A / 4 = {eta * 1e-3**2 * (0.2 * um) ** 2 / 4:.4e} W"
)
```

```text
wire: P = 3.3904e-05 W, R = 2P/|I|^2 = 67.81 ohm, beta = 0.5000
sheet: P = 3.7671e-18 W, eta |K|^2 A / 4 = 3.7673e-18 W
```

:::{recipe-figure} line-and-surface-currents
```python
z = np.linspace(0.3, 1.2, 45) * um  # m, across the sheet's plane
line = np.column_stack([np.full_like(z, 0.1 * um), np.full_like(z, 0.1 * um), z])
sheet_field = currents.e_field(f0, "sheet").at(line)[:, 1]  # V/m, E_y
k0 = 2 * np.pi * f0 / sc.c
plane_wave = -eta * 1e-3 / 2 * np.exp(-1j * k0 * abs(z - 0.74 * um))
```

```python
import matplotlib.pyplot as plt

plt.style.use("gfem.plot.light")
fig, ax = plt.subplots(layout="constrained")
ax.plot(z * 1e6, plane_wave.real, "-", label=r"$-\eta K/2\,e^{-ik|z-z_0|}$")
ax.plot(z * 1e6, sheet_field.real, "o", markersize=4, color="#262626", label="solved")
ax.axvline(0.74, linewidth=0.8, linestyle=":")
ax.set(
    xlabel="position $z$ (µm)",
    ylabel=r"$\mathrm{Re}\,E_y$ (V/m)",
)
ax.legend(loc="lower right")
plt.show()
```
:::

- The emitted power is $P = -\tfrac12 \operatorname{Re}\int
  \mathbf{J}^* \cdot \mathbf{E}\,\mathrm{d}V$, and the radiation
  resistance of a feed carrying $I$ is $R = 2P/|I|^2$, here the resistance of
  the line seen by the wire.
- A sheet current across a guide's whole cross-section of area $A$ launches a
  plane wave to each side and emits $\eta |K|^2 A / 4$, half into the port.
- A short line of length $l$ is the dipole of moment $p = Il/(i\omega)$.
- There is no Purcell factor: an extended source has no
  {term}`bulk power`, and `gfem.purcell_factor` raises `ValueError`.
- `result.port_wave`, `result.e_field(f0, name)` and `gfem.far_field` take a
  current's name as a dipole's.

`source_fields=False` reads a current's port waves by reciprocity too, from
the ports' own fields, with no column per current and no field to keep:

```python
reciprocal = gfem.solve(
    model,
    gfem.Driven(f0, excite=(), sources=(wire, sheet), source_fields=False),
    options=gfem.SolverOptions(order=3),
)
b = reciprocal.port_waves[0, 0]  # sqrt(W): port p1, one value per current
ref = np.array([currents.port_wave("p1", s)[0] for s in ("wire", "sheet")])
print(f"largest difference {max(abs(b - ref)) / max(abs(ref)):.1e} of the largest wave")
```

```text
largest difference 3.8e-14 of the largest wave
```

The gradients of a current's outputs are those of a dipole's: material fields,
law parameters and node coordinates, and, in the current's own values,
`current`, `density` (real and imaginary parts), `start`, `end` and `corner`;
`sides` is a fixed value. A traced current parameter needs a uniform sweep
(an adaptive sweep refuses it).

## Limits

- **Uniform currents on straight pieces**: a `LineCurrent` is one straight
  segment of one complex current and a `SurfaceCurrent` one parallelogram of
  one tangent density (a normal component, parallel sides or a zero-length
  line raise `ValueError`); build curves and varying sheets from several.
- **Inside the lossless, isotropic domain**: a current raises `ValueError` where
  it leaves the solve domain, enters a perfectly matched layer region or a lossy
  material.
- **No Purcell factor for a current**: `gfem.purcell_factor` raises
  `ValueError`; read $P$ and $R = 2P/|I|^2$ instead.
- **Traced current parameters on a uniform sweep only**: `current`, `density`,
  `start`, `end` and `corner` take `jax.grad` there; an adaptive sweep raises
  `NotImplementedError`, and `sides` cannot be traced
  (`gfem.NonDifferentiableError`).
