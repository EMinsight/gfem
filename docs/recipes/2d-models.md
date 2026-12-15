# 2D models

When nothing varies along z (a bend in effective indices, a parallel-plate
line, a grating's cross-section), gfem solves the plane alone as a
{term}`2D model`: one field component, $E_z$ or $H_z$, per metre along z.

## A 2D model, a slab or a 3D model

- **2D model:** waves in the $(x, y)$ plane, one polarization,
  {term}`Ez polarization` or {term}`Hz polarization`; they do not mix.
- **Slab:** the plane extruded one element thick
  ({py:meth}`gfem.Mesh.from_gmsh_cross_section`, {term}`slab model`); it takes
  what a 2D model refuses.
- **3D model:** anything varies along z.

## The mesh

Mesh the plane in gmsh with triangles only, read with
{py:meth}`gfem.Mesh.from_gmsh`:

- a physical surface is an area (a material);
- a physical curve is a line (a boundary condition or a port).

```python
import numpy as np
from scipy.constants import c

import gfem

gfem.data.fetch("bend2d.msh")
mesh = gfem.Mesh.from_gmsh("bend2d.msh", length_unit="um")
print(mesh.dim)  # 2: a plane of triangles
print(mesh.volumes, mesh.surfaces)  # the areas, then the lines
```

`mesh.nodes` holds $(x, y)$ in m.

## Solve one polarization

The bend of {doc}`../tutorials/bend`: core and cladding areas, an absorbing
outer line and two {term}`line ports <Line port>`. Every driven problem on a
2D model states its polarization:

```python
core = gfem.Material(eps_r=2.25**2)
cladding = gfem.Material(eps_r=1.444**2)
bend = gfem.Model(
    mesh,
    materials={"core": core, "cladding": cladding, "design": cladding},
    boundaries=[gfem.Absorbing("outer", order=2)],
    ports=[
        gfem.WavePort("p1", "port1", pec_edges=("outer",)),
        gfem.WavePort("p2", "port2", pec_edges=("outer",)),
    ],
)
f0 = c / 1.55e-6  # Hz
problem = gfem.Driven(frequency=f0, excite="p1", polarization="Ez", keep_fields=True)
result = gfem.solve(bend, problem)

t = abs(result.s["p2", "p1"][0]) ** 2  # the power fraction into p2's mode
ez = result.e_field(f0, excite="p1")  # E_z in V/m for 1 W/m incident
values = ez.at(np.array([[0.0, 0.0], [-2e-6, 0.0]]))  # one value per (x, y), m
```

Draw $E_z$ on its mesh:

```python
import matplotlib.pyplot as plt

import gfem.plot

plt.style.use("gfem.plot.light")
fig, ax = plt.subplots(layout="constrained")
image = gfem.plot.field(ez, ax=ax)
fig.savefig("bend-ez.png")
```

:::{recipe-figure} 2d-models
:::

- In Hz read $H_z$, A/m, with `result.h_field(f0, excite="p1")`; the other
  component raises `ValueError` naming the right one.
- S follows the electric field in both polarizations.

## Line ports

A {py:obj}`gfem.WavePort` on a straight exterior line is a line port, with the
mode of the line's cross-section. {py:obj}`gfem.PortMode` solves it alone:

```python
mode = gfem.solve(bend, gfem.PortMode("p1", f0, polarization="Ez"))
print(mode.n_eff)  # the effective index of the port's fundamental mode
```

- A port line is straight and on the outside of the mesh.
- `pec_edges` makes the ends of a port line conducting. In Hz such a line must
  be a `PEC`, `Absorbing` or port line: the default PMC raises.
- A line port needs no reference impedance: `voltage_path` raises and
  $Z_{PV}$ is NaN.
- Lumped ports raise: feed a line with a line port, as the
  {doc}`topology tutorial <../tutorials/topology>` does.

## Per metre along z

Each excited port is fed 1 W/m. S is a ratio of powers, the same as a slab's;
a slab of thickness $h$ fed 1 W has $E^{\mathrm{2D}} = \sqrt{h}\,E^{\mathrm{slab}}$
({py:obj}`gfem.conventions`, "2D models").

## Power and loss

Measurements on a 2D field are per metre along z: W/m, J/m, area means.

```python
x0 = -2e-6  # m, a cut across the input arm
p_in = gfem.power_flow(ez, lambda c: c[:, 0] < x0, model=bend)  # W/m
p_abs = gfem.dissipated_power(ez, model=bend)  # W/m; lossless: 0 up to round-off
```

## Eigenmodes

{py:obj}`gfem.Eigenmode` on a 2D model needs a polarization and returns the
resonances of the section:

```python
problem = gfem.Eigenmode(target=8e9, n_modes=2, polarization="Hz")  # Hz
result = gfem.solve(cavity, problem)
hz = result.h_field(0)  # H_z in A/m; Ez modes are read with e_field
```

Each mode carries 1 J/m of total energy. An `Absorbing` wall can add a
root with $Q \sim 1$ whose frequency follows the mesh: no resonance.

## Capacitance per metre

{py:obj}`gfem.Electrostatic` on a 2D model gives the Maxwell matrix per metre
along z:

```python
problem = gfem.Electrostatic(["top"], ground="bottom")
c_per_m = gfem.solve(model, problem).capacitance[0, 0]  # F/m
```

## Conductors in each polarization

An exterior line no boundary names is a PMC.

| Line | Ez polarization | Hz polarization |
| --- | --- | --- |
| `PEC` | $E_z = 0$ | $\partial_n H_z = 0$ |
| `PMC`, or unnamed | $\partial_n E_z = 0$ | $H_z = 0$ |

- **Ez.** A metal is a `PEC` line, interior or exterior, or an area with a
  conducting or Drude {py:obj}`gfem.Material`.
- **Hz.** A metal is a hole: leave it out of the mesh or exclude its area
  (`excluded=`), and name its edge `PEC`; an unnamed edge is a wrong PMC wall.
  A `PEC` on an interior line raises (a thin strip would pass the wave): cut
  the mesh along it or exclude the area.
- A `PMC` on an interior line raises in Ez, for the same reason.
- {py:obj}`gfem.Conductor` and {py:obj}`gfem.Impedance` surfaces raise.

## Absorbing boundaries

{py:obj}`gfem.Absorbing` works in both polarizations, at first or second order.

## Sources

A scatterer in a uniform background, lit by a plane wave and a line
dipole, needs `Absorbing` lines all round and no port:

```python
scatterer = gfem.Model(
    mesh,
    materials={"core": cladding, "cladding": cladding, "design": core},
    boundaries=[gfem.Absorbing(n, order=2) for n in ("outer", "port1", "port2")],
    background=cladding,
)
wave = gfem.PlaneWave("w", theta=np.pi / 2, phi=0.0, polarization="TM")
dipole = gfem.ElectricDipole("d", position=(0.5e-6, 0.5e-6), moment=(0, 0, 1e-20))
lit = gfem.Driven(
    f0, excite=(), polarization="Ez", sources=[wave, dipole], keep_fields=True
)
result = gfem.solve(scatterer, lit)
sca = result.e_field(f0, "w", part="scattered")  # E_z, V/m
xs = gfem.cross_sections(result, "w", model=scatterer)  # widths, m
p_line = result.emitted_power["d"]  # W/m
```

- `"TM"` is Ez with $E_z = -E_0$; `"TE"` is Hz. Moments are per metre.
- See {doc}`incident-fields`, {doc}`point-dipoles` and {doc}`cross-sections`.

## Designs and gradients

A design is written as on a 3D model ({doc}`robust-optimization`):

```python
from gfem import design

grid = design.LayerGrid(mesh, "design", pitch=0.05e-6)
drude = gfem.Drude(plasma_frequency=2.2e15, damping=1.3e13)  # Hz
gold = gfem.Material(eps_r=gfem.PermittivityLaw(terms=[drude]))


def material(rho):
    density = grid.to_elements(rho)  # the pixels, bound to the grid
    return gfem.MaterialField.interpolate(density, cladding, gold, scheme="index")
```

- The solve samples the pixels' bilinear interpolation inside each triangle:
  a material edge is not rounded to whole triangles.
- `grid.to_elements(rho)` is bound to the grid, not one value per triangle:
  `np.asarray` of it raises.
- `jax.grad` of any S functional reaches the pixels, in both polarizations. A
  line-port design differentiates through its mode, `PortMode` included. Node
  coordinates differentiate for ports, `PortMode` and a line port's Kerr,
  free-carrier and Raman overlaps, Ez or Hz ({ref}`shape-gradients-2d`); law
  parameters and boundary values do not.
- Hz takes blends of constant permittivities only: a law or a conductivity in
  a blend raises. A {py:obj}`gfem.Material` region with one is accepted.

(shape-gradients-2d)=

## Shape gradients

{py:obj}`gfem.shape.boundary_morph` moves a mesh line; `PortMode` line ports follow it, `Driven`
ones stay put. `guide` has a core bounded by `core_wall`:

```python
morph = gfem.shape.boundary_morph(guide, "core_wall", grows="core")


def transmission(dw):  # the core widens by dw metres
    moved = guide.replace(mesh=morph(dw / 2 * jnp.ones(morph.n_params)))
    s = gfem.solve(moved, problem).s
    return jnp.abs(s["p2", "p1"][0]) ** 2


grad = jax.grad(transmission)(0.0)  # per metre of width
```

See {doc}`shape-gradient`.

## Check your results

- **Port mode.** `PortMode(...).n_eff` matches the symmetric slab guide's
  closed form, as in the {doc}`bend tutorial <../tutorials/bend>`.
- **Element order.** Solve at `order=3`; the change in S bounds the error.
- **Slab.** Ez gives the same S as a slab; Hz differs by a few $10^{-3}$.

## Limits

A 2D model raises `NotImplementedError` for these, naming the alternative
(most often the slab):

- DC conduction and thermal problems;
- oblique incidence (`wave_vector=`) beyond Floquet cells ({doc}`floquet-ports`),
  conical incidence, layered backgrounds, two pairs;
- lumped ports, conductor and impedance surfaces, sheet designs;
- line wave ports in eigenmode solves, and Hz mode-field gradients with a
  permittivity law or conductivity in the model;
- anisotropic materials and PMLs ({doc}`piezoelectric-admittance` takes the
  former);
- iterative and GPU solvers, multi-process solves;
- participations, characteristic impedance, far fields, multipoles and the
  heating coupling to thermal problems (slab only);
- mesh refinement, error estimates;
- node gradients of sources, adaptive sweeps, layer grids and symmetry planes,
  and moved nodes in `Eigenmode` and `Electrostatic` solves
  ({doc}`piezoelectric-gradient` takes node maps).

`sweep="adaptive"` works on a 2D model, with `samples=` for gradients; see
{doc}`adaptive-sweep-gradient`.

## Next

- {doc}`../tutorials/bend`, {doc}`../tutorials/metal-bend` and
  {doc}`../tutorials/topology`: three designs on 2D models.
- {py:obj}`gfem.conventions`: each polarization's equations and the per-metre
  normalization.
- {doc}`prepare-a-mesh`: gmsh files and the cross-section reader.
- {doc}`../verification`: how 2D models are checked.
