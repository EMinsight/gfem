# Incident fields

An {term}`incident field` is the field a {term}`source` would have in the
{term}`background stack` alone: a plane wave ({py:obj}`gfem.PlaneWave`), a
focused Gaussian beam ({py:obj}`gfem.GaussianBeam`) or a function
({py:obj}`gfem.IncidentField`). Pass it to {py:obj}`gfem.Driven` as
`sources=`; each source is one more {term}`excitation` on the same factorization. gfem
solves for the {term}`total field`, and for the {term}`scattered field` inside
the {term}`perfectly matched layer`.

## Give the model a background

`Model(background=...)` sets the medium: a {py:obj}`gfem.Material` or a
{py:obj}`gfem.Background`. The {term}`scatterer` is every region whose
material is not the background's. A sphere of radius 0.25 µm
($\varepsilon = 4 - i$) in air, at 1 µm:

```python
import numpy as np

import gfem

gfem.data.fetch("sphere.msh")
mesh = gfem.Mesh.from_gmsh("sphere.msh", length_unit="um")

air = gfem.Material()
model = gfem.Model(
    mesh,
    materials={
        "sphere": gfem.Material(eps_r=4.0, tan_delta=0.25),
        "air": air,
        "pml": air,
    },
    pml=gfem.PML("pml"),
    background=air,
)
```

## Light it with plane waves

A {py:obj}`gfem.PlaneWave` travels along
$\hat k = (\sin\theta\cos\phi, \sin\theta\sin\phi, \cos\theta)$, with
`theta` from $+z$: a wave coming down at 30° from the vertical is
`theta=np.pi - np.radians(30)`. Polarization is `"TE"`, `"TM"`, `"RCP"`,
`"LCP"` or a Jones pair; `amplitude` is the peak $E_0$ in V/m, zero phase at
the origin ({doc}`../conventions`, Incident fields). Two waves at 30° from
$+z$, solved as two columns:

```python
theta = np.radians(30)
waves = (
    gfem.PlaneWave("te", theta=theta, phi=0.0, polarization="TE"),
    gfem.PlaneWave("tm", theta=theta, phi=0.0, polarization="TM"),
)
f = 299792458.0 / 1e-6
problem = gfem.Driven(f, sources=waves, keep_fields=True)
result = gfem.solve(model, problem, options=gfem.SolverOptions(order=2))
print(result)
```

```text
DrivenResult(1 frequencies 299.8 THz, ports=[], excited=[], sources=['te', 'tm'], 2 kept fields, SweepInfo(uniform, 1 frequencies solved))
```

With ports, `excite=()` solves the sources only, and `result.port_wave(port,
source)` is the wave each source sends into each port.

## Focus a Gaussian beam

A {term}`Gaussian beam` ({py:obj}`gfem.GaussianBeam`) takes the angles and
polarizations of the plane wave, a {term}`waist` $w_0$ (m) and a focus (m). It
is an exact solution of Maxwell's equations and carries 1 W through any plane
across its axis. Its focal field and {term}`focal intensity` take the
frequency and the model:

```python
beam = gfem.GaussianBeam("beam", waist=3e-6, theta=theta, phi=0.0, polarization="TE")
print(f"focal field {beam.focal_field(f, model=model):.4g} V/m")
print(f"focal intensity {beam.focal_intensity(f, model=model):.4g} W/m²")
```

```text
focal field 7.27e+06 V/m
focal intensity 7.014e+10 W/m²
```

A {py:obj}`gfem.LaguerreGaussianBeam` adds a charge ({doc}`vortex-beam-torque`);
a {py:obj}`gfem.BesselBeam` is a cone of plane waves that crosses a stack like one.

## Read the total, scattered and incident fields

`result.e_field(f, source)` is the total field; `part="scattered"` and
`part="incident"` give the other two, which add exactly:

```python
total = result.e_field(f, "te")
scattered = result.e_field(f, "te", part="scattered")
incident = result.e_field(f, "te", part="incident")
parts = scattered.coefficients + incident.coefficients
print("the parts add up:", np.allclose(parts, total.coefficients, rtol=1e-14, atol=0))
```

```text
the parts add up: True
```

:::{recipe-figure} incident-fields
```python
from scipy.constants import c
from scipy.ndimage import gaussian_filter

# The field's normal component jumps across element faces (the mesh is about half
# a wavelength coarse), which would draw the elements on a fine grid: the total
# field is averaged over five planes 0.02 um apart in y, then each component is
# smoothed over 0.02 um (a twentieth of the wavelength). The wave and the sphere's
# pattern are untouched, the jumps are not drawn.
side = np.linspace(-0.55, 0.55, 221) * 1e-6  # clear of the layer, whose edge is at 0.8
planes = [
    gfem.sample(total, x=side, y=dy * 1e-6, z=side).values
    for dy in (-0.04, -0.02, 0.0, 0.02, 0.04)
]
mean = np.mean(planes, axis=0)
sigma = 0.02e-6 / (side[1] - side[0])  # in samples


def smooth(values):
    return gaussian_filter(values.real, sigma) + 1j * gaussian_filter(
        values.imag, sigma
    )


# The scattered field is the total minus the wave itself, written out: the solver's
# incident part is its projection on the mesh, rough near the layer.
x, z = np.meshgrid(side, side)
wave_y = np.exp(-2j * np.pi * f / c * (x * np.sin(theta) + z * np.cos(theta)))
scattered_parts = [mean[..., 0], mean[..., 1] - wave_y, mean[..., 2]]
scattered_v_per_m = np.sqrt(sum(abs(smooth(part)) ** 2 for part in scattered_parts))
```

```python
import numpy as np
import pyvista as pv

import gfem.plot

plotter = pv.Plotter(theme=gfem.plot.theme("light"))
# |E_s| in the plane of incidence, y = 0.
x, z = np.meshgrid(side, side)
plane = pv.StructuredGrid(x, np.zeros_like(x), z)
plane["|E_s| (V/m)"] = scattered_v_per_m.ravel(order="F")  # x fastest in pyvista
plotter.add_mesh(
    plane,
    cmap="gfem_magnitude",
    clim=(0.0, scattered_v_per_m.max()),
    scalar_bar_args={"title": "|E_s| (V/m)"},
)
tets = np.asarray(mesh.tetrahedra)[mesh.elements("sphere")]
sphere = pv.UnstructuredGrid({pv.CellType.TETRA: tets}, np.asarray(mesh.nodes))
plotter.add_mesh(
    sphere.extract_surface(algorithm=None), color="lightgrey", opacity=0.35
)
plotter.show()
```
:::

:::{recipe-figure} incident-fields-wave
```python
# E_y of the total field on the same plane, smoothed in the same way.
e_y = gfem.FieldSample(
    smooth(mean[..., 1]),
    x=side,
    y=np.asarray(0.0),
    z=side,
    dims=("z", "x"),
    quantity="Ey",
    unit="V/m",
)
```

```python
import matplotlib.pyplot as plt

import gfem.plot

plt.style.use("gfem.plot.light")
fig, ax = plt.subplots(layout="constrained")
image = gfem.plot.field(e_y, ax=ax)
image.colorbar.set_label(r"$\mathrm{Re}\,E_y$ (V/m)")
angle = np.linspace(0.0, 2 * np.pi, 200)
radius = 0.25e-6  # the page's sphere
ax.plot(radius * np.cos(angle), radius * np.sin(angle), color="#262626", lw=0.8)
ax.set_aspect("equal")
anim = gfem.plot.loop(image)
plt.show()
```
:::

## Many beams, few ports

`Driven(source_fields=False)` solves no column for an incident field: it reads
each source's port wave from the ports' own solutions, one solve per port
whatever the number of sources, and keeps no field of them. An angle or
position scan of beams coupling into a port, `gfem.Driven(f, excite=(),
sources=beams, source_fields=False)` with a model that has a port, is then one
solve per port.

The waves are the ones `source_fields=True` gives, to round-off, and so are
their gradients by a material field, a permittivity law, a lumped value or the
node coordinates. The reading needs a uniform sweep; the stack's plane heights
and any gradient across MPI ranks are refused.

## Measure the absorption of one region

{py:obj}`gfem.power_flow` on a source's total field is the net power leaving a
side, exact; minus it is the power the side absorbs:

```python
absorbed = -gfem.power_flow(total, "sphere", model=model)
print(f"sphere absorbs {float(absorbed):.4e} W")
```

```text
sphere absorbs 2.6990e-16 W
```

That is the {term}`cross sections` absorption ({doc}`cross-sections`) in
watts, split per region. The side must stay outside the layer.

## Give the field as a function

{py:obj}`gfem.IncidentField` takes `function(points, frequency) -> E`: `points`
is `(n, 3)` in metres, `frequency` in Hz, and it returns the `(n, 3)` complex
peak field in V/m. It is evaluated on the host with NumPy arrays, so it must
be pure. The same wave as `"te"` above:

```python
def te_wave(points, frequency):
    k = 2 * np.pi * frequency / 299792458.0
    k_hat = np.array([np.sin(theta), 0.0, np.cos(theta)])
    return np.exp(-1j * k * points @ k_hat)[:, None] * np.array([0.0, 1.0, 0.0])


wave = gfem.IncidentField("te_function", te_wave)
```

gfem does not check that it solves Maxwell's equations. Define it in a module,
not in `__main__`, so frequency workers can load it.

## Save a function as a table

A function is code, so a job file, a result bundle and the solve cache cannot
hold it. {py:obj}`gfem.IncidentField.tabulate` samples it on the model's mesh
into a {py:obj}`gfem.TabulatedIncidentField`, which is data: the field at the
points a solve of that order reads it at, for each frequency of the sweep.
It runs the checks of a solve first, so it refuses what the solve would.

```python
table = wave.tabulate(model, f, order=2)
problem = gfem.Driven(f, sources=table, keep_fields=True)
job = gfem.Job(model, problem, gfem.SolverOptions(order=2))
job.to_json("tabulated/job.json")
print(table)
```

```text
TabulatedIncidentField('te_function', order=2, frequencies=1, points=16188, h_points=0)
```

Solve with the table instead of the function: the port waves and fields are
the function's to solver round-off, and the job, its result bundle and
`cache=` accept it. Tabulate again to save a result solved with the function:
the second solve costs one more factorization. A parametric field is sampled at
its concrete parameters, so the table is frozen at them; a traced parameter
raises {py:obj}`gfem.NonDifferentiableError`.

The table is bound to what it was sampled on:

- the mesh and the model's walls and ports: the solve looks the field up by
  coordinates, and raises before factorizing if a point is missing;
- the element `order`;
- the frequencies. For an adaptive sweep tabulate with `sweep="adaptive"` and
  the same grid: the table then also holds the frequencies in between at which
  the sweep evaluates the field, about twice as many.

A table costs 6 to 8 times a kept field's coefficients per frequency, and every
kept field of a result carries its own frequency's slice, about 9 to 11 times
a field. Tabulate on the whole mesh, serially: under MPI every rank reads the
whole table.

## Differentiate by a parameter of the field

A design parameter can ride in the field. Give
{py:obj}`gfem.IncidentField` a `parameters=` pytree of numbers or arrays, and
write the function with `jax.numpy` taking them as a third argument,
`function(points, frequency, parameters)`. Under `jax.grad` the parameters are
traced and the gradient flows through the solve to the port waves, the kept
fields and `result.e_field(f, source, part=...)`. The energy of the scattered
field of the wave above, by its polar angle, against a central difference:

```python
import jax
import jax.numpy as jnp
import scipy.constants as sc


def te_angle(points, frequency, parameters):
    k = 2 * jnp.pi * frequency / sc.c
    theta = parameters["theta"]
    k_hat = jnp.stack([jnp.sin(theta), 0.0 * theta, jnp.cos(theta)])
    phase = jnp.exp(-1j * k * jnp.asarray(points) @ k_hat)
    return phase[:, None] * jnp.array([0.0, 1.0, 0.0])


def energy(theta):
    wave = gfem.IncidentField("te_theta", te_angle, parameters={"theta": theta})
    problem = gfem.Driven(f, sources=wave, keep_fields=True)
    solved = gfem.solve(model, problem, options=gfem.SolverOptions(order=2))
    scattered = solved.e_field(f, "te_theta", part="scattered")
    return jnp.sum(jnp.abs(scattered.coefficients) ** 2)


theta0 = np.pi - np.radians(30)
gradient = jax.grad(energy)(theta0)
step = 1e-4
difference = (energy(theta0 + step) - energy(theta0 - step)) / (2 * step)
print(
    "the gradient is the difference:",
    np.isclose(gradient, difference, rtol=1e-6, atol=0),
)
```

```text
the gradient is the difference: True
```

The function must trace: a NumPy call on the parameters is refused before the
solve. Settings that stay fixed (a waist, an integer) are bound with
`functools.partial` of a module-level function, not put in `parameters`. The
parameters are not read by the measurements that evaluate the field on the
host (cross sections, power flow, far fields).

## Put the scatterer on a substrate

A {py:obj}`gfem.Background` of several layers is a planar stack along $z$,
bottom to top, separated by `interfaces` (m); `ground=` ends it below on a
perfect conductor. gfem solves the stack for each wave, so the incident field
already holds the substrate's reflection and transmission and the scatterer is
only what differs from it:

```python
glass, air = gfem.Material(eps_r=2.25), gfem.Material()
film = gfem.Material(eps_r=4.0, tan_delta=0.01)
stack = gfem.Background([glass, film, air], interfaces=[0.0, 0.12e-6])
```

Mesh the stack's planes so no tetrahedron crosses one, and pass the same
{py:obj}`gfem.Material` to `materials` and to the stack. Split the layer's
regions at the planes too, each with the stack's material at its height.
`theta < pi/2` comes up from the bottom layer, `theta > pi/2` down from the
top one; that {term}`incidence layer` must be lossless. With `ground=z` the
model ends on a {py:obj}`gfem.PEC` face on that plane and the wave comes from
above.

## Choose the truncation

The incident field must leave the model without meeting what absorbs or
reflects it:

- A {py:obj}`gfem.PML` layer or {py:obj}`gfem.Absorbing` faces truncate the
  model and drop the incident field there, so where a scatterer reaches them
  the field must be at most $10^{-3}$ of its peak, the {term}`incident
  contact`.
- An exterior wall must be satisfied by the incident field: a
  {py:obj}`gfem.PEC` wall where its $E$ is normal, a magnetic wall (the default)
  where its $H$ is normal. Such a wall is a symmetry plane: a model cut by $n$
  of them reports $2^{-n}$ of the full model's cross sections and powers.
- Ports read the scattered field and must lie outside the incident field.

Each rule is checked before factorization and names the face and the remedy.

## Limits

- **A radiating truncation**: needs a perfectly matched layer or absorbing
  face; exterior impedance, conductor and lumped port faces are refused.
- **Scatterers clear of the truncation**: a scatterer meeting the layer under
  a plane wave is refused; use a narrow beam that misses it.
- **Walls the incident field satisfies**: an exterior PEC or magnetic wall it
  crosses is refused.
- **Ports outside the incident field**: a wave port face it reaches is
  refused.
- **Lossless incidence**: a plane wave needs a lossless incidence layer; a
  beam on a stack or ground plane is refused, so give its field as an
  {py:obj}`gfem.IncidentField`.
- **Stacks matched to the mesh**: a plane cutting a tetrahedron, grazing
  incidence, a ground without a PEC face and a layer region off the stack are
  refused.
- **Beams not too tight**: $k w_0 < 0.2$ (a waist under about $\lambda/30$)
  is refused.
- **Gradients**: gradients flow to the scatterer's material fields and
  permittivity laws, also a design touching the truncation or a wave port
  face, and to the node coordinates (not of a wave port's face), also through
  the scattered and incident parts of the field, the corrected power flow, the
  cross sections, the multipoles and the radar cross section. An
  {py:obj}`gfem.IncidentField` is differenced there. Cross sections and
  multipoles still need background elements between a design and the
  truncation. Stack plane heights need a uniform sweep.
- **Traced field parameters**: the parameters of an
  {py:obj}`gfem.IncidentField` are differentiated on a uniform sweep, through
  port waves, kept fields and `e_field(part=...)`, with a function written in
  `jax.numpy`; an adaptive sweep, a NumPy function and the host readers
  (cross sections, power flow, far fields) are refused.
- **Port waves alone under `source_fields=False`**: an incident field needs a
  uniform sweep; its gradients by the stack's plane heights and across MPI
  ranks are refused, and its field is not kept.
- **A table fits one solve**: a {py:obj}`gfem.TabulatedIncidentField` holds
  the field at the points, order and frequencies it was tabulated on, and a
  solve on another mesh or walls, order or frequency is refused; its gradient
  by the node coordinates and a traced frequency are refused too. A function
  itself cannot be saved: tabulate it.
