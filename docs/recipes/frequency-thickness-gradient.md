# Frequency and thickness gradients

How does a design's response move when the frequency shifts, a layer thickens
or a port's reference plane moves? Under {py:obj}`jax.grad`, the frequencies of
a {py:obj}`gfem.Driven` solve, a wave port's `offset` and the planes of a
{py:obj}`gfem.Background` are inputs like a material. The first section
differentiates the group delay of a line and runs; the others differentiate a
layer's thickness and a port's offset, and show the code only.

## Group delay of the line

The line of {doc}`../get-started` transmits with a phase
$\varphi = \arg S_{21}$, and its group delay is
$\tau = -\mathrm{d}\varphi/\mathrm{d}\omega = -\varphi'(f)/2\pi$. One reverse
pass gives $\tau$ at every frequency of the sweep, because each frequency is its
own solve. Compare it with a central difference of the solves and with the
closed-form cascade of the three line sections.

```python
import jax
import jax.numpy as jnp
import numpy as np
from scipy.constants import c

import gfem

gfem.data.fetch("line.msh")
mesh = gfem.Mesh.from_gmsh("line.msh", length_unit="mm")
z_line = 376.73 / 6  # ohm: the 6 mm wide, 1 mm high parallel-plate line in air
model = gfem.Model(
    mesh,
    materials={"feed": gfem.Material(), "design": gfem.Material(eps_r=10.0)},
    boundaries=[gfem.PEC("bottom"), gfem.PEC("top")],
    ports=[
        gfem.LumpedPort("p1", "port1", "+z", impedance=z_line),
        gfem.LumpedPort("p2", "port2", "+z", impedance=z_line),
    ],
)


def phases(f):
    """arg S21 at each frequency of the sweep."""
    return jnp.angle(gfem.solve(model, gfem.Driven(f)).s["p2", "p1"])


f = jnp.linspace(3e9, 8e9, 6)
tau = -jax.grad(lambda f: jnp.sum(phases(f)))(f) / (2 * jnp.pi)

h = 1e6  # Hz
gfem.release_memory()
up = phases(f + h)
gfem.release_memory()
down = phases(f - h)
step = jnp.angle(jnp.exp(1j * (up - down)))  # the phase change, without a 2 pi jump
tau_fd = -step / (2 * h) / (2 * jnp.pi)


def cascade_phase(f):
    """arg S21 of 10 mm of feed, 20 mm of ceramic and 10 mm of feed."""
    z2 = z_line / jnp.sqrt(10.0)
    k0 = 2 * jnp.pi * f / c
    bl = jnp.sqrt(10.0) * k0 * 20e-3
    s21 = 2 / (2 * jnp.cos(bl) + 1j * jnp.sin(bl) * (z2 / z_line + z_line / z2))
    return jnp.angle(s21) - k0 * 20e-3  # the matched feeds only delay the wave


tau_exact = -jax.vmap(jax.grad(cascade_phase))(f) / (2 * jnp.pi)
for name, value in (("jax.grad", tau), ("difference", tau_fd), ("cascade", tau_exact)):
    print(f"{name:10s}", np.round(np.asarray(value) * 1e12, 1), "ps")
```

```text
jax.grad   [240.4 219.7 364.8 188.8 418.5 201.1] ps
difference [240.4 219.7 364.8 188.8 418.5 201.1] ps
cascade    [240.4 219.7 364.8 188.8 418.5 201.1] ps
```

:::{recipe-figure} frequency-thickness-gradient
```python
dense = jnp.linspace(3e9, 8e9, 400)  # about 190 points per fringe of the cascade
tau_dense = -jax.vmap(jax.grad(cascade_phase))(dense) / (2 * jnp.pi)
```

```python
import matplotlib.pyplot as plt

plt.style.use("gfem.plot.light")
fig, ax = plt.subplots(layout="constrained")
ax.plot(np.asarray(dense) / 1e9, np.asarray(tau_dense) * 1e12, label="cascade")
(adjoint,) = ax.plot(
    np.asarray(f) / 1e9,
    np.asarray(tau) * 1e12,
    "o",
    markersize=5,
    label="adjoint, one reverse pass",
)
(central,) = ax.plot(
    np.asarray(f) / 1e9,
    np.asarray(tau_fd) * 1e12,
    "x",
    markersize=7,
    label="central difference",
)
adjoint.set_color("#262626")
central.set_color("#262626")
ax.set(xlabel="frequency (GHz)", ylabel=r"group delay $\tau$ (ps)")
ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3, frameon=False)
plt.show()
```
:::

- `phases` is any function of the frequencies; `jax.grad` of its sum gives one
  $\tau$ per row. gfem solves the frequencies once and runs one adjoint solve
  per frequency, with no solve for the port not excited.
- The difference needs two sweeps of the same size; `release_memory` makes each
  solve as if alone ({doc}`s-parameter-gradient`). Its step is $h = 1$ MHz.
- The cascade is the textbook section product; the mesh error is the small gap
  between it and the solves.
- With a {py:obj}`gfem.PML`, pin `reference_frequency`: the layer's stretch is
  held at it and does not move with $\omega$, so the gradients are those of that
  held stretch.

## The thickness of a layer

A layer's thickness is a node map ({term}`node map`) that moves the nodes on the
plane: the shape gradient of {doc}`shape-gradient`. Three cases differ in what
the plane also moves.

### A BOX under wave ports

An SOI strip on its buried oxide (BOX) on a silicon substrate, two
{py:obj}`gfem.WavePort` and a $z$ PML, no `Background`. The BOX thickens by
moving its lower face down by $t$. With `soi` the model, `z_sub` the height of
that face, `z_pml` the PML's inner face below it and `z_box` the BOX top, a hat
map keeps the other two where they are:

```py
x0 = jnp.asarray(soi.mesh.imported_nodes)
z = x0[:, 2]
v = jnp.minimum((z - z_pml) / (z_sub - z_pml), (z_box - z) / (z_box - z_sub)).clip(0, 1)


def transmission(t):
    nodes = x0.at[:, 2].add(-t * v)
    moved = soi.replace(mesh=soi.mesh.with_nodes(nodes))
    return jnp.abs(gfem.solve(moved, gfem.Driven(f0)).s["out", "in"][0])


d_dt = jax.grad(transmission)(0.0)  # d|S21| / dt_BOX
```

Take a step of about 1 % of the guide height for a difference check.

### A film under a plane wave

When a {py:obj}`gfem.Background` holds the stack, its planes are inputs too, and
a plane wave's field depends on them. With `film_model` a particle on a stack of the materials `glass`,
`film` and `air`, `z0` and `z1` the glass-film and film-air planes, `z_top`
the particle's top and `z_pml` the PML's inner face, move the film-air plane in
the node map and in the stack with the same $t$:

```py
x0 = jnp.asarray(film_model.mesh.imported_nodes)
z = x0[:, 2]
hat = jnp.minimum((z - z0) / (z1 - z0), (z_pml - z) / (z_pml - z_top)).clip(0, 1)
wave = gfem.PlaneWave("w", theta=jnp.pi - 0.5, phi=0.3, polarization="TE")


def extinction(t):
    background = gfem.Background([glass, film, air], interfaces=[z0, z1 + t])
    mesh = film_model.mesh.with_nodes(x0.at[:, 2].add(t * hat))
    moved = film_model.replace(mesh=mesh, background=background)
    result = gfem.solve(moved, gfem.Driven(f0, sources=wave, keep_fields=True))
    return jnp.sum(gfem.cross_sections(result, "w", model=moved).extinction)
```

`jax.grad(extinction)(0.0)` is $\mathrm{d}\sigma_\mathrm{ext}/\mathrm{d}t$.
The hat is 1 on the moving plane and on whatever rides on it (a particle), and 0
at the neighbouring plane and the PML's inner face. Dropping either term is
wrong: the node term alone is off by tens to hundreds of percent. Read probes
in elements the map holds, or read coefficients and S.

## The offset of a port

Moving a wave port's reference plane by $\ell_k$ multiplies S by
$e^{\gamma_k\ell_k}$ after the solve, so
$\partial S_{ij}/\partial\ell_k = \gamma_k S_{ij}(\delta_{ik} + \delta_{jk})$
and the gradient costs no solve. `with_offsets` takes traced distances, so one
solve serves a whole sweep of planes:

```py
result = gfem.solve(guide, gfem.Driven(f0))  # a guide with wave ports "in" and "out"


def phase(length):
    shifted = result.with_offsets({"in": length, "out": length})
    return jnp.angle(shifted.s["out", "in"][0])


slopes = jax.vmap(jax.grad(phase))(jnp.linspace(0.0, 2e-6, 9))
```

## Limits

- A frequency gradient needs a uniform 3D sweep with lumped ports, dipoles or
  wave ports. It raises {py:obj}`gfem.NonDifferentiableError` for an adaptive
  sweep, a 2D model, a Bloch wave vector or fixed angle, a Floquet port, an
  incident source, port waves read by reciprocity (`source_fields=False`) and
  MPI ranks: close over the frequency instead.
- A gradient by a stack plane covers `PlaneWave` columns and `far_field`; an
  {py:obj}`gfem.IncidentField` raises, and so do MPI ranks.
- The PML stretch is held at its reference frequency, not differentiated. A
  wave port's mode follows the frequency: its propagation constant and field
  differentiate through the port mode problem. Beyond three frequencies the
  rows between the port mode sweep's exact solves read its reduced model,
  within `port_mode_tolerance` of the exact mode the gradient follows.
- Readers that need a concrete frequency (`e_field(frequency=...)`,
  `far_field`, `to_skrf`, `cross_sections`) refuse a traced one. Index
  `result.e_fields[row]` with `result.s.frequency[row]`.
- `Bend.at` differentiates along `outward` only; `junction_coupling` refuses a
  traced `at`.

## Next

{doc}`s-parameter-gradient`, {doc}`shape-gradient`, {doc}`tolerance-report`,
{doc}`port-mode-gradient`; {doc}`../capabilities`.
