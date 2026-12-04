# Custom incident fields

An {py:obj}`gfem.IncidentField` is an {term}`incident field` given by a Python
function ({doc}`incident-fields`). The same plane wave as a function, a saved
table of it, a gradient by its parameters, and a scan of many beams, on the
{term}`scatterer` of that page: a sphere of radius 0.25 µm in air, at 1 µm.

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
theta = np.radians(30)
f = 299792458.0 / 1e-6
```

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

:::{recipe-figure} custom-incident-fields
```python
angles = theta0 + np.radians(np.linspace(-20, 20, 9))  # rad
scan = np.array([float(energy(a)) for a in angles])  # energy of the scattered field
e0 = float(energy(theta0))
relative = scan / e0
tangent = 1 + float(gradient) / e0 * (angles - theta0)
```

```python
import matplotlib.pyplot as plt

plt.style.use("gfem.plot.light")
fig, ax = plt.subplots(layout="constrained")
ax.plot(np.degrees(angles), relative, "o-", markersize=4, label="solved")
ax.plot(np.degrees(angles), tangent, "--", color="#262626", label="gradient")
ax.set(
    xlabel=r"polar angle $\theta$ (°)",
    ylabel=r"scattered-field energy $W/W_0$ (dimensionless)",
)
ax.legend(loc="best")
plt.show()
```
:::

The function must trace: a NumPy call on the parameters is refused before the
solve. Settings that stay fixed (a waist, an integer) are bound with
`functools.partial` of a module-level function, not put in `parameters`. The
parameters are not read by the measurements that evaluate the field on the
host (cross sections, power flow, far fields).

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

## Limits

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
