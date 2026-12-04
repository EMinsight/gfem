# Point dipoles and Purcell factor

A {term}`point dipole` ({py:obj}`gfem.ElectricDipole`,
{py:obj}`gfem.MagneticDipole`) is a current at one point, such as a molecule
or a quantum dot. Give it to a driven problem as a
{term}`source`: the solve returns its {term}`emitted power`, the power it sends
into each port, and its field, one more column on the same factorization. A
model with dipoles needs no port, only a {term}`perfectly matched layer`,
absorbing faces or walls.

## Place a dipole

The layer's TEM line (0.2 µm × 0.2 µm, metal plates on its $y$ walls, a
{term}`wave port` on its open end, a layer at the far end), with an electric
dipole along $y$ in its air, solved at 1 µm:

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
r0 = np.array([0.07, 0.13, 0.74]) * 1e-6  # m
dipole = gfem.ElectricDipole("d", position=r0, moment=(0, 1e-30, 0))  # C m
problem = gfem.Driven(f0, excite=(), sources=dipole, keep_fields=True)
result = gfem.solve(model, problem, options=gfem.SolverOptions(order=3))

power = result.emitted_power["d"][0]
purcell = gfem.purcell_factor(result, "d", model=model)[0]
guided = abs(result.port_wave("p1", "d")[0]) ** 2
print(f"P = {power:.4e} W, Purcell factor {purcell:.3f}")
print(f"into the port: {guided:.4e} W, beta = {guided / power:.4f}")
```

```text
P = 8.3534e-15 W, Purcell factor 5.968
into the port: 4.1767e-15 W, beta = 0.5000
```

- `excite=()` feeds no port: the solve has the dipole's column only.
- The moment is a peak phasor in C·m. An antenna's current moment $Il$ (A·m) is
  $p = Il / (i\omega)$; a magnetic dipole's moment is in A·m²
  (`gfem.conventions`, Point dipoles).
- `result.emitted_power[name]` is $P = -\tfrac{\omega}{2}
  \operatorname{Im}\left(p^* \cdot E(r_0)\right)$ in W, one value per
  frequency, positive and finite although the exact field at $r_0$ is not.
- `result.port_wave(port, name)` is the {term}`port wave`, outgoing in √W: $|b|^2$
  is the power the dipole sends into the port, and the {term}`beta factor` of
  that port's mode is $\beta = |b|^2 / P$. On a {term}`shared port surface`
  each mode has its own port.

## The Purcell factor and the local density of states

`gfem.purcell_factor(result, name, model=model)` is the {term}`Purcell factor`
$F = P / P_0$, the emitted power over the {term}`bulk power`: the power of the
same dipole in the unbounded material at its position,

$$
P_0^{(p)} = \frac{\mu_0 \mu_r n\, \omega^4 |p|^2}{12 \pi c}, \qquad
P_0^{(m)} = \frac{\mu_0 \varepsilon_r n\, \omega^4 |m|^2}{12 \pi c^3},
\qquad n = \sqrt{\varepsilon_r \mu_r},
$$

read from the model at each frequency. In a non-magnetic medium the local
density of states along the moment is $\rho_p = \rho_0 F$, with
$\rho_0 = \omega^2 n / (\pi^2 c^3)$.

## Where the power goes

The emitted power splits exactly into what the ports carry away, what the layer
takes and what lossy materials absorb. {py:func}`gfem.power_flow` gives the
last two:

```python
field = result.e_field(f0, "d")
radiated = -gfem.power_flow(field, "pml", model=model)
absorbed = 0.0  # -gfem.power_flow(field, ["lossy", ...], model=model)
print(f"port {guided:.4e} + layer {radiated:.4e} + absorbed {absorbed:.1e} W")
print(f"sum / P = {(guided + radiated + absorbed) / power:.8f}")
print(f"radiative efficiency {1 - absorbed / power:.3f}")
```

```text
port 4.1767e-15 + layer 4.1767e-15 + absorbed 0.0e+00 W
sum / P = 1.00000000
radiative efficiency 1.000
```

- The {term}`radiative efficiency` $\eta = 1 - P_\text{abs} / P$ is the share
  that leaves rather than heats the materials: near a metal it falls
  (quenching) while the Purcell factor grows.

## The best orientation

The emitted power is a quadratic form of a real moment: with the fields
$E^{(j)}$ of three unit moments along $x$, $y$, $z$ at the same point and
$M_{ij} = \hat e_i \cdot E^{(j)}(r_0)$, $P(p) = -\tfrac{\omega}{2}\,
p^\mathsf{T} \operatorname{Im}(M)\, p$. The orientation that emits most is the
top eigenvector of $-\operatorname{Im}(M)$, from three columns on one
factorization:

```python
size = 1e-30  # C m
axes = [
    gfem.ElectricDipole(f"d{a}", position=r0, moment=size * np.eye(3)[k])
    for k, a in enumerate("xyz")
]
three = gfem.solve(
    model,
    gfem.Driven(f0, excite=(), sources=axes, keep_fields=True),
    options=gfem.SolverOptions(order=3),
)
M = np.stack([three.e_field(f0, d.name).at(r0) for d in axes], axis=1) / size
omega = 2 * np.pi * f0
form = -omega / 2 * np.imag(M + M.T) / 2  # W per (C m)^2
values, vectors = np.linalg.eigh(form)
best = vectors[:, -1] * np.sign(vectors[np.argmax(abs(vectors[:, -1])), -1])
print(f"best orientation {np.round(best, 3) + 0.0}, P = {values[-1] * size**2:.4e} W")
```

```text
best orientation [0. 1. 0.], P = 8.3534e-15 W
```

Only the imaginary part of $M$ enters, and it converges under refinement.

## Many positions: port waves by reciprocity

For a coupling map, `Driven(source_fields=False)` solves each port's own field
once and reads every dipole's port wave from it by reciprocity:

$$
b_i = -\frac{i\omega}{4}\,\mathbf{p}\cdot\mathbf{E}_i(\mathbf{r}_0),
$$

where $\mathbf{E}_i$ is the field with port $i$ fed 1 W and every other port
terminated. Ten positions along the line, reusing `model`, `f0` and `r0`:

```python
z = np.linspace(0.3, 1.2, 10) * 1e-6  # m, along the line
row = [
    gfem.ElectricDipole(f"z{i}", position=(r0[0], r0[1], zi), moment=(0, 1e-30, 0))
    for i, zi in enumerate(z)
]
coupling = gfem.solve(
    model,
    gfem.Driven(f0, excite=(), sources=row, source_fields=False),
    options=gfem.SolverOptions(order=3),
)
b = coupling.port_waves[0, 0]  # sqrt(W): port p1, one value per position
k0 = 2 * np.pi * f0 / sc.c
slope = np.polyfit(z, np.unwrap(np.angle(b)), 1)[0]
print(f"|b|^2 from {min(abs(b) ** 2):.4e} to {max(abs(b) ** 2):.4e} W")
print(f"phase slope {slope / k0:.4f} k0")
```

```text
|b|^2 from 4.1770e-15 to 4.1770e-15 W
phase slope -1.0000 k0
```

:::{recipe-figure} point-dipoles
```python
own_row = [
    gfem.ElectricDipole(f"z{i}", position=(r0[0], r0[1], zi), moment=(0, 1e-30, 0))
    for i, zi in enumerate(z)
]
own = gfem.solve(
    model,
    gfem.Driven(f0, excite=(), sources=own_row, keep_fields=True),
    options=gfem.SolverOptions(order=3),
)
emitted = np.array([float(own.emitted_power[d.name][0]) for d in own_row])
purcell_row = np.array(
    [float(gfem.purcell_factor(own, d.name, model=model)[0]) for d in own_row]
)
beta_solved = (
    np.array([abs(own.port_wave("p1", d.name)[0]) ** 2 for d in own_row]) / emitted
)
beta_reciprocity = np.abs(np.asarray(b)) ** 2 / emitted
```

```python
import matplotlib.pyplot as plt

plt.style.use("gfem.plot.light")
fig, (top, bottom) = plt.subplots(2, 1, sharex=True, layout="constrained")
top.plot(z * 1e6, purcell_row, "o-", markersize=4)
top.set(ylabel="$F$ (dimensionless)", ylim=(0.0, 1.25 * purcell_row.max()))
bottom.plot(z * 1e6, beta_solved, "o-", markersize=4, label="dipole solved")
bottom.plot(
    z * 1e6, beta_reciprocity, "x", markersize=6, color="#262626", label="reciprocity"
)
bottom.set(
    xlabel="dipole position $z$ (µm)",
    ylabel=r"$\beta$ (dimensionless)",
    ylim=(0.0, 1.0),
)
bottom.legend(loc="lower right")
plt.show()
```
:::

- The cost is one solve per port plus one point overlap per dipole; the values
  match the solved source fields to about $10^{-9}$ relative here.
- On this line $\mathbf{E}_1$ is the TEM field, so $|b|^2$ is the same at every
  position and the phase falls by $k_0$ per metre from the port.
- The dipoles' own fields are not solved: `coupling.emitted_power` is `{}`, and
  `gfem.purcell_factor`, `coupling.e_field(f0, "z0")` and `gfem.far_field`
  raise `ValueError` naming the flag. Solve the positions where $|b|^2 / P$
  matters with `source_fields=True` (the default).

## Magnetic dipoles

A {py:obj}`gfem.MagneticDipole` has the same outputs and $P_0$ with
$\varepsilon_r$ in place of $\mu_r$. Its emitted power converges one order more
slowly than an electric dipole's.

## Line and surface currents

A {term}`current source` is the extended cousin of a dipole: a
{py:obj}`gfem.LineCurrent` carries a uniform current $I$ (A) along a straight
segment from `start` to `end`, a {py:obj}`gfem.SurfaceCurrent` a uniform
tangent density $K$ (A/m) over a parallelogram (`corner`, `sides`), both in
model coordinates (m) and peak phasors. Give them to `Driven(sources=...)`
beside or instead of dipoles; each is one more column and takes the same
outputs (`gfem.conventions`, Line and surface currents).

On the same line, a feed across its gap at 0.74 µm (a current along $y$ from
$y = 0.04$ µm to $0.16$ µm, 1 mA) and a sheet current of 1 mA/m over the
whole cross-section at the same plane:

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
print(f"largest difference {max(abs(b - ref) / abs(ref)):.1e} relative")
```

```text
largest difference 3.4e-14 relative
```

The gradients of a current's outputs are those of a dipole's: material fields,
law parameters and node coordinates, and, in the current's own values,
`current`, `density` (real and imaginary parts), `start`, `end` and `corner`;
`sides` is a fixed value. A traced current parameter needs a uniform sweep
(an adaptive sweep refuses it).

## Accuracy

The emitted power is accurate to 1-3 % at about 50 000 unknowns: order 3 with
elements of $\lambda/5$ (or order 2 at $\lambda/6$) and a layer half a
wavelength thick. Refining around the dipole alone does not help.

## Sweeps and gradients

- The adaptive sweep ({doc}`frequency-sweep`) takes dipoles and gives their
  emitted power and port waves at every grid frequency.
- `emitted_power`, `port_waves` and `purcell_factor` are differentiable with
  respect to material fields and law parameters. For a moment that is real up
  to one phase the gradient costs no extra solve; a circular moment, such as
  $(0, 1, i)/\sqrt2$, costs one adjoint column.
- Node coordinates ({py:func}`gfem.shape.boundary_morph`) are differentiable
  with either dipole.
- The port waves of `source_fields=False` cost one adjoint per port at each
  frequency carrying a cotangent, whatever the number of dipoles.
- A dipole's position and moment are fixed values.

## Limits

- **A position inside one lossless, isotropic material**: a dipole raises a
  `ValueError` on an interface, in a perfectly matched layer region, in an
  excluded volume, outside the mesh, or in a lossy, anisotropic or
  {py:obj}`gfem.MaterialField` material.
- **No boundary or sheet face**: a dipole on a PEC, PMC, absorbing, impedance or
  conductor face, a port face or the boundary of the solve domain raises.
- **A power side clear of the dipole**: `power_flow` refuses a side whose
  outside element layer holds a dipole.
- **Port waves alone under `source_fields=False`**: it takes point dipoles, line
  and surface currents and incident fields (an incident field on an adaptive sweep raises
  `NotImplementedError`), and the model needs a port with a defined wave;
  `excite=()` takes no `keep_fields`.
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
