# Sources on a periodic cell

A {term}`point dipole`, a current or a plane wave on a cell paired with
{py:obj}`gfem.Periodic` ({doc}`periodic-cell`) is the whole lattice's source: a
dipole stands for an infinite array of dipoles, each phased by the Bloch factor
$e^{-i\mathbf{k}\cdot\mathbf{R}}$ of its cell, and a plane wave lights the
lattice as one. Close the open faces with {py:obj}`gfem.FloquetPort` ports
({doc}`floquet-ports`) and read the power each {term}`diffraction order`
carries away.

## A dipole array

An air cell $1\,\mu\mathrm{m} \times 0.8\,\mu\mathrm{m}$, open faces `"top"`
and `"bottom"`, one electric dipole in it, a wavelength of 0.8 µm and a Bloch
vector at 20° from the normal. The dipole must lie inside the cell, off the
paired faces. The meshes here are your own:

```python
import numpy as np
import scipy.constants as sc

import gfem

f = sc.c / 0.8e-6  # Hz
omega = 2 * np.pi * f
air = gfem.Material()
pairs = [gfem.Periodic(("x_min", "x_max")), gfem.Periodic(("y_min", "y_max"))]
base = gfem.Model(
    gfem.Mesh.from_gmsh("dipole_cell.msh", length_unit="um"),
    materials={"air": air},
    boundaries=pairs,
)
k = base.bloch_wave_vector("top", f, theta=np.radians(20.0), phi=np.radians(30.0))
ports = [
    gfem.FloquetPort(
        f"{face} {m:+d},{n:+d} {pol}", face, order=(m, n), polarization=pol
    )
    for face in ("top", "bottom")
    for m, n in base.propagating_orders(face, f, wave_vector=k)
    for pol in ("TE", "TM")
]
model = base.replace(ports=ports)

moment = np.array([1.0, 0.3j, 0.7]) * 1e-30  # C m
dipole = gfem.ElectricDipole("d", position=(0.35e-6, 0.27e-6, 1.0e-6), moment=moment)
problem = gfem.Driven(f, excite=(), sources=dipole, wave_vector=k)
result = gfem.solve(model, problem, options=gfem.SolverOptions(order=3))

power = result.emitted_power["d"][0]  # W per cell
orders = {p.name: abs(result.port_wave(p.name, "d")[0]) ** 2 for p in ports}
factor = power / gfem.bulk_power(dipole, omega)  # the array factor
```

- `emitted_power` is the power of one cell of the phased array, in W.
  Lossless and open on both faces, it equals $\sum |b|^2$ over the ports.
- `port_wave(port, "d")` is the wave of one order and polarization, in √W:
  $|b|^2$ is the power that order carries per cell.
- The array factor $F = P / P_0$ divides by the {term}`bulk power` of one
  isolated dipole. It is not a {term}`Purcell factor`: the cell's dipole is
  every dipole of the lattice, and {py:obj}`gfem.purcell_factor` refuses a
  periodic model.

## The closed form

In a homogeneous lossless medium ($\mu = \mu_0\mu_r$, $k = k_0 n$) the array
radiates a plane wave per order $\boldsymbol\kappa = \mathbf{k}_t +
m\mathbf{b}_1 + n\mathbf{b}_2$ into each half-space, with
$\beta = \sqrt{k^2 - |\boldsymbol\kappa|^2}$ and $A$ the cell area:

$$
P_\mathrm{TE} = \frac{\omega^3 \mu\, |\mathbf{p}\cdot\hat{\mathbf{s}}|^2}{8 A \beta},
\qquad
P_\mathrm{TM} = \frac{\omega^3 \mu\,
\left|\beta\,\mathbf{p}\cdot\hat{\boldsymbol\kappa} -
|\boldsymbol\kappa|\,\mathbf{p}\cdot\hat{\mathbf{n}}\right|^2}{8 A \beta k^2},
$$

where $\hat{\mathbf{s}} = \hat{\mathbf{e}}_3 \times \hat{\boldsymbol\kappa}$ and
$\hat{\mathbf{n}}$ points out of the half-space. The emitted power is their sum
over the propagating orders, both sides and both polarizations:

```python
k0 = omega / sc.c
area = 1.0e-6 * 0.8e-6  # m^2
b = (2 * np.pi / 1.0e-6, 2 * np.pi / 0.8e-6)  # rad/m, reciprocal lattice
exact = {}
for m in range(-4, 5):
    for n in range(-4, 5):
        kappa = np.array([k[0] + m * b[0], k[1] + n * b[1]])
        q = np.hypot(*kappa)
        if q >= k0:
            continue  # evanescent: no power
        beta = np.sqrt(k0**2 - q**2)
        khat = kappa / q if q else np.array([1.0, 0.0])
        along = khat @ moment[:2]
        across = -khat[1] * moment[0] + khat[0] * moment[1]
        scale = omega**3 * sc.mu_0 / (8 * area * beta)
        for face, normal in (("top", 1.0), ("bottom", -1.0)):
            exact[f"{face} {m:+d},{n:+d} TE"] = scale * abs(across) ** 2
            tm = beta * along - q * normal * moment[2]
            exact[f"{face} {m:+d},{n:+d} TM"] = scale * abs(tm) ** 2 / k0**2
```

`exact` matches `orders` and `sum(exact.values())` matches `power`, to the
discretization error of the mesh and `order`. Keep the period between
$\lambda/2$ and $1.5\lambda$ for a few orders.

- Across the Brillouin zone the mean of $F$ is 1: the isolated dipole is the
  zone average of the arrays. For a period well under $\lambda$ only the
  specular order propagates and $F = 3\lambda^2 / (4\pi A)$ for an in-plane
  dipole at normal incidence.
- Where an order nears grazing, $\beta \to 0$ and its power grows as
  $1/\beta$: a {term}`Rayleigh anomaly`. The emitted power is large and
  sensitive to the period and the frequency there, and the order needs a port
  from the moment it opens.

## A plane wave on a cell

A plane wave whose in-plane wave vector is the solve's `wave_vector` (modulo a
reciprocal lattice vector) is Bloch-periodic. A rod in an air background,
between two Floquet faces it does not touch:

```python
rod_model = gfem.Model(
    gfem.Mesh.from_gmsh("rod_cell.msh", length_unit="um"),
    materials={"air": air, "rod": gfem.Material(eps_r=4.0)},
    boundaries=pairs,
    ports=ports,
    background=air,
)
wave = gfem.PlaneWave(
    "w", theta=np.pi - np.radians(20.0), phi=np.radians(30.0), polarization="TE"
)
lit = gfem.Driven(f, excite=(), sources=wave, wave_vector=k, keep_fields=True)
scattered = gfem.solve(rod_model, lit, options=gfem.SolverOptions(order=3))
into_order = abs(scattered.port_wave("bottom +0,+0 TE", "w")[0]) ** 2
```

- `port_wave` of a plane wave is the {term}`scattered field`'s wave in that
  order, per cell: the incident wave and the background's own reflection are
  not in it. `e_field(f, "w")` is the total field.
- A wave off the lattice raises, and the message gives the vector to pass.
  `Model.bloch_wave_vector` builds it from the angles; at normal incidence
  leave `wave_vector` out.

## What is refused

- **Beams**: a Gaussian, Laguerre-Gaussian or Bessel beam is not
  Bloch-periodic. Give a periodic field as {py:obj}`gfem.IncidentField`; its
  quasi-periodicity is checked.
- **No truncation**: a cell without a Floquet port or a
  {term}`perfectly matched layer` on its open faces has no radiating
  exterior.
- **A scatterer on a Floquet face**: the scattered field leaves through that
  face in the background's medium.
- **A source on a seam**: a dipole on a periodic face, or a current crossing
  one, raises: shift the cell.
- **Reciprocity at a nonzero wave vector**: `source_fields=False` needs a
  symmetric operator; solve with the default.
- **Gradients**: beside a dipole or current, node coordinates, a current's
  amplitude and position and the wave vector raise
  {py:obj}`gfem.NonDifferentiableError`; material fields, port waves and the
  emitted power are kept. Any gradient through an incident field on a periodic
  cell raises.
- **One process**: MPI ranks raise.
- **Cross sections**: an incident field on a periodic cell is an infinite
  array, and {py:obj}`gfem.cross_sections` refuses it.
