# Cross sections

{py:obj}`gfem.cross_sections` gives the extinction, absorption and
scattering {term}`cross sections` of the {term}`scatterer` under an
{term}`incident field`: the power removed from the incident field, the power
the scatterer absorbs and the power the {term}`scattered field` carries out,
each divided by the {term}`incident intensity`, in m². They come from one exact
power balance of the solved fields, read on the {term}`truncation layer`.

## Cross sections of a sphere

The sphere of {doc}`incident-fields` ($\varepsilon = 4 - i$, radius 0.25 µm,
$ka = \pi/2$) under the same two plane waves, solved at order 3:

```python
import numpy as np
import scipy.constants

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
waves = (
    gfem.PlaneWave("te", theta=theta, phi=0.0, polarization="TE"),
    gfem.PlaneWave("tm", theta=theta, phi=0.0, polarization="TM"),
)
f = scipy.constants.c / 1e-6
problem = gfem.Driven(f, sources=waves, keep_fields=True)
result = gfem.solve(model, problem, options=gfem.SolverOptions(order=3))

for name in ("te", "tm"):
    xs = gfem.cross_sections(result, name, model=model)
    ext, ab, sca = (
        float(x[0]) * 1e12 for x in (xs.extinction, xs.absorption, xs.scattering)
    )
    print(
        f"{name}: extinction {ext:.4f}, absorption {ab:.4f}, scattering {sca:.4f} um^2"
    )
```

```text
te: extinction 0.6012, absorption 0.2214, scattering 0.3798 um^2
tm: extinction 0.6019, absorption 0.2224, scattering 0.3795 um^2
```

A sphere scatters both polarizations alike; the columns differ by the mesh.

## Compare with Mie

Compare with the Mie series at the radius of the sphere's meshed volume, not
the nominal one (2-3 % off). The Bohren-Huffman
series takes the index $m = \sqrt{\varepsilon' + i\varepsilon''}$ for gfem's
$\varepsilon = \varepsilon' - i\varepsilon''$:

```python
from scipy.special import spherical_jn, spherical_yn


def mie(eps, x):
    """Extinction, absorption, scattering efficiencies at size parameter x."""
    n = np.arange(1, int(x + 4 * x ** (1 / 3) + 8))
    m = np.sqrt(np.conj(eps))

    def psi(z):
        return z * spherical_jn(n, z)

    def dpsi(z):
        return spherical_jn(n, z) + z * spherical_jn(n, z, derivative=True)

    h = spherical_jn(n, x) + 1j * spherical_yn(n, x)
    xi = x * h
    dxi = h + x * (spherical_jn(n, x, True) + 1j * spherical_yn(n, x, True))
    a = (m * psi(m * x) * dpsi(x) - psi(x) * dpsi(m * x)) / (
        m * psi(m * x) * dxi - xi * dpsi(m * x)
    )
    b = (psi(m * x) * dpsi(x) - m * psi(x) * dpsi(m * x)) / (
        psi(m * x) * dxi - m * xi * dpsi(m * x)
    )
    q_ext = 2 / x**2 * np.sum((2 * n + 1) * np.real(a + b))
    q_sca = 2 / x**2 * np.sum((2 * n + 1) * (abs(a) ** 2 + abs(b) ** 2))
    return q_ext, q_ext - q_sca, q_sca


p = np.asarray(mesh.nodes)[mesh.tetrahedra[mesh.elements("sphere")]]
volume = (
    abs(
        np.einsum(
            "ij,ij->i",
            np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]),
            p[:, 3] - p[:, 0],
        )
    ).sum()
    / 6
)
radius = (3 * volume / (4 * np.pi)) ** (1 / 3)
k = 2 * np.pi / 1e-6
reference = np.array(mie(4 - 1j, k * radius)) * np.pi * radius**2 * 1e12
xs = gfem.cross_sections(result, "te", model=model)
measured = np.array(
    [float(x[0]) * 1e12 for x in (xs.extinction, xs.absorption, xs.scattering)]
)
print(f"Mie at a_vol = {radius * 1e6:.4f} um: {np.round(reference, 4)} um^2")
print(f"error: {np.round(100 * (measured / reference - 1), 2)} %")
```

```text
Mie at a_vol = 0.2410 um: [0.6053 0.2263 0.3789] um^2
error: [-0.67 -2.19  0.23] %
```

:::{recipe-figure} cross-sections
```python
from scipy.constants import c

wavelength = np.linspace(0.7e-6, 1.5e-6, 9)  # m
sweep = gfem.solve(
    model,
    gfem.Driven(c / wavelength, sources=waves[:1], keep_fields=True),
    options=gfem.SolverOptions(order=3),
)
swept = gfem.cross_sections(sweep, "te", model=model)
dense = np.linspace(0.7e-6, 1.5e-6, 81)
mie_curves = (
    np.pi * radius**2 * np.array([mie(4 - 1j, 2 * np.pi * radius / w) for w in dense]).T
)
```

```python
import matplotlib.pyplot as plt

plt.style.use("gfem.plot.light")
fig, ax = plt.subplots(layout="constrained")
for name in ("extinction", "absorption", "scattering"):
    ax.plot(
        wavelength * 1e6,
        np.asarray(getattr(swept, name)) * 1e12,
        "o-",
        markersize=4,
        label=name,
    )
for row, curve in enumerate(mie_curves):
    ax.plot(
        dense * 1e6,
        curve * 1e12,
        "--",
        color="#262626",
        lw=0.9,
        label="Mie" if row == 0 else None,
    )
ax.set(xlabel="wavelength (µm)", ylabel="cross section (µm$^2$)", ylim=(0, None))
ax.legend()
plt.show()
```
:::

Absorption converges slowest: it lives inside the sphere, at half the vacuum
wavelength. Elements of a sixth of that wavelength bring each of
the three within 0.5 % of Mie.

## Sweep a spectrum adaptively

With `sweep="adaptive"` the cross sections come at every grid frequency from a {term}`reduced model` built on a few full solves
({doc}`frequency-sweep`). The sphere at order 1, 41 frequencies over 0.9 to
1.1 µm wavelengths, against the uniform sweep:

```python
wave = waves[0]
tau = 1e-4
c0 = scipy.constants.c
grid = np.linspace(c0 / 1.1e-6, c0 / 0.9e-6, 41)
# tolerance, the expansion of the incident load, is a tenth of tau or less.
options = gfem.SolverOptions(
    order=1, linear_solver="direct", adaptive_tolerance=tau, tolerance=1e-5
)
spectra = {}
for sweep in ("uniform", "adaptive"):
    problem = gfem.Driven(grid, sources=(wave,), keep_fields=True, sweep=sweep)
    res = gfem.solve(model, problem, options=options)
    xs = gfem.cross_sections(res, "te", model=model)
    spectra[sweep] = np.array(
        [np.asarray(x) * 1e12 for x in (xs.extinction, xs.absorption, xs.scattering)]
    )
    if sweep == "adaptive":
        solved = int(np.sum(res.sweep.solved))

error = np.max(np.abs(spectra["adaptive"] / spectra["uniform"] - 1))
print(f"under a third of the grid solved in full: {solved < grid.size / 3}")
print(f"cross sections within 100 tau of the uniform sweep: {error < 100 * tau}")
```

```text
under a third of the grid solved in full: True
cross sections within 100 tau of the uniform sweep: True
```

About a quarter of the grid is solved in full (`res.sweep.solved`). The sweep
certifies $\tau$ (`adaptive_tolerance`) at its last samples; between them the
field is off by tens of $\tau$, and the cross sections inherit it (scattering
doubles it, times the total-to-scattered field norm ratio). Keep `tolerance` at
a tenth of $\tau$ or less. The incident load is read from a Chebyshev
expansion of about $a$ terms plus a few per decade of `tolerance`, with
$a = \pi n R (1/\lambda_\text{min} - 1/\lambda_\text{max})$ for background
index $n$ and domain half-extent $R$; each term holds one field-sized vector
per source, so a large domain or band costs memory. A broad, low-$Q$ band
gains modestly, sharp resonances and dense grids more. Below about 20
frequencies, keep the uniform sweep.

## How the power balance is read

The {term}`truncation layer` is the physical elements touching the
{term}`perfectly matched layer` or an absorbing face. With $u$ the total field,
$b$ the incident load, $e_s$ the scattered field and $\operatorname{flux}$ the
residual form of {py:obj}`gfem.power_flow` out of the elements $S$ inside that
layer:

$$
P_\text{sca} = \operatorname{flux}(e_s), \qquad
P_\text{abs} = \frac{\operatorname{Im}(u_S^H b)}{2\omega\mu_0} - \operatorname{flux}(u),
\qquad P_\text{ext} = P_\text{abs} + P_\text{sca}.
$$

Any set of elements holding the scatterer gives the same three numbers, and
extinction is absorption plus scattering exactly. A Poynting integral of
point-sampled fields over a sphere has neither property.

## The intensity of each source

The powers are divided by:

- {py:obj}`gfem.PlaneWave`: $|E_0|^2 / (2\eta)$, $\eta$ the wave impedance
  of the background, or of the layer the wave comes from in a stack
  (`xs.intensity` holds it);
- {py:obj}`gfem.GaussianBeam`: its {term}`focal intensity` at each frequency,
  `beam.focal_intensity(f, model=model)`: a beam wide against the scatterer
  then gives the plane wave's cross sections;
- {py:obj}`gfem.IncidentField`: the `intensity=` you pass, W/m², a number or
  one per kept frequency: gfem cannot tell the intensity of a field it only
  evaluates. Passing `intensity=` for a plane wave or a beam is refused, so
  each source has one normalization.

## On a substrate

On a layered {py:obj}`gfem.Background` the same balance holds and the incident
field is the stack's own solution, reflections included.
Extinction is the power the scatterer removes from that stack field;
scattering is what the scattered field carries to the truncation. Every layer
must be lossless, or its loss would count as absorption.

## Absorption per region

For one region's absorption, use {py:obj}`gfem.power_flow` on the source's
total field ({doc}`incident-fields`): `-power_flow(result.e_field(f, "te"),
"sphere", model=model)` is the absorbed power in W.

## Symmetry-reduced models

A scatterer and an incident field that a plane maps onto themselves need
half the mesh. Mesh one side and declare the plane with
`symmetry_planes=gfem.SymmetryPlane("y", "PMC")` in {py:obj}`gfem.Model`
(up to three, one per axis, at `position=` in m); gfem places the wall on the
plane.

The wall is the one the incident field satisfies on the plane: `"PEC"` where
its $E$ is normal to the plane, `"PMC"` where its $E$ is tangential (its $H$
normal). gfem checks the symmetry of the mesh, the materials, the truncation
layer and the source, and refuses with the offending region named when the
full device is not its own mirror image. {py:obj}`gfem.cross_sections`,
{py:obj}`gfem.power_flow`, {py:obj}`gfem.dissipated_power` and
{py:obj}`gfem.electric_energy` then report the full device: the meshed part
and its $2^n - 1$ images for $n$ planes, over the same incident intensity. A
sphere meshed on $y \ge 0$ with a PMC plane gives the cross sections of the
whole sphere.

A plain {py:obj}`gfem.PEC` or {py:obj}`gfem.PMC` on a mirror surface, with no
declared plane, still reports the meshed part, $2^{-n}$ of the full cross
sections: gfem cannot tell such a wall from a physical one.
Only {py:obj}`gfem.Driven`, {py:obj}`gfem.Eigenmode` and
{py:obj}`gfem.PortMode` honour planes; other problems, and
{py:obj}`gfem.multipoles`, refuse a model that declares them
(`model.replace(symmetry_planes=())` gives the plain model).

## Gradients

Under {py:obj}`jax.grad`, a {py:obj}`gfem.MaterialField` in the scatterer gets
its gradient, so maximizing absorption is an objective, as is a shape design
({py:func}`gfem.shape.boundary_morph`), also one that touches the truncation
layer. The source, its intensity and the
frequency are static. An adaptive sweep keeps the material gradient and
refuses node coordinates and background-stack planes: use the uniform sweep for
a shape design.

To check the shape gradient, grow the sphere by a normal displacement $t$ of
its surface. The slope $d\sigma/dt$ is the Mie slope
$d\sigma/da$ at the meshed radius times how fast that radius grows,
$da_\text{vol}/dt$:

```python
import jax
import jax.numpy as jnp

morph = gfem.shape.boundary_morph(model, "shell", grows="sphere")
sphere = mesh.tetrahedra[mesh.elements("sphere")]


def volume_radius(t):
    p = morph(t).nodes[sphere]
    v = jnp.abs(
        jnp.einsum(
            "ij,ij->i",
            jnp.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]),
            p[:, 3] - p[:, 0],
        )
    ).sum()
    return (v / 8 / jnp.pi) ** (1 / 3)


def absorbed_and_scattered(t):
    moved = model.replace(mesh=morph(t))
    problem = gfem.Driven(f, sources=waves[:1], keep_fields=True)
    res = gfem.solve(moved, problem, options=gfem.SolverOptions(order=3))
    xs = gfem.cross_sections(res, "te", model=moved)
    return 1e12 * jnp.stack([xs.absorption[0], xs.scattering[0]])


ab, sca = jax.jacrev(absorbed_and_scattered)(0.0) * 1e-6
gfem_slope = np.array([ab + sca, ab, sca])

h = 1e-4 * radius
mie_at = [
    np.array(mie(4 - 1j, k * (radius + i * h))) * np.pi * (radius + i * h) ** 2
    for i in (-2, -1, 1, 2)
]
dmie = (8 * (mie_at[2] - mie_at[1]) - (mie_at[3] - mie_at[0])) / (12 * h)
mie_slope = dmie * float(jax.grad(volume_radius)(0.0)) * 1e6
print(f"gfem: {np.round(gfem_slope, 4)} um^2/um")
print(f"Mie:  {np.round(mie_slope, 4)} um^2/um")
print(f"error: {np.round(100 * (gfem_slope / mie_slope - 1), 2)} %")
```

```text
gfem: [5.1789 1.1344 4.0446] um^2/um
Mie:  [5.3286 1.337  3.9916] um^2/um
error: [ -2.81 -15.16   1.33] %
```

The gradient is the exact derivative of the meshed problem; the gap to Mie is
the mesh's, largest for absorption, inside the coarsely resolved sphere. A
finer sphere brings the three slopes within 1.5 % of Mie.

## Across ranks

On a result of a {term}`distributed solve`, {py:obj}`gfem.cross_sections`
and {py:obj}`gfem.power_flow` are collective calls: call them on every rank,
and every rank gets the same numbers ({doc}`distributed-solve`).

## Limits

- **Incident-field columns only**: a port column has no cross sections.
- **Kept fields**: solve with `keep_fields=True`.
- **One intensity per source**: see above.
- **A background truncation layer**: a scatterer reaching it is refused; leave
  one background element between, or use {py:obj}`gfem.power_flow`.
- **Lossless backgrounds**: a lossy background or stack layer is refused.
- **Wave ports outside the side**: a side reaching a wave port's face is
  refused; keep the port one element outside it.
- **Power flow of an incident column**: {py:obj}`gfem.power_flow` refuses the
  incident part and a side holding layer elements.
