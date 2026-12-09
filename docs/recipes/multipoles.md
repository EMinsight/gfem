# Multipole decomposition

{py:obj}`gfem.multipoles` reads the field a {term}`scatterer` radiates under an
{term}`incident field` as a sum of electric and magnetic multipoles about an
origin you choose: a {term}`multipole decomposition`. It gives the
{term}`multipole coefficients`, the {term}`partial scattering cross section` of
each multipole and the {term}`exact multipole moments` of the dipoles and
quadrupoles. Here: a silicon-like sphere ($\varepsilon = 12.25$,
radius about 0.24 µm) where its electric and magnetic dipoles are equal.

## The call

The sphere of {doc}`cross-sections`, lossless, at $ka = 0.7839$ of its meshed
volume (the first Kerker point of an index-3.5 sphere, $\lambda_0 \approx
1.93$ µm). One solve at order 3 holds every reading below:

```python
import numpy as np

import gfem

gfem.data.fetch("sphere.msh")
mesh = gfem.Mesh.from_gmsh("sphere.msh", length_unit="um")

# the radius of the sphere of the same volume as the meshed one, m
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

c0 = 299792458.0
f = 0.783916362855 * c0 / (2 * np.pi * radius)  # Hz

air = gfem.Material()
model = gfem.Model(
    mesh,
    materials={"sphere": gfem.Material(eps_r=12.25), "air": air, "pml": air},
    pml=gfem.PML("pml"),
    background=air,
)
wave = gfem.PlaneWave("z", theta=0, polarization="TM")
problem = gfem.Driven(f, sources=(wave,), keep_fields=True)
result = gfem.solve(model, problem, options=gfem.SolverOptions(order=3))

mp = gfem.multipoles(result, "z", model=model)
print(f"wavelength {c0 / f * 1e6:.4f} um, degrees up to {mp.lmax}")
```

```text
wavelength 1.9316 um, degrees up to 7
```

The solve keeps its fields, as for {py:obj}`gfem.cross_sections`. The wave
comes along $+z$ with $E$ along $x$; the sphere sits at the default
{term}`multipole origin`, the model origin. The result is a
{py:obj}`gfem.Multipoles`.

## Partial cross sections

The {term}`partial scattering cross section` of the electric (E) and magnetic
(M) multipole of each {term}`degree <Multipole degree>` $l$ is
$k^{-2}\sum_m|\alpha_{lm}|^2$ and $k^{-2}\sum_m|\beta_{lm}|^2$, in m², over the
{term}`incident intensity`. `electric_scattering` and `magnetic_scattering`
hold them, one column per degree:

```python
um2 = 1e12
sigma_e = np.asarray(mp.electric_scattering)[0] * um2  # per degree
sigma_m = np.asarray(mp.magnetic_scattering)[0] * um2
ed, eq = sigma_e[:2]
md, mq = sigma_m[:2]
print(f"ED {ed:.4f}  MD {md:.4f}  EQ {eq:.6f}  MQ {mq:.7f} um^2")
print(f"ED / MD = {ed / md:.3f}")
```

```text
ED 0.1908  MD 0.1827  EQ 0.000207  MQ 0.0000072 um^2
ED / MD = 1.044
```

The dipoles carry almost all of the scattering and are nearly equal; the
quadrupoles are a thousandth of it.

## Compare with Mie

For a sphere the coefficients are the Bohren-Huffman $a_l$ and $b_l$, and the
partial cross sections are $2\pi(2l+1)|a_l|^2/k^2$ and
$2\pi(2l+1)|b_l|^2/k^2$. Compare at the radius of the sphere of equal volume:

```python
from scipy.special import spherical_jn, spherical_yn


def mie(eps, x, lmax):
    """Bohren-Huffman a_l, b_l for l = 1..lmax at size parameter x."""
    n = np.arange(1, lmax + 1)
    m = np.sqrt(np.conj(eps))  # their e^{-i omega t} index, for gfem's eps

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
    return a, b


k = mp.wavenumber[0]
a, b = mie(12.25, k * radius, 2)
l = np.arange(1, 3)
mie_e = 2 * np.pi * (2 * l + 1) * abs(a) ** 2 / k**2 * um2
mie_m = 2 * np.pi * (2 * l + 1) * abs(b) ** 2 / k**2 * um2
gfem_e = np.asarray(mp.electric_scattering)[0, :2] * um2
gfem_m = np.asarray(mp.magnetic_scattering)[0, :2] * um2
print(f"Mie at a_vol = {radius * 1e6:.4f} um")
error_e = np.round(100 * (gfem_e / mie_e - 1), 2)
error_m = np.round(100 * (gfem_m / mie_m - 1), 2)
print(f"E, l = 1, 2: Mie {mie_e[0]:.4f} {mie_e[1]:.2e} um^2, error {error_e} %")
print(f"M, l = 1, 2: Mie {mie_m[0]:.4f} {mie_m[1]:.2e} um^2, error {error_m} %")
```

```text
Mie at a_vol = 0.2410 um
E, l = 1, 2: Mie 0.1869 1.98e-04 um^2, error [2.07 4.76] %
M, l = 1, 2: Mie 0.1869 9.95e-06 um^2, error [ -2.27 -27.3 ] %
```

:::{recipe-figure} multipoles
```python
degrees = np.arange(1, 4)  # beyond degree 3 gfem reads the mesh's noise floor, not Mie
a3, b3 = mie(12.25, k * radius, 3)
mie_e3 = 2 * np.pi * (2 * degrees + 1) * abs(a3) ** 2 / k**2 * um2
mie_m3 = 2 * np.pi * (2 * degrees + 1) * abs(b3) ** 2 / k**2 * um2
```

```python
import matplotlib.pyplot as plt

plt.style.use("gfem.plot.light")
fig, ax = plt.subplots(layout="constrained")
ax.semilogy(degrees, sigma_e[:3], "o", markersize=5, label="electric")
ax.semilogy(degrees, sigma_m[:3], "s", markersize=5, label="magnetic")
ax.semilogy(degrees, mie_e3, "--", color="#262626", lw=0.9, label="Mie")
ax.semilogy(degrees, mie_m3, "--", color="#262626", lw=0.9)
ax.set_xlabel("multipole degree $l$ (dimensionless)")
ax.set_ylabel(r"partial cross section (µm$^2$)")
ax.set_xticks(degrees)
ax.legend()
plt.show()
```
:::

The dipoles agree with the series to about 2 %; the quadrupoles' larger
relative errors cost nothing in the sum. The errors belong to this mesh and
order.

## Coefficients by degree and order

`mp.alpha` and `mp.beta` hold the dimensionless coefficients in flat order, one
row per kept frequency. `mp.index(l, m)` gives the position of one, and `mp.l`
and `mp.m` the degree and order of each, to build masks:

```python
alpha = np.asarray(mp.alpha)[0]
beta = np.asarray(mp.beta)[0]
for l_, m_ in ((1, -1), (1, 0), (1, 1)):
    j = mp.index(l_, m_)
    print(f"l={l_} m={m_:+d}: |alpha| {abs(alpha[j]):.4f}  |beta| {abs(beta[j]):.4f}")
dipole = np.asarray(mp.l) == 1
power = abs(alpha) ** 2 + abs(beta) ** 2
fraction = power[dipole].sum() / power.sum()
print(f"dipole fraction of the partial scattering cross sections: {fraction:.5f}")
```

```text
l=1 m=-1: |alpha| 1.0056  |beta| 0.9837
l=1 m=+0: |alpha| 0.0012  |beta| 0.0057
l=1 m=+1: |alpha| 1.0038  |beta| 0.9825
dipole fraction of the partial scattering cross sections: 0.99943
```

A plane wave along $z$ polarized along $x$ only drives $m = \pm1$; the $m = 0$
coefficients are the mesh's error. They are per the {term}`incident amplitude`
`mp.incident_amplitude`, complex, with its phase at the model origin.

## Kerker and Huygens

The exact dipoles are in SI units: `mp.electric_dipole` $p$ in C·m and
`mp.magnetic_dipole` $m$ in A·m², of shape `(frequencies, 3)`. The first
{term}`Kerker condition` for a wave along $z$ is $p_x = m_y/v$, with $v$ the
speed of light in the background. Where it holds the dipoles scatter nothing
backward:

```python
p = np.asarray(mp.electric_dipole)[0]
m = np.asarray(mp.magnetic_dipole)[0]
print(f"p_x = {p[0]:.4e} C m, m_y / v = {m[1] / c0:.4e} C m")
print(f"(m_y / v) / p_x = {m[1] / c0 / p[0]:.4f}")

angles = np.array([0.0, np.pi])
ff = gfem.far_field(result, "z", angles, np.zeros(2), model=model)
forward, backward = np.asarray(ff.intensity)[0]
print(f"backward / forward intensity = {backward / forward:.2e}")
```

```text
p_x = 1.4971e-30-5.2638e-31j C m, m_y / v = 1.4739e-30-4.8862e-31j C m
(m_y / v) / p_x = 0.9784+0.0176j
backward / forward intensity = 2.34e-04
```

:::{recipe-figure} multipoles-field
```python
from scipy.constants import mu_0
from scipy.ndimage import gaussian_filter

e_field = result.e_field(f, "z")
# |E| in the plane y = 0, the plane of the incident field. The normal component of
# E jumps by the permittivity ratio across the sphere and across element faces,
# which would draw the mesh: five planes 0.015 um apart are averaged and each
# component is smoothed with a Gaussian of 0.015 um (a lambda/129).
side = np.linspace(-0.6, 0.6, 201) * 1e-6
planes = [
    gfem.sample(e_field, x=side, y=dy * 1e-6, z=side).values
    for dy in (-0.03, -0.015, 0.0, 0.015, 0.03)
]
mean = np.nan_to_num(np.mean(planes, axis=0))
sigma = 0.015e-6 / (side[1] - side[0])  # in samples
cut_v_per_m = np.sqrt(
    sum(
        gaussian_filter(mean[..., i].real, sigma) ** 2
        + gaussian_filter(mean[..., i].imag, sigma) ** 2
        for i in range(3)
    )
)
# The power flow (1/2) Re(E x H*) on a coarse cube, with H = B / mu_0 from the
# solver's own curl of E: exact on each element, so nothing is differenced across
# the sphere's surface, where the normal component of E jumps.
cube = np.linspace(-0.8, 0.8, 33) * 1e-6
xs, ys, zs = np.meshgrid(cube, cube, cube, indexing="ij")
points = np.column_stack([xs.ravel(), ys.ravel(), zs.ravel()])
e = np.nan_to_num(np.asarray(e_field.at(points)))
h = np.nan_to_num(np.asarray(e_field.b().at(points))) / mu_0
flow = (0.5 * np.real(np.cross(e, np.conj(h)))).reshape(33, 33, 33, 3)
# The sphere's outer surface is the boundary of its tetrahedra.
tets = np.asarray(mesh.tetrahedra)[mesh.elements("sphere")]
```

```python
import numpy as np
import pyvista as pv

import gfem.plot

plotter = pv.Plotter(theme=gfem.plot.theme("light"))
# |E| in the plane of the incident field.
x, z = np.meshgrid(side, side)
plane = pv.StructuredGrid(x, np.zeros_like(x), z)
plane["|E| (V/m)"] = cut_v_per_m.ravel(order="F")  # pyvista orders the points x fastest
plotter.add_mesh(
    plane,
    cmap="gfem_magnitude",
    clim=(0.0, cut_v_per_m.max()),
    scalar_bar_args={"title": "|E| (V/m)"},
)
sphere = pv.UnstructuredGrid({pv.CellType.TETRA: tets}, np.asarray(mesh.nodes))
plotter.add_mesh(sphere.extract_surface(algorithm=None), color="lightgrey", opacity=0.5)
# Streamlines of the power flow, in tubes: a square grid of seeds upstream of the
# sphere, where the wave arrives.
cloud = pv.ImageData(
    dimensions=(33, 33, 33), spacing=(cube[1] - cube[0],) * 3, origin=(cube[0],) * 3
)
cloud["S"] = np.transpose(flow, (2, 1, 0, 3)).reshape(-1, 3)  # x fastest
grid = np.array([-0.3, -0.15, 0.0, 0.15, 0.3]) * 1e-6
sx, sy = np.meshgrid(grid, grid)
seeds = np.column_stack([sx.ravel(), sy.ravel(), np.full(sx.size, -0.72e-6)])
lines = cloud.streamlines_from_source(pv.PolyData(seeds), vectors="S", max_length=3e-6)
plotter.add_mesh(lines.tube(radius=6.4e-9, n_sides=6), color=plotter.theme.font.color)
plotter.show()
```
:::

The dipoles are equal to a few percent, and the backward intensity is four
orders of magnitude under the forward one; what is left is the quadrupoles'.

## Anapoles: two calls

An {term}`anapole` is a scatterer whose exact electric dipole vanishes, $p = 0$,
because a long-wavelength electric dipole and a {term}`toroidal dipole` cancel.
{py:obj}`gfem.current_moments` reads them from the {term}`induced current` and
the {term}`current moments` of the same result, with the same `origin`:

```python
cm = gfem.current_moments(result, "z", model=model)
p0 = np.asarray(cm.long_wavelength_dipole)[0]
t = np.asarray(cm.toroidal_dipole)[0]
ikt = 1j * k * t
norm = np.linalg.norm
print(f"|p| {norm(p):.4e}, |p0| {norm(p0):.4e}, |ikT| {norm(ikt):.4e} C m")
print(f"|p - (p0 - ikT)| / |p| = {norm(p - (p0 - ikt)) / norm(p):.4f}")
```

```text
|p| 1.5869e-30, |p0| 1.6560e-30, |ikT| 7.0144e-32 C m
|p - (p0 - ikT)| / |p| = 0.0007
```

`gfem.multipoles` gives the exact $p$, which carries the whole expansion, and
`gfem.current_moments` the {term}`long-wavelength dipole` $p_0$ and the toroidal
dipole $T$ that explain it, $p \approx p_0 - ikT$ under gfem's $e^{+i\omega t}$.
Read an anapole from the exact $p$, which goes through zero; $p_0 = ikT$ is a
rough guide to where.

## Check against the cross sections

The partial cross sections add up to the scattering cross section that
{py:obj}`gfem.cross_sections` measures as a power balance:

```python
xs = gfem.cross_sections(result, "z", model=model)
mp_sca = float(mp.scattering[0]) * um2
xs_sca = float(xs.scattering[0]) * um2
print(f"multipoles {mp_sca:.4f} um^2, cross_sections {xs_sca:.4f} um^2")
print(f"gap {100 * (mp_sca / xs_sca - 1):.2f} %")
```

```text
multipoles 0.3737 um^2, cross_sections 0.3739 um^2
gap -0.06 %
```

They are two discretizations of one power: they agree to the mesh.

## Origin and degree cap

The partial cross sections depend on the {term}`multipole origin`; their sum
does not. Move it with `origin=` (m, model coordinates). The degree cap is
`lmax=`, by default Wiscombe's count for the scatterer's size about the origin;
raise it to check the tail:

```python
moved = gfem.multipoles(result, "z", model=model, origin=(0.1e-6, 0.0, 0.0))
more = gfem.multipoles(result, "z", model=model, lmax=10)
ed_moved = float(moved.electric_scattering[0, 0]) * um2
md_moved = float(moved.magnetic_scattering[0, 0]) * um2
print(f"origin moved 0.1 um: ED {ed_moved:.4f}, MD {md_moved:.4f} um^2")
print(
    f"sum {float(moved.scattering[0]) * um2:.4f} um^2, "
    f"{float(mp.scattering[0]) * um2:.4f} um^2 at the model origin"
)
print(
    f"lmax = 10: sum {float(more.scattering[0]) * um2:.4f} um^2, "
    f"lmax = {mp.lmax}: {float(mp.scattering[0]) * um2:.4f} um^2"
)
```

```text
origin moved 0.1 um: ED 0.1914, MD 0.1752 um^2
sum 0.3737 um^2, 0.3737 um^2 at the model origin
lmax = 10: sum 0.3737 um^2, lmax = 7: 0.3737 um^2
```

At order 2 coefficients below about $10^{-3}$ of the norm are hidden by the
discretization: do not read the high degrees of a coarse solve.

## Beams and incident-field functions

A {py:obj}`gfem.GaussianBeam` is decomposed with its focal field as the
{term}`incident amplitude`. An {py:obj}`gfem.IncidentField` needs `intensity=`
in W/m², as for {py:obj}`gfem.cross_sections`.

## As an objective

The multipoles differentiate with respect to a {py:obj}`gfem.MaterialField` in
the scatterer and to the node coordinates, inside {py:obj}`jax.grad` but outside {py:obj}`jax.jit`.
Maximize the magnetic dipole by its absolute partial cross section in m²:

```py
def objective(density):
    model = build_model(density)  # a MaterialField in the scatterer
    result = gfem.solve(model, problem, options=gfem.SolverOptions(order=2))
    mp = gfem.multipoles(result, "z", model=model)
    return -mp.magnetic_scattering[0, 0]


gradient = jax.grad(objective)(density)
```

- Use square magnitudes, a partial cross section or $|p|^2$, never the absolute
  value of a moment: at an exact anapole the gradient of $|p|$ is undefined.
- {py:obj}`gfem.current_moments` is not differentiable: apply
  `jax.lax.stop_gradient` to its inputs inside a function that is.

On a {term}`distributed solve`, `gfem.multipoles` and `gfem.current_moments` are
collective calls: call them on every rank ({doc}`distributed-solve`).

## Limits

- **Incident-field columns only**: a port or a dipole column is refused (read
  it with {py:obj}`gfem.far_field`), and the solve must keep the fields.
- **A homogeneous lossless background**: one lossless medium, not a stack,
  with the whole scatterer meshed: a ground plane, a mirror half (declared
  with `gfem.SymmetryPlane` or not) or a PEC or PMC wall beside the region is
  refused.
- **3D, a truncation layer and the degree cap**: a 2D mesh is refused; keep the
  scatterer clear of the layer and of wave ports; `lmax` is at least 2.
- **Volume currents only**: `gfem.current_moments` refuses a perfect conductor,
  a sheet, a lumped port or a magnetic contrast; `gfem.multipoles` reads those
  exactly.
- **Not differentiable**: the origin and the intensity for `gfem.multipoles`
  (the default degree and the quadrature grid read the imported nodes, so they
  stay fixed through a shape design); everything for `gfem.current_moments`.

## Next

- {doc}`cross-sections`: the power balance the sum is checked against.
- {doc}`far-field`: the pattern of the same solved field.
- `gfem.conventions`: the basis and normalization.
