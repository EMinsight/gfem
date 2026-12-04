# Torque from a vortex beam

A {term}`Laguerre-Gaussian beam` ({py:obj}`gfem.LaguerreGaussianBeam`) carries
a {term}`topological charge` $\ell$: its phase winds as $e^{-i\ell\phi}$ about
the axis. Light an absorbing sphere on that axis and
{py:obj}`gfem.optical_force` returns a torque along $z$ that you can check
against the power the sphere absorbs, with no free parameter.

## Charge, spin and angular momentum

With circular polarization of spin $\sigma = \pm 1$ ($+1$ for `"RCP"` on a
beam along $+z$) each photon carries $\hbar m$ of angular momentum along the
axis, with $m = \ell + \sigma$. A sphere centred on the axis is
axisymmetric, so scattering conserves $m$. Every absorbed photon
hands $\hbar m$ to the sphere, and the photons that scatter leave with the
same $m$. The torque is then exactly

$$
\tau_z = \frac{m P_\mathrm{abs}}{\omega}
$$

for the absorbed power $P_\mathrm{abs}$, whatever the sphere's size or
material. The sign follows {py:data}`~gfem.conventions.CHARGE_PHASE`,
$e^{-i\ell\phi}$ with $\phi$ right-handed about the propagation direction and
phasors following $e^{+i\omega t}$ ({doc}`../conventions`): $\ell > 0$ with
`"RCP"` adds, $\ell > 0$ with `"LCP"` subtracts.

## Solve four beams

The sphere of {doc}`incident-fields`, radius 0.25 µm with $\varepsilon = 4 - i$,
at 1 µm. Each {py:obj}`gfem.LaguerreGaussianBeam` is a source with a waist of
0.6 µm, a focus on the origin and `theta=0.0`, travelling up the $z$ axis; the
four beams share one factorization:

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

# name: (charge, polarization, spin)
cases = {"rcp_1": (1, "RCP", 1), "lcp_2": (2, "LCP", -1)}
cases |= {"rcp_m2": (-2, "RCP", 1), "lcp_1": (1, "LCP", -1)}
beams = [
    gfem.LaguerreGaussianBeam(
        name, waist=0.6e-6, theta=0.0, charge=charge, polarization=polarization
    )
    for name, (charge, polarization, _) in cases.items()
]
f = 299792458.0 / 1e-6
problem = gfem.Driven(f, sources=beams, keep_fields=True)
options = gfem.SolverOptions(order=3, linear_solver="direct")
result = gfem.solve(model, problem, options=options)
```

Each beam carries 1 W, so the fields are per watt. The charge is an integer
fixed in the source; it is not differentiable.

## Compare the torque with the absorbed power

{py:obj}`gfem.dissipated_power` gives the heat in each region, and the torque
is about the sphere's centroid on the axis. In units of $P_\mathrm{abs}/\omega$
the torque is $m$:

```python
omega = 2 * np.pi * f
for name, (charge, _, spin) in cases.items():
    field = result.e_field(f, name)
    absorbed = float(gfem.dissipated_power(field, model=model)["sphere"])
    torque = float(gfem.optical_force(field, "sphere", model=model).torque[2])
    print(
        f"{name}: m = {charge + spin:+d}, "
        f"tau_z omega / P_abs = {torque * omega / absorbed:+.4f}"
    )
```

```text
rcp_1: m = +2, tau_z omega / P_abs = +2.0059
lcp_2: m = +1, tau_z omega / P_abs = +0.9991
rcp_m2: m = -1, tau_z omega / P_abs = -0.9988
lcp_1: m = +0, tau_z omega / P_abs = -0.0006
```

:::{recipe-figure} vortex-beam-torque
```python
spins = {"RCP": 1, "LCP": -1}
sweep_beams = [
    gfem.LaguerreGaussianBeam(
        f"b{charge}{pol}", waist=0.6e-6, theta=0.0, charge=charge, polarization=pol
    )
    for charge in (-2, -1, 0, 1, 2)
    for pol in spins
]
sweep = gfem.solve(
    model, gfem.Driven(f, sources=sweep_beams, keep_fields=True), options=options
)
momentum, ratio = [], []
for beam in sweep_beams:
    field = sweep.e_field(f, beam.name)
    absorbed = float(gfem.dissipated_power(field, model=model)["sphere"])
    torque = float(gfem.optical_force(field, "sphere", model=model).torque[2])
    momentum.append(beam.charge + spins[beam.polarization])
    ratio.append(torque * omega / absorbed)
momentum, ratio = np.array(momentum, float), np.array(ratio)
```

```python
import matplotlib.pyplot as plt

plt.style.use("gfem.plot.light")
fig, ax = plt.subplots(layout="constrained")
ax.plot([-3.5, 3.5], [-3.5, 3.5], "--", color="#262626", lw=0.9, label="$m$")
ax.plot(momentum, ratio, "o", markersize=5, label="gfem")
ax.set(
    xlim=(-3.5, 3.5),
    ylim=(-3.5, 3.5),
    xticks=np.arange(-3, 4),
    xlabel=r"angular momentum $m = \ell + \sigma$ (dimensionless)",
    ylabel=r"$\tau_z\,\omega / P_\mathrm{abs}$ (dimensionless)",
)
ax.legend(loc="upper left")
plt.show()
```
:::

The torque reverses with $m$, and the beam of $m = 0$ (`"LCP"` at
$\ell = 1$, where the spin cancels the charge) twists the sphere not at all,
though it heats it more than any other. The torque about the beam's axis is
all there is: the components across it vanish by symmetry.

## What the residual is

The difference from an integer is discretization error, not physics: the mesh
is the one of {doc}`optical-force`, 2003 tetrahedra, with a sphere about
$\lambda/4$ across. At order 2 the same four beams read within about 2 % of
$m$, at order 3 within 0.3 %. The torque and the absorbed power are two integrals of the same field, one of the Maxwell stress on the {term}`stress shell` and one of the loss in the sphere. A sphere off the axis, or a
body that is not axisymmetric, mixes $m$ and the torque is no longer $m
P_\mathrm{abs}/\omega$.

## Focus a radial beam

`polarization="radial"` and `"azimuthal"` need `charge=0`. A radially
polarized beam points outward from its axis, so its transverse field vanishes
on the axis, where a tightly focused one has a longitudinal $E_z$ instead. The
`reference_intensity(f, model=model)` of a Laguerre-Gaussian beam is the
focal intensity of the Gaussian beam of the same waist, for every charge and
polarization.

## Through a stack

A {py:obj}`gfem.BesselBeam` is a cone of plane waves of one `cone_angle` and
the same charge phase. It does not diffract and carries infinite power, so it
reads its `amplitude` in V/m; it goes through a layered
{py:obj}`gfem.Background` like a plane wave, its axis normal to the planes, and
a beam of a Laguerre-Gaussian charge on a stack is refused with a pointer to it.

## Limits

- **Integer charge**: a beam with a bool, a non-integer or $|\ell| > 20$ is
  refused.
- **Beams not too tight**: $k w_0 < 0.2$ is refused, as for a Gaussian beam.
- **No stack**: a Laguerre-Gaussian beam needs a homogeneous lossless
  background; use a Bessel beam on a stack.
- **Fixed parameters**: waist, charge, direction and focus do not differentiate
  as traced values; the node coordinates do.
