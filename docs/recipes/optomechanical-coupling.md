# Optomechanical coupling

Find the vacuum optomechanical coupling $g_0$ of the mechanical modes of a
suspended silicon wire to the guided optical mode of the same wire: the
shift of the optical resonance per zero-point amplitude of a vibration, the
quantity that sets the Brillouin gain of the guide and the optomechanical
rate of a ring built from it. {py:obj}`gfem.optomechanical_coupling` reads the
modes of {py:class}`gfem.MechanicalEigenmode` against one optical solve and
returns $\tilde g_0$ for every mode, split into the moving-boundary and the
photoelastic part; for a guide of length $L$, $g_0 = \tilde g_0/\sqrt{L}$.

The wire is the published one (Rakich et al., Phys. Rev. X 2, 011008 (2012); Qiu
et al., Opt. Express 21, 31402 (2013)): 315 nm by 283.5 nm, light at 1.552 µm,
meshed twice by {download}`wire_section.py <wire_section.py>`.

## Assumptions

- The modes overlap at one cross-section, the mechanical one at $q = 0$: an
  intramodal forward interaction. The {term}`optomechanical overlap` is the
  first-order change of the optical $n_\mathrm{eff}$ at fixed frequency.
- The optical mode is held constant; a lossy section makes the overlap and
  $g_0$ complex. The wire is an
  isotropic solid (170 GPa, $\nu = 0.28$) with a cubic photoelastic tensor, as
  published.
- The meshes need not share nodes. The optical outer wall is a truncation and
  must clear the moving parts.

## Conventions

Modes carry 1 J per metre of guide. $\tilde g_0$ is in rad s$^{-1}$ m$^{1/2}$ and
$g_0$ in rad/s: divide by $2\pi$ for hertz. The sign of $\tilde g_0$ follows the
mode's phase (largest displacement coefficient real and positive); $|g_0|$ does
not ({doc}`../conventions`, "Optomechanical coupling").

## The wire and its vibrations

Silicon has index 3.5 and $p_{11} = -0.09$, $p_{12} = 0.017$, $p_{44} = -0.051$
for the light, and a quality factor of 1000 for the sound, which only enters the
gain.

```python
import jax
import jax.numpy as jnp
import numpy as np
import scipy.constants as sc

import gfem

gfem.data.fetch("wire_section.py")
from wire_section import mechanical_section, optical_section  # noqa: E402

width, height = 315e-9, 283.5e-9  # m
frequency = sc.c / 1.552e-6  # Hz

p = np.zeros((6, 6))
p[:3, :3] = 0.017
p[[0, 1, 2], [0, 1, 2]] = -0.09
p[3:, 3:] = -0.051 * np.eye(3)
optical = gfem.Model(
    optical_section(width, height),
    materials={
        "wire": gfem.Material(eps_r=3.5**2, photoelastic_tensor=p),
        "air": gfem.Material(),
    },
    boundaries=[gfem.PEC("wall")],
    ports=[gfem.WavePort("p", "front")],
)

silicon = gfem.Material(
    stiffness=gfem.isotropic_stiffness(170e9, 0.28),
    mass_density=2329.0,
    mechanical_quality_factor=1000.0,
)
mechanical = gfem.Model(mechanical_section(width, height), materials={"wire": silicon})
modes = gfem.solve(
    mechanical,
    gfem.MechanicalEigenmode(12.5e9, n_modes=3),
    options=gfem.SolverOptions(order=3),
)
print(modes)
```


```text
MechanicalEigenmodeResult([12.5613 GHz (Q 1000), 12.67 GHz (Q 1000), 13.1399 GHz (Q 1000)])
```


Symmetry decides which mode couples: the share of $|u_z|^2$ tells the shear modes
(motion along the guide) from the in-plane ones:

```python
x, y = np.meshgrid(
    np.linspace(-0.8, 0.8, 9) * width / 2, np.linspace(-0.8, 0.8, 9) * height / 2
)
points = list(zip(x.ravel(), y.ravel(), strict=True))
for k in range(modes.n_modes):
    u = modes.displacement(k)
    power = {c: np.sum(np.abs(np.asarray(u[c].at(points))) ** 2) for c in "xyz"}
    print(
        f"mode {k}: {modes.frequency[k] / 1e9:.3f} GHz, motion along z {power['z'] / sum(power.values()):.2f}"
    )
```


```text
mode 0: 12.561 GHz, motion along z 0.00
mode 1: 12.670 GHz, motion along z 1.00
mode 2: 13.140 GHz, motion along z 0.00
```

:::{recipe-figure} optomechanical-coupling
```python
# Each mode on a grid over the wire and along its four edges, divided by its largest
# |u| and turned so that the peak of its main component is real and positive.
lo, hi = mechanical.mesh.nodes.min(axis=0)[:2], mechanical.mesh.nodes.max(axis=0)[:2]
gx, gy = np.linspace(lo[0], hi[0], 81), np.linspace(lo[1], hi[1], 73)
s = np.linspace(0.0, 1.0, 80)
edges = (
    {"x": lo[0] + s * (hi[0] - lo[0]), "y": lo[1]},  # bottom
    {"x": lo[0] + s * (hi[0] - lo[0]), "y": hi[1]},  # top
    {"x": lo[0], "y": lo[1] + s * (hi[1] - lo[1])},  # left
    {"x": hi[0], "y": lo[1] + s * (hi[1] - lo[1])},  # right
)
maps, outlines, mains = [], [], []
for k in range(3):
    u = modes.displacement(k)
    grid = np.nan_to_num(
        np.stack([gfem.sample(u[c], x=gx, y=gy).values for c in "xyz"], axis=-1)
    )  # (ny, nx, 3)
    peaks = np.abs(grid).reshape(-1, 3).max(axis=0)
    main = int(np.argmax(peaks))
    flat = grid[..., main].ravel()
    turn = np.exp(-1j * np.angle(flat[np.argmax(np.abs(flat))])) / peaks.max()
    maps.append(
        gfem.FieldSample(
            grid[..., main] * turn,
            x=gx,
            y=gy,
            z=None,
            dims=("y", "x"),
            quantity=f"u{'xyz'[main]}",
            unit="",
        )
    )
    mains.append("xyz"[main])
    outlines.append([])
    for edge in edges:
        lines = [gfem.sample(u[c], **edge) for c in "xy"]
        position = np.column_stack(np.broadcast_arrays(lines[0].x, lines[0].y))
        motion = np.nan_to_num(np.stack([ln.values for ln in lines], axis=-1)) * turn
        outlines[-1].append((position, motion))
swing = 0.15 * (hi[0] - lo[0])  # the largest in-plane displacement, m
```

```python
import matplotlib.pyplot as plt

import gfem.plot

plt.style.use("gfem.plot.light")
fig, axes = plt.subplots(1, 3, layout="constrained")
for k, ax in enumerate(axes):
    # one scale for the three: only the last panel keeps its colour bar
    image = gfem.plot.field(maps[k], ax=ax, colorbar=k == 2)
    for position, motion in outlines[k]:
        moved = position + swing * np.real(motion)
        ax.plot(*position.T, ":", color="#262626", lw=0.5)
        ax.plot(*moved.T, "-", color="#262626", lw=0.9)
    ax.set_title(f"{modes.frequency[k] / 1e9:.2f} GHz, $u_{mains[k]}$", fontsize=8)
    ax.set(xlim=(-0.75 * (hi[0] - lo[0]), 0.75 * (hi[0] - lo[0])))  # one window
    ax.set(ylim=ax.get_xlim(), xlabel="x (nm)", ylabel="y (nm)" if k == 0 else "")
    ax.set_aspect("equal")
    if k > 0:
        ax.tick_params(labelleft=False)
image.colorbar.set_label(r"$\mathrm{Re}\,u_i\,/\,\max|u|$")
plt.show()
```
:::


## The coupling of every mode

One call solves the optical mode once, the first of the port, and reads every
mechanical mode against it:

```python
coupling = gfem.optomechanical_coupling(optical, modes, port="p", frequency=frequency)
print(
    f"n_eff {float(coupling.overlap.n_eff):.4f}, n_g {float(coupling.overlap.n_g):.4f}"
)
for k in coupling.modes:
    print(f"mode {k}: |g0 sqrt(L)| = {abs(coupling.total[k]):.4g} rad/s m^1/2")
```


```text
n_eff 1.8392, n_g 5.6650
mode 0: |g0 sqrt(L)| = 1.09e+04 rad/s m^1/2
mode 1: |g0 sqrt(L)| = 2.281e-11 rad/s m^1/2
mode 2: |g0 sqrt(L)| = 157.3 rad/s m^1/2
```

:::{recipe-figure} optomechanical-coupling-coupling
```python
# Each part turned so that the total is real and positive, in units of 1e4.
total = np.asarray(coupling.total)[:3]
turn = np.conj(total) / np.maximum(np.abs(total), 1e-300)
unit = 1e4
bars = {
    "moving boundary": np.real(np.asarray(coupling.moving_boundary)[:3] * turn) / unit,
    "photoelastic": np.real(np.asarray(coupling.photoelastic)[:3] * turn) / unit,
    "total": np.abs(total) / unit,
}
# A coupling forbidden by symmetry is left at the overlap integrals' round-off
# (6e-14 of the largest here); the weakest allowed one is 1.4e-2 of it. 1e-6
# sits between, many decades from either.
forbidden = np.abs(total) < 1e-6 * np.abs(total).max()
frequency_ghz = np.asarray(modes.frequency)[:3] / 1e9
```

```python
import matplotlib.pyplot as plt

plt.style.use("gfem.plot.light")
fig, ax = plt.subplots(layout="constrained")
bar = 0.26
for j, (label, values) in enumerate(bars.items()):
    ax.bar(
        np.arange(3) + (j - 1) * bar,
        np.where(forbidden, np.nan, values),
        bar,
        label=label,
    )
ax.set_axisbelow(True)  # the grid runs under the bars
for k in np.flatnonzero(forbidden):
    ax.text(
        k, 0.0, "≈ 0 (forbidden\nby symmetry)", ha="center", va="bottom", fontsize=7
    )
ax.axhline(0.0, color="#262626", lw=0.6)
ax.set_xticks(range(3), [f"{f:.2f}" for f in frequency_ghz])
ax.set_xlabel("mechanical mode frequency (GHz)")
ax.set_ylabel(r"$g_0\sqrt{L}$ ($10^4$ rad s$^{-1}$ m$^{1/2}$)")
ax.legend(loc="upper right")
plt.show()
```
:::


The first mode, in-plane and even under both mirrors, couples; the shear mode
couples to nothing and the third, odd under a mirror, almost nothing. Pick modes
with `mechanical_modes=`.

The two parts of the first mode, and the coupling of a ring of radius 10 µm
treated as a cavity of length $L = 2\pi R$:

```python
mb, pe = coupling.moving_boundary[0], coupling.photoelastic[0]
print(
    f"moving boundary {mb.real:.4g}, photoelastic {pe.real:.4g}, total {coupling.total[0].real:.4g} rad/s m^1/2"
)
length = 2 * np.pi * 10e-6  # m
g0 = coupling.g0(length)[0]
print(
    f"g0 / 2 pi = {abs(g0) / (2 * np.pi) / 1e3:.1f} kHz for L = {length * 1e6:.1f} um"
)
```


```text
moving boundary -5534, photoelastic -5367, total -1.09e+04 rad/s m^1/2
g0 / 2 pi = 218.9 kHz for L = 62.8 um
```


The parts add here; for another wire or mode they can oppose. Read $|g_0|$.

## The Brillouin gain of the guide

The forward gain follows from $\tilde g_0$, $Q_m$ and $v_g = c/n_g$ (Van Laer et
al., Phys. Rev. A 93, 053828 (2016)):

$$
G_\mathrm{B} = \frac{4 Q_m \tilde g_0^2}{\hbar\omega\,v_g^2\,\mathrm{Re}\,\Omega},
$$

in 1/(W m). The parts add in amplitude, not in gain:

```python
omega = 2 * np.pi * frequency
v_g = sc.c / coupling.overlap.n_g


def gain(g):
    """The Brillouin gain, 1/(W m), of a coupling g (rad/s m^1/2) of mode 0."""
    return (
        4 * modes.q[0] * abs(g) ** 2 / (sc.hbar * omega * v_g**2 * modes.omega[0].real)
    )


print(
    f"moving boundary {gain(mb):.0f}, photoelastic {gain(pe):.0f}, total {gain(coupling.total[0]):.0f} 1/(W m)"
)
```


```text
moving boundary 4330, photoelastic 4073, total 16802 1/(W m)
```


The published values for this wire are 4400, 4200 and 17200 1/(W m). This mesh
is 2 % low in the total, converging from below ({doc}`../verification`,
"Optomechanical coupling").

## The overlap of any displacement

{py:obj}`gfem.optomechanical_overlap` reads any displacement field map on a 2D
mesh, such as a driven {py:class}`gfem.Piezoelectric` problem's at $q = 0$. It
gives $\partial n_\mathrm{eff}/\partial\alpha$ for the displacement scaled by
$\alpha$; the mode's coupling is that times $(\omega/n_g)\sqrt{\hbar\,\mathrm{Re}\,\Omega/4}$:

```python
overlap = gfem.optomechanical_overlap(
    optical, modes.displacement(0), port="p", frequency=frequency
)
scale = omega / overlap.n_g * np.sqrt(sc.hbar * modes.omega[0].real / 4)
print(
    f"d n_eff / d alpha: moving boundary {overlap.moving_boundary.real:.4g}, photoelastic {overlap.photoelastic.real:.4g}"
)
print(
    f"scaled by the zero-point factor, the total is the coupling: {complex(scale * overlap.total / coupling.total[0]).real:.6f}"
)
```


```text
d n_eff / d alpha: moving boundary -17.91, photoelastic -17.37
scaled by the zero-point factor, the total is the coupling: 1.000000
```


## The gradient of the coupling

The coupling is differentiable in every input of the mechanical solve and in the
photoelastic tensor of a {py:obj}`gfem.MaterialField`. For an isotropic wire,
$\Omega \propto E^{1/2}$ and the overlap $\propto E^{-1/2}$, so
$\mathrm{d}\ln\tilde g_0/\mathrm{d}\ln E = -1/4$:

```python
def coupling_of(young):
    wire = gfem.MaterialField(
        stiffness=gfem.isotropic_stiffness(young, 0.28),
        mass_density=2329.0,
        mechanical_quality_factor=1000.0,
    )
    solved = gfem.solve(
        gfem.Model(mechanical.mesh, materials={"wire": wire}),
        gfem.MechanicalEigenmode(12.5e9, n_modes=1),
        options=gfem.SolverOptions(order=3),
    )
    return jnp.real(
        gfem.optomechanical_coupling(
            optical, solved, port="p", frequency=frequency
        ).total[0]
    )


young = 170e9
d_log = jax.grad(coupling_of)(young) * young / coupling_of(young)
print(f"d ln g0 / d ln E = {float(d_log):.5f}")
```


```text
d ln g0 / d ln E = -0.25000
```


## Check your results

- **Parts and total.** The total gain is $(\sqrt{G_\mathrm{MB}} \pm \sqrt{G_\mathrm{PE}})^2$,
  plus when the parts have the same sign.
- **A finer mesh.** Halving the edge lengths near the wire takes the total gain
  from 2.3 % to 0.1 % off the published value.
- **Symmetry.** A mode moving only along $z$ has $|\tilde g_0|$ at round-off; one
  odd under a mirror couples at 1.4 % of the even mode's here.
- **The normalization.** `gfem.optomechanical_overlap` of a displacement of
  another size gives the overlap per unit of that displacement, not $\tilde g_0$.

## Limits

- Forward intramodal couplings at $q = 0$ only: a mechanical mode or displacement
  with $q \ne 0$ raises `ValueError`; the backward gain is {doc}`brillouin-gain`.
- A 3D slab model only: a 2D optical model raises `NotImplementedError`. On a
  lossy section (a complex `eps_r`, a `tan_delta` or a `conductivity`) the
  overlap $\partial\tilde n/\partial\alpha$ and $g_0$ are complex: the real
  part is dispersive, the imaginary part dissipative, with
  $\partial(\kappa/2)/\partial\alpha = -(\omega/n_g)\,\mathrm{Im}\,\partial\tilde n/\partial\alpha$
  for $e^{+i\omega t}$. The node-coordinate and `mu_r` gradients of a lossy
  section raise.
- The roto-optic rotation is not counted. A photoelastic element outside the
  mechanical mesh raises `ValueError`, naming its region.
- The optical mode is held constant: a traced optical permittivity, conductivity
  or node coordinate raises `NonDifferentiableError`. The helpers run under
  `jax.jit` with the optical model closed over (built outside the jitted function).
- A displacement that moves a node across the optical outer wall raises
  `ValueError`: enlarge the optical section.
- `mechanical_modes` out of range raises `IndexError`; an empty selection or a
  length that is not positive raises `ValueError`. A clustered mechanical mode has
  no gradient.

```python
cases = {
    "length": lambda: coupling.g0(0.0),
    "mode": lambda: gfem.optomechanical_coupling(
        optical, modes, port="p", frequency=frequency, mechanical_modes=3
    ),
    "2D model": lambda: gfem.optomechanical_coupling(
        mechanical, modes, port="p", frequency=frequency
    ),
}
for name, call in cases.items():
    try:
        call()
    except (ValueError, IndexError, NotImplementedError) as error:
        print(f"{name}: {type(error).__name__}")
```


```text
length: ValueError
mode: IndexError
2D model: NotImplementedError
```


## Next

- {doc}`mechanical-modes`: the vibrations of a section.
- {doc}`acousto-optic-shift`: the photoelastic shift of a driven wave.
- {doc}`optical-force`: the force of the light on the wire, the reciprocal of the coupling.
- {doc}`brillouin-gain`: the forward and backward gain of every mode.
- {doc}`waveguide-dispersion`: the group index $n_g$ that sets the scale.
