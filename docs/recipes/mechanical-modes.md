# Mechanical modes

Find the modes of vibration of a solid cross-section that propagate along its
axis: the {term}`mechanical eigenmode` of a suspended film (its Lamb modes) or
of a rib, at a given {term}`axial wavenumber` $q$. Each mode has a frequency, a
quality factor $Q$, a displacement and a group velocity.
{py:class}`gfem.MechanicalEigenmode` solves a 2D section, one solve a wavenumber;
a 3D body is in {doc}`mechanical-resonators`.

## A solid and its modes

A solid needs a `stiffness` ({py:obj}`gfem.isotropic_stiffness`), a
`mass_density` and, for a loss, a {term}`mechanical quality factor`. The problem
takes $q$ in rad/m, a `target` in Hz, `n_modes` and the `clamped` line.

```python
import numpy as np

import gfem

gfem.data.fetch("plate_section.py")
from plate_section import plate_section  # noqa: E402

mesh = plate_section()
glass = gfem.Material(
    stiffness=gfem.isotropic_stiffness(70e9, 0.25),
    mass_density=2500.0,
    mechanical_quality_factor=1000.0,
)
model = gfem.Model(
    mesh, materials={"film": glass, "frame_left": glass, "frame_right": glass}
)

wavenumber = 2e6  # rad/m, a wavelength of 3.1 um along z
problem = gfem.MechanicalEigenmode(1e9, n_modes=3, wavenumber=wavenumber, clamped="end")
res = gfem.solve(model, problem)
print(res)
```

```text
MechanicalEigenmodeResult([974.596 MHz (Q 1000), 1.08455 GHz (Q 1000), 1.11127 GHz (Q 1000)], wavenumber=2e+06 rad/m)
```

:::{recipe-figure} mechanical-modes
```python
# The first mode on the section, turned so that its largest |u_y| is real and
# positive (phase 0 is the instant of the peak), in units of that peak.
lo, hi = mesh.nodes.min(axis=0)[:2], mesh.nodes.max(axis=0)[:2]
x = np.linspace(lo[0], hi[0], 361)
y = np.linspace(lo[1], hi[1], 41)
u = res.displacement(0)
raw = gfem.sample(u["y"], x=x, y=y)
peak = np.nanargmax(np.abs(raw.values))
turn = np.exp(-1j * np.angle(raw.values.flat[peak])) / np.abs(raw.values.flat[peak])
uy = gfem.FieldSample(
    raw.values * turn, x=x, y=y, z=raw.z, dims=raw.dims, quantity="u_y", unit=""
)
# The outline of the plate: displacement (u_x, u_y) along its four edges.
s = np.linspace(0.0, 1.0, 200)
edges = []
for ex, ey in (
    (lo[0] + s * (hi[0] - lo[0]), lo[1]),
    (lo[0] + s * (hi[0] - lo[0]), hi[1]),
    (lo[0], lo[1] + s * (hi[1] - lo[1])),
    (hi[0], lo[1] + s * (hi[1] - lo[1])),
):
    xy = np.column_stack([np.broadcast_to(ex, s.shape), np.broadcast_to(ey, s.shape)])
    along = [gfem.sample(u[c], x=ex, y=ey).values * turn for c in "xy"]
    edges.append((xy, np.column_stack(along)))
```

```python
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation

import gfem.plot

plt.style.use("gfem.plot.light")
fig, ax = plt.subplots(layout="constrained")
image = gfem.plot.field(uy, ax=ax)
image.colorbar.set_label(r"$\mathrm{Re}\,u_y\,/\,\max|u|$")
# The plate's outline moves with the mode, enlarged to 2 % of its span at the peak.
scale = 0.02 * (uy.x[-1] - uy.x[0])
moving = []
for xy, motion in edges:
    ax.plot(xy[:, 0], xy[:, 1], ":", color="0.15", lw=0.6)
    (line,) = ax.plot([], [], "-", color="0.15", lw=1.1)
    moving.append((line, xy, motion))
ax.set_xlim(uy.x[0] - 0.2e-6, uy.x[-1] + 0.2e-6)
ax.set_ylim(-0.5e-6, 1.0e-6)
ax.set_aspect("equal")


def frame(k):
    phase = 2 * np.pi * k / 32  # Re(F exp(i phase)), a full turn in 32 frames
    turn = np.exp(1j * phase)
    image.set_data(np.real(uy.values * turn))
    for line, xy, motion in moving:
        line.set_data(*(xy + scale * np.real(motion * turn)).T)
    return [image, *[m[0] for m in moving]]


anim = FuncAnimation(fig, frame, frames=32, interval=62.5)
plt.show()
```
:::

The device is a silica-like plate held at both ends by a frame;
{download}`plate_section.py <plate_section.py>` meshes it. The frames' outer
ends are the line `"end"`.

The modes are the `n_modes` nearest the `target`. `res.omega` is the complex
angular frequency, `res.frequency` its real part over $2\pi$ in Hz and `res.q`
the quality factor $Q = \mathrm{Re}\,\omega / (2\,\mathrm{Im}\,\omega)$. A
uniform $Q_m$ gives $Q = Q_m$ for every mode, as here. `res.error` is the
backward error of each mode.

## The displacement at a point

`res.displacement(0)` is a map of the scalar fields `"x"`, `"y"` and `"z"`, in
metres, read with `.at(points)` at $(x, y)$ points. A mode is normalized to 1 J
per metre along $z$ with its largest coefficient real. The first mode is
flexural, moving along $y$:

```python
u = res.displacement(0)
points = [(x * 1e-6, 0.25e-6) for x in (-1, 0, 1)]  # on the mid-plane
uy = np.abs(np.asarray(u["y"].at(points)))
print(
    f"|u_y| at x = -1, 0, 1 um: {uy[0] / uy[1]:.4f}, 1, {uy[2] / uy[1]:.4f} of the centre"
)
ux = abs(complex(u["x"].at([(0.0, 0.25e-6)][0])))
print("no motion along x at the centre:", ux < 1e-9 * uy[1])
```

```text
|u_y| at x = -1, 0, 1 um: 0.8155, 1, 0.8155 of the centre
no motion along x at the centre: True
```

## Group velocity

`res.group_velocity` is $\mathrm{Re}\,\mathrm{d}\omega/\mathrm{d}q$ in m/s, read
from the left eigenvector without a second solve; a difference of two solves at
$q \pm \delta q$ agrees with it:

```python
dq = 1e-3 * wavenumber
bands = [
    gfem.solve(
        model,
        gfem.MechanicalEigenmode(1e9, wavenumber=wavenumber + s * dq, clamped="end"),
    )
    for s in (-1, 1)
]
slope = (float(bands[1].omega[0].real) - float(bands[0].omega[0].real)) / (2 * dq)
print(f"v_g = {float(res.group_velocity[0]):.1f} m/s, difference {slope:.1f} m/s")
```

```text
v_g = 1797.7 m/s, difference 1797.7 m/s
```

A mode with $q > 0$ travels along $+z$ where its group velocity is positive;
$\omega(-q) = \omega(q)$ with the opposite group velocity, and at $q = 0$ it is 0.

## A damping frame

A {py:class}`gfem.DampingFrame` makes the frame regions absorb the waves that
reach them, as for {py:class}`gfem.Piezoelectric` ({doc}`../conventions`,
"Piezoelectric problems"): the stiffness there is
$c\,(1 + i(1/Q_m + \eta r^2))$, with $\eta$ the `loss_factor` and $r$ the depth
into the frame. $Q$ is then the plate's anchor loss:

```python
frame = gfem.DampingFrame(["frame_left", "frame_right"])
problem = gfem.MechanicalEigenmode(
    1e9, n_modes=3, wavenumber=wavenumber, clamped="end", damping_frame=frame
)
lossy = gfem.solve(model, problem)
for f, quality in zip(np.asarray(lossy.frequency), np.asarray(lossy.q), strict=True):
    print(f"{f / 1e9:.4f} GHz, Q = {quality:.2f}")
```

```text
1.0099 GHz, Q = 4.46
1.1017 GHz, Q = 22.89
0.8777 GHz, Q = 4.52
```

Under $e^{+i\omega t}$ a decaying mode has $\mathrm{Im}\,\omega > 0$
({doc}`../conventions`). A mode that overlaps the frames little keeps a higher
$Q$ (22.9) than one that fills them (4.5); the order differs between the two
solves.

## Limits

- A slab mesh raises; a 3D body takes no wavenumber
  ({doc}`mechanical-resonators`).
- `linear_solver="petsc"`, any solve under `comm` and a GPU `device`: one
  process and the sparse direct solver.
- A `gfem.Absorbing` line on a solid's edge: use a damping frame or `pml=`
  ({doc}`mechanical-resonators`).
- A region of the mechanical domain without a stiffness or a density.
- A gradient of `group_velocity` or `error`, or of a mode in a cluster:
  `gfem.NonDifferentiableError`. `omega` and the fields (`displacement`,
  `potential`, and what reads them, such as `gfem.strain` or `Field.at`)
  differentiate in the materials and the node coordinates.
- Fewer than `n_modes` modes meeting `SolverOptions.eigen_tolerance`:
  {py:obj}`gfem.EigenmodeConvergenceError`.
- The quality factor is a constant per material.

## Next

- {doc}`mechanical-resonators`: a 3D body, with its root clamped.
- {doc}`optomechanical-coupling`: the coupling of these modes to the light of a
  waveguide.
- {doc}`piezoelectric-admittance`: the same solids driven by electrodes.
- {doc}`../conventions`, "Mechanical eigenmodes": the sign of $q$ and the
  normalization.
- {doc}`2d-models`: what a 2D model is and what it refuses.
