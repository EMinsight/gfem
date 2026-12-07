# Length sweeps by mode cascade

How long should a multimode interference coupler be? A full solve per length
meshes and solves the whole device each time. The field in a uniform section
is a sum of its guide modes, each carried as $e^{-\gamma\ell}$ over a length
$\ell$, so only the discontinuities need the finite element method. You solve
the two ends of the coupler once, with
{py:obj}`gfem.WavePort.kept_modes` ports at planes inside the section, and
{py:obj}`gfem.cascade` joins them through a section of any length: a
{term}`mode cascade`. The length is a plain number, so a sweep is a
{py:obj}`jax.vmap` and the length has a gradient.

## Solve the two ends

The coupler is a 2 µm multimode section in a perfectly conducting box, with one
0.5 µm input guide and two output guides ({doc}`2d-models` has the 2D setup).
{download}`mmi_blocks.py <mmi_blocks.py>` meshes each end with its plane
`DEPTH` inside the section, and the whole device for the check. The planes
carry {term}`kept mode`s: the six propagating modes of the section and
{term}`evanescent port mode`s beyond them. Every port of a block is excited:

```python
import functools

import jax
import jax.numpy as jnp
import numpy as np
from scipy.constants import c

import gfem

gfem.data.fetch("mmi_blocks.py")
from mmi_blocks import full_device, input_block, output_block  # noqa: E402

FREQUENCY = c / 1.55e-6  # Hz
DEPTH = 0.5  # um from each discontinuity to its plane
materials = {"core": gfem.Material(eps_r=2.0**2), "clad": gfem.Material(eps_r=1.444**2)}
options = gfem.SolverOptions(order=4, linear_solver="direct")


def solve(mesh, ports):
    model = gfem.Model(
        mesh, materials=materials, boundaries=[gfem.PEC("side")], ports=ports
    )
    return gfem.solve(model, gfem.Driven(FREQUENCY, polarization="Ez"), options=options)


@functools.cache
def ends(kept):
    """The input and output ends, each with ``kept`` modes at its plane."""
    first = solve(
        input_block(DEPTH),
        [gfem.WavePort("in1", "left"), *gfem.WavePort.kept_modes("mmi", "right", kept)],
    )
    second = solve(
        output_block(DEPTH),
        [
            *gfem.WavePort.kept_modes("mmi", "left", kept),
            gfem.WavePort("out1", "right", mode=1),  # the even pair of the two guides
            gfem.WavePort("out2", "right", mode=2),
        ],
    )
    return first, second


blocks = ends(12)
gamma = np.array([blocks[0].port_modes[f"mmi@{m}"].gamma[0] for m in range(1, 13)])
propagating = int(np.sum(np.abs(gamma.imag) > np.abs(gamma.real)))
print(f"{propagating} of 12 kept modes propagate")
print(f"first evanescent decay length {1e6 / gamma[propagating].real:.2f} um")
```

```text
6 of 12 kept modes propagate
first evanescent decay length 1.73 um
```

## Sweep the length

The section's length $\ell$ runs between the two planes, so for a coupler of
length $L$ it is $\ell = L - 2\,\mathrm{DEPTH}$. The power at the first output
is $T = |S_{\mathrm{out1,in1}}|^2$. A sweep of 1101 lengths is one
{py:obj}`jax.vmap`, and Newton steps on $\mathrm{d}T/\mathrm{d}L$ refine its
maximum:

```python
def transmission(length, blocks=blocks):
    """T at the first output for a coupler ``length`` um long."""
    s = gfem.cascade(blocks, sections={"mmi": (length - 2 * DEPTH) * 1e-6}).s
    return jnp.abs(s.values[0, s.ports.index("out1"), s.ports.index("in1")]) ** 2


lengths = jnp.linspace(1.0, 12.0, 1101)
power = jax.vmap(transmission)(lengths)
best = lengths[jnp.argmax(power)]
slope = jax.grad(transmission)
for _ in range(3):  # Newton steps on dT/dL
    best = best - slope(best) / jax.grad(slope)(best)
print(f"L* = {best:.3f} um, T(L*) = {transmission(best):.5f}")
table = jnp.array([1.5, 2, 3, 4, 5, 6, 8, 10])
for length, value in zip(table, jax.vmap(transmission)(table)):
    print(f"{length:5.1f} um  {value:.4f}")
```

```text
L* = 3.195 um, T(L*) = 0.95248
  1.5 um  0.6425
  2.0 um  0.6915
  3.0 um  0.9189
  4.0 um  0.7610
  5.0 um  0.7641
  6.0 um  0.4882
  8.0 um  0.5538
 10.0 um  0.8853
```

A full solve of the whole coupler at $L^*$ gives the same power:

```python
full = solve(
    full_device(float(best)),
    [
        gfem.WavePort("in1", "left"),
        gfem.WavePort("out1", "right", mode=1),
        gfem.WavePort("out2", "right", mode=2),
    ],
)
t_full = abs(np.asarray(full.s.values)[0, 1, 0]) ** 2
print(f"full solve at L*: T = {t_full:.5f}")
```

```text
full solve at L*: T = 0.95248
```

:::{recipe-figure} mode-cascade-sweep
```python
printed = jax.vmap(transmission)(table)  # the rows above
```

```python
import matplotlib.pyplot as plt

plt.style.use("gfem.plot.light")
fig, ax = plt.subplots(layout="constrained")
ax.plot(lengths, power, label="cascade")
(rows,) = ax.plot(table, printed, "o", markersize=4, label="printed")
rows.set_color("#262626")
(check,) = ax.plot(
    [float(best)], [t_full], "x", markersize=7, label="full solve at $L^*$"
)
check.set_color("#262626")
ax.set_xlabel("coupler length $L$ (µm)")
ax.set_ylabel("$T$ at the first output")
ax.legend(loc="lower right")
plt.show()
```
:::

## Kept modes

How many modes must the planes keep? Each dropped mode is a reflection the
joined blocks lose: it decays as $e^{-\alpha d}$ from the discontinuity to the
plane and back, so the error falls as $e^{-2\alpha_{N+1} d}$ with $\alpha_{N+1}$
the decay rate of the first mode dropped and $d$ the distance from the
discontinuity. Keep every propagating mode and the near-cutoff evanescent
ones. The boxed section has some propagating modes that the guides do not
carry: they are an artifact of the closed box. To check $N$, re-solve the
blocks at a larger $N$ and compare. Dropping modes from one solve looks
converged when it is not: the planes then hold only the modes they were
solved with. Against that full solve:

```python
names = ["in1", "out1", "out2"]


def external(s):
    index = [s.ports.index(name) for name in names]
    return np.asarray(s.values)[0][np.ix_(index, index)]


for kept in (7, 8, 10, 12):
    s = gfem.cascade(ends(kept), sections={"mmi": (best - 2 * DEPTH) * 1e-6}).s
    print(
        f"N = {kept:2d}  max |S - S_full| = {np.abs(external(s) - external(full.s)).max():.1e}"
    )
```

```text
N =  7  max |S - S_full| = 1.9e-04
N =  8  max |S - S_full| = 4.4e-06
N = 10  max |S - S_full| = 9.5e-08
N = 12  max |S - S_full| = 5.6e-08
```

From $N = 10$ the difference stops falling near $5\times10^{-8}$: the blocks and
the full device are meshed separately, so what remains is the difference
between the two meshes, not a dropped mode; it falls with the mesh size or the
element order.

## Tapers

A linear taper is a staircase of width steps. {download}`taper_blocks.py <taper_blocks.py>`
widens a 0.5 µm guide to 0.9 µm over 16 µm; $M$ segments take the width at
their midpoints, so the taper is $M + 1$ steps, each solved once between planes
`PLANE` $= 0.2$ µm either side of it and joined by sections
$16/M - 2\,\mathrm{PLANE}$ long:

```python
gfem.data.fetch("taper_blocks.py")
import taper_blocks as tb  # noqa: E402

PLANE = 0.2  # um from each step to its planes


def lead(name, surface, x):
    return gfem.WavePort(name, surface, polarity=((x * 1e-6, 1.003e-6), "+z"))


def staircase(m, kept=6):
    models = []
    for k in range(m + 1):
        ports = (
            [lead("in", "left", 0.0)]
            if k == 0
            else list(gfem.WavePort.kept_modes(f"s{k}", "left", kept))
        )
        ports += (
            [lead("out", "right", 2 * tb.LEAD + tb.LENGTH)]
            if k == m
            else list(gfem.WavePort.kept_modes(f"s{k + 1}", "right", kept))
        )
        models.append(solve(tb.step_block(k, m, PLANE), ports))
    lengths = {f"s{k}": (tb.LENGTH / m - 2 * PLANE) * 1e-6 for k in range(1, m + 1)}
    return gfem.cascade(models, sections=lengths).s


def through(s):
    return np.asarray(s.values)[0, s.ports.index("out"), s.ports.index("in")]


smooth = through(
    solve(tb.full_taper(), [lead("in", "left", 0.0), lead("out", "right", 18.0)]).s
)
for m in (4, 8, 16, 32):
    print(
        f"M = {m:2d}: {m + 1:2d} blocks, |T - T_full| = {abs(through(staircase(m)) - smooth):.1e}"
    )
```

```text
M =  4:  5 blocks, |T - T_full| = 7.6e-02
M =  8:  9 blocks, |T - T_full| = 1.1e-02
M = 16: 17 blocks, |T - T_full| = 1.9e-03
M = 32: 33 blocks, |T - T_full| = 3.7e-04
```

The error in $T$ falls about as $M^{-2.5}$: a staircase converges in its steps
as well as in its kept modes. Its reflection does not, because segments about
half a guided wavelength long make a grating.

## Differentiate in the length

`jax.grad` of $T$ in the length goes through the cascade's linear solve:

```python
slope_at_3 = jax.grad(transmission)(3.0)
step = 1e-3  # um
central = (transmission(3.0 + step) - transmission(3.0 - step)) / (2 * step)
print(f"dT/dL at 3 um: {slope_at_3:.5f} /um, central difference {central:.5f} /um")
```

```text
dT/dL at 3 um: 0.12934 /um, central difference 0.12934 /um
```

To differentiate in the blocks too, a permittivity or a shape, solve them
inside the traced function. Their port fields are then traced and the sign of
each mode cannot be read from them, so give every kept mode a `polarity` point
in `WavePort.kept_modes(..., polarity={m: (point, "+z")})`; without it
{py:obj}`gfem.NonDifferentiableError` says which mode.

## Check your results

The full solve at $L^*$ has the same power at the first output as the cascade;
the rest of the incident power is reflected or goes to box modes that neither
output port carries:

```python
t_cascade = float(transmission(best))
print(f"T cascade {t_cascade:.5f}, T full solve {t_full:.5f}")
```

```text
T cascade 0.95248, T full solve 0.95248
```

:::{recipe-figure} mode-cascade-field
```python
# E_z of the whole coupler at L* for the first guide's mode at 1 W, turned so
# that its largest value is real and positive (phase 0 is the instant of the peak).
import mmi_blocks

solved = gfem.solve(
    gfem.Model(
        full_device(float(best)),
        materials=materials,
        boundaries=[gfem.PEC("side")],
        ports=[
            gfem.WavePort("in1", "left"),
            gfem.WavePort("out1", "right", mode=1),
            gfem.WavePort("out2", "right", mode=2),
        ],
    ),
    gfem.Driven(FREQUENCY, polarization="Ez", excite="in1", keep_fields=True),
    options=options,
)
x = np.linspace(-mmi_blocks.LEAD, float(best) + mmi_blocks.LEAD, 321) * 1e-6
y = np.linspace(0.0, mmi_blocks.WIDTH, 101) * 1e-6
raw = gfem.sample(solved.e_field(FREQUENCY, excite="in1"), x=x, y=y, phase="peak")
ez = gfem.FieldSample(
    raw.values / 1e3, x=x, y=y, z=raw.z, dims=raw.dims, quantity="E_z", unit="kV/m"
)
# The cores' outlines (x0, x1, y0, y1), m: the input guide, the section, the outputs.
lead, guide, core = mmi_blocks.LEAD, mmi_blocks.GUIDE, mmi_blocks.CORE
mid = mmi_blocks.WIDTH / 2
cores = 1e-6 * np.array(
    [
        (-lead, 0.0, mid - guide / 2, mid + guide / 2),
        (0.0, float(best), mid - core / 2, mid + core / 2),
        (
            float(best),
            float(best) + lead,
            mid + core / 4 - guide / 2,
            mid + core / 4 + guide / 2,
        ),
        (
            float(best),
            float(best) + lead,
            mid - core / 4 - guide / 2,
            mid - core / 4 + guide / 2,
        ),
    ]
)
```

```python
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

import gfem.plot

plt.style.use("gfem.plot.light")
fig, ax = plt.subplots(layout="constrained")
image = gfem.plot.field(ez, ax=ax)
image.colorbar.set_label(r"$\mathrm{Re}\,E_z$ (kV/m)")
for x0, x1, y0, y1 in cores:
    ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, lw=0.8))
ax.set_aspect("equal")
anim = gfem.plot.loop(image)
plt.show()
```
:::

## Periodic stacks

The same joining works for 3D periodic cells. Pair each cell's sides with
{py:obj}`gfem.Periodic` ({doc}`floquet-ports`), solve each cell once, and join
the cells through a {term}`spacer`: a layer of the faces' medium of any
thickness. Each {term}`diffraction order` and polarization crosses it as
$e^{-\gamma d}$, so a thickness sweep needs no new solve.

A face reads the evanescent orders as well as the propagating ones, because
they carry the near field across the spacer. Declare them as
{term}`kept order`s with `allow_evanescent=True`. Name the ports of the shared
face with `section=`, and pass the face on the other side as `facing=`: both
ends then rank the union of their orders, so `gap@k` is the same order and
polarization on both. The outer faces take plain ports:

```python
import jax
import jax.numpy as jnp
from scipy.constants import c

import gfem
from gfem import diffraction

f = c / 1.0e-6  # Hz, a wavelength of 1 um
options = gfem.SolverOptions(order=3, linear_solver="direct")
pairs = [gfem.Periodic(("x_min", "x_max")), gfem.Periodic(("y_min", "y_max"))]
glass, air = gfem.Material(eps_r=2.25), gfem.Material()
# two cells of the same period, each with its own meshed structure
lower = gfem.Model(
    gfem.Mesh.from_gmsh("lower_cell.msh", length_unit="um"),
    materials={"substrate": glass, "film": gfem.Material(eps_r=4.0), "air": air},
    boundaries=pairs,
)
upper = gfem.Model(
    gfem.Mesh.from_gmsh("upper_cell.msh", length_unit="um"),
    materials={"air": air, "film": gfem.Material(eps_r=4.0), "cover": glass},
    boundaries=pairs,
)
kept = {"allow_evanescent": True, "section": "gap", "options": options}
lower = lower.replace(
    ports=[
        *diffraction.floquet_ports(lower, "z_min", f, options=options),
        *diffraction.floquet_ports(lower, "z_max", f, facing=(upper, "z_min"), **kept),
    ]
)
upper = upper.replace(
    ports=[
        *diffraction.floquet_ports(upper, "z_min", f, facing=(lower, "z_max"), **kept),
        *diffraction.floquet_ports(upper, "z_max", f, options=options),
    ]
)
problem = gfem.Driven(f, excite=None)  # every port is excited
blocks = [gfem.solve(model, problem, options=options) for model in (lower, upper)]


def reflection(gap):
    """Specular TE reflection from below, for a spacer ``gap`` m thick."""
    s = gfem.cascade(blocks, sections={"gap": gap}).s
    name = "z_min (0, 0) TE"
    return jnp.abs(s[name, name][0]) ** 2


gaps = jnp.linspace(0.0, 1.0e-6, 101)
sweep = jax.vmap(reflection)(gaps)
slope = jax.grad(reflection)(0.3e-6)  # per m
```

A face drops the orders whose round trip to the nearest structure has decayed
below a tolerance. "How many orders" gives the count.

### Block copies

To stack the same cell $N$ times, solve it once with kept ports on both faces,
named `bot` and `top` (`section="bot"` on its lower face and `section="top"` on
its upper one, each with `facing=` the other face of the same model), and list
it $N$ times. An entry `(block, {stem: new})`
renames the part of each port name before its `@`, so every copy gets its own
joints:

```python
# both_kept: the cell with kept ports on both faces, as above
cell = gfem.solve(both_kept, problem, options=options)  # ports bot@k and top@k
stack = gfem.cascade(
    [
        (cell, {"top": "j1"}),
        (cell, {"bot": "j1", "top": "j2"}),
        (cell, {"bot": "j2"}),
    ],
    sections={"j1": 0.25e-6, "j2": 0.4e-6},
)
```

The entry works for any cascade, wave-port ones included. The result has the
`bot@k` ports of the first copy and the `top@k` ports of the last.

### Many copies

The result of a cascade is a block again, with the same stems. Joining a block
to itself doubles the stack, so $N$ copies cost about $\log_2 N$ joins:

```python
def join(a, b, gap):
    return gfem.cascade([(a, {"top": "g"}), (b, {"bot": "g"})], {"g": gap})


def double(cell, n, gap):
    out = None
    while n:
        if n & 1:
            out = cell if out is None else join(out, cell, gap)
        n >>= 1
        cell = join(cell, cell, gap) if n else cell
    return out
```

`double(cell, 13, 0.3e-6)` is thirteen copies with a spacer of 0.3 µm between
neighbours. The thickness stays a plain number, so the sweep and the gradient
above apply to the whole stack.

### How many orders

A face keeps every propagating order and each evanescent one whose round trip
to the nearest structure, $e^{-2\alpha d}$, stays above
`SolverOptions.floquet_order_tolerance`. It keeps the orders with
$|\boldsymbol{\kappa}|^2 \le \mathrm{Re}\,k^2 + \alpha_\mathrm{max}^2$, where
$k$ is the wave number behind the face and
$\alpha_\mathrm{max} = \ln(1/\mathrm{tol})/(2d)$, and there are two ports per
order. For a square period $\lambda$ in vacuum at the default tolerance
$10^{-4}$:

| distance $d$ to the structure | orders kept | ports |
|---|---|---|
| $\lambda/2$ | 9 | 18 |
| $\lambda/4$ | 29 | 58 |
| $\lambda/10$ | 177 | 354 |

Two knobs set the count: the distance $d$ of the face to the structure (a face
twice as far keeps about four times fewer evanescent orders) and the tolerance
(the count grows as $\ln(1/\mathrm{tol})^2$). Each kept order is a
column to solve, so a face close to the structure costs more. A
mesh that cannot resolve an order caps the count, and
`floquet_ports` names the longest face edge that does.

Joining only the propagating orders is exact only when the cells are far apart
enough for every evanescent order to have decayed. Kept orders carry the near
field across, so two cells can sit closer than that.

## Limits

- **Ports.** 2D line ports or 3D Floquet ports; other 3D ports raise.
- **Walls.** Closed or {py:obj}`gfem.Absorbing` sections; no cut by a perfectly
  matched layer.
- **Geometry.** No bends: a section is straight and uniform.
- **Frequencies.** All blocks share one frequency grid.
- **Spacer.** One medium: the two faces of a joint share it.
- **Cells.** No lateral shift between stacked cells.
- **Evanescent rows.** An evanescent port mode's row of S is a pseudo-wave that
  carries no power; read S only at the external ports.

## Next

{py:obj}`gfem.cascade`, {py:obj}`gfem.CascadeResult`,
{py:obj}`gfem.WavePort.kept_modes`, {doc}`shared-port-surface`,
{doc}`port-mode-gradient`, {doc}`sax-circuit`, {doc}`floquet-ports`.
