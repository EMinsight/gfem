# Cascade periodic layers

Stack periodic cells and sweep the gap between them without a new solve. The
field between two cells is a sum of {term}`diffraction order`s, each crossing the
gap as $e^{-\gamma d}$, so you solve each cell once and join the cells with
{py:obj}`gfem.cascade` ({doc}`mode-cascade`), the thickness being a plain
number.

## Kept orders

To join two periodic cells through a spacer, a face must also carry its
evanescent orders. Declare them with
`gfem.diffraction.floquet_ports(..., allow_evanescent=True)`. A
{term}`kept order` is a pseudo-wave where it does not propagate: it carries no
power, `z_ref` is NaN there, and the power outputs (`power_balance`,
efficiencies) skip those rows. Read S at the propagating orders only.

A kept port has offset 0 and no layered exterior. The power outputs refuse it
on an absorbing face (there an order's power is not the squared modulus of its
pseudo-wave), and `effective_medium`, `cell_response`, `angle_sweep` and the
emissivity refuse a model that has one: build plain ports for those.

## Join two cells

Pair each cell's sides with
{py:obj}`gfem.Periodic` ({doc}`floquet-ports`), solve each cell once, and join
the cells through a {term}`spacer`: a layer of the faces' medium of any
thickness. Each {term}`diffraction order` and polarization crosses it as
$e^{-\gamma d}$, so a thickness sweep needs no new solve.

The kept orders carry the near field across the spacer. Name the ports of the shared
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
below a tolerance; "How many orders" gives the count.

## Block copies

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

## Many copies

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

## How many orders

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

## Next

{py:obj}`gfem.cascade`, {doc}`mode-cascade`, {doc}`floquet-ports`, {doc}`periodic-cell`.
