r"""Blocks for the mode cascade tests.

The synthetic part builds blocks without any FEM: a `gfem.CascadeResult` (the
same kind of block `gfem.cascade` takes from a driven solve) made of an S
matrix, the propagation constants of its section ports and their polarity
arrows. A Fresnel junction between two guides of propagation constants
:math:`\gamma_1`, :math:`\gamma_2` has :math:`S = \begin{pmatrix} r & t \\ t &
-r \end{pmatrix}`, :math:`r = (\gamma_1 - \gamma_2)/(\gamma_1 + \gamma_2)`,
:math:`t^2 = 1 - r^2`.
"""

from __future__ import annotations

import dataclasses
import itertools
import math
import warnings
from collections.abc import Mapping, Sequence
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import structured_meshes as sm

import gfem
from gfem.results import NetworkParameters, PortModeResult

C0 = 299792458.0
#: Two frequencies, Hz.
FREQUENCY = (1.0e14, 1.1e14)
#: The +z polarity arrow of a line port: a point and a direction.
UP = ((0.0, 0.0), (0.0, 0.0, 1.0))
DOWN = ((0.0, 0.0), (0.0, 0.0, -1.0))


def k0(frequency: Sequence[float] = FREQUENCY) -> np.ndarray:
    """The free-space wave number at each frequency, 1/m."""
    return 2 * np.pi * np.asarray(frequency) / C0


def synthetic_block(
    ports: Sequence[str],
    values,
    *,
    gamma: Mapping[str, object] | None = None,
    polarity: Mapping[str, object] | None = None,
    frequency: Sequence[float] = FREQUENCY,
    z_ref: float = 50.0,
    polarization: str | None = "Ez",
    offsets: tuple[tuple[str, float], ...] = (),
    **mode_fields,
) -> gfem.CascadeResult:
    """A block of ``ports`` with S ``values`` (``(n_freq, n, n)``) and no FEM.

    ``gamma`` gives a port mode its propagation constant (a scalar or one
    value per frequency); ``polarity`` its arrow (default: ``UP`` on every
    port with a ``gamma``). ``mode_fields`` set other `PortModeResult` fields
    of every such port (``pml``, ``Z_PV``, ``e_field``).
    """
    n_f = len(frequency)
    values = jnp.asarray(values)
    ports = tuple(ports)
    modes = {}
    for name, g in (gamma or {}).items():
        rank = int(name.split("@")[1]) if "@" in name else 1
        arrow = (polarity or {}).get(name, UP) if polarity is not None else UP
        fields = {"Z_PV": jnp.full(n_f, jnp.nan), "polarity": arrow, **mode_fields}
        modes[name] = PortModeResult(
            port=name,
            mode=rank,
            frequency=jnp.asarray(frequency),
            gamma=jnp.broadcast_to(jnp.asarray(g, dtype=complex), (n_f,)),
            residual=jnp.zeros(n_f),
            solved=jnp.ones(n_f, dtype=bool),
            **fields,
        )
    s = NetworkParameters(
        values=values,
        z_ref=jnp.full((n_f, len(ports)), z_ref),
        frequency=tuple(frequency),
        ports=ports,
        excited=ports,
    )
    return gfem.CascadeResult(
        s=s, port_modes=modes, polarization=polarization, offsets=offsets
    )


def section_ports(section: str, n: int) -> list[str]:
    """The names ``section@1 .. section@n``."""
    return [f"{section}@{m}" for m in range(1, n + 1)]


def evanescent(n: int, frequency: Sequence[float] = FREQUENCY) -> np.ndarray:
    """:math:`\\gamma` of a mode far below cutoff, :math:`\\alpha = (2 + n) k_0`."""
    return (2.0 + n) * k0(frequency)


def fresnel_pair(
    gamma_outer, gamma_slab, *, section: str = "s", n_pad: int = 1
) -> tuple[gfem.CascadeResult, gfem.CascadeResult]:
    r"""Two Fresnel junctions bounding a slab: ports (a, s@1) and (s@1, b).

    The slab's mode is ``s@1`` (propagation constant ``gamma_slab``); the
    section keeps ``n_pad`` evanescent modes beyond it that couple to
    nothing (their rows of S are zero), so that the last kept mode cannot
    propagate. The first block is the outer guide into the slab,
    :math:`r = (\gamma_1 - \gamma_2)/(\gamma_1+\gamma_2)`; the second is the
    slab into the outer guide.
    """
    g1, g2 = (
        np.broadcast_to(gamma_outer, (len(FREQUENCY),)),
        np.broadcast_to(gamma_slab, (len(FREQUENCY),)),
    )
    r = (g1 - g2) / (g1 + g2)
    t = np.sqrt(1 - r**2 + 0j)
    n = 1 + n_pad
    names = section_ports(section, n)
    gamma = {names[0]: g2} | {names[m]: evanescent(m + 1) for m in range(1, n)}
    first = np.zeros((len(FREQUENCY), 1 + n, 1 + n), complex)
    second = first.copy()
    # block one: ports (a, s@1, ...); block two: (s@1, ..., b)
    first[:, 0, 0], first[:, 0, 1], first[:, 1, 0], first[:, 1, 1] = r, t, t, -r
    second[:, 0, 0], second[:, 0, n], second[:, n, 0], second[:, n, n] = -r, t, t, r
    a = synthetic_block(["a", *names], first, gamma=gamma)
    b = synthetic_block([*names, "b"], second, gamma=gamma)
    return a, b


def airy(gamma_outer, gamma_slab, length) -> tuple[np.ndarray, np.ndarray]:
    r"""Reflection and transmission of a slab of length :math:`\ell` in the outer guide.

    :math:`\rho = r(1 - p)/(1 - r^2 p)`, :math:`\tau = (1 - r^2)\,e^{-\gamma_2
    \ell}/(1 - r^2 p)` with :math:`p = e^{-2\gamma_2 \ell}`.
    """
    g1, g2 = np.asarray(gamma_outer), np.asarray(gamma_slab)
    r = (g1 - g2) / (g1 + g2)
    p = np.exp(-2 * g2 * length)
    return r * (1 - p) / (1 - r**2 * p), (1 - r**2) * np.exp(-g2 * length) / (
        1 - r**2 * p
    )


def random_block(
    rng: np.random.Generator,
    ports: Sequence[str],
    *,
    kind: str = "passive",
    dead: Sequence[str] = (),
    gamma: Mapping[str, object] | None = None,
    **kwargs,
) -> gfem.CascadeResult:
    """A reciprocal block of random S: symmetric, passive or unitary.

    ``passive`` scales a complex symmetric matrix to spectral norm 0.9;
    ``unitary`` is :math:`Q Q^\\mathsf{T}` of a random unitary :math:`Q`, over
    the ports that are not ``dead`` (the rows and columns of a dead port are
    zero, a mode that couples to nothing).
    """
    n_f, n = len(FREQUENCY), len(ports)
    live = [i for i, p in enumerate(ports) if p not in dead]
    out = np.zeros((n_f, n, n), complex)
    for f in range(n_f):
        m = len(live)
        z = rng.normal(size=(m, m)) + 1j * rng.normal(size=(m, m))
        if kind == "passive":
            sym = (z + z.T) / 2
            sub = 0.9 * sym / np.linalg.norm(sym, 2)
        else:
            q, _ = np.linalg.qr(z)
            sub = q @ q.T
        out[f][np.ix_(live, live)] = sub
    return synthetic_block(ports, out, gamma=gamma, **kwargs)


# --- FEM blocks: a width step in a box -------------------------------------------


def lines(marks, h):
    """Sorted unique nodes of a 1D grid through ``marks``, spacing at most ``h``."""
    pieces = [
        np.linspace(a, b, max(2, math.ceil((b - a) / h) + 1))
        for a, b in itertools.pairwise(marks)
    ]
    return np.unique(np.round(np.concatenate(pieces), 12))


def box_mesh(path, xs, ys, region, *, ports=("left", "right")):
    """Structured triangles on ``xs`` x ``ys`` (um), PEC ``side`` top and bottom.

    ``region(xc, yc)`` names a cell; the end lines are ``ports``. A 2D ``ys``
    of shape ``(len(xs), ny)`` gives each column its own nodes (a sheared
    grid), the cell named at the mean of its four corners.
    """
    nx, ny = len(xs), np.shape(ys)[-1]
    sheared = np.ndim(ys) == 2
    columns = ys if sheared else np.tile(ys, (nx, 1))
    nodes = np.c_[np.repeat(xs, ny), np.ravel(columns), np.zeros(nx * ny)]

    def idx(i, j):
        return i * ny + j

    tris, names = [], []
    for i in range(nx - 1):
        for j in range(ny - 1):
            a, b, d, e = idx(i, j), idx(i + 1, j), idx(i + 1, j + 1), idx(i, j + 1)
            yc = 0.25 * (
                columns[i, j]
                + columns[i, j + 1]
                + columns[i + 1, j]
                + columns[i + 1, j + 1]
            )
            name = region(0.5 * (xs[i] + xs[i + 1]), yc)
            tris += [(a, b, d), (a, d, e)]
            names += [name, name]
    segs = [(idx(i, 0), idx(i + 1, 0)) for i in range(nx - 1)]
    segs += [(idx(i, ny - 1), idx(i + 1, ny - 1)) for i in range(nx - 1)]
    segs += [(idx(0, j), idx(0, j + 1)) for j in range(ny - 1)]
    segs += [(idx(nx - 1, j), idx(nx - 1, j + 1)) for j in range(ny - 1)]
    seg_names = (
        ["side"] * (2 * (nx - 1)) + [ports[0]] * (ny - 1) + [ports[1]] * (ny - 1)
    )
    mesh = (nodes, np.array(tris), names, np.array(segs), seg_names)
    return gfem.Mesh.from_gmsh(sm.write_msh22(path, mesh), length_unit="um")


#: The step: a box of width ``A`` (um) whose core ``[Y0, Y1]`` widens to
#: ``[Y0, Y2]`` between ``X_STEP`` and ``X_BACK``; block A ends at the plane
#: ``X_A`` after the first step, block B starts at ``X_B`` before the second
#: (the two planes sit 0.5 um apart, in different meshes).
A, Y0, Y1, Y2 = 2.0, 0.75, 1.25, 1.65
X_STEP, X_BACK, X_A, X_B, X_END = 1.0, 2.0, 1.25, 1.75, 3.0
LAMBDA = 1.55  # um
F_STEP = C0 / (LAMBDA * 1e-6)
EPS_CORE, EPS_CLAD = 2.0**2, 1.444**2
#: Where each kept mode's polarity is read, um: off the nodes of the first six.
POLARITY_Y = (1.193, 1.515, 0.470, 0.307, 1.777, 1.817)
STEP_OPTIONS = gfem.SolverOptions(order=2, linear_solver="direct", threads=1)


def _step_y(h, shift):
    """The transverse nodes; ``shift`` moves the cladding nodes (another mesh)."""
    y = lines([0.0, Y0, Y1, Y2, A], h)
    if shift:
        inner = (y > 0) & (y < A) & ~np.isin(y, [Y0, Y1, Y2])
        y = y.copy()
        y[inner] += shift * np.diff(y).min() * np.sin(7.3 * y[inner])
    return y


def step_meshes(
    directory: Path, *, h: float = 0.1, shift: float = 0.0, d: float = X_A - X_STEP
):
    """The meshes ``(A, B)`` of the step's two blocks, B's transverse nodes shifted.

    A spans ``[0, X_STEP + d]`` with its plane ``mid`` on the right; B spans
    ``[X_BACK - d, X_END]`` with ``mid`` on the left, ``d`` the distance of
    each plane from its step. With ``shift`` the plane of B is not conforming
    to the plane of A. The blocks do not depend on the section's length.
    """
    x_a, x_b = X_STEP + d, X_BACK - d
    mesh_a = box_mesh(
        directory / "a.msh",
        lines([0.0, X_STEP, x_a], h),
        _step_y(h, 0.0),
        lambda x, y: "core" if Y0 < y < (Y1 if x < X_STEP else Y2) else "clad",
        ports=("left", "mid"),
    )
    mesh_b = box_mesh(
        directory / "b.msh",
        lines([x_b, X_BACK, X_END], h),
        _step_y(h, shift),
        lambda x, y: "core" if Y0 < y < (Y2 if x < X_BACK else Y1) else "clad",
        ports=("mid", "right"),
    )
    return mesh_a, mesh_b


def polarity_points(x_um: float, ranks: Sequence[int], y=None) -> dict:
    """``{rank: (point, "+z")}`` reading each mode at ``y`` (default `POLARITY_Y`)."""
    y = POLARITY_Y if y is None else y
    return {m: ((x_um * 1e-6, y[m - 1] * 1e-6), "+z") for m in ranks}


def _step_materials(eps_core, tan_delta):
    """The step's materials; a traced ``eps_core`` is a differentiable field."""
    design = not isinstance(eps_core, float)
    core = gfem.Material(eps_r=EPS_CORE if design else eps_core, tan_delta=tan_delta)
    if design:  # a design value: a differentiable field
        core = dataclasses.replace(
            gfem.MaterialField.uniform("core", core), eps_r=eps_core
        )
    return {"core": core, "clad": gfem.Material(eps_r=EPS_CLAD)}


def _fixed_mesh(model, design):
    """The model with its mesh held fixed under a design gradient."""
    return model.replace(mesh=jax.lax.stop_gradient(model.mesh)) if design else model


#: Where a lead's mode 1 is read for its polarity, um: off the nodes, in the core.
LEAD_Y = 1.003


def step_models(
    meshes,
    *,
    n: int,
    polarity: tuple[Mapping | None, Mapping | None] = (None, None),
    eps_core=EPS_CORE,
    tan_delta: float = 0.0,
    absorbing: bool = False,
    lead_x: tuple[float, float] | None = None,
):
    """The models ``(A, B)``: a lead port, ``n`` kept modes of section ``s``.

    Block A has the exposed port ``in`` on the left, block B ``out`` on the
    right; ``polarity`` is each block's ``kept_modes`` polarity. The walls are
    PEC, or absorbing lines (an open guide) with ``absorbing``. With
    ``lead_x`` (the x of the left and right lines, um) the lead ports carry a
    polarity, so that their sign agrees with the full device's.
    """
    mats = _step_materials(eps_core, tan_delta)
    wall = gfem.Absorbing("side") if absorbing else gfem.PEC("side")
    mesh_a, mesh_b = meshes
    ports_a = [
        _lead_port("in", "left", None if lead_x is None else lead_x[0]),
        *gfem.WavePort.kept_modes("s", "mid", n, polarity=polarity[0]),
    ]
    ports_b = [
        *gfem.WavePort.kept_modes("s", "mid", n, polarity=polarity[1]),
        _lead_port("out", "right", None if lead_x is None else lead_x[1]),
    ]
    design = not isinstance(eps_core, float)
    return tuple(
        _fixed_mesh(
            gfem.Model(m, materials=mats, boundaries=[wall], ports=ports), design
        )
        for m, ports in ((mesh_a, ports_a), (mesh_b, ports_b))
    )


def _lead_port(name, surface, x_um, y_um=LEAD_Y):
    """A lead's mode 1, signed positive at ``y_um`` of the line at ``x_um``."""
    if x_um is None:
        return gfem.WavePort(name, surface)
    return gfem.WavePort(name, surface, polarity=((x_um * 1e-6, y_um * 1e-6), "+z"))


def step_full_mesh(path: Path, length: float, *, h: float = 0.1):
    """The whole step device, the section ``length`` (um) long between its steps."""
    xs = lines([0.0, X_STEP, X_STEP + length, X_STEP + length + 1.0], h)
    return box_mesh(
        path,
        xs,
        _step_y(h, 0.0),
        lambda x, y: (
            "core" if Y0 < y < (Y2 if X_STEP < x < X_STEP + length else Y1) else "clad"
        ),
    )


def step_full_model(
    mesh,
    length: float,
    *,
    eps_core=EPS_CORE,
    tan_delta: float = 0.0,
    absorbing: bool = False,
):
    """The full step device with lead ports ``in`` and ``out`` (as the blocks')."""
    wall = gfem.Absorbing("side") if absorbing else gfem.PEC("side")
    model = gfem.Model(
        mesh,
        materials=_step_materials(eps_core, tan_delta),
        boundaries=[wall],
        ports=[
            _lead_port("in", "left", 0.0),
            _lead_port("out", "right", X_STEP + length + 1.0),
        ],
    )
    return _fixed_mesh(model, not isinstance(eps_core, float))


def solve_step(
    models,
    polarization: str = "Ez",
    frequency: float = F_STEP,
    options: gfem.SolverOptions = STEP_OPTIONS,
):
    """The blocks solved (every port excited), without warnings."""
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        return tuple(
            gfem.solve(
                m,
                gfem.Driven(frequency, polarization=polarization),
                options=options,
            )
            for m in models
        )


# --- FEM blocks: a 1x2 MMI in a box ----------------------------------------------

#: The 1x2 multimode interference splitter: a box of width ``MMI_WB`` (um)
#: whose core, ``MMI_W`` wide, spans ``[MMI_X, MMI_X + length]``. A 0.5 um
#: guide centred in the box feeds it, two of them centred at +-``MMI_W``/4
#: leave it, each lead ``MMI_X`` long.
MMI_WB, MMI_W, MMI_G, MMI_X = 3.0, 2.0, 0.5, 1.0
_YC = MMI_WB / 2
MMI_IN = (_YC - MMI_G / 2, _YC + MMI_G / 2)
MMI_OUT = tuple(
    (_YC + s * MMI_W / 4 - MMI_G / 2, _YC + s * MMI_W / 4 + MMI_G / 2) for s in (-1, 1)
)
MMI_OPTIONS = gfem.SolverOptions(order=4, linear_solver="direct", threads=1)
#: Where each external mode is read for its polarity, um: off the nodes, in a core
#: of the lead it belongs to (both outputs' modes are read in the lower guide).
MMI_Y_IN, MMI_Y_OUT = 1.513, 1.013


def _mmi_core(x, y, span):
    a, b = span
    if a < x < b:
        return _YC - MMI_W / 2 < y < _YC + MMI_W / 2
    bands = (MMI_IN,) if x <= a else MMI_OUT
    return any(lo < y < hi for lo, hi in bands)


def mmi_mesh(path, x0, x1, length, *, h=0.05, ports=("left", "right"), start=MMI_X):
    """The MMI between ``x0`` and ``x1`` (um): core on ``[start, start + length]``.

    A block that ends inside the MMI, or starts inside it, passes a
    ``length`` that reaches past its end.
    """
    span = (start, start + length)
    marks = [0.0, MMI_WB, _YC - MMI_W / 2, _YC + MMI_W / 2, *MMI_IN, *sum(MMI_OUT, ())]
    ys = lines(sorted(marks), h)
    xs = lines([x0, x1, *[s for s in span if x0 < s < x1]], h)
    return box_mesh(
        path,
        xs,
        ys,
        lambda x, y: "core" if _mmi_core(x, y, span) else "clad",
        ports=ports,
    )


def _mmi_lead(name, surface, x_um, mode=1):
    """An external mode, signed positive at the point read for it."""
    y = MMI_Y_IN if name.startswith("in") else MMI_Y_OUT
    return gfem.WavePort(
        name, surface, mode=mode, polarity=((x_um * 1e-6, y * 1e-6), "+z")
    )


def mmi_model(mesh, ports, *, eps_core=EPS_CORE):
    """An MMI model (PEC ``side`` walls) with ``ports``."""
    mats = _step_materials(eps_core, 0.0)
    design = not isinstance(eps_core, float)
    model = gfem.Model(mesh, materials=mats, boundaries=[gfem.PEC("side")], ports=ports)
    return _fixed_mesh(model, design)


def mmi_full(directory: Path, length: float, *, h=0.05, eps_core=EPS_CORE):
    """The full device, ``length`` um of MMI: ports ``in1``, ``out1``, ``out2``."""
    x_end = 2 * MMI_X + length
    mesh = mmi_mesh(directory / "full.msh", 0.0, x_end, length, h=h)
    ports = [
        _mmi_lead("in1", "left", 0.0),
        _mmi_lead("out1", "right", x_end, 1),
        _mmi_lead("out2", "right", x_end, 2),
    ]
    return mmi_model(mesh, ports, eps_core=eps_core)


#: Where each kept mode of the MMI section is read for its polarity, um: the
#: maximum of the field of mode 1 to 12, so that no mode has a node there.
MMI_POLARITY_Y = (1.5, 0.908, 2.296, 1.802, 0.507, 2.664, 0.268, 2.776, 2.809, 0.167)
MMI_POLARITY_Y += (2.557, 2.867)


def mmi_block_meshes(directory: Path, d: float, *, h=0.05):
    """The meshes ``(A, B)`` of the MMI's two blocks, planes ``d`` um inside it.

    A ends at its plane ``mid`` on the right, B starts at its on the left
    (its frame: the plane at 0, the end of the MMI ``d`` after it). The
    blocks do not depend on the MMI's length.
    """
    reach = 2 * d + 1.0  # the core runs past each block's plane
    mesh_a = mmi_mesh(
        directory / "a.msh", 0.0, MMI_X + d, reach, h=h, ports=("left", "mid")
    )
    mesh_b = mmi_mesh(
        directory / "b.msh",
        0.0,
        d + MMI_X,
        reach,
        h=h,
        ports=("mid", "right"),
        start=d - reach,
    )
    return mesh_a, mesh_b


def mmi_block_models(
    meshes,
    d: float,
    n: int,
    *,
    eps_core=EPS_CORE,
    polarity: bool = False,
):
    """The models ``(A, B)``: ``in1`` and ``n`` kept modes, then them and the outputs.

    With ``polarity`` the kept modes carry their `MMI_POLARITY_Y` arrows.
    """
    ranks = range(1, n + 1)
    pol = [
        polarity_points(x, ranks, MMI_POLARITY_Y) if polarity else None
        for x in (MMI_X + d, 0.0)
    ]
    mesh_a, mesh_b = meshes
    a = [
        _mmi_lead("in1", "left", 0.0),
        *gfem.WavePort.kept_modes("s", "mid", n, polarity=pol[0]),
    ]
    b = [
        *gfem.WavePort.kept_modes("s", "mid", n, polarity=pol[1]),
        _mmi_lead("out1", "right", d + MMI_X, 1),
        _mmi_lead("out2", "right", d + MMI_X, 2),
    ]
    return (
        mmi_model(mesh_a, a, eps_core=eps_core),
        mmi_model(mesh_b, b, eps_core=eps_core),
    )


# --- FEM blocks: a linear taper as a staircase ------------------------------------

#: The taper: the step's box whose core ``[Y0, Y0 + w]`` widens linearly from
#: ``TAPER_W0`` to ``TAPER_W1`` (um) over ``TAPER_L``, between leads
#: ``TAPER_LEAD`` long. A staircase of ``m`` segments of constant width (the
#: smooth width at the segment's midpoint) is ``m + 1`` width steps.
TAPER_W0, TAPER_W1, TAPER_L, TAPER_LEAD = 0.5, 0.9, 16.0, 1.0


def taper_width(x):
    """The core's width (um) of the smooth taper at ``x`` (um)."""
    t = np.clip((np.asarray(x) - TAPER_LEAD) / TAPER_L, 0.0, 1.0)
    return TAPER_W0 + (TAPER_W1 - TAPER_W0) * t


def taper_full_mesh(path: Path, *, h: float = 0.1):
    """The smooth taper: its core edge is a straight line on the sheared nodes."""
    x1 = TAPER_LEAD + TAPER_L
    xs = lines([0.0, TAPER_LEAD, x1, x1 + TAPER_LEAD], h)
    # every column has the same number of nodes, spacing at most ``h`` at the
    # widest core and the narrowest upper cladding
    n_low, n_core = math.ceil(Y0 / h), math.ceil(TAPER_W1 / h)
    n_up = math.ceil((A - Y0 - TAPER_W0) / h)
    columns = np.array(
        [
            np.unique(
                np.concatenate(
                    [
                        np.linspace(0.0, Y0, n_low + 1),
                        np.linspace(Y0, Y0 + w, n_core + 1),
                        np.linspace(Y0 + w, A, n_up + 1),
                    ]
                )
            )
            for w in taper_width(xs)
        ]
    )
    return box_mesh(
        path,
        xs,
        columns,
        lambda x, y: "core" if Y0 < y < Y0 + float(taper_width(x)) else "clad",
    )


def taper_full_model(mesh):
    """The smooth taper with lead ports ``in`` and ``out`` (as the blocks')."""
    x_end = 2 * TAPER_LEAD + TAPER_L
    return gfem.Model(
        mesh,
        materials=_step_materials(EPS_CORE, 0.0),
        boundaries=[gfem.PEC("side")],
        ports=[_lead_port("in", "left", 0.0), _lead_port("out", "right", x_end)],
    )


def staircase_widths(m: int) -> np.ndarray:
    """The ``m + 2`` widths (um) of the lead, ``m`` midpoint segments, the lead."""
    mid = TAPER_LEAD + (np.arange(m) + 0.5) * TAPER_L / m
    return np.concatenate([[TAPER_W0], taper_width(mid), [TAPER_W1]])


def taper_blocks(directory: Path, m: int, n: int, d: float, *, h: float = 0.1):
    """The ``m + 1`` models of the width steps of an ``m``-segment staircase.

    Step ``k`` at ``x_k = TAPER_LEAD + k L / m`` is solved on its own between
    planes ``d`` um either side of it, with ``n`` kept modes of the section
    ``s{k}`` on its left and ``s{k + 1}`` on its right; the first has the
    lead ``in`` on its left end, the last ``out`` on its right. The planes
    of consecutive blocks are ``L / m - 2 d`` apart.
    """
    widths = staircase_widths(m)
    models = []
    for k in range(m + 1):
        x_k = TAPER_LEAD + k * TAPER_L / m
        left = 0.0 if k == 0 else x_k - d
        right = x_k + TAPER_LEAD if k == m else x_k + d
        w_l, w_r = widths[k], widths[k + 1]
        mesh = box_mesh(
            directory / f"step{k}.msh",
            lines([left, x_k, right], h),
            lines([0.0, Y0, Y0 + w_l, Y0 + w_r, A], h),
            lambda x, y, x_k=x_k, w_l=w_l, w_r=w_r: (
                "core" if Y0 < y < Y0 + (w_l if x < x_k else w_r) else "clad"
            ),
        )
        ports = (
            [_lead_port("in", "left", 0.0)]
            if k == 0
            else list(gfem.WavePort.kept_modes(f"s{k}", "left", n))
        )
        ports += (
            [_lead_port("out", "right", right)]
            if k == m
            else gfem.WavePort.kept_modes(f"s{k + 1}", "right", n)
        )
        models.append(
            gfem.Model(
                mesh,
                materials=_step_materials(EPS_CORE, 0.0),
                boundaries=[gfem.PEC("side")],
                ports=ports,
            )
        )
    return models


def taper_sections(m: int, d: float) -> dict:
    """The sections' plane-to-plane lengths (m) of `taper_blocks`."""
    return {f"s{k}": (TAPER_L / m - 2 * d) * 1e-6 for k in range(1, m + 1)}


# --- 3D periodic cells joined through Floquet sections ------------------------------

#: The layer height of the Floquet cells, um: one lateral-uniform cell per layer.
FLOQUET_HZ = 0.1
#: Two threads, the direct solver: one factorization per frequency.
FLOQUET_OPTIONS = gfem.SolverOptions(order=2, threads=2, linear_solver="direct")


def floquet_cell(
    directory: Path,
    layers: Sequence[tuple[gfem.Material, float]],
    *,
    lateral: int = 2,
    cells: Sequence[int] | None = None,
) -> gfem.Model:
    """A periodic stack with no ports yet, um: ``layers`` = (material, thickness).

    The layers stack from z = 0 up on `periodic_cases.flat_cell_mesh`, each one
    `FLOQUET_HZ` thick per element layer (or ``cells[i]`` element layers in
    layer ``i``, so that a thickness sweep keeps its topology); the open faces
    are "z_min" and "z_max".
    """
    import periodic_cases as pc

    counts = cells or [round(t / FLOQUET_HZ) for _, t in layers]
    grid = [
        (f"l{i}", t, n)
        for i, ((_, t), n) in enumerate(zip(layers, counts, strict=True))
    ]
    mesh = pc.flat_cell_mesh(directory, grid, lateral)
    return gfem.Model(
        mesh,
        materials={f"l{i}": m for i, (m, _) in enumerate(layers)},
        boundaries=[
            gfem.Periodic(("x_min", "x_max")),
            gfem.Periodic(("y_min", "y_max")),
        ],
    )


def floquet_ported(
    bare: gfem.Model,
    frequency: float,
    wave_vector,
    *,
    exposed: str | Sequence[str] = (),
    joined: str | None = None,
    facing: tuple[gfem.Model, str] | None = None,
    section: str = "gap",
    options: gfem.SolverOptions = FLOQUET_OPTIONS,
) -> gfem.Model:
    """``bare`` with plain ports on ``exposed`` and a kept section on ``joined``.

    The exposed face gets the propagating orders (`gfem.diffraction.floquet_ports`);
    the joined face gets the modelled orders as ``section@1 ... section@N``,
    ranked over the union with the ``facing`` face.
    """
    from gfem import diffraction as dif

    ports = []
    for surface in [exposed] if isinstance(exposed, str) else exposed:
        ports += dif.floquet_ports(
            bare, surface, frequency, wave_vector=wave_vector, options=options
        )
    if joined is not None:
        ports += dif.floquet_ports(
            bare,
            joined,
            frequency,
            wave_vector=wave_vector,
            options=options,
            allow_evanescent=True,
            section=section,
            facing=facing,
        )
    return bare.replace(ports=ports)


def floquet_solve(
    model: gfem.Model,
    frequency: float,
    wave_vector,
    options: gfem.SolverOptions = FLOQUET_OPTIONS,
):
    """The driven solve with every port excited, at one frequency and wave vector."""
    return gfem.solve(
        model,
        gfem.Driven([frequency], excite=None, wave_vector=wave_vector),
        options=options,
    )


def floquet_kept_cell(
    bare: gfem.Model,
    frequency: float,
    wave_vector,
    *,
    facing: tuple[gfem.Model, gfem.Model] | None = None,
    options: gfem.SolverOptions = FLOQUET_OPTIONS,
) -> gfem.Model:
    """``bare`` with kept orders on both faces: ``bot@m`` below, ``top@m`` above.

    ``facing`` = (the cell below, the cell above) whose faces the bottom and
    top face are joined to (default: ``bare`` itself, as a stack of copies).
    """
    below, above = facing or (bare, bare)
    keep = {"allow_evanescent": True, "wave_vector": wave_vector, "options": options}
    from gfem import diffraction as dif

    return bare.replace(
        ports=[
            *dif.floquet_ports(
                bare, "z_min", frequency, section="bot", facing=(below, "z_max"), **keep
            ),
            *dif.floquet_ports(
                bare, "z_max", frequency, section="top", facing=(above, "z_min"), **keep
            ),
        ]
    )


def stack_eps(material: gfem.Material) -> complex:
    """:math:`\\varepsilon_r(1 - i\\tan\\delta)` of a `gfem.Material`."""
    return complex(material.eps_r) * (1 - 1j * (material.tan_delta or 0.0))


def flat_reference(result, layers: Sequence[tuple[complex, float]], frequency: float):
    r"""The analytic S of a laterally uniform stack on the ports of ``result``.

    ``layers`` lists ``(eps_r, thickness in m)`` from the top port plane
    (surface "z_max") down to the bottom one ("z_min"), as `pc.airy` takes
    them. An order of one polarization does not couple to any other, so
    :math:`S_{pq}` is nonzero only between ports of one (order,
    polarization): the reflection :math:`S_{11}` of the stack seen from the
    port's own side for two ports on one face, and :math:`S_{21}` (power
    normalized) for one port on each face. The in-plane wave number of each
    order is read off the result's `gfem.DiffractionOrderResult`.
    """
    import periodic_cases as pc

    names = result.s.ports
    info = []
    for name in names:
        order = result.diffraction_orders[name]
        kappa = float(np.linalg.norm(np.asarray(order.wave_vector)[0]))
        info.append((order.order, order.polarization, order.surface == "z_max", kappa))
    flipped = list(layers)[::-1]
    out = np.zeros((len(names), len(names)), complex)
    for i, (oi, pi, top_i, k) in enumerate(info):
        for j, (oj, pj, top_j, _) in enumerate(info):
            if (oi, pi) != (oj, pj):
                continue
            stack = list(layers) if top_j else flipped  # the side the wave comes from
            r, t = pc.airy(frequency, k, stack, pi)
            out[i, j] = r if top_i == top_j else t
    return out


def join_parts(a, b, section: str, length: float):
    r"""The pieces of the interconnection of two blocks, in NumPy.

    An independent implementation of the algebra of `gfem.cascade` for one
    frequency: the block-diagonal :math:`S`, the exposed and joined index
    lists, and :math:`\Gamma` of the section of ``length``, built from the
    ends' :math:`\gamma` as :math:`e^{-\gamma\ell}` with the mean of the two.
    Returns ``(S, exposed, joined, Gamma, names)``.
    """
    blocks = [a, b]
    names = [(k, p) for k, blk in enumerate(blocks) for p in blk.s.ports]
    n = len(names)
    s = np.zeros((n, n), complex)
    at = 0
    for blk in blocks:
        m = len(blk.s.ports)
        s[at : at + m, at : at + m] = np.asarray(blk.s.values)[0]
        at += m
    joined = [i for i, (_, p) in enumerate(names) if p.startswith(f"{section}@")]
    exposed = [i for i in range(n) if i not in joined]
    place = {names[i]: pos for pos, i in enumerate(joined)}
    gamma = np.zeros((len(joined), len(joined)), complex)
    ranks = sorted({p for _, p in (names[i] for i in joined)})
    for p in ranks:
        ga = np.asarray(a.diffraction_orders[p].gamma)[0]
        gb = np.asarray(b.diffraction_orders[p].gamma)[0]
        decay = np.exp(-0.5 * (ga + gb) * length)
        gamma[place[0, p], place[1, p]] = decay
        gamma[place[1, p], place[0, p]] = decay
    return s, exposed, joined, gamma, names


def join_reference(a, b, section: str, length: float):
    """``(S_ext, mu, kappa)``: the NumPy interconnection and its two norms.

    ``mu`` is :math:`\\|\\Gamma(I - S_{ii}\\Gamma)^{-1}\\|_2` and ``kappa`` is
    :math:`\\|(I - \\Gamma S_{ii})^{-1}\\Gamma S_{ie}\\|_2`.
    """
    s, e, i, g, _ = join_parts(a, b, section, length)
    see, sei = s[np.ix_(e, e)], s[np.ix_(e, i)]
    sie, sii = s[np.ix_(i, e)], s[np.ix_(i, i)]
    eye = np.eye(len(i))
    inv = np.linalg.inv(eye - sii @ g)
    s_ext = see + sei @ g @ inv @ sie
    mu = np.linalg.norm(g @ inv, 2)
    kappa = np.linalg.norm(np.linalg.inv(eye - g @ sii) @ g @ sie, 2)
    return s_ext, float(mu), float(kappa)


def interconnection_bound(
    s, reference, *, exposed, joined, gamma, keys, compare=None
) -> float:
    r"""A bound on :math:`\|C-C_A\|_2` from the blocks' errors over what they resolve.

    ``s`` and ``reference`` are the block-diagonal :math:`S` of the solved
    blocks and :math:`A` of their analytic counterparts, over every port;
    ``exposed`` and ``joined`` index them, ``gamma`` is :math:`\Gamma` over
    the joined ports and ``keys`` the (order, polarization) of each port.
    ``compare`` is the set of keys over which :math:`C-C_A` is bounded
    (default: every exposed port's); the bound holds for the sub-matrix of
    the exposed ports with those keys, written :math:`e` below.
    :math:`C` and :math:`C_A` are the interconnections
    :math:`S_{ee}+S_{ei}\Gamma M S_{ie}` of the two, with
    :math:`M=(I-S_{ii}\Gamma)^{-1}`, :math:`M_A=(I-A_{ii}\Gamma)^{-1}`.

    With :math:`E=S-A` and :math:`G=\Gamma M_A`, :math:`\Gamma M=G+G
    E_{ii}\Gamma M=G+\Gamma M E_{ii}G` gives the exact split

    .. math::

        C-C_A=\begin{pmatrix}I & A_{ei}G\end{pmatrix}E
        \begin{pmatrix}I\\ GA_{ie}\end{pmatrix}
        +(E_{ei}+A_{ei}GE_{ii})\,\Gamma M\,(E_{ie}+E_{ii}GA_{ie}).

    :math:`A`, :math:`\Gamma` and so :math:`G` couple only ports of one
    (order, polarization), so :math:`A_{ei}G` and :math:`GA_{ie}` vanish
    off the joined ports :math:`R` whose key is in ``compare``: the first
    term reads :math:`E` only over :math:`e` and :math:`R`, the
    orders a block resolves. The unresolved orders, whose
    :math:`E` is of order one on a coarse lateral grid, enter only the
    second term, through their coupling to :math:`R` and the exposed ports,
    and only multiplied by another error. Hence

    .. math::

        \|C-C_A\|_2\le\|(I\;A_{ei}G)\|_2\,\|E_{XX}\|_2\,
        \|(I\;GA_{ie})^\mathsf{T}\|_2
        +\|E_{ei}+A_{ei}GE_{ii}\|_2\,\mu\,\|E_{ie}+E_{ii}GA_{ie}\|_2,

    :math:`X` the ports :math:`e` and :math:`R`, :math:`A_{ei}G` and
    :math:`GA_{ie}` taken over :math:`R`, :math:`\mu=\|\Gamma M\|_2`;
    :math:`\|E_{XX}\|_2` is the largest block's since :math:`E` is block
    diagonal. The norms are evaluated, not bounded further, so the bound is
    loose only by the norm inequalities.

    Round-off: :math:`C`, :math:`C_A` and the terms are each one solve of a
    system of condition number at most :math:`\mathrm{cond}(I-S_{ii}\Gamma)`
    on entries up to :math:`\max|S|`; :math:`C_A` is the exact stack, which
    the caller computes another way, to a few :math:`\varepsilon`.
    :math:`64\varepsilon\max(1,\max|S|)\,\mathrm{cond}` covers them, as for
    the interconnection itself.
    """
    i = list(joined)
    if compare is None:
        compare = {keys[k] for k in exposed}
    e = [k for k in exposed if keys[k] in compare]
    resolved = [k for k in i if keys[k] in compare]
    s, reference = np.asarray(s), np.asarray(reference)
    err = s - reference
    a_ei = reference[np.ix_(e, i)]
    a_ie = reference[np.ix_(i, e)]
    eye = np.eye(len(i))
    g = gamma @ np.linalg.inv(eye - reference[np.ix_(i, i)] @ gamma)
    left, right = a_ei @ g, g @ a_ie
    at = [i.index(k) for k in resolved]
    x = e + resolved
    first = (
        np.linalg.norm(np.hstack([np.eye(len(e)), left[:, at]]), 2)
        * np.linalg.norm(err[np.ix_(x, x)], 2)
        * np.linalg.norm(np.vstack([np.eye(len(e)), right[at, :]]), 2)
    )
    system = eye - s[np.ix_(i, i)] @ gamma
    mu = np.linalg.norm(gamma @ np.linalg.inv(system), 2)
    e_ii = err[np.ix_(i, i)]
    second = (
        np.linalg.norm(err[np.ix_(e, i)] + left @ e_ii, 2)
        * mu
        * np.linalg.norm(err[np.ix_(i, e)] + e_ii @ right, 2)
    )
    eps = np.finfo(float).eps
    roundoff = 64 * eps * max(1.0, np.abs(s).max()) * np.linalg.cond(system)
    return float(first + second + roundoff)


def flat_join_bound(blocks, layers, section: str, length: float, frequency: float):
    """`interconnection_bound` of two flat blocks against their `flat_reference`.

    ``blocks`` = (a, b) and ``layers`` their two stacks, as `flat_reference`
    takes them; the section of ``length`` (m) joins them.
    """
    a, b = blocks
    s, e, i, g, names = join_parts(a, b, section, length)
    ref = np.zeros_like(s)
    at = 0
    for blk, stack in zip(blocks, layers, strict=True):
        m = len(blk.s.ports)
        ref[at : at + m, at : at + m] = flat_reference(blk, stack, frequency)
        at += m
    orders = [blocks[k].diffraction_orders[p] for k, p in names]
    keys = [(o.order, o.polarization) for o in orders]
    return interconnection_bound(s, ref, exposed=e, joined=i, gamma=g, keys=keys)


# --- NumPy chains of Floquet blocks, and ridge layers -------------------------------


@dataclasses.dataclass
class Chain:
    r"""Copies of Floquet blocks joined in a chain, in NumPy.

    ``s`` and ``ref`` are the block-diagonal :math:`S` of the solved blocks
    and :math:`A` of their analytic counterparts (zero where no stack was
    given); ``exposed`` and ``joined`` index them, ``gamma`` is :math:`\Gamma`
    over the joined ports, ``keys`` the (order, polarization) and ``labels``
    the (block, port name) of every port.
    """

    s: np.ndarray
    ref: np.ndarray
    exposed: list[int]
    joined: list[int]
    gamma: np.ndarray
    keys: list[tuple]
    labels: list[tuple[int, str]]


def _order_key(block, port):
    order = block.diffraction_orders[port]
    return (order.order, order.polarization)


def chain_parts(
    cells,
    lengths: Sequence[float],
    *,
    stacks=None,
    frequency: float | None = None,
    keep=None,
) -> Chain:
    r"""``cells`` joined top to bottom through sections of ``lengths`` (m), in NumPy.

    Each cell has the ports ``bot@m`` and ``top@m`` of `gfem.floquet_ports`
    kept on both faces; the ``top`` ports of cell :math:`k` face the ``bot``
    ports of cell :math:`k+1` of the same (order, polarization), joined by
    :math:`e^{-\bar\gamma\ell}` with :math:`\bar\gamma` the mean of the two
    ends' :math:`\gamma`, as `join_parts`. ``keep`` (a set of
    (order, polarization), default all) drops every other port of every cell:
    the sub-block of the orders the interconnection models. ``stacks`` gives
    each cell's analytic stack as `flat_reference` takes it, at ``frequency``.
    """
    names = [
        [p for p in c.s.ports if keep is None or _order_key(c, p) in keep]
        for c in cells
    ]
    size = sum(map(len, names))
    s = np.zeros((size, size), complex)
    ref = np.zeros_like(s)
    labels, at = [], []
    for k, (c, ns) in enumerate(zip(cells, names, strict=True)):
        ix = [c.s.ports.index(p) for p in ns]
        lo = len(labels)
        s[lo : lo + len(ns), lo : lo + len(ns)] = np.asarray(c.s.values)[0][
            np.ix_(ix, ix)
        ]
        if stacks is not None:
            full = flat_reference(c, stacks[k], frequency)
            ref[lo : lo + len(ns), lo : lo + len(ns)] = full[np.ix_(ix, ix)]
        labels += [(k, p) for p in ns]
        at.append(lo)
    index = {label: i for i, label in enumerate(labels)}
    joined = [
        i
        for i, (k, p) in enumerate(labels)
        if (p.startswith("top@") and k < len(cells) - 1)
        or (p.startswith("bot@") and k > 0)
    ]
    exposed = [i for i in range(size) if i not in joined]
    place = {g: i for i, g in enumerate(joined)}
    gamma = np.zeros((len(joined),) * 2, complex)
    for k, length in enumerate(lengths):
        for p in names[k]:
            if not p.startswith("top@"):
                continue
            key = _order_key(cells[k], p)
            partner = next(
                q
                for q in names[k + 1]
                if q.startswith("bot@") and _order_key(cells[k + 1], q) == key
            )
            g_top = cells[k].diffraction_orders[p].gamma[0]
            g_bot = cells[k + 1].diffraction_orders[partner].gamma[0]
            decay = np.exp(-0.5 * (g_top + g_bot) * length)
            i, j = place[index[k, p]], place[index[k + 1, partner]]
            gamma[i, j] = gamma[j, i] = decay
    keys = [_order_key(cells[k], p) for k, p in labels]
    return Chain(s, ref, exposed, joined, gamma, keys, labels)


def chain_interconnection(chain: Chain) -> np.ndarray:
    r""":math:`S_{ee}+S_{ei}\Gamma(I-S_{ii}\Gamma)^{-1}S_{ie}` of a `Chain`, NumPy."""
    e, i = chain.exposed, chain.joined
    s = chain.s
    inner = np.eye(len(i)) - s[np.ix_(i, i)] @ chain.gamma
    return s[np.ix_(e, e)] + s[np.ix_(e, i)] @ chain.gamma @ np.linalg.solve(
        inner, s[np.ix_(i, e)]
    )


def chain_bound(chain: Chain, compare=None) -> float:
    """`interconnection_bound` of a `Chain` built with ``stacks``."""
    return interconnection_bound(
        chain.s,
        chain.ref,
        exposed=chain.exposed,
        joined=chain.joined,
        gamma=chain.gamma,
        keys=chain.keys,
        compare=compare,
    )


def port_key(block, port):
    """``(surface, order, polarization)`` of a port: the same on any block's face."""
    order = block.diffraction_orders[port]
    return (order.surface, order.order, order.polarization)


def ridge_layer_mesh(directory: Path, layers: Sequence[tuple[str, float]]):
    """A periodic stack of air and ridge layers on the ridge cell's lateral grid.

    ``layers`` lists ``(kind, thickness um)`` from z = 0 up, ``kind`` "air" or
    "ridge" (the ridge of `periodic_cases.RIDGE_W0` in air, regions "atom" and
    "air"); each layer has cells of at most `FLOQUET_HZ`. The lateral grid
    is `periodic_cases.ridge_lateral_grid`'s and the faces are "z_min" and
    "z_max" (`structured_meshes.periodic_cell`, paired along x and y).
    """
    import periodic_cases as pc

    ex, ey = pc.ridge_lateral_grid()
    edges = np.concatenate([[0.0], np.cumsum([t for _, t in layers])])
    ez = [0.0]
    for a, b in itertools.pairwise(edges):
        ez += list(np.linspace(a, b, max(1, round((b - a) / FLOQUET_HZ)) + 1)[1:])
    lo, hi = pc.RIDGE_PITCH / 2 - pc.RIDGE_W0 / 2, pc.RIDGE_PITCH / 2 + pc.RIDGE_W0 / 2

    def volume(c):
        kind = layers[int(np.searchsorted(edges, c[2]) - 1)][0]
        return "atom" if kind == "ridge" and lo < c[0] < hi else "air"

    cell = sm.periodic_cell((ex, ey, np.array(ez)), volume, paired="xy")
    path = sm.write_msh22(Path(directory) / "ridge_layers.msh", cell)
    return gfem.Mesh.from_gmsh(path, length_unit="um")


def ridge_layer_cell(directory: Path, layers: Sequence[tuple[str, float]]):
    """`ridge_layer_mesh` as a model with no ports yet."""
    import periodic_cases as pc

    mesh = ridge_layer_mesh(directory, layers)
    materials = {"air": gfem.Material()}
    if any(kind == "ridge" for kind, _ in layers):
        materials["atom"] = gfem.Material(eps_r=pc.RIDGE_EPS)
    return gfem.Model(
        mesh,
        materials=materials,
        boundaries=[
            gfem.Periodic(("x_min", "x_max")),
            gfem.Periodic(("y_min", "y_max")),
        ],
    )
