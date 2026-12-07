r"""`gfem.cascade` through Floquet sections: 3D periodic cells and a uniform spacer.

Two cells of a laterally uniform stack are solved once each, with kept Floquet
orders on the faces they share (`gfem.diffraction.floquet_ports` with
``section=`` and ``facing=``), and joined by ``gfem.cascade`` through a spacer
whose thickness is a plain number: each (order, polarization) crosses it as
:math:`e^{-\gamma d}`. The cells are p = 2 stacks on `periodic_cases.flat_cell_mesh`
(0.1 um element layers, 2 lateral cells on the 0.2 um period) at
:math:`\lambda_0 = 1` um; the references are the whole cell and the analytic
stack `periodic_cases.airy`.
"""

import dataclasses
import importlib
import math
import re

import cascade_cases as cc
import jax
import jax.numpy as jnp
import numpy as np
import periodic_cases as pc
import pytest

import gfem
from gfem import diffraction as dif
from gfem._engine import driven as driven_engine
from gfem._text import hertz

UM = pc.UM
F0 = pc.C0 / UM
EPS = np.finfo(float).eps
OPTIONS = cc.FLOQUET_OPTIONS
AIR, GLASS, SLAB = gfem.Material(), gfem.Material(eps_r=2.25), gfem.Material(eps_r=4.0)


def _bare(path_factory, name, layers, lateral=2):
    directory = path_factory.mktemp(name)
    return cc.floquet_cell(directory, layers, lateral=lateral)


# --- the builder ------------------------------------------------------------------


@pytest.fixture(scope="module")
def near(tmp_path_factory):
    """Substrate, slab, 0.1 um of air: its top face keeps nine orders."""
    layers = [(GLASS, 0.3), (SLAB, 0.3), (AIR, 0.1)]
    return _bare(tmp_path_factory, "near", layers)


@pytest.fixture(scope="module")
def far(tmp_path_factory):
    """0.3 um of air under a slab: its bottom face keeps the specular order only."""
    return _bare(tmp_path_factory, "far", [(AIR, 0.3), (SLAB, 0.3), (AIR, 0.3)])


def _sections(ports):
    return [(p.name, p.order, p.polarization) for p in ports]


def test_two_ends_built_facing_each_other_rank_the_same_union(near, far):
    a = dif.floquet_ports(
        near,
        "z_max",
        F0,
        options=OPTIONS,
        allow_evanescent=True,
        section="gap",
        facing=(far, "z_min"),
    )
    b = dif.floquet_ports(
        far,
        "z_min",
        F0,
        options=OPTIONS,
        allow_evanescent=True,
        section="gap",
        facing=(near, "z_max"),
    )
    own = dif.floquet_ports(near, "z_max", F0, options=OPTIONS, allow_evanescent=True)
    alone = dif.floquet_ports(far, "z_min", F0, options=OPTIONS, allow_evanescent=True)
    # the union of the two faces' modelled sets: the far face's is inside the near one
    assert len(alone) == 2
    assert len(own) == 18
    assert [(p.order, p.polarization) for p in a] == [
        (p.order, p.polarization) for p in b
    ]
    assert [(p.order, p.polarization) for p in a] == [
        (p.order, p.polarization) for p in own
    ]
    assert [p.name for p in a] == [f"gap@{k}" for k in range(1, 19)]
    assert [p.name for p in b] == [p.name for p in a]
    assert all(p.allow_evanescent for p in a + b)
    assert {p.surface for p in a} == {"z_max"}
    assert {p.surface for p in b} == {"z_min"}
    # TE before TM, orders as the solver sorts them
    assert [p.polarization for p in a] == ["TE", "TM"] * 9


def test_without_a_facing_face_a_section_ranks_its_own_set(far):
    ports = dif.floquet_ports(
        far, "z_min", F0, options=OPTIONS, allow_evanescent=True, section="gap"
    )
    assert [p.name for p in ports] == ["gap@1", "gap@2"]
    assert [p.order for p in ports] == [(0, 0), (0, 0)]


def test_a_section_without_allow_evanescent_is_refused(far):
    with pytest.raises(ValueError, match=r"section.*allow_evanescent"):
        dif.floquet_ports(far, "z_min", F0, options=OPTIONS, section="gap")
    with pytest.raises(ValueError, match=r"facing.*section"):
        dif.floquet_ports(
            far,
            "z_min",
            F0,
            options=OPTIONS,
            allow_evanescent=True,
            facing=(far, "z_max"),
        )


def test_an_order_of_the_union_past_this_faces_cap_names_the_resolving_edge(
    near, tmp_path_factory
):
    # at tolerance 1e-8 the finer face (3 lateral cells, cap 2) keeps (2, 0) at
    # 0.1 um: exp(-2 alpha d) = 1e-8 at alpha = 9.2e7 > |b| 2 = 6.3e7 /m
    tight = dataclasses.replace(OPTIONS, floquet_order_tolerance=1e-8)
    fine = _bare(
        tmp_path_factory, "fine", [(AIR, 0.1), (SLAB, 0.3), (AIR, 0.3)], lateral=3
    )
    with pytest.raises(ValueError, match=r"past the order cap.*no longer than"):
        dif.floquet_ports(
            near,
            "z_max",
            F0,
            options=tight,
            allow_evanescent=True,
            section="gap",
            facing=(fine, "z_min"),
        )


# --- the private plane of an order ----------------------------------------------------


@pytest.fixture(scope="module")
def uniform(tmp_path_factory):
    """One 0.3 um air cell: a plain port below, kept ports above, solved once."""
    bare = _bare(tmp_path_factory, "uniform", [(AIR, 0.3)])
    model = cc.floquet_ported(bare, F0, None, exposed="z_min", joined="z_max")
    return model, cc.floquet_solve(model, F0, None)


def test_an_order_carries_its_lattice_and_inward_normal(uniform):
    _model, uniform = uniform
    order = uniform.diffraction_orders["gap@1"]
    a1, a2, normal = order._plane
    # the 0.2 um lattice, and the face z_max looks down into the cell
    np.testing.assert_allclose(a1, (pc.FLAT_A * UM, 0.0, 0.0), rtol=1e-12)
    np.testing.assert_allclose(a2, (0.0, pc.FLAT_A * UM, 0.0), rtol=1e-12)
    np.testing.assert_allclose(normal, (0.0, 0.0, -1.0), atol=1e-12)
    below = uniform.diffraction_orders["z_min (0, 0) TE"]._plane
    np.testing.assert_allclose(below[2], (0.0, 0.0, 1.0), atol=1e-12)


def test_the_plane_survives_jit_vmap_and_replace(uniform):
    _model, uniform = uniform
    order = uniform.diffraction_orders["gap@1"]
    kept = order._plane
    assert kept is not None
    assert dataclasses.replace(order, port="other")._plane == kept
    # the plane is static: it comes back from jit and vmap unchanged
    assert jax.jit(lambda o: o)(order)._plane == kept
    batch = jax.tree.map(lambda x: jnp.stack([x, x]), order)
    assert jax.vmap(lambda o: o)(batch)._plane == kept
    assert jax.jit(lambda r: r.diffraction_orders["gap@1"])(uniform)._plane == kept


def test_a_result_read_back_from_a_bundle_has_no_plane(uniform, tmp_path):
    model, _ = uniform
    path = tmp_path / "out"
    job = gfem.Job(model, gfem.Driven([F0], excite=None), OPTIONS)
    job.run(out=path)
    loaded = gfem.load_result(path)
    assert loaded.diffraction_orders["gap@1"]._plane is None
    assert "_plane" not in (path / "result.json").read_text()


# --- the flat cells: U1 to U4 ---------------------------------------------------------

LOSSY = gfem.Material(eps_r=2.25, tan_delta=0.05)
GLASS_EPS = 2.25
SLAB_EPS = 4.0


class Flat:
    """Two cells, their whole cell, and the stacks that `flat_reference` reads."""

    def __init__(self, tmp_path_factory, name, a, b, whole, kt_face, theta, phi):  # noqa: PLR0917
        make = lambda tag, layers: cc.floquet_cell(  # noqa: E731
            tmp_path_factory.mktemp(f"{name}-{tag}"), layers
        )
        bare_a, bare_b, bare_w = make("a", a), make("b", b), make("w", whole)
        self.kt = bare_b.bloch_wave_vector(
            kt_face, F0, theta=math.radians(theta), phi=math.radians(phi)
        )
        self.a = cc.floquet_solve(
            cc.floquet_ported(
                bare_a,
                F0,
                self.kt,
                exposed="z_min",
                joined="z_max",
                facing=(bare_b, "z_min"),
            ),
            F0,
            self.kt,
        )
        self.b = cc.floquet_solve(
            cc.floquet_ported(
                bare_b,
                F0,
                self.kt,
                exposed="z_max",
                joined="z_min",
                facing=(bare_a, "z_max"),
            ),
            F0,
            self.kt,
        )
        self.w = cc.floquet_solve(
            cc.floquet_ported(bare_w, F0, self.kt, exposed=("z_min", "z_max")),
            F0,
            self.kt,
        )


def _stack(layers):
    """``(eps_r, thickness in m)`` of ``(material, thickness in um)`` layers."""
    return [(cc.stack_eps(m), t * UM) for m, t in layers]


def _u1(tmp_path_factory, kind):
    """A = sub | slab | spacer 0.1, B = spacer 0.1 | slab | air; spacer 0.3 between."""
    spacer = AIR if kind == "lossless" else LOSSY
    a = [(GLASS, 0.3), (SLAB, 0.3), (spacer, 0.1)]
    b = [(spacer, 0.1), (SLAB, 0.3), (AIR, 0.3)]
    whole = [(GLASS, 0.3), (SLAB, 0.3), (spacer, 0.5), (SLAB, 0.3), (AIR, 0.3)]
    flat = Flat(tmp_path_factory, f"u1-{kind}", a, b, whole, "z_max", 40, 30)
    flat.lossless = kind == "lossless"
    flat.length = 0.3 * UM
    # the stacks from the top port plane down, for the blocks and the whole cell
    flat.layers_a = _stack(a[::-1])
    flat.layers_b = _stack(b[::-1])
    flat.layers_w = _stack(whole[::-1])
    flat.layers_at = lambda length: _stack(
        [
            (AIR, 0.3),
            (SLAB, 0.3),
            (spacer, 0.2 + length / UM),
            (SLAB, 0.3),
            (GLASS, 0.3),
        ]
    )
    return flat


@pytest.fixture(scope="module")
def u1_lossless(tmp_path_factory):
    return _u1(tmp_path_factory, "lossless")


@pytest.fixture(scope="module")
def u1_lossy(tmp_path_factory):
    return _u1(tmp_path_factory, "lossy")


@pytest.fixture(params=["lossless", "lossy"])
def u1(request):
    return request.getfixturevalue(f"u1_{request.param}")


def _propagating(result):
    return [
        i
        for i, p in enumerate(result.s.ports)
        if bool(np.asarray(result.diffraction_orders[p].propagating)[0])
    ]


def test_two_flat_cells_and_a_spacer_are_the_whole_flat_cell(u1):
    c = gfem.cascade([u1.a, u1.b], {"gap": u1.length})
    s = np.asarray(c.s.values)[0]
    names = c.s.ports
    assert names == tuple(
        n for blk in (u1.a, u1.b) for n in blk.s.ports if not n.startswith("gap@")
    )
    index = [u1.w.s.ports.index(n) for n in names]
    whole = np.asarray(u1.w.s.values)[0][np.ix_(index, index)]
    airy = cc.flat_reference(c, u1.layers_w, F0)

    # (i) The cascade differs from the whole cell by less than half the whole
    # cell's own error: both discretize the same stack and share its resolution
    # error, which the cascade does not add to. Measured ratio 0.03 to 0.12 over
    # the cases; the factor 0.5 leaves 4 times above the worst.
    worst_whole = np.abs(whole - airy).max()
    assert np.abs(s - whole).max() <= 0.5 * worst_whole

    # (ii) The cascade adds no error to the blocks' own. The interconnection
    # of the exact blocks is the exact stack, so C - Airy splits exactly into
    # the blocks' errors over the orders they resolve (the exposed ports'
    # (order, polarization), here the specular order) carried by the analytic
    # interconnection, plus a product of two errors through Gamma (I - S_ii
    # Gamma)^-1 (`cc.interconnection_bound`). The higher kept orders, off by
    # order one on two lateral cells, enter only that product. Only norm
    # inequalities lie between the identity and the bound: it sits 1.2 to 1.7
    # times above the measured error over U1, U2 and the U3 sweep.
    bound = cc.flat_join_bound(
        (u1.a, u1.b), (u1.layers_a, u1.layers_b), "gap", u1.length, F0
    )
    assert np.linalg.norm(s - airy, 2) <= bound
    s_ref, _, kappa = cc.join_reference(u1.a, u1.b, "gap", u1.length)

    # the NumPy interconnection is the same algebra: both solve one system
    # I - S_ii G, so they differ by its condition number times a few
    # eps max|S| per entry; 64 eps cond covers the pivoting growth
    parts = cc.join_parts(u1.a, u1.b, "gap", u1.length)
    cond = np.linalg.cond(
        np.eye(len(parts[2])) - parts[0][np.ix_(parts[2], parts[2])] @ parts[3]
    )
    atol = 64 * EPS * max(1.0, np.abs(parts[0]).max()) * cond
    assert np.abs(s - s_ref).max() <= atol

    if u1.lossless:
        # (iii) power over the exposed rows: the propagating part of each
        # block conserves power up to D_k = I - S_pp^H S_pp (discretization),
        # the evanescent pseudo-waves carry none but take S_ep of the
        # propagating columns; a joined mode returns through G M with norm
        # kappa, so D_k enters twice (1 + kappa^2) and S_ep once squared.
        defect = np.abs(1 - (np.abs(s) ** 2).sum(axis=0))
        unitary, leak = [], 0.0
        for blk in (u1.a, u1.b):
            sk = np.asarray(blk.s.values)[0]
            p = _propagating(blk)
            e = [i for i in range(sk.shape[0]) if i not in p]
            d = np.eye(len(p)) - sk[np.ix_(p, p)].conj().T @ sk[np.ix_(p, p)]
            unitary.append(np.linalg.norm(d, 2))
            leak += np.linalg.norm(sk[np.ix_(e, p)], 2) ** 2
        assert defect.max() <= (1 + kappa**2) * max(unitary) + leak + 64 * EPS


@pytest.fixture(scope="module")
def u2(tmp_path_factory):
    """Glass | air cells at 50 degrees from the glass: beyond the critical angle."""
    a = [(GLASS, 0.3), (AIR, 0.1)]
    b = [(AIR, 0.1), (GLASS, 0.3)]
    whole = [(GLASS, 0.3), (AIR, 0.3), (GLASS, 0.3)]
    flat = Flat(tmp_path_factory, "u2", a, b, whole, "z_max", 50, 0)
    flat.layers_a = _stack(a[::-1])
    flat.layers_b = _stack(b[::-1])
    flat.layers_w = _stack(whole[::-1])
    flat.layers_at = lambda length: _stack(
        [(GLASS, 0.3), (AIR, 0.2 + length / UM), (GLASS, 0.3)]
    )
    return flat


@pytest.mark.parametrize("length", [0.1, 0.3])
def test_frustrated_total_internal_reflection_tunnels_through_the_spacer(u2, length):
    ell = length * UM
    c = gfem.cascade([u2.a, u2.b], {"gap": ell})
    s = np.asarray(c.s.values)[0]
    airy = cc.flat_reference(c, u2.layers_at(ell), F0)
    # the orders in the air are evanescent: this is tunnelling, not propagation
    assert not np.asarray(u2.a.diffraction_orders["gap@1"].propagating).any()
    assert np.abs(airy).max() > 0.5

    # (i) at the whole cell's 0.1 um spacer
    if length == 0.1:
        index = [u2.w.s.ports.index(n) for n in c.s.ports]
        whole = np.asarray(u2.w.s.values)[0][np.ix_(index, index)]
        airy_w = cc.flat_reference(c, u2.layers_w, F0)
        assert np.abs(s - whole).max() <= 0.5 * np.abs(whole - airy_w).max()

    # (ii) as for the flat cells
    bound = cc.flat_join_bound((u2.a, u2.b), (u2.layers_a, u2.layers_b), "gap", ell, F0)
    assert np.linalg.norm(s - airy, 2) <= bound

    # Power over the glass rows. The analytic S is unitary on them (lossless,
    # the glass ports carry all the power) up to round-off, 64 eps, so by
    # |sum |C|^2 - sum |A|^2| <= sum (|C| + |A|) |C - A| per column.
    defect = np.abs(1 - (np.abs(s) ** 2).sum(axis=0))
    bound = ((np.abs(s) + np.abs(airy)) * np.abs(s - airy)).sum(axis=0) + 64 * EPS
    assert (defect <= bound).all()


SWEEP = np.linspace(0.0, 0.5 * UM, 16)  # includes 0: the blocks joined directly


@pytest.fixture(params=["u1_lossless", "u1_lossy", "u2"])
def sweep_case(request):
    return request.getfixturevalue(request.param)


def test_a_thickness_sweep_is_one_trace_and_no_solve(sweep_case, monkeypatch):
    case = sweep_case
    traces = []

    def spectrum(ell):
        traces.append(1)  # runs once per trace, never per call of the compiled one
        return gfem.cascade([case.a, case.b], {"gap": ell}).s.values

    def boom(*_args, **_kwargs):
        raise AssertionError("the sweep must not solve")

    # the public entry, the dispatcher behind it and the assembly of the driven
    # operator: a solve through any internal path trips one of them
    monkeypatch.setattr(gfem, "solve", boom)
    monkeypatch.setattr(importlib.import_module("gfem.solve"), "_solve", boom)
    monkeypatch.setattr(driven_engine, "driven_operator", boom)
    monkeypatch.setattr(driven_engine, "solve_cells", boom)
    sweep = jax.jit(jax.vmap(spectrum))
    batch = jnp.asarray(SWEEP)
    got = np.asarray(sweep(batch))
    np.asarray(sweep(batch[::-1]))  # a second batch of the same shape
    assert len(traces) == 1

    eager = np.stack([np.asarray(spectrum(jnp.asarray(x))) for x in SWEEP])
    # the same solve of I - S_ii G in two compilations (a batched LU under jit
    # against one LU each): they differ by the condition number times a few eps
    # max|S|, 64 eps covers the pivoting growth; the worst length sets cond
    conds, scale = [], 0.0
    for x in SWEEP:
        s, _, i, g, _ = cc.join_parts(case.a, case.b, "gap", float(x))
        conds.append(np.linalg.cond(np.eye(len(i)) - s[np.ix_(i, i)] @ g))
        scale = max(scale, np.abs(s).max())
    atol = 64 * EPS * max(1.0, scale) * max(conds)
    assert np.abs(got - eager).max() <= atol

    # every point is an Airy stack within the blocks' own error, (ii) of U1
    for x, s in zip(SWEEP, got, strict=True):
        c = gfem.cascade([case.a, case.b], {"gap": float(x)})
        airy = cc.flat_reference(c, case.layers_at(float(x)), F0)
        bound = cc.flat_join_bound(
            (case.a, case.b), (case.layers_a, case.layers_b), "gap", float(x), F0
        )
        assert np.linalg.norm(s[0] - airy, 2) <= bound


@pytest.mark.parametrize(
    ("name", "row", "column", "length"),
    [
        ("u1_lossless", "z_max (0, 0) TM", "z_max (0, 0) TM", 0.3),
        ("u1_lossy", "z_max (0, 0) TM", "z_max (0, 0) TM", 0.3),
        ("u2", "z_max (0, 0) TM", "z_min (0, 0) TM", 0.1),
        ("u2", "z_max (0, 0) TM", "z_min (0, 0) TM", 0.3),
    ],
)
def test_the_thickness_gradient_is_the_fourth_order_difference_of_the_cascade(
    request, name, row, column, length
):
    case = request.getfixturevalue(name)
    assert row in case.b.s.ports or row in case.a.s.ports

    def power(ell):
        c = gfem.cascade([case.a, case.b], {"gap": ell})
        s = c.s.values[0]
        return jnp.abs(s[c.s.ports.index(row), c.s.ports.index(column)]) ** 2

    # the fastest exponent of the joined orders sets the scale of f(ell)
    gamma_max = max(
        float(np.abs(np.asarray(o.gamma)).max())
        for blk in (case.a, case.b)
        for n, o in blk.diffraction_orders.items()
        if n.startswith("gap@")
    )
    h = 0.02 / gamma_max
    ell = length * UM
    grid = ell + h * np.arange(-2, 3)
    f = np.array([float(power(jnp.asarray(x))) for x in grid])
    fd4 = (f[0] - 8 * f[1] + 8 * f[3] - f[4]) / (12 * h)
    grad = float(jax.grad(power)(jnp.asarray(ell)))

    # f is a sum of exponentials e^(-g ell) with |g| <= 2 gamma_max (a power
    # is a product of two amplitudes), so |f^(5)| <= (2 gamma_max)^5 max|f| and
    # the four-point central difference has truncation h^4 |f^(5)| / 30
    # = 2 gamma_max (2 gamma_max h)^4 / 30 max|f| = 2 gamma_max 8.5e-8 max|f|
    # at 2 gamma_max h = 0.04. The stencil weights sum to 1.5 in absolute
    # value, so the round-off of the values is 1.5 eps max|f| / h. The factor 4
    # covers the unit-roundoff slack of the cascade's own solve in f (the
    # gradient is exact up to a few eps) and the max over the stencil.
    gate = 4 * (8.5e-8 * 2 * gamma_max + 1.5 * EPS / h) * np.abs(f).max()
    assert abs(grad - fd4) <= gate
    assert abs(grad) > 100 * gate  # the gate is tight: a real derivative


# --- refusals ---------------------------------------------------------------------


@pytest.fixture(scope="module")
def pair(tmp_path_factory):
    """Two 0.3 um air cells joined by a kept section, solved at normal incidence."""
    bare_a = _bare(tmp_path_factory, "pair-a", [(AIR, 0.3)])
    bare_b = _bare(tmp_path_factory, "pair-b", [(AIR, 0.3)])
    model_a = cc.floquet_ported(
        bare_a, F0, None, exposed="z_min", joined="z_max", facing=(bare_b, "z_min")
    )
    model_b = cc.floquet_ported(
        bare_b, F0, None, exposed="z_max", joined="z_min", facing=(bare_a, "z_max")
    )
    a = cc.floquet_solve(model_a, F0, None)
    b = cc.floquet_solve(model_b, F0, None)
    return a, b, model_a


def _edit(block, port=None, **changes):
    """``block`` with ``changes`` on one order, or on every ``gap@`` order."""
    ports = [port] if port else [p for p in block.diffraction_orders if "@" in p]
    orders = dict(block.diffraction_orders)
    for p in ports:
        orders[p] = dataclasses.replace(orders[p], **changes)
    return dataclasses.replace(block, diffraction_orders=orders)


def _join_fails(a, b, match):
    with pytest.raises(ValueError, match=match):
        gfem.cascade([a, b], {"gap": 0.1 * UM})


def test_the_untouched_pair_joins(pair):
    a, b, _ = pair
    c = gfem.cascade([a, b], {"gap": 0.1 * UM})
    assert c.s.ports == (
        "z_min (0, 0) TE",
        "z_min (0, 0) TM",
        "z_max (0, 0) TE",
        "z_max (0, 0) TM",
    )


def test_blocks_solved_at_other_frequencies_are_refused(pair):
    a, b, _ = pair
    other = dataclasses.replace(b.s, frequency=(F0 * 1.01,))
    _join_fails(a, dataclasses.replace(b, s=other), "frequencies")


def test_a_joined_port_that_is_not_kept_is_refused(pair):
    a, b, _ = pair
    _join_fails(a, _edit(b, "gap@2", allow_evanescent=False), "is not kept")


def test_a_joined_port_that_does_not_read_is_refused(pair):
    a, b, _ = pair
    never = np.zeros_like(np.asarray(b.diffraction_orders["gap@1"].propagating))
    # the message names the frequency where the order is not read
    _join_fails(
        a, _edit(b, "gap@1", reads=never), rf"does not read.* at {re.escape(hertz(F0))}"
    )


def test_a_different_bloch_wave_vector_is_refused(pair):
    a, b, _ = pair
    shifted = np.asarray(b.diffraction_orders["gap@1"].wave_vector) + np.array(
        [1e5, 0, 0]
    )
    _join_fails(a, _edit(b, "gap@1", wave_vector=shifted), "Bloch wave vector")


def test_a_different_lattice_is_refused(pair):
    a, b, _ = pair
    a1, a2, normal = b.diffraction_orders["gap@1"]._plane
    stretched = ((1.1 * a1[0], a1[1], a1[2]), a2, normal)
    _join_fails(a, _edit(b, _plane=stretched), "different lattices")


def test_two_faces_that_do_not_look_at_each_other_are_refused(pair):
    a, b, _ = pair
    a1, a2, _ = b.diffraction_orders["gap@1"]._plane
    # a block joined at its z_max against another z_max face: the normals agree
    _join_fails(a, _edit(b, _plane=(a1, a2, (0.0, 0.0, -1.0))), "antiparallel")


def test_a_medium_of_another_index_is_refused(pair):
    a, b, _ = pair
    _join_fails(a, _edit(b, index=1.5), "different index")


def test_a_gamma_off_by_more_than_the_mismatch_is_refused(pair):
    a, b, _ = pair
    k0 = 2 * np.pi * F0 / pc.C0
    # 10 x the limit, in units of k0 (round-off in gamma is 1e-16 k0)
    off = np.asarray(b.diffraction_orders["gap@1"].gamma) + 1e-5 * k0
    _join_fails(a, _edit(b, "gap@1", gamma=off), "do not face one medium")


def test_a_different_reference_impedance_is_refused(pair):
    a, b, _ = pair
    z = np.asarray(b.s.z_ref).copy()
    z[:, b.s.ports.index("gap@1")] *= 1.01
    _join_fails(a, dataclasses.replace(b, s=dataclasses.replace(b.s, z_ref=z)), "z_ref")


def test_another_floquet_port_on_a_joined_surface_is_refused(pair):
    a, b, _ = pair
    orders = dict(b.diffraction_orders)
    orders["extra"] = dataclasses.replace(orders["gap@1"], port="extra")
    _join_fails(
        a, dataclasses.replace(b, diffraction_orders=orders), "another Floquet port"
    )


def test_an_offset_on_a_joined_port_is_refused(pair):
    a, b, _ = pair
    _join_fails(a, dataclasses.replace(b, offsets=(("gap@1", 1e-9),)), "offset")


def _wave_block(n, polarization=None):
    return cc.synthetic_block(
        cc.section_ports("gap", n),
        np.eye(n)[None].repeat(2, 0) * 0.5,
        gamma={p: cc.evanescent(1) for p in cc.section_ports("gap", n)},
        polarization=polarization,
    )


def test_a_wave_port_section_touching_a_3d_block_is_refused():
    # a block with no polarization is a 3D one: Ez and Hz name 2D fields
    _join_fails(_wave_block(2), _wave_block(2), "3D")


def test_a_section_mixing_floquet_and_wave_ports_is_refused(pair):
    a, b, _ = pair
    n = len([p for p in b.s.ports if p.startswith("gap@")])
    wave = _wave_block(n)
    wave = dataclasses.replace(
        wave, s=dataclasses.replace(wave.s, frequency=tuple(b.s.frequency))
    )
    with pytest.raises(ValueError, match="mixes port kinds"):
        gfem.cascade([a, wave], {"gap": 0.1 * UM})


def test_unequal_sets_name_the_missing_order_and_polarization(pair):
    a, b, _ = pair
    # gap@2 of one end is the (7, 7) order: it lacks the other end's gap@2
    # order and the other end lacks (7, 7)
    bad = _edit(b, "gap@2", order=(7, 7))
    held = b.diffraction_orders["gap@2"]
    with pytest.raises(ValueError, match="unequal sets") as err:
        gfem.cascade([a, bad], {"gap": 0.1 * UM})
    text = str(err.value)
    assert f"block 0 lacks (7, 7) {held.polarization}" in text
    assert f"block 1 lacks {held.order} {held.polarization}" in text


def test_a_joined_set_other_than_the_modelled_one_is_refused(pair):
    a, b, _ = pair
    (surface, held), *_ = [m for m in b.modelled_orders if m[0] == "z_min"]
    short = tuple((s, o[:-1] if s == surface else o) for s, o in b.modelled_orders)
    bad = dataclasses.replace(b, modelled_orders=short)
    with pytest.raises(ValueError, match="not the orders block 1 modelled") as err:
        gfem.cascade([a, bad], {"gap": 0.1 * UM})
    assert f"not modelled: {[held[-1]]}" in str(err.value)


def test_two_exposed_faces_of_one_surface_name_are_refused(pair):
    a, b, _ = pair
    clash = {
        p: dataclasses.replace(o, surface="z_min") if p.startswith("z_max") else o
        for p, o in b.diffraction_orders.items()
    }
    with pytest.raises(ValueError, match="surface named 'z_min'"):
        gfem.cascade(
            [a, dataclasses.replace(b, diffraction_orders=clash)], {"gap": 0.1 * UM}
        )


def test_a_result_read_from_a_bundle_joins_and_skips_only_the_plane_checks(
    pair, tmp_path
):
    _, b, model_a = pair
    path = tmp_path / "a"
    # the very result that is written is the one that is joined live
    a = gfem.Job(model_a, gfem.Driven([F0], excite=None), OPTIONS).run(out=path)
    loaded = gfem.load_result(path)
    assert loaded.diffraction_orders["gap@1"]._plane is None
    live = gfem.cascade([a, b], {"gap": 0.1 * UM}).s.values
    got = gfem.cascade([loaded, b], {"gap": 0.1 * UM}).s.values
    # the bundle holds float64 exactly and the join runs the same operations
    # on the same numbers: 64 eps per entry of |S| <= 1 is a margin, not a need
    assert np.abs(np.asarray(got) - np.asarray(live)).max() <= 64 * EPS
    # the other end's lattice is not checked against a plane that is not there ...
    a1, a2, normal = b.diffraction_orders["gap@1"]._plane
    stretched = _edit(b, _plane=((1.1 * a1[0], a1[1], a1[2]), a2, normal))
    gfem.cascade([loaded, stretched], {"gap": 0.1 * UM})
    # ... but the kept values still are
    _join_fails(loaded, _edit(b, index=1.5), "different index")


# --- nesting ----------------------------------------------------------------------


@pytest.fixture(scope="module")
def chain(tmp_path_factory):
    """Cells A | B | C of a slab stack, joined by sections g1 (A, B) and g2 (B, C)."""
    a_layers = [(GLASS, 0.3), (AIR, 0.1)]
    b_layers = [(AIR, 0.1), (SLAB, 0.3), (AIR, 0.1)]
    c_layers = [(AIR, 0.1), (GLASS, 0.3)]
    bare = [
        _bare(tmp_path_factory, f"chain-{k}", layers)
        for k, layers in zip("abc", (a_layers, b_layers, c_layers), strict=True)
    ]
    bare_a, bare_b, bare_c = bare
    kt = bare_b.bloch_wave_vector(
        "z_min", F0, theta=math.radians(30), phi=math.radians(20)
    )
    ports = lambda m, *args, **kw: dif.floquet_ports(  # noqa: E731
        m, *args, wave_vector=kt, options=OPTIONS, **kw
    )
    keep = {"allow_evanescent": True}
    model_a = bare_a.replace(
        ports=[
            *ports(bare_a, "z_min", F0),
            *ports(bare_a, "z_max", F0, section="g1", facing=(bare_b, "z_min"), **keep),
        ]
    )
    model_b = bare_b.replace(
        ports=[
            *ports(bare_b, "z_min", F0, section="g1", facing=(bare_a, "z_max"), **keep),
            *ports(bare_b, "z_max", F0, section="g2", facing=(bare_c, "z_min"), **keep),
        ]
    )
    model_c = bare_c.replace(
        ports=[
            *ports(bare_c, "z_min", F0, section="g2", facing=(bare_b, "z_max"), **keep),
            *ports(bare_c, "z_max", F0),
        ]
    )
    return [cc.floquet_solve(m, F0, kt) for m in (model_a, model_b, model_c)]


def test_a_cascade_exposes_its_orders_and_joins_again(chain):
    a, b, c = chain
    l1, l2 = 0.07 * UM, 0.11 * UM
    ab = gfem.cascade([a, b], {"g1": l1})
    # the exposed ports of A and the free face of B, each with its order
    assert set(ab.diffraction_orders) == set(ab.s.ports)
    assert {n for n in ab.s.ports if n.startswith("g2@")} == {
        n for n in b.s.ports if n.startswith("g2@")
    }
    assert dict(ab.modelled_orders).keys() == {
        o.surface for o in ab.diffraction_orders.values()
    }
    for port, order in ab.diffraction_orders.items():
        source = a if port in a.diffraction_orders else b
        assert order is source.diffraction_orders[port]
    nested = gfem.cascade([ab, c], {"g2": l2}).s.values
    flat = gfem.cascade([a, b, c], {"g1": l1, "g2": l2}).s.values
    assert nested.shape == flat.shape

    # The two eliminate the same interconnection in two orders: the whole
    # system I - S_ii G at once against the g1 system, then the g2 one. Each
    # solve has a relative error of a few eps cond(.), and the two steps add;
    # 64 eps (1 + max|S|) times the largest of the three conds covers it.
    conds = []
    for pair_, name in (((a, b), "g1"), ((ab, c), "g2")):
        s, _, i, g, _ = cc.join_parts(*pair_, name, l1 if name == "g1" else l2)
        conds.append(np.linalg.cond(np.eye(len(i)) - s[np.ix_(i, i)] @ g))
    s_a, s_b, s_c = (np.asarray(x.s.values)[0] for x in chain)
    all_ports = [(k, p) for k, x in enumerate(chain) for p in x.s.ports]
    s_all = np.zeros((len(all_ports),) * 2, complex)
    at = 0
    for s_k in (s_a, s_b, s_c):
        s_all[at : at + len(s_k), at : at + len(s_k)] = s_k
        at += len(s_k)
    joined = [n for n, (_, p) in enumerate(all_ports) if "@" in p]
    pos = {all_ports[n]: j for j, n in enumerate(joined)}
    g_all = np.zeros((len(joined),) * 2, complex)
    for name, (x, y), length in (("g1", (0, 1), l1), ("g2", (1, 2), l2)):
        for p in (p for p in chain[x].s.ports if p.startswith(f"{name}@")):
            decay = np.exp(
                -0.5
                * (
                    chain[x].diffraction_orders[p].gamma[0]
                    + chain[y].diffraction_orders[p].gamma[0]
                )
                * length
            )
            g_all[pos[x, p], pos[y, p]] = g_all[pos[y, p], pos[x, p]] = decay
    conds.append(
        np.linalg.cond(np.eye(len(joined)) - s_all[np.ix_(joined, joined)] @ g_all)
    )
    atol = 64 * EPS * (1 + np.abs(s_all).max()) * max(conds)
    assert np.abs(np.asarray(nested) - np.asarray(flat)).max() <= atol
