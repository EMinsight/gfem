r"""Block copies in `gfem.cascade`: ``(block, {stem: new_stem})`` entries.

One solved cell is stacked N times without solving it N times: the mapping
renames the part of each port name before its first ``@`` inside the cascade.
Items without FEM use synthetic blocks (`cascade_cases.random_block`); the
Floquet stack uses three copies of one flat periodic cell against the analytic
stack.
"""

import dataclasses
import math

import cascade_cases as cc
import numpy as np
import periodic_cases as pc
import pytest

import gfem
from gfem import diffraction as dif

EPS = np.finfo(float).eps
# The mapping builds the same blocks as three separately named ones and runs
# the same operations on the same numbers: a few eps; the 1e-13 gate of the
# mode cascade tests.
TOL = 1e-13
UM = pc.UM
F0 = pc.C0 / UM
AIR, SLAB = gfem.Material(), gfem.Material(eps_r=4.0)

# --- the recipe: nested cascades as doubling ---------------------------------------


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


# --- synthetic cells --------------------------------------------------------------


def _cell(rng, kind="passive", n=3):
    """Ports bot@1..n and top@1..n; the last mode of each face is evanescent."""
    gamma = {}
    for face in ("bot", "top"):
        for m in range(1, n):
            gamma[f"{face}@{m}"] = 1j * (1.5 + m) * cc.k0()
        gamma[f"{face}@{n}"] = cc.evanescent(n)
    ports = cc.section_ports("bot", n) + cc.section_ports("top", n)
    return rng.bit_generator.state, cc.random_block(rng, ports, kind=kind, gamma=gamma)


def _named(cell, face_names):
    """The cell as a block with its ``bot``/``top`` stems renamed by hand."""
    rename = lambda p: face_names[p.partition("@")[0]] + p[p.index("@") :]  # noqa: E731
    modes = {
        rename(p): dataclasses.replace(m, port=rename(p))
        for p, m in cell.port_modes.items()
    }
    s = dataclasses.replace(
        cell.s,
        ports=tuple(map(rename, cell.s.ports)),
        excited=tuple(map(rename, cell.s.excited)),
    )
    return dataclasses.replace(cell, s=s, port_modes=modes)


def test_three_copies_through_the_mapping_equal_three_separately_named_blocks():
    _, cell = _cell(np.random.default_rng(1))
    lengths = {"j1": 0.4e-6, "j2": 0.7e-6}
    copies = gfem.cascade(
        [
            (cell, {"top": "j1"}),
            (cell, {"bot": "j1", "top": "j2"}),
            (cell, {"bot": "j2"}),
        ],
        lengths,
    )
    named = gfem.cascade(
        [
            _named(cell, {"bot": "bot", "top": "j1"}),
            _named(cell, {"bot": "j1", "top": "j2"}),
            _named(cell, {"bot": "j2", "top": "top"}),
        ],
        lengths,
    )
    assert copies.s.ports == named.s.ports
    assert set(copies.port_modes) == set(named.port_modes)
    assert all(m.port == p for p, m in copies.port_modes.items())
    np.testing.assert_allclose(copies.s.values, named.s.values, rtol=0, atol=TOL)
    np.testing.assert_allclose(copies.gamma["j1"], named.gamma["j1"], rtol=0, atol=TOL)


def _plain(cell, n, gap):
    """N copies through N - 1 sections of ``gap``, one interconnection."""
    entries = []
    for k in range(n):
        names = {}
        if k:
            names["bot"] = f"g{k}"
        if k < n - 1:
            names["top"] = f"g{k + 1}"
        entries.append((cell, names))
    return gfem.cascade(entries, {f"g{k}": gap for k in range(1, n)})


def _plain_cond(cell, n, gap):
    """``cond(I - S_ii Gamma)`` of the plain interconnection of N copies, NumPy."""
    p = len(cell.s.ports) // 2
    s = np.asarray(cell.s.values)[0]
    gam = np.array([cell.port_modes[f"top@{m}"].gamma[0] for m in range(1, p + 1)])
    decay = np.exp(-gam * gap)
    # joined faces: top of copy k < n - 1 and bottom of copy k > 0
    joined = [(k, 1) for k in range(n - 1)] + [(k, 0) for k in range(1, n)]
    index = {j: i for i, j in enumerate(joined)}
    sii = np.zeros((len(joined) * p,) * 2, complex)
    g = np.zeros_like(sii)
    for (k, f), i in index.items():
        for (k2, f2), i2 in index.items():
            if k == k2:
                sii[i * p : (i + 1) * p, i2 * p : (i2 + 1) * p] = s[
                    f * p : (f + 1) * p, f2 * p : (f2 + 1) * p
                ]
    for k in range(n - 1):
        a, b = index[k, 1], index[k + 1, 0]
        g[a * p : (a + 1) * p, b * p : (b + 1) * p] = np.diag(decay)
        g[b * p : (b + 1) * p, a * p : (a + 1) * p] = np.diag(decay)
    return np.linalg.cond(np.eye(len(g)) - sii @ g), np.abs(s).max()


@pytest.mark.parametrize("n", [4, 5])
def test_doubling_is_plain_interconnection_of_n_copies(n):
    _, cell = _cell(np.random.default_rng(7), kind="unitary")
    gap = 0.3e-6
    plain = np.asarray(_plain(cell, n, gap).s.values)
    doubled = np.asarray(double(cell, n, gap).s.values)
    assert plain.shape == doubled.shape
    # Both eliminate the same joined ports, in one solve against nested
    # pairs: each solve has a relative error of a few eps cond(I - S_ii G), and
    # 64 eps covers the pivoting growth and the sum of the steps.
    cond, smax = _plain_cond(cell, n, gap)
    atol = 64 * EPS * cond * max(1.0, smax)
    assert np.abs(plain - doubled).max() <= atol


# --- refusals ---------------------------------------------------------------------


def _pair_of_cells():
    rng = np.random.default_rng(3)
    _, cell = _cell(rng, n=2)
    return cell


def test_an_unknown_key_is_refused():
    cell = _pair_of_cells()
    with pytest.raises(ValueError, match="no port stem"):
        gfem.cascade([(cell, {"middle": "j1"}), (cell, {"bot": "j1"})], {"j1": 0.0})


def test_a_new_name_with_an_at_sign_is_refused():
    cell = _pair_of_cells()
    with pytest.raises(ValueError, match="without '@'"):
        gfem.cascade([(cell, {"top": "j@1"}), (cell, {"bot": "j@1"})], {"j@1": 0.0})


def test_a_collision_after_renaming_is_refused():
    cell = _pair_of_cells()
    with pytest.raises(ValueError, match="two ports the name"):
        gfem.cascade([(cell, {"top": "bot"}), cell], {})


@pytest.mark.parametrize(
    "entry",
    [
        (None, {"top": "j1"}),
        ("cell",),
        ("cell", {"top": "j1"}, 3),
        ("cell", ["top", "j1"]),
        "cell",
        42,
    ],
)
def test_an_entry_that_is_not_a_block_and_a_mapping_is_refused(entry):
    cell = _pair_of_cells()
    if isinstance(entry, tuple):
        entry = tuple(cell if x == "cell" else x for x in entry)
    with pytest.raises(ValueError, match="entry 1"):
        gfem.cascade([cell, entry], {})


def test_three_blocks_on_one_section_and_a_shared_port_name_suggest_a_copy():
    cell = _pair_of_cells()
    remedy = '(block, {"top": "j1"})'
    # three blocks carry the section "top"
    with pytest.raises(ValueError, match="exactly two blocks") as three:
        gfem.cascade([cell, cell, cell], {"top": 0.0})
    assert remedy in str(three.value)
    # the same exposed port name in two blocks
    with pytest.raises(ValueError, match="occurs in blocks") as twice:
        gfem.cascade([cell, cell], {"top": 0.0})
    assert remedy in str(twice.value)


# --- a cascade as a copy ----------------------------------------------------------


def _order(port, surface):
    """A diffraction order of one frequency row per frequency, for a rename check."""
    n = len(cc.FREQUENCY)
    return gfem.DiffractionOrderResult(
        port=port,
        frequency=np.asarray(cc.FREQUENCY),
        order=(0, 0),
        polarization="TE",
        surface=surface,
        index=1.0,
        wave_vector=np.zeros((n, 3)),
        gamma=1j * np.ones(n),
        propagating=np.ones(n, dtype=bool),
        theta=np.zeros(n),
        phi=np.zeros(n),
    )


def test_a_cascade_result_is_a_copy_with_its_orders_and_modes_rekeyed():
    rng = np.random.default_rng(5)
    gamma = {"top@1": cc.evanescent(1)}
    a = cc.random_block(rng, ["end", "top@1"], gamma=gamma, offsets=(("end", 1e-7),))
    b = cc.random_block(rng, ["top@1", "end"], gamma=gamma)
    a = dataclasses.replace(a, diffraction_orders={"end": _order("end", "face_a")})
    b = dataclasses.replace(b, diffraction_orders={"end": _order("end", "face_b")})
    ab = gfem.cascade([(a, {"end": "left"}), (b, {"end": "right"})], {"top": 0.2e-6})
    assert isinstance(ab, gfem.CascadeResult)
    assert ab.s.ports == ("left", "right")
    assert set(ab.diffraction_orders) == {"left", "right"}
    assert {k: o.port for k, o in ab.diffraction_orders.items()} == {
        "left": "left",
        "right": "right",
    }
    assert dict(ab.offsets) == {"left": 1e-7}
    assert a.s.ports == ("end", "top@1")  # the source block is not changed
    assert set(a.diffraction_orders) == {"end"}

    # a CascadeResult as a copy: its ports are renamed in S and in the maps
    copy = gfem.cascade([(ab, {"left": "p", "right": "q"})], {})
    assert copy.s.ports == ("p", "q")
    assert set(copy.diffraction_orders) == {"p", "q"}
    assert {k: o.port for k, o in copy.diffraction_orders.items()} == {
        "p": "p",
        "q": "q",
    }
    assert dict(copy.offsets) == {"p": 1e-7}
    # a renamed view only relabels: S is the same array
    np.testing.assert_array_equal(copy.s.values, ab.s.values)


# --- a Floquet stack against Airy -------------------------------------------------


def _both_faces_kept(bare, kt):
    """The cell with kept orders on both faces: ``bot@m`` below, ``top@m`` above."""
    keep = {"allow_evanescent": True, "wave_vector": kt, "options": cc.FLOQUET_OPTIONS}
    return bare.replace(
        ports=[
            *dif.floquet_ports(
                bare, "z_min", F0, section="bot", facing=(bare, "z_max"), **keep
            ),
            *dif.floquet_ports(
                bare, "z_max", F0, section="top", facing=(bare, "z_min"), **keep
            ),
        ]
    )


@pytest.fixture(scope="module")
def stack(tmp_path_factory):
    """One cell air 0.1 | slab 0.3 | air 0.1 solved once, joined three times."""
    layers = [(AIR, 0.1), (SLAB, 0.3), (AIR, 0.1)]
    bare = cc.floquet_cell(tmp_path_factory.mktemp("copies"), layers)
    kt = bare.bloch_wave_vector(
        "z_min", F0, theta=math.radians(30), phi=math.radians(20)
    )
    cell = cc.floquet_solve(_both_faces_kept(bare, kt), F0, kt)
    return cell, [(cc.stack_eps(m), t * UM) for m, t in layers[::-1]]


def _chain(cell, layers, lengths):
    r"""Copies of ``cell`` joined in a chain, in NumPy, for `cc.interconnection_bound`.

    Returns the block-diagonal :math:`S` and its `cc.flat_reference`
    :math:`A`, the exposed and joined indices, :math:`\Gamma` of the
    sections of ``lengths`` (the mean :math:`\gamma` of the two ends) and
    the (order, polarization) of each port.
    """
    s = np.asarray(cell.s.values)[0]
    a = cc.flat_reference(cell, layers, F0)
    p = len(cell.s.ports) // 2
    top = [cell.s.ports.index(f"top@{m}") for m in range(1, p + 1)]
    bot = [cell.s.ports.index(f"bot@{m}") for m in range(1, p + 1)]
    n = len(lengths) + 1
    ports = [(k, q) for k in range(n) for q in range(2 * p)]
    at = {key: i for i, key in enumerate(ports)}
    full = np.zeros((len(ports),) * 2, complex)
    ref = np.zeros_like(full)
    for k in range(n):
        block = slice(k * 2 * p, (k + 1) * 2 * p)
        full[block, block], ref[block, block] = s, a
    joined = [at[k, q] for k in range(n - 1) for q in top] + [
        at[k, q] for k in range(1, n) for q in bot
    ]
    exposed = [i for i in range(len(ports)) if i not in joined]
    place = {g: i for i, g in enumerate(joined)}
    gam = np.zeros((len(joined),) * 2, complex)
    for k, length in enumerate(lengths):
        for m in range(p):
            a_, b_ = top[m], bot[m]
            decay = np.exp(
                -0.5
                * (
                    cell.diffraction_orders[cell.s.ports[a_]].gamma[0]
                    + cell.diffraction_orders[cell.s.ports[b_]].gamma[0]
                )
                * length
            )
            i, j = place[at[k, a_]], place[at[k + 1, b_]]
            gam[i, j] = gam[j, i] = decay
    orders = [cell.diffraction_orders[cell.s.ports[q]] for _, q in ports]
    keys = [(o.order, o.polarization) for o in orders]
    return full, ref, exposed, joined, gam, keys


def test_three_copies_of_a_flat_floquet_cell_are_the_airy_stack(stack):
    cell, layers = stack
    l1, l2 = 0.25 * UM, 0.4 * UM
    c = gfem.cascade(
        [
            (cell, {"top": "j1"}),
            (cell, {"bot": "j1", "top": "j2"}),
            (cell, {"bot": "j2"}),
        ],
        {"j1": l1, "j2": l2},
    )
    assert c.s.ports == tuple(
        [p for p in cell.s.ports if p.startswith("bot@")]
        + [p for p in cell.s.ports if p.startswith("top@")]
    )
    # layers from the top plane down: the exposed top face is the last copy's
    # (above j2), the bottom one the first copy's (below j1), so the third
    # cell, 0.1 + l2 + 0.1 of air, the second cell, 0.1 + l1 + 0.1, the first
    top, mid, bottom = layers[0], layers[1], layers[2]
    spacer = lambda length: (top[0], top[1] + length + bottom[1])  # noqa: E731
    stacked = [top, mid, spacer(l2), mid, spacer(l1), mid, bottom]
    airy = cc.flat_reference(c, stacked, F0)

    # Gate (ii) of the two-cell stack, over the propagating orders: the
    # exposed faces keep every modelled order, and the higher ones are off by
    # order one on two lateral cells in the cell and in the cascade alike, so
    # both sides of the bound are taken over the orders the cell resolves.
    # `cc.interconnection_bound` splits C - Airy there exactly into the
    # cell's error over those orders, carried by the analytic interconnection,
    # plus a product of two errors through Gamma (I - S_ii Gamma)^-1.
    full, ref, exposed, joined, gam, keys = _chain(cell, layers, [l1, l2])
    resolved = {
        (o.order, o.polarization)
        for o in cell.diffraction_orders.values()
        if bool(np.asarray(o.propagating)[0])
    }
    bound = cc.interconnection_bound(
        full,
        ref,
        exposed=exposed,
        joined=joined,
        gamma=gam,
        keys=keys,
        compare=resolved,
    )
    rows = [
        n
        for n, p in enumerate(c.s.ports)
        if (c.diffraction_orders[p].order, c.diffraction_orders[p].polarization)
        in resolved
    ]
    assert len(rows) == 2 * len(resolved)  # both faces, every resolved order
    s = np.asarray(c.s.values)[0]
    assert np.linalg.norm((s - airy)[np.ix_(rows, rows)], 2) <= bound
