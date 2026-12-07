r"""Periodic stacks by cascade against the analytic multilayer and the whole cell.

V1: three flat cells (one of them solved once and used twice through block
copies) joined through two spacers are the Airy multilayer, at normal and
conical incidence and over a thickness sweep. V2: two non-planar ridge layers
in each other's near field match the whole cell, and the match comes from the
kept evanescent orders. V3: the thickness gradient of the cascade is the
fourth-order difference of whole-cell solves.

Every cell is p = 3 on elements of 0.1 um (`cascade_cases.FLOQUET_HZ`). Gates
scale with the error each cell measures in the test itself.
"""

import math

import cascade_cases as cc
import jax
import jax.numpy as jnp
import numpy as np
import periodic_cases as pc
import pytest

import gfem

pytestmark = pytest.mark.verification

UM = pc.UM
F0 = pc.C0 / UM
EPS = np.finfo(float).eps
OPTIONS = gfem.SolverOptions(order=3, threads=2, linear_solver="direct")
AIR = gfem.Material()
GLASS = gfem.Material(eps_r=2.25)
LOSSY = gfem.Material(eps_r=2.25, tan_delta=0.05)
SLAB = gfem.Material(eps_r=4.0)


def _stack(layers):
    """``(eps_r, thickness in m)`` of ``(material, thickness in um)`` layers."""
    return [(cc.stack_eps(m), t * UM) for m, t in layers]


def _resolved(cell):
    """The (order, polarization) of the propagating orders: what the cell resolves."""
    return {
        (o.order, o.polarization)
        for o in cell.diffraction_orders.values()
        if bool(np.asarray(o.propagating)[0])
    }


# --- V1: three flat cells through two spacers are the Airy multilayer ---------------

K1 = [(AIR, 0.1), (SLAB, 0.3), (AIR, 0.1)]
K2 = [(AIR, 0.1), (LOSSY, 0.2), (AIR, 0.1)]
L1, L2 = 0.25, 0.4  # um: the spacers of K1 -L1- K2 -L2- K1
STACK = [(K1, {"top": "g1"}), (K2, {"bot": "g1", "top": "g2"}), (K1, {"bot": "g2"})]


@pytest.fixture(
    scope="module", params=[(0.0, 0.0), (40.0, 30.0)], ids=["normal", "conical"]
)
def v1(request, tmp_path_factory):
    """K1 and K2 solved once each, kept on both faces, at one incidence."""
    theta, phi = request.param
    bare1 = cc.floquet_cell(tmp_path_factory.mktemp("k1"), K1)
    bare2 = cc.floquet_cell(tmp_path_factory.mktemp("k2"), K2)
    kt = bare1.bloch_wave_vector(
        "z_min", F0, theta=math.radians(theta), phi=math.radians(phi)
    )
    cells = [
        cc.floquet_solve(
            cc.floquet_kept_cell(bare, F0, kt, facing=(other, other), options=OPTIONS),
            F0,
            kt,
            OPTIONS,
        )
        for bare, other in ((bare1, bare2), (bare2, bare1))
    ]
    return cells


def _multilayer(l1, l2):
    """The Airy stack from the top port plane down: the last copy is the top one."""
    top, mid = _stack(K1[::-1]), _stack(K2[::-1])
    spacer = lambda length: (top[0][0], top[0][1] + length + top[0][1])  # noqa: E731
    return [top[0], top[1], spacer(l2), mid[1], spacer(l1), top[1], top[2]]


def _v1_gate(cells, l1, l2):
    """``(chain, bound)`` of the stack K1, K2, K1 with spacers ``l1``, ``l2`` (m)."""
    k1, k2 = cells
    stacks = [_stack(K1[::-1]), _stack(K2[::-1]), _stack(K1[::-1])]
    chain = cc.chain_parts([k1, k2, k1], [l1, l2], stacks=stacks, frequency=F0)
    return chain, cc.chain_bound(chain, compare=_resolved(k1))


def _exposed_rows(c, resolved):
    return [
        n
        for n, p in enumerate(c.s.ports)
        if (c.diffraction_orders[p].order, c.diffraction_orders[p].polarization)
        in resolved
    ]


def test_slab_cells_cascaded_through_spacers_are_the_airy_multilayer(v1):
    k1, k2 = v1
    l1, l2 = L1 * UM, L2 * UM
    c = gfem.cascade(
        [(k1 if b is K1 else k2, m) for b, m in STACK], {"g1": l1, "g2": l2}
    )
    airy = cc.flat_reference(c, _multilayer(l1, l2), F0)
    resolved = _resolved(k1)
    rows = _exposed_rows(c, resolved)
    assert len(rows) == 2 * len(resolved)  # both faces, every resolved order
    s = np.asarray(c.s.values)[0]

    # The cells resolve the orders that propagate and are off by order one on
    # the 0.2 um lateral grid on the higher kept ones. Interconnecting exact
    # blocks gives the exact stack, so C - Airy splits exactly into the
    # blocks' errors over the resolved orders, carried by the analytic
    # interconnection, plus a product of two errors through Gamma (I - S_ii
    # Gamma)^-1 (`cc.interconnection_bound`): the norm of that sum bounds the
    # error, and only norm inequalities separate the two.
    chain, bound = _v1_gate(v1, l1, l2)
    measured = np.linalg.norm((s - airy)[np.ix_(rows, rows)], 2)
    assert measured <= bound
    # the gate measures something: the cells' own error is not zero
    assert bound > 0.0

    # the independent NumPy interconnection is the same algebra: both solve
    # one system I - S_ii Gamma, so they differ by its condition number times
    # a few eps max|S| per entry, 64 eps cond covers the pivoting growth
    exposed = [chain.labels[i][1] for i in chain.exposed]  # unique: bot@ and top@
    order = [exposed.index(p) for p in c.s.ports]
    ext = cc.chain_interconnection(chain)
    cond = np.linalg.cond(
        np.eye(len(chain.joined))
        - chain.s[np.ix_(chain.joined, chain.joined)] @ chain.gamma
    )
    atol = 64 * EPS * max(1.0, np.abs(chain.s).max()) * cond
    assert np.abs(s - ext[np.ix_(order, order)]).max() <= atol


def test_the_thickness_sweep_of_the_slab_stack_is_the_airy_multilayer(v1):
    k1, k2 = v1
    lengths = np.linspace(0.1, 0.6, 8) * UM  # um of the first spacer

    def spectrum(l1):
        c = gfem.cascade(
            [(k1 if b is K1 else k2, m) for b, m in STACK], {"g1": l1, "g2": L2 * UM}
        )
        return c.s.values

    swept = np.asarray(jax.jit(jax.vmap(spectrum))(jnp.asarray(lengths)))
    resolved = _resolved(k1)
    c = gfem.cascade(
        [(k1 if b is K1 else k2, m) for b, m in STACK],
        {"g1": float(lengths[0]), "g2": L2 * UM},
    )
    rows = _exposed_rows(c, resolved)
    # every point is an Airy stack within the blocks' own error, as above
    for l1, s in zip(lengths, swept, strict=True):
        airy = cc.flat_reference(c, _multilayer(float(l1), L2 * UM), F0)
        _, bound = _v1_gate(v1, float(l1), L2 * UM)
        assert np.linalg.norm((s[0] - airy)[np.ix_(rows, rows)], 2) <= bound


# --- V2: two ridge layers in each other's near field are the whole cell -------------

RIDGE = [("air", 0.1), ("ridge", 0.6), ("air", 0.1)]
STUB = 0.1  # um of air each side of a ridge layer in the cell
#: Nested sets of the kept orders: (0, 0); +(+-1, 0); +(+-2, 0) and (0, +-1); all.
NESTED = tuple(
    None if orders is None else {(o, pol) for o in orders for pol in ("TE", "TM")}
    for orders in (
        {(0, 0)},
        {(0, 0), (1, 0), (-1, 0)},
        {(0, 0), (1, 0), (-1, 0), (2, 0), (-2, 0), (0, 1), (0, -1)},
        None,
    )
)


def _whole(directory, gap):
    """The two ridge layers ``gap`` um apart as one cell, plain ports, normal."""
    layers = [*RIDGE[:2], ("air", gap), *RIDGE[1:]]
    bare = cc.ridge_layer_cell(directory, layers)
    kt = bare.bloch_wave_vector("z_min", F0, theta=0.0, phi=0.0)
    ported = cc.floquet_ported(
        bare, F0, kt, exposed=("z_min", "z_max"), options=OPTIONS
    )
    return cc.floquet_solve(ported, F0, kt, OPTIONS)


def _zero_zero(c):
    """The (0, 0) ports of a block: ``{(surface, order, polarization): index}``."""
    return {
        cc.port_key(c, p): i
        for i, p in enumerate(c.s.ports)
        if c.diffraction_orders[p].order == (0, 0)
    }


class _Ridges:
    """R solved once with kept orders, and the whole cells it is compared to."""

    def __init__(self, tmp_path_factory):
        bare = cc.ridge_layer_cell(tmp_path_factory.mktemp("ridge"), RIDGE)
        self.kt = bare.bloch_wave_vector("z_min", F0, theta=0.0, phi=0.0)
        self.cell = cc.floquet_solve(
            cc.floquet_kept_cell(bare, F0, self.kt, options=OPTIONS),
            F0,
            self.kt,
            OPTIONS,
        )
        self.whole = {
            gap: _whole(tmp_path_factory.mktemp(f"whole-{gap}"), gap)
            for gap in (0.3, 1.2)
        }

    def length(self, gap):
        """The spacer, m, of two copies whose ridges are ``gap`` um apart."""
        return (gap - 2 * STUB) * UM

    def chain(self, gap, keep):
        return cc.chain_parts([self.cell, self.cell], [self.length(gap)], keep=keep)

    def cascade(self, gap):
        return gfem.cascade(
            [(self.cell, {"top": "g"}), (self.cell, {"bot": "g"})],
            {"g": self.length(gap)},
        )

    def difference(self, gap, keep):
        """``(C - W, C, W)`` over the (0, 0) ports, C the NumPy stack of ``keep``."""
        chain = self.chain(gap, keep)
        c = cc.chain_interconnection(chain)
        # a port of the stack is the first copy's bot@ or the last one's top@
        keys = [cc.port_key(self.cell, chain.labels[i][1]) for i in chain.exposed]
        whole = _zero_zero(self.whole[gap])
        rows = [i for i, k in enumerate(keys) if k[1] == (0, 0)]
        index = [whole[keys[i]] for i in rows]
        c = c[np.ix_(rows, rows)]
        w = np.asarray(self.whole[gap].s.values)[0][np.ix_(index, index)]
        return c - w, c, w


@pytest.fixture(scope="module")
def ridges(tmp_path_factory):
    return _Ridges(tmp_path_factory)


def _whole_matrix(block, ports):
    """The S entries of ``block`` over the ports of ``ports`` (a dict of indices)."""
    ix = list(ports.values())
    return np.asarray(block.s.values)[0][np.ix_(ix, ix)]


def test_two_ridge_layers_in_near_field_are_the_whole_cell(ridges):
    short, control = 0.3, 1.2  # um between the two ridge layers

    # Round-off of one interconnection, as in `cc.interconnection_bound`: a
    # solve of I - S_ii Gamma, 64 eps cond max|S|.
    def roundoff(gap, keep):
        chain = ridges.chain(gap, keep)
        inner = np.eye(len(chain.joined)) - (
            chain.s[np.ix_(chain.joined, chain.joined)] @ chain.gamma
        )
        return 64 * EPS * max(1.0, np.abs(chain.s).max()) * np.linalg.cond(inner)

    def error(gap, keep):
        return float(np.abs(ridges.difference(gap, keep)[0]).max())

    # The cascade's own C at the short gap, over the (0, 0) ports, and the
    # NumPy interconnection of the same blocks: the same algebra, one system
    # I - S_ii Gamma each, so they differ by its round-off.
    c = ridges.cascade(short)
    zz, wz = _zero_zero(c), _zero_zero(ridges.whole[short])
    keys = sorted(zz, key=str)
    cm = _whole_matrix(c, {k: zz[k] for k in keys})
    wm = _whole_matrix(ridges.whole[short], {k: wz[k] for k in keys})
    err_kept = float(np.abs(cm - wm).max())
    assert abs(err_kept - error(short, None)) <= roundoff(short, None)

    # (i) At 0.3 um the kept orders bring C to the whole cell's own floor:
    # the control at 1.2 um, where (0, 0) alone suffices (the coupling
    # through the next orders is e^{-alpha 1.0 um} < 1e-4 of the first), is
    # the discretization floor of W itself, a ratio of about one; the gate
    # leaves a factor 3 for the difference of the two cells' floors.
    err_prop_control = error(control, NESTED[0])
    assert err_kept <= 3 * err_prop_control

    # (ii) The (0, 0) orders alone miss the coupling by far more than the
    # floor: the kept evanescent orders carry it.
    errs = [error(short, keep) for keep in NESTED]
    assert errs[0] >= 10 * err_kept

    # (iii) The power defect of C and W over the (0, 0) columns,
    # |sum |C|^2 - sum |W|^2| <= sum (|C| + |W|) |C - W| per column, to 64 eps.
    defect_c = 1 - (np.abs(cm) ** 2).sum(axis=0)
    defect_w = 1 - (np.abs(wm) ** 2).sum(axis=0)
    bound = ((np.abs(cm) + np.abs(wm)) * np.abs(cm - wm)).sum(axis=0) + 64 * EPS
    assert (np.abs(defect_c - defect_w) <= bound).all()

    # (iv) Each larger set of orders brings C no further from W, up to the
    # discretization floor. |C - W| holds the cells' own discretization
    # errors, measured by the control (about 2e-6 at p = 3), besides the
    # order truncation. Once the truncation falls below that floor, an extra
    # order moves C by less than its coupling, itself below the floor, and
    # the difference can shift either way by a fraction of the floor (5% of
    # it measured from the third set to the full one, and the same rise at
    # the control). So each step may rise by at most one floor, plus the
    # interconnections' round-off; a set that breaks the coupling moves C by
    # the coupling it drops, 4.5e-3 for the (0, 0) set, far above it.
    allow = [roundoff(short, keep) for keep in NESTED]
    for j in range(1, len(NESTED)):
        rise = errs[j] - errs[j - 1]
        assert rise <= err_prop_control + max(allow[j], allow[j - 1])


# --- V3: the thickness gradient against differences of the whole cell ---------------

GRADIENT_ROW = "z_max (0, 0) TM"
STEP = 0.003  # um, the difference step of the whole cell's thickness
GAP_CELLS = 5  # element layers of the whole cell's gap, whatever its thickness


@pytest.fixture(scope="module")
def v3(tmp_path_factory):
    """Cells A and B for a spacer, at 40 degrees from the normal and 30 azimuth."""
    a = [(GLASS, 0.3), (SLAB, 0.3), (AIR, 0.1)]
    b = [(AIR, 0.1), (SLAB, 0.3), (AIR, 0.3)]
    bare_a = cc.floquet_cell(tmp_path_factory.mktemp("v3-a"), a)
    bare_b = cc.floquet_cell(tmp_path_factory.mktemp("v3-b"), b)
    kt = bare_b.bloch_wave_vector(
        "z_max", F0, theta=math.radians(40), phi=math.radians(30)
    )
    block_a = cc.floquet_solve(
        cc.floquet_ported(
            bare_a,
            F0,
            kt,
            exposed="z_min",
            joined="z_max",
            facing=(bare_b, "z_min"),
            options=OPTIONS,
        ),
        F0,
        kt,
        OPTIONS,
    )
    block_b = cc.floquet_solve(
        cc.floquet_ported(
            bare_b,
            F0,
            kt,
            exposed="z_max",
            joined="z_min",
            facing=(bare_a, "z_max"),
            options=OPTIONS,
        ),
        F0,
        kt,
        OPTIONS,
    )

    def whole(gap):
        """The whole cell with the gap ``gap`` um thick, always `GAP_CELLS` cells."""
        layers = [(GLASS, 0.3), (SLAB, 0.3), (AIR, gap), (SLAB, 0.3), (AIR, 0.3)]
        directory = tmp_path_factory.mktemp(f"v3-w{gap:.4f}")
        bare = cc.floquet_cell(directory, layers, cells=[3, 3, GAP_CELLS, 3, 3])
        ported = cc.floquet_ported(
            bare, F0, kt, exposed=("z_min", "z_max"), options=OPTIONS
        )
        return cc.floquet_solve(ported, F0, kt, OPTIONS)

    return block_a, block_b, whole


def test_the_thickness_gradient_matches_differences_of_the_whole_cell(v3):
    block_a, block_b, whole = v3
    ell = 0.3  # um
    stub = 0.2  # um of air of the two cells next to the spacer
    c = gfem.cascade([block_a, block_b], {"gap": ell * UM})
    row = c.s.ports.index(GRADIENT_ROW)

    def power(length):
        s = gfem.cascade([block_a, block_b], {"gap": length}).s.values[0]
        return jnp.abs(s[row, row]) ** 2

    def entry(block):
        i = block.s.ports.index(GRADIENT_ROW)
        return np.asarray(block.s.values)[0][i, i]

    grad = float(jax.grad(power)(jnp.asarray(ell * UM)))
    f = [
        abs(entry(whole(stub + ell + j * STEP))) ** 2 for j in (-2, -1, 1, 2)
    ]  # the whole cell's thickness stub + ell + j * STEP, m
    h = STEP * UM
    fd4 = (f[0] - 8 * f[1] + 8 * f[2] - f[3]) / (12 * h)

    # the cascade's own error at the centre: |C - W| of the differentiated entry
    centre = float(abs(np.asarray(c.s.values)[0][row, row] - entry(whole(stub + ell))))
    kz = abs(float(np.asarray(block_b.diffraction_orders[GRADIENT_ROW].gamma)[0].imag))
    k0 = 2 * math.pi * F0 / pc.C0

    # C and W differ by the cascade's error, which as a function of the
    # thickness oscillates at most at the round trip wave number 2 k_z of
    # the propagating order across the gap: the derivatives of C and W differ
    # by about 2 k_z |C - W|. The difference of W is the fourth-order central
    # one, whose truncation h^4 |f^(5)| / 30 has f a sum of exponentials of
    # at most 2 k0 (a power of an amplitude of wave number <= k0) and so
    # |f^(5)| <= (2 k0)^5 max f. Its round-off is 1.5 times the relative
    # error of a solve, 64 eps, over h. The factor 4 is slack that covers
    # |f'| <= 2 |S| (2 k_z |C - W|) with |S| <= 1, the 2 of the squared
    # modulus, and the change of W's own discretization error with the cell
    # size of its gap.
    truncation = (2 * k0) ** 5 * h**4 / 30 * max(f)
    noise = 1.5 * 64 * EPS * max(f) / h
    gate = 4 * (2 * kz * centre + truncation + noise)
    assert abs(grad - fd4) <= gate
    assert abs(grad) > 100 * gate  # the gate is tight: a real derivative
