"""Floquet ports before any solve: the order table, the helpers and the model checks.

The pure functions of `gfem._floquet` (lattice frame, diffraction orders,
DtN values, wave impedances, the modelled set and the order cap),
`gfem.FloquetPort` construction, the `Model` checks of a
Floquet surface, the
`Model.bloch_wave_vector` and `Model.propagating_orders` helpers, and the
codec. The cells are `structured_meshes.periodic_cell` boxes in um, 1.2 x
0.4 um, layered along z: substrate (eps 2.25) below z = 0.3 um, a slab
(eps 4) up to z = 0.5 um and air above, with the open faces z_min, z_max.
"""

import dataclasses
import math
import re
import warnings

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import scipy.constants as const
import scipy.linalg
import structured_meshes as sm

import gfem
from gfem import _floquet as fl
from gfem._periodic import Pairing

UM = 1e-6
AX, AY = 1.2 * UM, 0.4 * UM
ETA0 = const.mu_0 * const.c
#: λ0 = 1 um.
F0 = const.c / UM
K0 = 2 * np.pi / UM
X_EDGES = np.linspace(0, 1.2, 7)
Y_EDGES = np.linspace(0, 0.4, 3)
Z_EDGES = np.array([0, 0.15, 0.3, 0.4, 0.5, 0.75, 1.0])
MATERIALS = {
    "sub": gfem.Material(eps_r=2.25),
    "slab": gfem.Material(eps_r=4.0),
    "air": gfem.Material(),
}


def _layers(c):
    return "sub" if c[2] < 0.3 else ("slab" if c[2] < 0.5 else "air")


def _mesh(tmp_path, volume=_layers, surface=None, name="cell"):
    cell = sm.periodic_cell((X_EDGES, Y_EDGES, Z_EDGES), volume, surface=surface)
    return gfem.Mesh.from_gmsh(sm.write_msh22(tmp_path / f"{name}.msh", cell))


def _pairs(*axes):
    return [gfem.Periodic((f"{a}_min", f"{a}_max")) for a in axes]


def _ports(top="z_max", bottom="z_min"):
    return [
        gfem.FloquetPort("R", top, polarization="TE"),
        gfem.FloquetPort("T", bottom, polarization="TE"),
    ]


def _model(mesh, boundaries=None, ports=None, materials=None):
    return gfem.Model(
        mesh,
        materials=MATERIALS if materials is None else materials,
        boundaries=_pairs("x", "y") if boundaries is None else boundaries,
        ports=_ports() if ports is None else ports,
    )


@pytest.fixture(scope="module")
def mesh(tmp_path_factory):
    return _mesh(tmp_path_factory.mktemp("floquet"))


@pytest.fixture(scope="module")
def model(mesh):
    return _model(mesh)


# --- lattice and orders -------------------------------------------------------


def test_orders_on_a_rectangular_lattice_add_the_reciprocal_vectors():
    kt = (1e6, 2e6, 0.0)
    rows = fl.order_rows(
        [(2, -1), (0, 0)], F0, kt, a1=(AX, 0, 0), a2=(0, AY, 0), eps_r=1.0
    )
    expected = np.array([1e6 + 2 * 2 * np.pi / AX, 2e6 - 2 * np.pi / AY, 0.0])
    np.testing.assert_allclose(rows.wave_vector[0, 0], expected, rtol=1e-14)
    np.testing.assert_allclose(rows.wave_vector[0, 1], kt, rtol=1e-14)


def test_orders_on_a_hexagonal_lattice_use_its_reciprocal_lattice():
    a = 0.5 * UM
    rows = fl.order_rows(
        [(1, 0), (0, 1), (1, 1)],
        F0,
        None,
        a1=(a, 0, 0),
        a2=(a / 2, a * math.sqrt(3) / 2, 0),
        eps_r=1.0,
    )
    g = 2 * np.pi / a
    b1 = g * np.array([1, -1 / math.sqrt(3), 0])
    b2 = g * np.array([0, 2 / math.sqrt(3), 0])
    np.testing.assert_allclose(
        rows.wave_vector[0], [b1, b2, b1 + b2], rtol=0, atol=1e-9 * g
    )


def test_gamma_is_i_beta_when_propagating_alpha_when_evanescent_and_zero_at_grazing():
    k = K0  # air at F0
    # kt along x of exactly |k|: the specular order grazes
    rows = fl.order_rows(
        [(0, 0), (1, 0), (-1, 0)],
        F0,
        (float(fl.wavenumber(F0, 1, 1)), 0, 0),
        a1=(AX, 0, 0),
        a2=(0, AY, 0),
        eps_r=1.0,
    )
    gamma = rows.gamma[0, :, 0]
    assert gamma[0] == 0
    assert gamma[1].imag == 0
    assert gamma[1].real > 0
    np.testing.assert_allclose(
        gamma[1].real, math.sqrt((k + 2 * np.pi / AX) ** 2 - k**2), rtol=1e-12
    )
    # κ = k - 2π/AX = k / 6 along +x
    assert gamma[2].real == 0
    assert gamma[2].imag > 0
    np.testing.assert_allclose(
        gamma[2].imag, math.sqrt(k**2 - (k - 2 * np.pi / AX) ** 2), rtol=1e-12
    )
    # strictly: a grazing order does not propagate
    assert rows.propagating[0, :, 0].tolist() == [False, False, True]
    assert rows.theta[0, 0, 0] == np.pi / 2
    assert rows.phi[0, 0] == 0.0
    assert np.isnan(rows.theta[0, 1, 0])
    assert np.isnan(rows.phi[0, 1])
    np.testing.assert_allclose(
        rows.theta[0, 2, 0], math.asin(abs(k - 2 * np.pi / AX) / k), rtol=1e-12
    )
    assert rows.phi[0, 2] == 0.0


def test_the_frame_follows_the_pairs_and_takes_e1_at_normal_incidence():
    rows = fl.order_rows(
        [(0, 0), (0, 1)], F0, None, a1=(AX, 0, 0), a2=(0, AY, 0), eps_r=1.0
    )
    # κ = 0: TM along ê1 = x, TE along ê3 x ê1 = y
    np.testing.assert_array_equal(rows.tm[0, 0], [1, 0, 0])
    np.testing.assert_array_equal(rows.te[0, 0], [0, 1, 0])
    # κ along y: TM along y, TE along z x y = -x
    np.testing.assert_allclose(rows.tm[0, 1], [0, 1, 0], atol=1e-15)
    np.testing.assert_allclose(rows.te[0, 1], [-1, 0, 0], atol=1e-15)
    # pairs listed (y, x): ê1 = y, ê3 = y x x = -z
    swapped = fl.order_rows([(0, 0)], F0, None, a1=(0, AY, 0), a2=(AX, 0, 0), eps_r=1.0)
    np.testing.assert_array_equal(swapped.tm[0, 0], [0, 1, 0])
    np.testing.assert_allclose(swapped.te[0, 0], [1, 0, 0], atol=0)


def test_the_frame_is_continuous_along_phi_zero():
    for theta in (0.0, 1e-9, 0.3):
        k = fl.wavenumber(F0, 1, 1) * math.sin(theta)
        rows = fl.order_rows(
            [(0, 0)], F0, (float(k), 0, 0), a1=(AX, 0, 0), a2=(0, AY, 0), eps_r=1.0
        )
        np.testing.assert_allclose(rows.tm[0, 0], [1, 0, 0], atol=1e-15)
        np.testing.assert_allclose(rows.te[0, 0], [0, 1, 0], atol=1e-15)


def test_dtn_values_and_the_infinite_tm_flag_at_grazing():
    # propagating gamma = 2i, k = 3, μ_r = 1: λ_TE = iβ = 2i, λ_TM = i k²/β = 4.5i
    for gamma, te, tm in ((2j, 2j, 4.5j), (2.0, 2.0, -4.5)):
        assert fl.dtn(gamma, 3.0, 1.0, "TE")[0] == pytest.approx(te)
        assert fl.dtn(gamma, 3.0, 1.0, "TM")[0] == pytest.approx(tm)
    assert fl.dtn(2j, 3.0, 2.0, "TE")[0] == pytest.approx(1j)
    lam, infinite = fl.dtn(np.array([0.0, 2j]), 3.0, 1.0, "TM")
    assert infinite.tolist() == [True, False]
    assert lam[0].real == np.inf
    assert lam[0].imag == 0
    assert not np.isnan(lam).any()
    lam_te, flag_te = fl.dtn(0.0, 3.0, 1.0, "TE")
    assert lam_te == 0
    assert not flag_te


def test_wave_impedances_are_eta_over_cos_and_eta_cos_and_nan_off_propagation():
    # k = 1, gamma = 0.5i: cos θ = 0.5; eps_r = 4: η = η0 / 2
    eta = ETA0 / 2
    assert fl.wave_impedance(0.5j, 1.0, 4.0, 1.0, "TE") == pytest.approx(2 * eta)
    assert fl.wave_impedance(0.5j, 1.0, 4.0, 1.0, "TM") == pytest.approx(eta / 2)
    for gamma in (0.0, 0.5):
        assert np.isnan(fl.wave_impedance(gamma, 1.0, 4.0, 1.0, "TE"))
        assert np.isnan(fl.wave_impedance(gamma, 1.0, 4.0, 1.0, "TM"))


# --- the modelled set --------------------------------------------------------------


def _modelled(f, kt, distance=0.2 * UM, tol=1e-4, cap=(20, 20)):
    """The modelled set of an air face on the AX x AY lattice, d from a scatterer."""
    face = fl.FloquetFace(
        surface="top",
        region="air",
        eps_r=1.0,
        mu_r=1.0,
        normal=np.array([0.0, 0.0, 1.0]),
        origin=np.zeros(3),
        a1=np.array([AX, 0.0, 0.0]),
        a2=np.array([0.0, AY, 0.0]),
        pairs=(),  # ty: ignore[invalid-argument-type]
        area=AX * AY,
        h_face=0.1 * UM,
        distance=distance,
    )
    return fl.modelled_orders(face, f, kt, tolerance=tol, cap=cap)


def _rule(f, kt, distance, tol):
    """The truncation rule on the rectangular lattice, from its closed form."""
    k = 2 * np.pi * f / const.c
    out = set()
    for m in range(-40, 41):
        for n in range(-40, 41):
            kx = kt[0] + 2 * np.pi * m / AX
            ky = kt[1] + 2 * np.pi * n / AY
            alpha = math.sqrt(max(kx**2 + ky**2 - k**2, 0))
            if math.exp(-2 * alpha * distance) > tol:
                out.add((m, n))
    return out


def test_the_modelled_set_is_the_rule_and_the_union_over_the_grid():
    kt = (0.3 * K0, 0.1 * K0, 0.0)
    for f in (F0, 1.3 * F0):
        assert set(_modelled(f, kt).orders) == _rule(f, kt, 0.2 * UM, 1e-4)
    union = _rule(F0, kt, 0.2 * UM, 1e-4) | _rule(1.3 * F0, kt, 0.2 * UM, 1e-4)
    t = _modelled([F0, 1.3 * F0], kt)
    assert set(t.orders) == union
    assert t.orders == fl.sort_orders(union)
    assert not t.cut
    # the propagating orders are in, whatever the distance
    assert {(0, 0), (-1, 0)} <= set(_modelled(F0, kt, distance=math.inf).orders)


def _assert_lattice_margin(f, kt, cases):
    """Every lattice point is at least 1e-12 (relative) from every bound of ``cases``.

    A point enters when kappa^2 < k^2 + alpha_max^2, alpha_max = ln(1/tol) / (2 d)
    (and for the halved distance with sqrt(tol), alpha_max is the same). The sum
    kappa^2 - bound carries a few ulp, 1e-15 relative; 1e-12 leaves 1e3 of them.
    """
    k2 = (2 * np.pi * f / const.c) ** 2
    margin = math.inf
    for d, tol in cases:
        bound = k2 + (math.log(1 / tol) / (2 * d)) ** 2
        for m in range(-40, 41):
            for n in range(-40, 41):
                kappa2 = (kt[0] + 2 * np.pi * m / AX) ** 2 + (
                    kt[1] + 2 * np.pi * n / AY
                ) ** 2
                margin = min(margin, abs(kappa2 - bound) / bound)
    assert margin > 1e-12


def test_distance_and_tolerance_trade_through_the_decay_rate_alone():
    # The rule reads exp(-2 alpha d) > tol, that is alpha < ln(1/tol) / (2 d): a
    # face at d/2 with tolerance sqrt(tol) has the same alpha_max, so the set is
    # the same. The two bounds differ by round-off only (a lattice point within
    # 1e-15 relative of the bound), so a lattice point closer than that would flip
    # membership with the platform's libm ulps: the lattice margin is asserted.
    kt = (0.3 * K0, 0.1 * K0, 0.0)
    _assert_lattice_margin(
        F0, kt, ((0.2 * UM, 1e-4), (0.15 * UM, 1e-6), (0.5 * UM, 1e-3))
    )
    for d, tol in ((0.2 * UM, 1e-4), (0.15 * UM, 1e-6), (0.5 * UM, 1e-3)):
        assert set(_modelled(F0, kt, d, tol).orders) == set(
            _modelled(F0, kt, d / 2, math.sqrt(tol)).orders
        )
    # and the trade is not trivial: halving d alone keeps more orders
    assert len(_modelled(F0, kt, 0.1 * UM).orders) > len(
        _modelled(F0, kt, 0.2 * UM).orders
    )


def test_a_thin_face_distance_models_more_orders_on_the_square_lattice_of_the_recipe():
    # P = 0.7 um square cell, lambda = 1.55 um, glass (n = 1.45) behind the
    # face, tol = 1e-4, normal incidence. Counts are exact integers of the rule
    # (no float comparison); the lattice points are far from the bound.
    p, lam, tol = 0.7 * UM, 1.55 * UM, 1e-4
    face = fl.FloquetFace(
        surface="top",
        region="glass",
        eps_r=1.45**2,
        mu_r=1.0,
        normal=np.array([0.0, 0.0, 1.0]),
        origin=np.zeros(3),
        a1=np.array([p, 0.0, 0.0]),
        a2=np.array([0.0, p, 0.0]),
        pairs=(),  # ty: ignore[invalid-argument-type]
        area=p * p,
        h_face=0.1 * UM,
        distance=0.15 * UM,
    )
    f = const.c / lam

    def count(distance):
        face_d = dataclasses.replace(face, distance=distance)
        return len(
            fl.modelled_orders(face_d, f, None, tolerance=tol, cap=(40, 40)).orders
        )

    assert count(0.15 * UM) == 37
    assert count(0.5 * UM) == 5


def test_the_modelled_set_is_symmetric_at_normal_incidence_and_mirrors_under_minus_k():
    plain = set(_modelled([F0, 1.2 * F0], None).orders)
    assert plain == {(-m, -n) for m, n in plain}
    assert len(plain) > 3
    kt = np.array([0.3 * K0, 0.1 * K0, 0.0])
    forward = set(_modelled([F0, 1.2 * F0], kt).orders)
    backward = set(_modelled([F0, 1.2 * F0], -kt).orders)
    assert backward == {(-m, -n) for m, n in forward}
    # propagating only (no scatterer): the oblique set is not symmetric itself
    forward = set(_modelled(F0, kt, distance=math.inf).orders)
    backward = set(_modelled(F0, -kt, distance=math.inf).orders)
    assert forward == {(0, 0), (-1, 0)}
    assert backward == {(0, 0), (1, 0)}


def test_the_order_cap_cuts_the_rule_and_names_the_first_orders_past_it():
    b = 2 * np.pi / UM
    # pπ/(|b| h) = 2π/(2π 1e6 · 0.12e-6) = 8.33
    assert fl.order_cap((b, 0, 0), (0, b, 0), 0.12 * UM, 2) == (8, 8)
    t = _modelled(F0, None, distance=0.01 * UM, cap=(2, 1))
    assert max(abs(m) for m, _ in t.orders) == 2
    assert max(abs(n) for _, n in t.orders) == 1
    assert (3, 0) in t.cut
    # the slowest-decaying orders past the cap: (±3, 0)
    alpha = math.sqrt((3 * 2 * np.pi / AX) ** 2 - K0**2)
    assert t.alpha_cap == pytest.approx(alpha, rel=1e-12)


# --- FloquetPort ------------------------------------------------------------------


def test_a_floquet_port_defaults_to_the_specular_order_and_needs_a_polarization():
    port = gfem.FloquetPort("in", "top", polarization="TM")
    assert (port.order, port.polarization, port.offset) == ((0, 0), "TM", 0.0)
    assert gfem.FloquetPort("o", "top", order=[-1, 2], polarization="TE").order == (
        -1,
        2,
    )
    with pytest.raises(TypeError, match="polarization"):
        gfem.FloquetPort("in", "top")  # ty: ignore[missing-argument]
    with pytest.raises(TypeError):
        gfem.FloquetPort("in", "top", (0, 0), "TE")  # ty: ignore[too-many-positional-arguments]


@pytest.mark.parametrize(
    ("kwargs", "error", "match"),
    [
        ({"name": 3}, TypeError, "name must be a string"),
        ({"name": ""}, ValueError, "name must not be empty"),
        ({"surface": ("a", "b")}, TypeError, "surface must be one surface name"),
        ({"polarization": "s"}, ValueError, r"polarization must be 'TE' or 'TM'"),
        ({"order": (True, 0)}, TypeError, r"order must be two integers \(m, n\)"),
        ({"order": (1.0, 0)}, TypeError, "order must be two integers"),
        ({"order": (1, 0, 0)}, TypeError, "order must be two integers"),
        ({"order": 1}, TypeError, "order must be two integers"),
        ({"offset": -1e-6}, ValueError, "offset must be >= 0 m"),
        ({"offset": math.inf}, ValueError, "must be finite"),
    ],
)
def test_floquet_port_construction_checks(kwargs, error, match):
    args = {"name": "p", "surface": "top", "polarization": "TE", **kwargs}
    name, surface = args.pop("name"), args.pop("surface")
    with pytest.raises(error, match=match):
        gfem.FloquetPort(name, surface, **args)


def test_a_floquet_port_offset_is_a_design_input():
    # a traced offset is held as is by the constructor: the port returns it
    # unchanged, so the derivative of the held value is exactly 1
    def f(x):
        return gfem.FloquetPort("p", "top", polarization="TE", offset=x).offset

    assert float(jax.grad(f)(1e-6)) == 1.0
    # a concrete offset keeps the static contract: finite and >= 0 m
    with pytest.raises(ValueError, match=r"FloquetPort 'p': offset must be >= 0 m"):
        gfem.FloquetPort("p", "top", polarization="TE", offset=-1e-6)


# --- the face, the order table and the cap warning ------------------------------


def test_the_mesh_distance_is_the_geometric_distance_to_the_structure(model):
    table = fl.order_table(model, [F0], None, gfem.SolverOptions())
    top, bottom = table["z_max"].face, table["z_min"].face
    assert top.distance == pytest.approx(0.5 * UM, rel=1e-12)
    assert bottom.distance == pytest.approx(0.3 * UM, rel=1e-12)
    assert (top.region, top.eps_r, bottom.region, bottom.eps_r) == (
        "air",
        1.0,
        "sub",
        2.25,
    )
    np.testing.assert_allclose(top.normal, [0, 0, -1], atol=1e-15)
    np.testing.assert_allclose(bottom.normal, [0, 0, 1], atol=1e-15)
    assert top.area == pytest.approx(AX * AY, rel=1e-12)
    assert top.h_face == pytest.approx(math.hypot(0.2, 0.2) * UM, rel=1e-12)
    np.testing.assert_allclose(top.a1, (AX, 0, 0), atol=1e-12 * UM)
    np.testing.assert_allclose(top.a2, (0, AY, 0), atol=1e-12 * UM)


def test_the_order_table_holds_the_modelled_and_declared_orders(mesh):
    ports = [
        *_ports(),
        gfem.FloquetPort("far", "z_max", order=(9, 0), polarization="TM"),
    ]
    model = _model(mesh, ports=ports)
    options = gfem.SolverOptions(order=3)
    table = fl.order_table(model, [F0, 1.1 * F0], None, options)
    top = table["z_max"]
    assert top.ports == (ports[0], ports[2])
    assert top.truncation.cap == top.face.cap(3)
    assert (9, 0) in top.orders
    assert not top.modelled[top.orders.index((9, 0))]
    assert set(top.truncation.orders) == {
        o for o, m in zip(top.orders, top.modelled, strict=True) if m
    }
    assert (
        top.lam.shape
        == top.infinite.shape
        == top.impedance.shape
        == (2, len(top.orders), 2)
    )
    i = top.orders.index((0, 0))
    np.testing.assert_allclose(
        top.lam[:, i, 0], 1j * fl.wavenumber([F0, 1.1 * F0], 1, 1)
    )
    np.testing.assert_allclose(top.impedance[:, i], ETA0, rtol=1e-12)
    # the parent and a worker computing the table again get the same bits
    again = fl.order_table(model, [F0, 1.1 * F0], None, options)["z_max"]
    np.testing.assert_array_equal(again.lam, top.lam)
    assert again.orders == top.orders


def _cap_warning(table, order):
    with pytest.warns(gfem.FloquetOrderCapWarning) as record:
        fl.warn_order_cap(table, 1e-4, order)
    assert len(record) == 1
    return str(record[0].message)


def test_the_cap_warning_names_the_face_mesh_that_resolves_the_cut_orders(mesh):
    model = _model(mesh)
    table = fl.order_table(model, [F0], None, gfem.SolverOptions(order=1))
    cut = [s for s, t in table.items() if t.truncation.cut]
    assert cut == ["z_min"]  # 0.3 um from the slab, h = 0.28 um, order 1
    t, face = table["z_min"].truncation, table["z_min"].face
    text = _cap_warning(table, 1)
    assert text.startswith("Floquet surface 'z_min': its face mesh resolves")
    found = re.search(
        r"[Rr]efine the mesh of 'z_min' to triangles no longer than (\S+) m", text
    )
    assert found is not None, text
    h = float(found[1])
    # the edge it names gives a cap that reaches every order the rule keeps ...
    b1, b2 = face.reciprocal
    cap = fl.order_cap(b1, b2, h, 1)
    assert all(abs(m) <= cap[0] and abs(n) <= cap[1] for m, n in t.cut)
    # ... and is the longest that does, rounded down to the three digits it
    # prints: below the bound by less than one unit of the third digit, which
    # is at most 1e-2 of it (a leading digit 1)
    needed = [max(abs(o[i]) for o in (*t.orders, *t.cut)) for i in (0, 1)]
    bound = min(
        math.pi / (float(np.linalg.norm(b)) * m)
        for b, m in zip((b1, b2), needed, strict=True)
        if m
    )
    assert bound * (1 - 1e-2) <= h <= bound < face.h_face


def test_the_cap_warning_moves_the_face_to_a_tenth_of_the_tolerance(mesh):
    model = _model(mesh)
    table = fl.order_table(model, [F0], None, gfem.SolverOptions(order=1))
    t, face = table["z_min"].truncation, table["z_min"].face
    text = _cap_warning(table, 1)
    found = re.search(
        r"or move 'z_min' out to (\S+) m from the nearest structure", text
    )
    assert found is not None, text
    # where the round trip of the orders past the cap, weight e^{-2 alpha d},
    # is a tenth of the tolerance; three printed digits round to half a unit
    # of the third, at most 5e-3 of the value
    reach = math.log(10 * t.weight / 1e-4) / (2 * t.alpha_cap)
    assert float(found[1]) == pytest.approx(reach, rel=5e-3, abs=0)
    # a move of at least ln(10) / (2 alpha) past the tolerance's own reach
    assert reach - face.distance >= math.log(10) / (2 * t.alpha_cap)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        fl.warn_order_cap(
            fl.order_table(model, [F0], None, gfem.SolverOptions()), 1e-4, 2
        )


def test_a_face_at_the_structure_is_told_to_move_only(mesh):
    # at d = 0 the rule keeps every order, so no face mesh resolves them all
    model = _model(mesh)
    table = fl.order_table(model, [F0], None, gfem.SolverOptions(order=1))
    entry = table["z_min"]
    touching = dataclasses.replace(
        entry, face=dataclasses.replace(entry.face, distance=0.0)
    )
    text = _cap_warning({"z_min": touching}, 1)
    assert "efine the mesh" not in text
    reach = math.log(10 * entry.truncation.weight / 1e-4) / (
        2 * entry.truncation.alpha_cap
    )
    assert f"Move 'z_min' out to {reach:.3g} m from the nearest structure" in text


# --- Model helpers ----------------------------------------------------------------


def test_bloch_wave_vector_reads_the_index_behind_the_face(model):
    theta, phi = 0.3, 0.2
    direction = np.array([math.cos(phi), math.sin(phi), 0.0])
    k = model.bloch_wave_vector("z_max", F0, theta=theta, phi=phi)
    np.testing.assert_allclose(k, K0 * math.sin(theta) * direction, rtol=1e-14)
    k = model.bloch_wave_vector("z_min", F0, theta=theta, phi=phi)
    np.testing.assert_allclose(k, 1.5 * K0 * math.sin(theta) * direction, rtol=1e-14)
    assert model.bloch_wave_vector("z_max", F0, theta=0.0) == (0.0, 0.0, 0.0)
    # works on a cell with no Floquet port yet
    bare = _model(model.mesh, ports=[])
    assert bare.bloch_wave_vector("z_max", F0, theta=0.1) == model.bloch_wave_vector(
        "z_max", F0, theta=0.1
    )


def test_bloch_wave_vector_takes_a_traced_angle(model):
    theta, phi = 0.3, 0.2
    direction = np.array([math.cos(phi), math.sin(phi), 0.0])

    def f(t):
        return model.bloch_wave_vector("z_max", F0, theta=t, phi=phi)

    # one expression of the angle: rounding only
    np.testing.assert_allclose(
        jax.jit(f)(theta), K0 * math.sin(theta) * direction, rtol=1e-14
    )
    np.testing.assert_allclose(
        jax.jacfwd(f)(theta), K0 * math.cos(theta) * direction, rtol=1e-14
    )


def test_bloch_wave_vector_checks_its_numbers(model):
    with pytest.raises(ValueError, match=r"theta must be in \[-pi/2, pi/2\] rad"):
        model.bloch_wave_vector("z_max", F0, theta=2.0)
    with pytest.raises(ValueError, match="frequency must be > 0 Hz"):
        model.bloch_wave_vector("z_max", -F0, theta=0.1)
    with pytest.raises(ValueError, match="is a volume, not a surface"):
        model.bloch_wave_vector("air", F0, theta=0.1)


def test_propagating_orders_are_sorted_and_unite_the_frequencies(model):
    assert model.propagating_orders("z_max", F0) == ((0, 0), (-1, 0), (1, 0))
    kt = (0.5 * K0, 0.0, 0.0)
    # air: |0.5 + m/1.2| < 1 for m = 0, -1
    assert model.propagating_orders("z_max", F0, wave_vector=kt) == ((0, 0), (-1, 0))
    # substrate, n = 1.5: m = -2..1
    assert model.propagating_orders("z_min", F0, wave_vector=kt) == (
        (0, 0),
        (-1, 0),
        (1, 0),
        (-2, 0),
    )
    # 1.3 f0 in air adds m = -2 (|0.5 - 2/1.2| < 1.3), not m = 1 (1.33)
    assert model.propagating_orders("z_max", [F0, 1.3 * F0], wave_vector=kt) == (
        (0, 0),
        (-1, 0),
        (-2, 0),
    )
    with pytest.raises(ValueError, match="outside the span"):
        model.propagating_orders("z_max", F0, wave_vector=(0, 0, 1e6))


# --- Model-time checks of a Floquet surface ------------------------------------------


def test_floquet_ports_need_a_periodic_pair(mesh):
    with pytest.raises(
        ValueError,
        match=r"FloquetPort 'R' on surface 'z_max': the model has no gfem\.Periodic "
        r"pair, but a Floquet port's diffraction orders are those of a periodic "
        r"cell\. Pair the surfaces that meet 'z_max' with gfem\.Periodic, or end a "
        r"closed model with gfem\.WavePort or gfem\.Absorbing\.",
    ):
        _model(mesh, boundaries=[])


def test_a_pair_along_the_normal_closes_the_face(tmp_path):
    # z_max and z_min split at x = 0.6: "top"/"bot" for x < 0.6, a z pair beyond
    def surface(c):
        if c[0] < 0.6 and abs(c[2] - 1.0) < 1e-9:
            return "top"
        if c[0] < 0.6 and abs(c[2]) < 1e-9:
            return "bot"
        return ""

    mesh = _mesh(tmp_path, surface=surface)
    with pytest.raises(
        ValueError,
        match=r"FloquetPort 'R' on surface 'top': Periodic\(\('z_min', 'z_max'\)\) "
        r"translates along the normal of 'top', so 'top' is not an open face of the "
        r"cell\. Remove that pair: a Floquet port needs the cell open along its "
        r"normal\.",
    ):
        _model(
            mesh,
            boundaries=_pairs("x", "y", "z"),
            ports=[gfem.FloquetPort("R", "top", polarization="TE")],
        )


def test_rim_edges_off_the_pairs_are_refused(tmp_path):
    def surface(c):
        if abs(c[2] - 1.0) < 1e-9:
            return "top" if c[0] < 0.6 else "lid"
        return ""

    mesh = _mesh(tmp_path, surface=surface)
    with pytest.raises(
        gfem.PortGeometryError,
        match=r"FloquetPort 'R' on surface 'top': 2 edges of its rim lie on no "
        r"periodic pair's surface \(one at \(6e-07, [0-9.e-]+, 1e-06\) m\)\. A Floquet "
        r"surface spans the whole cell, its rim on the surfaces of two "
        r"gfem\.Periodic pairs: make 'top' one planar face across the cell, with no "
        r"other boundary or structure on it\.",
    ):
        _model(mesh, ports=_ports(top="top"))


def test_a_rim_on_one_pair_and_walls_is_not_implemented(mesh):
    with pytest.raises(
        NotImplementedError,
        match=r"FloquetPort 'R' on surface 'z_max': its rim lies on one periodic "
        r"pair \(Periodic\(\('x_min', 'x_max'\)\)\) and on 'y_max', 'y_min'\. In this "
        r"version of gfem a Floquet port needs a cell periodic along both directions "
        r"of its face: pair the two walls with gfem\.Periodic as well; one element "
        r"across them is enough\. A 1D grating is modelled this way: read its section "
        r"with gfem\.Mesh\.from_gmsh_cross_section and pair 'front' with 'back'\.",
    ):
        _model(mesh, boundaries=_pairs("x"))


def test_rim_twins_off_the_face_are_refused(model):
    # A conforming planar face whose rim lies on two pairs always meets the twin
    # edges, so the check is fed a pairing shifted one z layer down on x_max.
    x = model.mesh.imported_nodes
    p = model._periodic[0]
    first = x[p.first_nodes]
    second = x[p.second_nodes]
    zs = np.unique(np.round(first[:, 2] / UM, 9))
    lower = {z: zs[max(i - 1, 0)] if i else zs[-1] for i, z in enumerate(zs)}
    index = {
        (round(c[1] / UM, 9), round(c[2] / UM, 9)): n
        for c, n in zip(first, p.first_nodes, strict=True)
    }
    shifted = np.array(
        [index[(round(c[1] / UM, 9), lower[round(c[2] / UM, 9)])] for c in second]
    )
    bad = dataclasses.replace(p, first_nodes=shifted)
    assert isinstance(bad, Pairing)
    with pytest.raises(
        gfem.PortGeometryError,
        match=r"FloquetPort 'R' on surface 'z_max': it meets 'x_min' along 2 edges "
        r"whose twins on 'x_max' are not edges of 'z_max', so the face is not one "
        r"period of the cell\. Mesh 'z_max' across the whole cell\.",
    ):
        fl.floquet_face(
            model,
            "z_max",
            "FloquetPort 'R' on surface 'z_max'",
            [bad, model._periodic[1]],
        )


def test_several_regions_behind_the_face_are_not_implemented(tmp_path):
    def volume(c):
        return "air2" if c[2] > 0.75 and c[0] < 0.6 else _layers(c)

    mesh = _mesh(tmp_path, volume=volume)
    with pytest.raises(
        NotImplementedError,
        match=r"FloquetPort 'R' on surface 'z_max': the elements behind 'z_max' "
        r"belong to regions '.*', '.*'\. In this version of gfem a Floquet port "
        r"needs one homogeneous region behind its face, because its orders are plane "
        r"waves in that medium\. Move the face off the structure, leaving a layer of "
        r"one material between them\.",
    ):
        _model(mesh, materials={**MATERIALS, "air2": gfem.Material()})


@pytest.mark.parametrize(
    "material",
    [
        gfem.Material(conductivity=1.0),
        gfem.Material(tan_delta=1e-3),
        gfem.Material(
            eps_r=gfem.PermittivityLaw(
                terms=[gfem.Drude(plasma_frequency=1e15, damping=1e13)]
            )
        ),
    ],
    ids=["a conductivity", "a loss tangent", "a permittivity law"],
)
def test_a_lossy_or_dispersive_half_space_is_admitted(mesh, material):
    # the face takes the medium behind it, absorbing or following a law
    model = _model(mesh, materials={**MATERIALS, "air": material})
    face = fl.floquet_face(model, "z_max", "FloquetPort 'R' on surface 'z_max'")
    assert face.may_absorb


#: The principal axes of a field: the coordinate axes.
AXES = ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))


def _tilted(angle=0.3):
    c, s = math.cos(angle), math.sin(angle)
    return [[1, 0, 0], [0, c, s], [0, -s, c]]


@pytest.mark.parametrize(
    ("material", "why"),
    [
        (
            gfem.Material(eps_r=(1.0, 2.0, 3.0)),
            "eps_r with different values across the face normal",
        ),
        (
            gfem.Material(mu_r=(1.0, 1.5, 1.5)),
            "mu_r with different values across the face normal",
        ),
        (
            gfem.Material(eps_r=(1.0, 1.0, 2.0), axes=_tilted()),
            "a principal axis of eps_r that is not along the face normal",
        ),
        (
            gfem.Material(conductivity=(0.0, 0.0, 1.0), axes=_tilted()),
            "a principal axis of conductivity that is not along the face normal",
        ),
    ],
    ids=["biaxial eps_r", "in-plane mu_r", "tilted axis", "tilted conductivity"],
)
def test_a_half_space_that_is_not_transverse_isotropic_about_the_normal_is_refused(
    mesh, material, why
):
    # the optic axis is the face normal, with equal in-plane values: anything
    # else couples the polarizations and is a follow-up
    with pytest.raises(
        NotImplementedError,
        match=r"FloquetPort 'R' on surface 'z_max': region 'air' behind it has "
        + re.escape(why)
        + r"\. In this version of gfem a Floquet port needs a passive material "
        r"behind its face, isotropic or transverse-isotropic about the face "
        r"normal: ",
    ):
        _model(mesh, materials={**MATERIALS, "air": material})


def test_a_per_element_anisotropic_field_on_the_half_space_is_refused(mesh):
    n = len(mesh.elements("air"))
    field = gfem.MaterialField(eps_r=jnp.full((n, 3), 2.0), axes=AXES)
    with pytest.raises(NotImplementedError, match="one value per element"):
        _model(mesh, materials={**MATERIALS, "air": field})


UNIAXIAL = {"eps_t": 2.25, "eps_n": 5.0625, "mu_t": 1.3, "mu_n": 0.8}


def _uniaxial_face(mesh, *, as_field=False, **kw):
    values = {**UNIAXIAL, **kw}
    eps = (values["eps_t"], values["eps_t"], values["eps_n"])
    mu = (values["mu_t"], values["mu_t"], values["mu_n"])
    # a Material with equal values is isotropic; a field with axes keeps its structure
    material = (
        gfem.MaterialField(eps_r=jnp.asarray(eps), mu_r=jnp.asarray(mu), axes=AXES)
        if as_field
        else gfem.Material(eps_r=eps, mu_r=mu)
    )
    model = _model(mesh, materials={**MATERIALS, "air": material})
    return fl.floquet_face(model, "z_max", "FloquetPort 'R' on surface 'z_max'")


def test_a_transverse_isotropic_half_space_is_admitted_with_its_normal_values(mesh):
    face = _uniaxial_face(mesh)
    assert face.anisotropic
    assert (face.eps_r, face.eps_n, face.mu_r, face.mu_n) == (2.25, 5.0625, 1.3, 0.8)
    # the structure decides, not the values: a field of principal values with
    # equal entries stays on the anisotropic path, so no refusal flips with an input
    equal = _uniaxial_face(mesh, as_field=True, eps_n=2.25, mu_n=1.3)
    assert equal.anisotropic


def _det_roots(kappa, k0, p):
    """The kz^2 of the plane waves of the uniaxial medium: the roots of the determinant.

    Maxwell's curl-curl equation for E along z, with K = [k]_x for
    k = (kappa, 0, kz), reads (K mu^-1 K + k0^2 eps) E = 0. The matrix
    polynomial M0 + kz M1 + kz^2 M2 is linearized to a 6 x 6 pencil, whose
    finite eigenvalues are the kz (the rank-two K leaves M2 singular).
    """
    eps = np.diag([p["eps_t"], p["eps_t"], p["eps_n"]]).astype(complex)
    inv_mu = np.diag([1 / p["mu_t"], 1 / p["mu_t"], 1 / p["mu_n"]])

    def cross(v):
        return np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])

    kx, kz = cross([kappa, 0, 0]), cross([0, 0, 1])
    m0 = kx @ inv_mu @ kx + k0**2 * eps
    m1 = kx @ inv_mu @ kz + kz @ inv_mu @ kx
    m2 = kz @ inv_mu @ kz
    eye, zero = np.eye(3), np.zeros((3, 3))
    a = np.block([[zero, eye], [-m0, -m1]])
    b = np.block([[eye, zero], [zero, m2]])
    w = scipy.linalg.eig(a, b, right=False)
    return np.sort((w[np.isfinite(w)] ** 2).real)


@pytest.mark.parametrize(
    "kappa_over_k0", [0.0, 0.4, 1.1, 1.45, 1.9, 2.6], ids=lambda v: f"kappa={v}k0"
)
def test_the_order_table_is_the_roots_of_the_plane_wave_determinant(
    mesh, kappa_over_k0
):
    # gamma^2 = -kz^2 for TE and TM, in a medium where both light cones differ
    # (sqrt(eps_t mu_n) = 1.34, sqrt(eps_n mu_t) = 2.57, sqrt(eps_t mu_t) = 1.71).
    face = _uniaxial_face(mesh)
    kappa = kappa_over_k0 * K0
    rows = face.rows([(0, 0)], F0, (kappa, 0.0, 0.0))
    got = np.sort((-(rows.gamma[0, 0] ** 2)).real)
    # error model: the pencil has entries of size k0^2 eps_max = 5.1 k0^2 and
    # LAPACK's eigenvalues carry a backward error of a few machine epsilons of
    # that norm, so kz^2 is good to 1e-14 k0^2 eps_max; the table is a few
    # operations on gamma^2, good to 1e-15 relative. 1e-13 k0^2 holds both with
    # margin on every LAPACK flavour.
    roots = _det_roots(kappa, K0, UNIAXIAL)
    # each polarization appears twice (kz and -kz): take one of each
    np.testing.assert_allclose(got, roots[::2], rtol=0, atol=1e-13 * K0**2)


def test_the_two_polarizations_propagate_in_their_own_light_cones(mesh):
    face = _uniaxial_face(mesh)
    # TE cone: k0 sqrt(eps_t mu_n) = 1.342 k0, TM cone: k0 sqrt(eps_n mu_t) = 2.565 k0
    kappa = 2.0 * K0
    rows = face.rows([(0, 0)], F0, (kappa, 0.0, 0.0))
    assert rows.propagating.shape == (1, 1, 2)
    assert rows.propagating[0, 0].tolist() == [False, True]
    assert rows.gamma.shape == rows.theta.shape == (1, 1, 2)
    assert np.isnan(rows.theta[0, 0, 0])
    assert rows.phi[0, 0] == 0.0
    # the angle of the propagating wave's direction: tan(theta) = kappa / beta
    beta = -rows.gamma[0, 0, 1].imag * -1
    np.testing.assert_allclose(rows.theta[0, 0, 1], math.atan2(kappa, beta), rtol=1e-14)
    # the order is modelled and propagating once, as the union of the two
    assert (0, 0) in fl.propagating_orders(face, F0, (kappa, 0.0, 0.0))


def test_an_equal_valued_uniaxial_medium_matches_the_isotropic_one(mesh):
    iso = fl.floquet_face(_model(mesh), "z_max", "FloquetPort 'R' on surface 'z_max'")
    equal = _uniaxial_face(
        mesh, as_field=True, eps_t=1.0, eps_n=1.0, mu_t=1.0, mu_n=1.0
    )
    kt = (0.7 * K0, 0.0, 0.0)
    a, b = iso.rows([(0, 0), (1, 0)], F0, kt), equal.rows([(0, 0), (1, 0)], F0, kt)
    # the ratios of the equal values are exactly 1, so the same operations run
    # up to the stacking: round-off only (a few ulp of gamma^2 ~ k0^2)
    np.testing.assert_allclose(b.gamma[..., 0], a.gamma[..., 0], rtol=1e-14, atol=0)
    np.testing.assert_allclose(b.gamma[..., 1], a.gamma[..., 0], rtol=1e-14, atol=0)


def test_a_per_element_field_on_the_half_space_names_the_uniform_field(mesh):
    # one value per element is not one medium: the text points to the uniform
    # field, the form that differentiates
    field = gfem.MaterialField(eps_r=np.ones(len(mesh.elements("air"))))
    with pytest.raises(
        NotImplementedError,
        match=r"FloquetPort 'R' on surface 'z_max': region 'air' behind it has a "
        r"MaterialField with one value per element\. In this version of gfem a "
        r"Floquet port needs one homogeneous isotropic medium behind its "
        r"face; to differentiate with respect to that medium, assign "
        r"gfem\.MaterialField\.uniform\(region, material\), or a MaterialField "
        r"with one value of eps_r and mu_r\.",
    ):
        _model(mesh, materials={**MATERIALS, "air": field})


def test_a_floquet_surface_takes_only_floquet_ports_each_its_own_order(mesh):
    with pytest.raises(ValueError, match="more than one electromagnetic boundary"):
        _model(
            mesh,
            boundaries=[*_pairs("x", "y"), gfem.Absorbing("z_max")],
            ports=_ports(),
        )
    with pytest.raises(ValueError, match="more than one electromagnetic boundary"):
        _model(
            mesh,
            ports=[*_ports(), gfem.WavePort("w", "z_max")],
        )
    with pytest.raises(
        ValueError,
        match=r"FloquetPorts 'R' and 'R2' on surface 'z_max' both request order "
        r"\(0, 0\) in TE; give each Floquet port on a surface a different \(order, "
        r"polarization\)\.",
    ):
        _model(
            mesh,
            ports=[*_ports(), gfem.FloquetPort("R2", "z_max", polarization="TE")],
        )
    model = _model(
        mesh,
        ports=[
            *_ports(),
            gfem.FloquetPort("R_TM", "z_max", polarization="TM"),
            gfem.FloquetPort("R1", "z_max", order=(1, 0), polarization="TE"),
        ],
    )
    assert model.port_names == ("R", "T", "R_TM", "R1")


# --- options and codec ------------------------------------------------------------


def test_the_order_tolerance_option():
    assert gfem.SolverOptions().floquet_order_tolerance == 1e-4
    with pytest.raises(ValueError, match="floquet_order_tolerance must be in"):
        gfem.SolverOptions(floquet_order_tolerance=0.0)


def test_floquet_ports_round_trip_through_a_job_file(model, tmp_path):
    ports = (
        *model.ports,
        gfem.FloquetPort("R1", "z_max", order=(1, -2), polarization="TM", offset=2e-7),
    )
    model = model.replace(ports=ports)
    options = gfem.SolverOptions(floquet_order_tolerance=1e-3)
    path = gfem.Job(model, gfem.Driven(F0), options).to_json(tmp_path / "job.json")
    back = gfem.Job.from_json(path)
    assert back.model.ports == ports
    assert back.model.ports[2].order == (1, -2)
    assert back.options == options


def test_the_warning_classes_are_exported():
    for name in (
        "UnrequestedOrderWarning",
        "ObliqueAbsorberWarning",
        "FloquetOrderCapWarning",
    ):
        assert issubclass(getattr(gfem, name), UserWarning)
        assert name in gfem.__all__
    assert "FloquetPort" in gfem.__all__


# --- layers beyond a face --------------------------------------------------------


def _layered(mesh, half_space, film):
    """The cell with ``film`` over ``half_space`` beyond z_min, 0.1 um of face layer."""
    stack = gfem.Background(
        [half_space, film, MATERIALS["sub"]],
        interfaces=-np.array([0.1 + 0.15, 0.1]) * UM,
    )
    return _model(mesh).replace(background=stack)


def test_propagating_orders_are_those_of_the_half_space_medium(mesh):
    dense = _layered(mesh, gfem.Material(eps_r=9.0), gfem.Material(eps_r=4.0))
    # kappa = m / 1.2 k0 < 3 for |m| <= 3 in the eps 9 half-space medium, but
    # < 1.5 (eps 2.25) only for |m| <= 1 in the face's own
    assert {m for m, _ in dense.propagating_orders("z_min", F0)} == {
        -3,
        -2,
        -1,
        0,
        1,
        2,
        3,
    }
    assert {m for m, _ in _model(mesh).propagating_orders("z_min", F0)} == {-1, 0, 1}


def test_an_order_guided_in_a_layer_is_modelled_but_does_not_propagate(mesh):
    guide = _layered(mesh, gfem.Material(), gfem.Material(eps_r=5.76))
    face = fl.floquet_face(guide, "z_min", "lead")
    truncation = fl.modelled_orders(
        face, np.array([F0]), None, tolerance=1e-4, cap=face.cap(2)
    )
    # kappa = 2 / 1.2 k0 = 1.67 k0 lies between the face's n = 1.5 and the
    # guide's 2.4
    assert {(-2, 0), (2, 0)} <= set(truncation.orders)
    assert not {(-2, 0), (2, 0)} & set(guide.propagating_orders("z_min", F0))


def test_a_face_without_layers_has_a_truncation_weight_of_one(mesh):
    face = fl.floquet_face(_model(mesh), "z_min", "lead")
    truncation = fl.modelled_orders(
        face, np.array([F0]), None, tolerance=1e-4, cap=face.cap(2)
    )
    assert truncation.weight == 1.0
