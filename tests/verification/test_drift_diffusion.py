"""Drift-diffusion on strip PN junctions: the ohmic DC solve, its closed forms.

The strip is the slab of a one-dimensional junction, one element across. The
first group runs a 1e17/1e17 cm^-3 junction, 2 um per side, graded from 2.5 nm
at the junction to 50 nm: its terminal currents and contact charges satisfy two
exact identities of the discretization (the contacts' weights partition unity;
the Poisson stiffness rows sum to zero), and its vertex values at the contacts
are the closed forms of an ohmic contact. The closed-form group checks the
built-in potential, the depletion capacitance, the long-base diode and current
conservation on 1 nm high strips; then come the Debye-length warning, the job
file and the refusals.
"""

import dataclasses
import re
import warnings

import jax
import numpy as np
import pytest
import scipy.constants as sc
import semiconductor_cases as sc_cases

import gfem
from gfem._engine import drift_diffusion as dd

DENSITY = 1e23  # 1e17 cm^-3 in m^-3
SILICON = gfem.materials.silicon_static()
BIAS = [0.0, 0.6, -2.0]
VT = sc.k * 300.0 / sc.e
NI = SILICON.intrinsic_carrier_density


def _model(path, regions, nodes, *, boundaries=None, width=0.05, material=SILICON):
    sc_cases.write_strip(path, nodes, regions, width=width)
    mesh = gfem.Mesh.from_gmsh_cross_section(str(path), "um")
    return gfem.Model(
        mesh,
        materials={name: material for name, _, _ in regions},
        boundaries=boundaries or [gfem.Ohmic(name) for name in sc_cases.CONTACTS],
    )


def _doping(*, p="p", n="n", p_density=DENSITY, n_density=DENSITY):
    return [
        gfem.Doping.uniform(p, dopant="acceptor", density=p_density),
        gfem.Doping.uniform(n, dopant="donor", density=n_density),
    ]


@pytest.fixture(scope="module")
def junction(tmp_path_factory):
    path = tmp_path_factory.mktemp("pn") / "pn.msh"
    nodes = sc_cases.graded([0.0], fine=0.0025, coarse=0.05, ratio=1.3, lo=-2.0, hi=2.0)
    model = _model(path, [("p", -2, 0), ("n", 0, 2)], nodes)
    # 50 nm high, every diagonal is at least 50 nm: coarser than 1.5 Debye
    # lengths (12.9 nm at 1e17) where the junction depletes.
    with pytest.warns(gfem.UnresolvedDebyeLengthWarning):
        result = gfem.solve(model, gfem.DriftDiffusion(_doping(), bias={"anode": BIAS}))
    return model, result


def _points(model, x, fraction=0.5):
    """Points at ``x`` (m) just above the bottom edge, mid-thickness."""
    mesh = model.mesh
    width = float(np.ptp(np.asarray(mesh.nodes)[:, 1]))
    return np.array([[xi, 1e-6 * width, fraction * mesh.section_thickness] for xi in x])


def test_bias_table_covers_every_contact(junction):
    _, result = junction
    assert result.contacts == ("anode", "cathode")
    assert result.bias.shape == (3, 2)
    np.testing.assert_array_equal(np.asarray(result.bias)[:, 0], BIAS)
    np.testing.assert_array_equal(np.asarray(result.bias)[:, 1], 0.0)
    for name in ("capacitance", "conductance", "admittance"):
        assert getattr(result, name) is None


def test_the_terminal_currents_sum_to_zero_and_follow_the_diode(junction):
    _, result = junction
    current = np.asarray(result.current)
    # The two contacts' weights are 1 - w and w, so both sums hold the same
    # edge fluxes; the sum is round-off of one addition per edge, about
    # 1e-16 relative to the largest term, far below the 1e-10 asked.
    assert abs(current.sum(1)).max() <= 1e-10 * abs(current).max()
    # Forward current enters at the anode, and the reverse one is its
    # saturation, many decades smaller.
    assert current[1, 0] > 0 > current[1, 1]
    assert abs(current[2, 0]) < 1e-6 * current[1, 0]
    assert abs(current[0]).max() < 1e-12 * current[1, 0]
    np.testing.assert_allclose(
        np.asarray(result.current_per_length) * result._thickness, current, rtol=1e-15
    )


def test_the_contact_charges_balance_the_device_charge(junction):
    model, result = junction
    mesh = model.mesh
    n = len(mesh.imported_nodes) // 2
    nodes = np.asarray(mesh.nodes)
    tris = np.asarray(mesh.triangles)[mesh.elements("front")]
    x, y = nodes[:n, 0], nodes[:n, 1]
    a = np.stack([x[tris[:, 1]] - x[tris[:, 0]], y[tris[:, 1]] - y[tris[:, 0]]], 1)
    b = np.stack([x[tris[:, 2]] - x[tris[:, 0]], y[tris[:, 2]] - y[tris[:, 0]]], 1)
    area = abs(a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]) / 2
    centroid = nodes[:n][tris].mean(1)
    centroid[:, 2] = mesh.section_thickness / 2
    # The strip is one element across and the state does not vary across
    # it: read each vertex's value at its x, half way up the strip.
    height = float(np.ptp(y))
    vertex = np.stack(
        [x, np.full(n, y.min() + height / 2), np.full(n, mesh.section_thickness / 2)], 1
    )
    scale = 0.0
    for k in range(3):
        rho_nodes = np.asarray(result.holes(k).at(vertex)) - np.asarray(
            result.electrons(k).at(vertex)
        )
        c_tri = np.asarray(result.doping.at(centroid))
        charge = (
            sc.e
            * mesh.section_thickness
            * np.sum(area[:, None] / 3 * (rho_nodes[tris] + c_tri[:, None]))
        )
        q_total = np.asarray(result.charge)[k].sum()
        magnitude = (
            sc.e
            * mesh.section_thickness
            * np.sum(area[:, None] / 3 * np.abs(rho_nodes[tris] + c_tri[:, None]))
        )
        scale = max(scale, magnitude)
        # The free vertices' Poisson residuals vanish at the converged state
        # (update below 1e-10 V_T, quadratically convergent, so the residual
        # is far smaller), and the stiffness rows sum to zero: the contact
        # reactions are minus the lumped charge. The ohmic contacts sit in
        # neutral regions, so their charges are round-off (1e-33 C against
        # 6e-21 C of depletion charge) and cannot scale the bound: it is
        # relative to the lumped |charge| sum instead. Round-off of the sum
        # is about 1e-16 of it, and the free residuals' 1e-15 times the
        # stiffness (some 360 times the depletion charge) give 1e-13 at
        # worst; measured 2e-14, so 1e-12 keeps a margin of 50.
        assert abs(q_total + charge) <= 1e-12 * magnitude
    assert scale > 0


def test_ohmic_contacts_hold_their_closed_form_densities(junction):
    model, result = junction
    anode, cathode = _points(model, [-2e-6, 2e-6])
    # N_A = 1e23: p = N_A/2 + sqrt(N_A^2/4 + ni^2), n = ni^2 / p.
    major = DENSITY / 2 + np.sqrt(DENSITY**2 / 4 + NI**2)
    minor = NI**2 / major
    for k in range(3):
        n, p = result.electrons(k), result.holes(k)
        # Both sides evaluate exp(asinh(.)) of the same argument as the
        # Dirichlet value; the relative error is a few ulp of the exponent,
        # about 1e-14, so rtol 1e-12 holds with margin.
        np.testing.assert_allclose(n.at(anode[None]), minor, rtol=1e-12)
        np.testing.assert_allclose(p.at(anode[None]), major, rtol=1e-12)
        np.testing.assert_allclose(n.at(cathode[None]), major, rtol=1e-12)
        np.testing.assert_allclose(p.at(cathode[None]), minor, rtol=1e-12)


def test_the_potential_is_the_same_on_both_faces(junction):
    model, result = junction
    thickness = model.mesh.section_thickness
    xs = np.linspace(-2e-6, 2e-6, 9)
    for k in range(3):
        field = result.potential(k)
        front = field.at(_points(model, xs, 0.0))
        back = field.at(_points(model, xs, 1.0))
        # Both faces' dofs are filled from the same vertex value, so the
        # evaluations differ only by the point's z, to which the P1 interpolant
        # is blind in this prism.
        np.testing.assert_allclose(front, back, rtol=0, atol=1e-12)
    assert thickness > 0


def test_the_doping_field_is_the_net_doping(junction):
    model, result = junction
    xs = np.array([-1.5e-6, -0.5e-6, 0.5e-6, 1.5e-6])
    np.testing.assert_array_equal(
        result.doping.at(_points(model, xs)), [-DENSITY, -DENSITY, DENSITY, DENSITY]
    )


def test_the_quasi_fermi_potentials_vanish_at_equilibrium(junction):
    _, result = junction
    phi_n, phi_p = result.quasi_fermi(0)
    # Equilibrium converges to an update of 1e-10 V_T, so the state is at
    # its closed form within a few 1e-11 V_T (1e-12 V).
    assert float(np.abs(np.asarray(phi_n.coefficients)).max()) <= 1e-12
    assert float(np.abs(np.asarray(phi_p.coefficients)).max()) <= 1e-12


def test_the_xarray_dataset_holds_the_terminal_values(junction):
    pytest.importorskip("xarray")
    _, result = junction
    data = result.to_xarray()
    for name in (
        "bias",
        "current",
        "current_per_length",
        "charge",
        "charge_per_length",
    ):
        assert data[name].shape == (3, 2)
    np.testing.assert_array_equal(data["current"].values, np.asarray(result.current))
    assert list(data["contact"].values) == ["anode", "cathode"]


def test_a_point_outside_the_bias_table_raises(junction):
    _, result = junction
    with pytest.raises(ValueError, match="3 bias points"):
        result.potential(3)


def test_an_undoped_region_solves_as_intrinsic(tmp_path):
    nodes = sc_cases.graded([-0.3, 0.3], fine=0.05, coarse=0.2, ratio=1.4, lo=-1, hi=1)
    model = _model(
        tmp_path / "pin.msh",
        [("p", -1, -0.3), ("i", -0.3, 0.3), ("n", 0.3, 1)],
        nodes,
    )
    with pytest.warns(gfem.UnresolvedDebyeLengthWarning):  # 50 nm at 1e17
        result = gfem.solve(
            model, gfem.DriftDiffusion(_doping(), bias={"anode": [0.0, 0.3]})
        )
    middle = _points(model, [0.0])
    # The intrinsic region between 1e17 sides is depleted at equilibrium, and
    # forward bias raises the carriers there; the doping there is exactly 0.
    assert float(result.doping.at(middle)[0]) == 0.0
    assert np.all(np.isfinite(np.asarray(result.potential(1).coefficients)))
    assert np.asarray(result.current)[1, 0] > 0


# --- closed forms -----------------------------------------------------------------

#: The height (um) of the closed-form strips: 1 nm, so a triangle's longest
#: edge is its cell's width and the Debye-length check sees the cells.
THIN = 0.001
EPS = 11.7 * sc.epsilon_0
JUNCTION = [("p", -2, 0), ("n", 0, 2)]


def _resolved(model, problem):
    """``problem`` solved on ``model``, which must resolve its Debye lengths."""
    with warnings.catch_warnings():
        warnings.simplefilter("error", gfem.UnresolvedDebyeLengthWarning)
        return gfem.solve(model, problem)


def _triangles(model):
    """The section's vertices ``(n, 3)``, front triangles and their areas (m^2)."""
    mesh = model.mesh
    n = len(mesh.imported_nodes) // 2
    nodes = np.asarray(mesh.nodes)[:n]
    tris = np.asarray(mesh.triangles)[mesh.elements("front")]
    a = nodes[tris[:, 1]] - nodes[tris[:, 0]]
    b = nodes[tris[:, 2]] - nodes[tris[:, 0]]
    return nodes, tris, abs(a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]) / 2


def _mid(model, x):
    """Points at ``x`` (m) half way up the strip, mid-thickness."""
    y = np.asarray(model.mesh.nodes)[:, 1]
    middle = y.min() + np.ptp(y) / 2
    thickness = model.mesh.section_thickness
    return np.array([[xi, middle, thickness / 2] for xi in x])


def _area(model):
    """The strip's cross-section normal to x (m^2): height times thickness."""
    return THIN * 1e-6 * model.mesh.section_thickness


@pytest.fixture(scope="module")
def thin(tmp_path_factory):
    """2 um per side, 2.5 nm at the junction grown by 1.1 to 50 nm, 1 nm high.

    The growth of 1.1 keeps every depleted cell within 1.5 Debye lengths at
    equilibrium and forward bias (1.15 leaves one cell at 1.58).
    """
    nodes = sc_cases.graded([0.0], fine=0.0025, coarse=0.05, ratio=1.1, lo=-2, hi=2)
    path = tmp_path_factory.mktemp("thin") / "thin.msh"
    return _model(path, JUNCTION, nodes, width=THIN)


# Tests 1 and 6 compile the element functions for their mesh (about 2.5 s) and
# solve, so they belong to this tier and not to the unit tier.


def test_the_equilibrium_holds_the_built_in_potential(thin):
    na, nd = DENSITY, 10 * DENSITY
    result = _resolved(thin, gfem.DriftDiffusion(_doping(n_density=nd)))
    # 1.5 um from the junction is over 100 Debye lengths (12.9 nm at 1e17)
    # beyond the depletion edge, where neutrality holds to e^{-100}. The
    # discrete neutral potential is V_T asinh(C/2n_i), which differs from the
    # log form by (n_i/N)^2 = 1e-14; Newton stops at an update of 1e-10 V_T
    # (3e-12 V). Measured 4e-14 V.
    psi = np.asarray(result.potential(0).at(_mid(thin, [-1.5e-6, 1.5e-6])))
    built_in = VT * np.log(na * nd / NI**2)
    assert abs(psi[1] - psi[0] - built_in) <= 1e-9
    # The equilibrium solve ends with one coupled Newton step at 0 V. Its
    # exact answer is \phi = 0, but it starts from the continuity residuals at
    # \phi = 0, which are the round-off of edge fluxes that cancel in pairs
    # (each as large as the drift or the diffusion current, n_i e^{\psi/V_T}
    # with \psi/V_T up to 20). Measured |\phi| = 1.5e-13 V; 1e-11 V keeps a
    # margin of 65 for another platform's factorization order.
    for phi in result.quasi_fermi(0):
        assert np.abs(np.asarray(phi.coefficients)).max() <= 1e-11
    # np / n_i^2 = e^{(\phi_p - \phi_n)/V_T}: its deviation is at most
    # 2e-11 V / V_T = 8e-10 plus the exponentials' round-off (\epsilon times
    # |\psi|/V_T, 1e-14). Measured 6e-12.
    n = np.asarray(result.electrons(0).coefficients)
    p = np.asarray(result.holes(0).coefficients)
    np.testing.assert_allclose(n * p / NI**2, 1.0, rtol=1e-9, atol=0)


def test_the_forward_current_is_conserved_along_the_strip(thin):
    result = _resolved(thin, gfem.DriftDiffusion(_doping(), bias={"anode": [0.6]}))
    current = np.asarray(result.current)[0]
    # The contacts' weights are 1 - w and w: both sums hold the same edge
    # fluxes, so the sum is round-off of one addition per edge (1e-16).
    assert abs(current.sum()) <= 1e-7 * abs(current).max()
    nodes = sc_cases.graded([0.0], fine=0.0025, coarse=0.05, ratio=1.1, lo=-2, hi=2)
    cells = 0.5 * (nodes[1:] + nodes[:-1])
    # A graded strip is not exactly one-dimensional: a vertex's lumped area is
    # (h_{i-1} + 2 h_i)/6 times the height on the bottom row and
    # (2 h_{i-1} + h_i)/6 on the top one, so where the space charge is large
    # the two rows differ and the per-triangle current density varies by 1e-4
    # around the junction. Away from it (|x| >= 0.3 um, over 20 Debye lengths
    # beyond the 0.06 um depletion edge) it is constant to 1.6e-8 (measured),
    # well inside the 1e-6 asked; the strip's integral is the terminal current.
    far = np.abs(cells) >= 0.3
    jx = np.asarray(result.current_density(0)[0].at(_mid(thin, 1e-6 * cells[far])))
    assert np.ptp(jx) <= 1e-6 * abs(jx.mean())
    assert abs(jx.mean() * _area(thin) / current[0] - 1) <= 1e-6


def _fine_over(lo, hi, *, fine, coarse, ratio, end):
    """Nodes (um): ``fine`` over ``[lo, hi]``, growing by ``ratio`` to ``coarse``."""
    outer = sc_cases.graded(
        [lo, hi], fine=fine, coarse=coarse, ratio=ratio, lo=-end, hi=end
    )
    inner = np.linspace(lo, hi, round((hi - lo) / fine) + 1)
    return np.union1d(outer[(outer < lo) | (outer > hi)], inner)


#: The C-V strip: 2.5 nm over the depletion region of both junctions at -4 V
#: (0.18 um per side at 1e17/1e17; 0.23 um p side and 0.05 um n side at
#: 1e17/5e17), grown by 1.15 to 50 nm, out to 1 um per side (over 50 Debye
#: lengths beyond the depletion edge, where the space charge has vanished).
CV_NODES = _fine_over(-0.25, 0.2, fine=0.0025, coarse=0.05, ratio=1.15, end=1.0)
CV_VOLTAGES = (0.0, -1.0, -2.0, -4.0)
#: The central-difference step (V): its truncation, (dV)^2 C''/(6C) with
#: C \propto (V_{bi} - V - 2V_T)^{-1/2}, is 5e-7 at 0 V and smaller beyond;
#: its round-off is the Newton tolerance (1e-10 V_T on \psi) over 2 mV, 1e-9.
CV_STEP = 1e-3


@pytest.fixture(scope="module")
def cv_strip(tmp_path_factory):
    path = tmp_path_factory.mktemp("cv") / "cv.msh"
    return _model(path, JUNCTION, CV_NODES, width=THIN)


@pytest.fixture(scope="module", params=[DENSITY, 5 * DENSITY], ids=["1e17", "5e17"])
def cv(request, cv_strip):
    bias = [v + s * CV_STEP for v in CV_VOLTAGES for s in (-1, 1)]
    problem = gfem.DriftDiffusion(
        _doping(n_density=request.param), bias={"anode": bias}
    )
    # the mesh resolves the depletion region at the most reverse bias
    return request.param, _resolved(cv_strip, problem)


def _n_side_charge(model, result, k):
    """The space charge (C) of the n side at bias point ``k``."""
    nodes, tris, area = _triangles(model)
    centroid = nodes[tris].mean(1)
    centroid[:, 2] = model.mesh.section_thickness / 2
    n_side = centroid[:, 0] > 0
    vertex = _mid(model, nodes[:, 0])
    rho = np.asarray(result.holes(k).at(vertex)) - np.asarray(
        result.electrons(k).at(vertex)
    )
    c = np.asarray(result.doping.at(centroid))
    lumped = area[:, None] / 3 * (rho[tris] + c[:, None])
    return sc.e * model.mesh.section_thickness * lumped[n_side].sum()


def test_the_depletion_capacitance_follows_the_abrupt_junction(cv_strip, cv):
    nd, result = cv
    na = DENSITY
    # The contacts are ohmic and sit in neutral regions, so their Poisson
    # reactions are round-off: the junction's charge is the n side's space
    # charge, which the p side mirrors.
    n_eff = na * nd / (na + nd)
    built_in = VT * np.log(na * nd / NI**2)
    for i, v in enumerate(CV_VOLTAGES):
        dq = _n_side_charge(cv_strip, result, 2 * i + 1) - _n_side_charge(
            cv_strip, result, 2 * i
        )
        c = abs(dq) / (2 * CV_STEP) / _area(cv_strip)
        closed = np.sqrt(sc.e * EPS * n_eff / (2 * (built_in - v - 2 * VT)))
        # The closed form's error (depletion approximation with the 2 V_T
        # majority-tail correction) dominates: measured 5e-5 at 1e17/1e17 and
        # 7e-5 at 1e17/5e17 from -1 V. At 0 V on 1e17/5e17 the n-side depletion
        # is only 3.3 Debye lengths wide and the correction misses by 2.4e-3,
        # the same on a 1.25 nm mesh: that point is checked against the
        # closed form's own error, 5e-3.
        rtol = 5e-3 if (nd != na and v == 0.0) else 5e-4
        assert abs(c / closed - 1) <= rtol, (v, c, closed)


def test_coarse_quasi_neutral_elements_do_not_count_as_unresolved(cv):
    # The C-V strip's 50 nm cells are 3.9 Debye lengths at 1e17, yet its
    # solve does not warn (the fixture turns the warning into an error):
    # they lie in the neutral regions, where the potential does not bend.
    debye = np.sqrt(EPS * VT / (sc.e * DENSITY))
    assert np.diff(CV_NODES).max() * 1e-6 > 3 * debye
    assert cv[1].current.shape == (2 * len(CV_VOLTAGES), 2)


#: The long-base diode: 200 um per side, so the bases are 2 and 3.7 diffusion
#: lengths long, and the trap 0.5 V above the intrinsic level.
LONG_SIDE = 200.0
LIFETIME = 1e-7
TRAP = 0.5


def _long_base_nodes():
    """5 nm within 0.15 um of the junction, then grown by 1.2 to 3 um.

    252 cells: the 0.13 um depletion region at -2 V is within 0.15 um, and
    5 nm is 0.4 Debye lengths. Against 440 cells (2.5 nm, grown by 1.1 to
    2 um) the current moves by about 1e-4.
    """
    half, h = [0.0], 0.005
    while half[-1] < LONG_SIDE:
        half.append(min(half[-1] + h, LONG_SIDE))
        if half[-1] > 0.15:
            h = min(h * 1.2, 3.0)
    half = np.array(half)
    return np.concatenate([-half[::-1], half[1:]])


@pytest.fixture(scope="module")
def long_base(tmp_path_factory):
    material = dataclasses.replace(
        gfem.materials.silicon_static(lifetimes=(LIFETIME, LIFETIME)),
        mobility=gfem.Mobility.constant(0.14, 0.045),
        electron_auger_coefficient=None,
        hole_auger_coefficient=None,
        trap_level=TRAP,
    )
    path = tmp_path_factory.mktemp("long") / "long.msh"
    regions = [("p", -LONG_SIDE, 0), ("n", 0, LONG_SIDE)]
    return _model(path, regions, _long_base_nodes(), width=THIN, material=material)


def _shockley(v):
    """The long-base diode's current density (A/m^2) at ``v`` (V)."""
    # Shockley-Read-Hall at low injection in a base doped N:
    # R = N\Delta/(\tau (N + n_1 + p_1)), so both sides have
    # \tau_\mathrm{eff} = \tau (1 + (n_1 + p_1)/N) with n_1 = n_i e^{E_t/V_T}
    # and p_1 = n_i e^{-E_t/V_T}.
    n1, p1 = NI * np.exp(TRAP / VT), NI * np.exp(-TRAP / VT)
    tau = LIFETIME * (1 + (n1 + p1) / DENSITY)
    diffusivity = np.array([0.14, 0.045]) * VT
    length = np.sqrt(diffusivity * tau)
    built_in = VT * np.log(DENSITY**2 / NI**2)
    depletion = np.sqrt(4 * EPS / (sc.e * DENSITY) * (built_in - v - 2 * VT))
    base = LONG_SIDE * 1e-6 - depletion / 2  # each neutral base
    saturation = (
        sc.e * NI**2 / DENSITY * np.sum(diffusivity / length / np.tanh(base / length))
    )
    return saturation * np.expm1(v / VT)


# The forward and reverse halves solve apart, so each stays a few seconds.
@pytest.mark.parametrize(
    "voltages", [[0.2, 0.3, 0.4, 0.5, 0.6], [-0.5, -2.0]], ids=["forward", "reverse"]
)
def test_the_long_base_diode_follows_the_shockley_closed_form(long_base, voltages):
    problem = gfem.DriftDiffusion(_doping(), bias={"anode": voltages})
    result = _resolved(long_base, problem)
    current = np.asarray(result.current)[:, 0] / _area(long_base)
    for k, v in enumerate(voltages):
        closed = _shockley(v)
        # The closed form leaves out the depletion region's recombination and
        # generation (about 1e-3 of the diffusion current) and the minority
        # carriers' drift in the bases: measured 1e-3 forward, 1.4e-3 at
        # -0.5 V and 2e-3 at -2 V (1.9e-3 on 440 cells); 5e-3 keeps a margin
        # of 2.5.
        assert abs(current[k] / closed - 1) <= 5e-3, (v, current[k], closed)


# --- the Debye-length warning -------------------------------------------------------


def _debye_warnings(model, problem):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        gfem.solve(model, problem)
    return [
        str(w.message)
        for w in caught
        if issubclass(w.category, gfem.UnresolvedDebyeLengthWarning)
    ]


def test_a_uniform_20_nm_strip_warns_once_for_its_depletion_region(tmp_path):
    nodes = np.linspace(-2.0, 2.0, 201)
    model = _model(tmp_path / "u20.msh", JUNCTION, nodes, width=THIN)
    problem = gfem.DriftDiffusion(_doping(), bias={"anode": [0.0, -4.0]})
    (message,) = _debye_warnings(model, problem)
    ratio = float(re.search(r"longest edge ([0-9.]+) times", message).group(1))
    # 20 nm cells against L_D = 12.9 nm at 1e17
    assert ratio > 1.5
    assert "Refine the mesh" in message
    # Only the depleted cells count: the depletion region at -4 V spans
    # 0.18 um per side, so at most the triangles within 0.25 um (50 of 400).
    count = int(re.match(r"(\d+) elements", message).group(1))
    assert 0 < count <= 2 * np.count_nonzero(np.abs(nodes[:-1] + 0.01) < 0.25)


def _p_plus(window_start):
    """1e17 cm^-3 p doping with a 1e19 cm^-3 edge about 100 nm wide."""
    return [
        gfem.Doping.uniform("p", dopant="acceptor", density=DENSITY),
        gfem.Doping.diffusion(
            "p",
            dopant="acceptor",
            surface_density=100 * DENSITY,
            diffusion_length=1.0,
            surface=THIN * 1e-6,
            window=(window_start, None),
            lateral_straggle=30e-9,
        ),
    ]


@pytest.mark.parametrize(
    ("nodes", "warns"),
    [
        # 5 nm over the transition (L_D is 1.3 nm at 1e19, but the space
        # charge sits where the doping falls towards 1e17)
        (np.unique(np.r_[0:0.3:0.1, 0.3:0.7:0.005, 0.7:1.01:0.1].round(9)), False),
        (np.linspace(0, 1, 26), True),  # 40 nm everywhere
    ],
    ids=["resolved", "coarse"],
)
def test_a_graded_p_plus_transition_warns_only_when_coarse(tmp_path, nodes, warns):
    model = _model(
        tmp_path / "pp.msh",
        [("p", 0, 1)],
        nodes,
        width=THIN,
        boundaries=[gfem.Ohmic("anode")],
    )
    problem = gfem.DriftDiffusion(_p_plus(0.5e-6))
    assert len(_debye_warnings(model, problem)) == int(warns)


# --- the job file -------------------------------------------------------------------


def test_a_drift_diffusion_job_round_trips_its_problem_and_result(thin, tmp_path):
    problem = gfem.DriftDiffusion(_doping(), bias={"anode": [0.0, 0.3]})
    job = gfem.Job.from_json(gfem.Job(thin, problem).to_json(tmp_path / "job.json"))
    assert job.problem.doping == problem.doping
    assert job.problem.bias == problem.bias
    result = job.run(out=tmp_path / "out")
    loaded = gfem.load_result(tmp_path / "out")
    assert type(loaded) is gfem.DriftDiffusionResult
    assert repr(loaded) == repr(result)
    ours = jax.tree_util.tree_flatten_with_path(result)[0]
    theirs = jax.tree_util.tree_flatten_with_path(loaded)[0]
    assert [p for p, _ in ours] == [p for p, _ in theirs]
    for (path, a), (_, b) in zip(ours, theirs, strict=True):
        np.testing.assert_array_equal(np.asarray(a), np.asarray(b), err_msg=str(path))
    assert loaded.contacts == result.contacts


def test_a_function_doping_has_no_job_file_form(thin, tmp_path):
    doping = [
        gfem.Doping.function("p", lambda x: DENSITY + 0 * x[:, 0], dopant="acceptor"),
        gfem.Doping.uniform("n", dopant="donor", density=DENSITY),
    ]
    job = gfem.Job(thin, gfem.DriftDiffusion(doping))
    with pytest.raises(
        ValueError, match=r"Doping\.uniform, Doping\.implant or Doping\.diffusion"
    ):
        job.to_json(tmp_path / "job.json")


# --- refusals ---------------------------------------------------------------------


@pytest.fixture(scope="module")
def tiny(tmp_path_factory):
    path = tmp_path_factory.mktemp("tiny") / "tiny.msh"
    nodes = sc_cases.graded([0.0], fine=0.2, coarse=0.5, ratio=1.5, lo=-1, hi=1)
    return _model(path, [("p", -1, 0), ("n", 0, 1)], nodes)


def _solve(model, doping=None, bias=None, **kwargs):
    problem = gfem.DriftDiffusion(
        _doping() if doping is None else doping,
        bias={"anode": [0.0]} if bias is None else bias,
    )
    return gfem.solve(model, problem, **kwargs)


def test_a_bias_key_that_is_no_contact_raises(tiny):
    with pytest.raises(ValueError, match="'gate'"):
        _solve(tiny, bias={"gate": [0.0]})


def test_a_doping_region_outside_the_carriers_raises(tmp_path):
    nodes = sc_cases.graded([0.0], fine=0.2, coarse=0.5, ratio=1.5, lo=-1, hi=1)
    sc_cases.write_strip(tmp_path / "s.msh", nodes, [("p", -1, 0), ("n", 0, 1)])
    mesh = gfem.Mesh.from_gmsh_cross_section(str(tmp_path / "s.msh"), "um")
    model = gfem.Model(
        mesh,
        materials={"p": SILICON, "n": gfem.Material(eps_r=3.9)},
        boundaries=[gfem.Ohmic("anode")],
        excluded={"semiconductor": ("n",)},
    )
    with pytest.raises(ValueError, match="'n'"):
        _solve(model, bias={"anode": [0.0]})


def test_a_model_without_contacts_raises(tiny):
    bare = gfem.Model(tiny.mesh, materials=tiny.materials)
    with pytest.raises(ValueError, match="contact"):
        _solve(bare, bias={})


def test_missing_material_properties_are_listed_together(tiny):
    bare = gfem.Model(
        tiny.mesh,
        materials={"p": gfem.Material(eps_r=11.7), "n": SILICON},
        boundaries=list(tiny.boundaries),
    )
    with pytest.raises(gfem.MissingMaterialPropertyError) as caught:
        _solve(bare)
    text = str(caught.value)
    assert "intrinsic_carrier_density" in text
    assert "mobility" in text


def test_one_lifetime_alone_raises(tiny):
    one = gfem.Material(
        eps_r=11.7,
        intrinsic_carrier_density=NI,
        mobility=gfem.Mobility.constant(0.14, 0.045),
        electron_lifetime=1e-6,
    )
    model = gfem.Model(
        tiny.mesh,
        materials={"p": one, "n": one},
        boundaries=list(tiny.boundaries),
    )
    with pytest.raises(ValueError, match="hole_lifetime"):
        _solve(model)


def test_schottky_and_gate_contacts_are_named_as_unsolved(tmp_path):
    nodes = sc_cases.graded([0.0], fine=0.2, coarse=0.5, ratio=1.5, lo=-1, hi=1)
    sc_cases.write_strip(tmp_path / "s.msh", nodes, [("p", -1, 0), ("ox", 0, 1)])
    mesh = gfem.Mesh.from_gmsh_cross_section(str(tmp_path / "s.msh"), "um")
    oxide = gfem.Material(eps_r=3.9)
    kinds = {
        "Schottky": ([gfem.Ohmic("anode"), gfem.Schottky("cathode", barrier=0.7)], ()),
        "Gate": (
            [gfem.Ohmic("anode"), gfem.Gate("cathode", work_function=4.1)],
            ("ox",),
        ),
    }
    for name, (boundaries, excluded) in kinds.items():
        model = gfem.Model(
            mesh,
            materials={"p": SILICON, "ox": oxide},
            boundaries=boundaries,
            excluded={"semiconductor": excluded},
        )
        problem = gfem.DriftDiffusion(
            [gfem.Doping.uniform("p", dopant="acceptor", density=DENSITY)],
            bias={"anode": [0.0]},
        )
        with pytest.raises(NotImplementedError, match=name):
            gfem.solve(model, problem)


def test_a_linear_solver_other_than_direct_raises(tiny):
    options = gfem.SolverOptions(linear_solver="pmg_gmres")
    with pytest.raises(ValueError, match="linear_solver"):
        _solve(tiny, options=options)


def test_a_periodic_pair_raises(tmp_path):
    import periodic_cases as pc

    cell = pc.c1_mesh(tmp_path, cells=(4, 1, 1))
    model = gfem.Model(
        cell,
        materials={"cell": SILICON},
        boundaries=[gfem.Periodic(("x_min", "x_max")), gfem.Ohmic("z_min")],
    )
    problem = gfem.DriftDiffusion(
        [gfem.Doping.uniform("cell", dopant="donor", density=DENSITY)],
        bias={"z_min": [0.0]},
    )
    with pytest.raises(NotImplementedError, match="periodic"):
        gfem.solve(model, problem)


def test_a_mesh_that_is_no_cross_section_raises(tmp_path):
    import structured_meshes as sm

    edges = (np.array([0.0, 1.0, 2.0]),) * 3

    def surface(c):
        return (
            "anode" if abs(c[0]) < 1e-9 else ("cathode" if abs(c[0] - 2) < 1e-9 else "")
        )

    mesh = gfem.Mesh.from_gmsh(
        sm.write_msh22(
            tmp_path / "box.msh", sm.structured(edges, lambda _c: "p", surface)
        )
    )
    model = gfem.Model(
        mesh,
        materials={"p": SILICON},
        boundaries=[gfem.Ohmic("anode"), gfem.Ohmic("cathode")],
    )
    problem = gfem.DriftDiffusion(
        [gfem.Doping.uniform("p", dopant="donor", density=DENSITY)],
        bias={"anode": [0.0]},
    )
    with pytest.raises(NotImplementedError, match="from_gmsh_cross_section"):
        gfem.solve(model, problem)


def test_a_native_2d_mesh_names_the_slab(tmp_path):
    import strip2d

    mesh = gfem.Mesh.from_gmsh(str(strip2d.write_strip(tmp_path / "s.msh")))
    model = gfem.Model(mesh, materials={"a": SILICON, "b": SILICON, "c": SILICON})
    problem = gfem.DriftDiffusion(
        [gfem.Doping.uniform("a", dopant="donor", density=DENSITY)], bias={}
    )
    with pytest.raises(NotImplementedError, match="DriftDiffusion"):
        gfem.solve(model, problem)


def test_a_distributed_solve_is_refused_by_name(tiny):
    from gfem import _mpi

    with pytest.raises(gfem.DistributedUnsupportedError, match="drift-diffusion"):
        _mpi.refuse(tiny, gfem.DriftDiffusion(_doping()), gfem.SolverOptions())


# --- convergence and contacts sharing a region ------------------------------------


def test_an_exhausted_iteration_cap_names_the_last_voltages(tiny, monkeypatch):
    monkeypatch.setattr(dd, "NEWTON_ITERATIONS", 1)
    with pytest.raises(gfem.DriftDiffusionConvergenceError, match=r"anode = 0 V"):
        _solve(tiny, bias={"anode": [0.0, 0.6]})


def test_a_failing_continuation_names_the_last_converged_bias(tiny, monkeypatch):
    # The equilibrium needs several Newton steps; a cap between that and the
    # step needed for 0.6 V makes the continuation fail with the last
    # converged bias (0 V) named.
    monkeypatch.setattr(dd, "NEWTON_ITERATIONS", dd.NEWTON_ITERATIONS)
    real = dd.Solver.newton

    def newton(self, u, voltages, *, frozen=False):
        if np.max(np.abs(voltages)) > 0:
            return u, 1, False
        return real(self, u, voltages, frozen=frozen)

    monkeypatch.setattr(dd.Solver, "newton", newton)
    with pytest.raises(gfem.DriftDiffusionConvergenceError, match="last") as caught:
        _solve(tiny, bias={"anode": [0.0, 0.6]})
    assert "anode = 0 V" in str(caught.value)


def test_contacts_sharing_a_doped_region_warn_once(tmp_path):
    nodes = sc_cases.graded([0.0], fine=0.2, coarse=0.5, ratio=1.5, lo=-1, hi=1)
    model = _model(tmp_path / "res.msh", [("n", -1, 1)], nodes)
    problem = gfem.DriftDiffusion(
        [gfem.Doping.uniform("n", dopant="donor", density=DENSITY)],
        bias={"anode": [0.0, 0.01]},
    )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = gfem.solve(model, problem)
    shared = [w for w in caught if "share" in str(w.message)]
    assert len(shared) == 1
    assert issubclass(shared[0].category, UserWarning)
    current = np.asarray(result.current)
    # a resistor: current in at the anode, out at the cathode
    assert current[1, 0] > 0
    np.testing.assert_allclose(current[1].sum(), 0.0, atol=1e-9 * current[1, 0])
