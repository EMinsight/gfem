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
    # the matrices of every bias point; the admittance needs frequencies
    assert result.capacitance.shape == (3, 2, 2)
    assert result.conductance.shape == (3, 2, 2)
    assert result.admittance is None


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
        # The terminal charge of a contact is the lumped space charge weighted
        # by the contact's doping component, and the components of the two
        # contacts partition the vertices (each vertex has one sign of net
        # doping, and the junction's interface vertex, of mean net doping
        # of either sign, goes to one side): the weights sum to one at every
        # vertex, so the charges sum to the total lumped charge. Both sides
        # add the same terms in another order: the round-off is that of a sum
        # of the magnitude, about 1e-16 of it per term; 1e-12 of the lumped
        # |charge| sum keeps a margin of 1e3 over a sum of some 1e3 terms.
        assert abs(q_total - charge) <= 1e-12 * magnitude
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
        # about 1e-14, so rtol 1e-12 holds with margin. The point lookup adds
        # its barycentric round-off, about eps |x| / h = 2.2e-16 * 2 um / 50 nm
        # = 1e-14, times the neighbouring vertex's density relative to the
        # contact's. That ratio is at most 1 except for the minority carrier
        # under forward bias, where the injected density one cell inside is
        # about e^{V/V_T} h / W = 1.2e10 * 50 nm / 2 um = 3x10^8 times the
        # contact's: 3e-6, so rtol 1e-5 there (measured 2e-8 on one platform).
        minority = 1e-5 if BIAS[k] > 0 else 1e-12
        np.testing.assert_allclose(n.at(anode[None]), minor, rtol=minority)
        np.testing.assert_allclose(p.at(anode[None]), major, rtol=1e-12)
        np.testing.assert_allclose(n.at(cathode[None]), major, rtol=1e-12)
        np.testing.assert_allclose(p.at(cathode[None]), minor, rtol=minority)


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
    # The value is the mean of a constant over a degree-4 rule: the weights sum
    # to 1 to a few ulps, and the order of the dot's summation varies with the
    # SIMD width, so the mean is within 4 eps of the constant, not bitwise.
    np.testing.assert_allclose(
        result.doping.at(_points(model, xs)),
        [-DENSITY, -DENSITY, DENSITY, DENSITY],
        rtol=4 * np.finfo(float).eps,
        atol=0,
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
    for name in ("capacitance", "conductance_per_length"):
        assert data[name].shape == (3, 2, 2)
    # the junction was solved without frequencies
    assert result.admittance is None
    assert result.admittance_per_length is None
    assert "admittance" not in data
    np.testing.assert_array_equal(
        data["capacitance_per_length"].values, np.asarray(result.capacitance_per_length)
    )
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
#: The bias step (V) about each voltage: the central difference of the charge
#: is the mean of $\mathrm{d}Q/\mathrm{d}V$ over $\pm$ the step, off $C(V)$ by
#: $(\Delta V)^2 C''/(6C)$, $5\times10^{-7}$ at 0 V with
#: $C \propto (V_{bi} - V - 2V_T)^{-1/2}$, and smaller beyond; its round-off is
#: the charge's relative noise $3\times10^{-14}$ (the solve stops within an ulp
#: of its state) times $Q/(C\,\Delta V) \le 10^4$, $3\times10^{-10}$.
CV_STEP = 1e-3


@pytest.fixture(scope="module")
def cv_strip(tmp_path_factory):
    path = tmp_path_factory.mktemp("cv") / "cv.msh"
    return _model(path, JUNCTION, CV_NODES, width=THIN)


@pytest.fixture(scope="module", params=[DENSITY, 5 * DENSITY], ids=["1e17", "5e17"])
def cv(request, cv_strip):
    bias = [v + s * CV_STEP for v in CV_VOLTAGES for s in (-1, 0, 1)]
    problem = gfem.DriftDiffusion(
        _doping(n_density=request.param), bias={"anode": bias}
    )
    # the mesh resolves the depletion region at the most reverse bias
    return request.param, _resolved(cv_strip, problem)


def test_the_depletion_capacitance_follows_the_abrupt_junction(cv_strip, cv):
    nd, result = cv
    na = DENSITY
    # The cathode's terminal charge is the space charge of the n side, which
    # the anode's mirrors.
    n_eff = na * nd / (na + nd)
    built_in = VT * np.log(na * nd / NI**2)
    for i, v in enumerate(CV_VOLTAGES):
        cathode = np.asarray(result.charge)[:, sc_cases.CONTACTS.index("cathode")]
        dq = cathode[3 * i + 2] - cathode[3 * i]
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


def _spill(model, result, k):
    """The carriers of the other type in each doping component (C), point ``k``.

    Electrons on the vertices of negative net doping, holes on those of positive,
    times the lumped area of each vertex and the slab thickness: the carriers that
    a contact's terminal current brings across its component's boundary, which
    its terminal charge (the component's space charge) does not hold. A vertex's
    component is the sign of the area-weighted mean doping of its triangles, as
    the terminal weights read it.
    """
    nodes, tris, area = _triangles(model)
    thickness = model.mesh.section_thickness
    centroid = nodes[tris].mean(1)
    centroid[:, 2] = thickness / 2
    net = np.asarray(result.doping.at(centroid))
    mean, lump = np.zeros(len(nodes)), np.zeros(len(nodes))
    for j in range(3):
        np.add.at(mean, tris[:, j], net * area)
        np.add.at(lump, tris[:, j], area / 3)
    at = nodes.copy()
    at[:, 2] = thickness / 2
    n = np.asarray(result.electrons(k).at(at))
    p = np.asarray(result.holes(k).at(at))
    return sc.e * thickness * np.sum(lump * (n * (mean < 0) + p * (mean > 0)))


def test_the_quasi_static_capacitance_follows_the_depletion_form_and_the_charge(
    cv_strip, cv
):
    nd, result = cv
    na = DENSITY
    n_eff = na * nd / (na + nd)
    built_in = VT * np.log(na * nd / NI**2)
    c = np.asarray(result.capacitance)
    q = np.asarray(result.charge)
    for i, v in enumerate(CV_VOLTAGES):
        below, centre, above = 3 * i, 3 * i + 1, 3 * i + 2
        closed = np.sqrt(sc.e * EPS * n_eff / (2 * (built_in - v - 2 * VT)))
        # the closed form's own error, as in the test of the charge
        rtol = 5e-3 if (nd != na and v == 0.0) else 5e-4
        measured = c[centre, 0, 0] / _area(cv_strip)
        assert abs(measured / closed - 1) <= rtol, (v, measured, closed)
        # $C_\mathrm{qs}$ is the derivative of the charge the terminal current
        # carries: the contact's weighted space charge $Q_c$ plus the carriers
        # $S$ that cross its component's boundary (`_spill`, the diffusion
        # charge of a forward junction), $C = \mathrm{d}(\pm Q_c + S)/\mathrm{d}V$
        # in the anode's bias $V$ (minus for the cathode's charge). Simpson's
        # rule over the three points is the mean of $C$ over $\pm\Delta V$ to
        # $(\Delta V)^4 C''''/(180\,C)$: $10^{-13}$ for the depletion form
        # ($C''''/C = 105/(16x^4)$, $x = V_{bi} - V - 2V_T \ge 0.78$ V) and
        # $10^{-11}$ for the spill's $e^{V/V_T}$ at its $10^{-3}$ share of $C$
        # (0 V on 1e17/5e17). The difference's round-off is $3\times10^{-10}$
        # (`CV_STEP`); measured $6.5\times10^{-11}$ or better, the bound is 2e-9.
        simpson = (c[below, 0, 0] + 4 * c[centre, 0, 0] + c[above, 0, 0]) / 6
        spill = _spill(cv_strip, result, above) - _spill(cv_strip, result, below)
        for contact, sign in ((0, 1), (1, -1)):
            dq = sign * (q[above, contact] - q[below, contact])
            derivative = (dq + spill) / (2 * CV_STEP)
            assert abs(derivative / simpson - 1) <= 2e-9, (v, contact)
    # the matrix is Maxwell's: a row sums to zero, the diagonals agree
    np.testing.assert_allclose(c[:, 0, 0], c[:, 1, 1], rtol=1e-8)
    np.testing.assert_allclose(c[:, 0, 1], -c[:, 0, 0], rtol=1e-8)


def test_the_series_resistance_follows_the_sheet_resistance(cv_strip):
    problem = gfem.DriftDiffusion(_doping(), bias={"anode": [-2.0]}, frequencies=[1e9])
    result = _resolved(cv_strip, problem)
    y = np.asarray(result.admittance)[0, 0]
    # The resistance of the strip's undepleted arms in series: Re(1/Y) times
    # the slab thickness is R' of a section as high as the strip.
    measured = (1 / y[0, 0]).real * cv_strip.mesh.section_thickness
    n_eff = DENSITY / 2
    v = -2.0
    built_in = VT * np.log(DENSITY**2 / NI**2)
    depletion = np.sqrt(2 * EPS * (built_in - v - 2 * VT) / (sc.e * n_eff)) / 2
    # the contacts sit at +-1 um (CV_NODES), the depletion region is
    # symmetric at equal doping
    quasi_neutral = 1e-6 - depletion
    mu_n = float(SILICON.mobility.electrons(DENSITY))
    mu_p = float(SILICON.mobility.holes(DENSITY))
    height = THIN * 1e-6
    closed = quasi_neutral / (sc.e * DENSITY * height) * (1 / mu_n + 1 / mu_p)
    # The depletion edges are smooth over a Debye length (13 nm) rather than
    # sharp, and the 2 V_T of the depletion width is the majority tail's mean:
    # the neutral length differs from the closed form's by under 0.1 nm of
    # 0.9 um: measured 6.9e-5; the bound is 1e-3 for the closed form's
    # approximation on another mesh (the lateral-strip recipe sees 2e-3).
    assert abs(measured / closed - 1) <= 1e-3, (measured, closed)


def test_coarse_quasi_neutral_elements_do_not_count_as_unresolved(cv):
    # The C-V strip's 50 nm cells are 3.9 Debye lengths at 1e17, yet its
    # solve does not warn (the fixture turns the warning into an error):
    # they lie in the neutral regions, where the potential does not bend.
    debye = np.sqrt(EPS * VT / (sc.e * DENSITY))
    assert np.diff(CV_NODES).max() * 1e-6 > 3 * debye
    assert cv[1].current.shape == (3 * len(CV_VOLTAGES), 2)


#: The small-signal bias points of the thin strip: 0.4 V and its +-0.25 mV
#: neighbours, then 0.6 V; the admittance is read at 1 kHz and 1 GHz.
SMALL_STEP = 0.25e-3
SMALL_FREQUENCIES = (1e3, 1e9)


@pytest.fixture(scope="module")
def small(thin):
    bias = [0.4 - SMALL_STEP, 0.4, 0.4 + SMALL_STEP, 0.6]
    problem = gfem.DriftDiffusion(
        _doping(), bias={"anode": bias}, frequencies=SMALL_FREQUENCIES
    )
    return _resolved(thin, problem)


def test_the_conductance_is_the_derivative_of_the_current(small):
    current = np.asarray(small.current)
    g = np.asarray(small.conductance)[1]
    derivative = (current[2] - current[0]) / (2 * SMALL_STEP)
    # The central difference's truncation, (dV/V_T)^2/6 of the conductance for
    # an exponential current, is 1.6e-5 (measured 1.54e-5); the conductance is
    # exact to the discretization. The bound is 1e-4, 6 times the truncation.
    np.testing.assert_allclose(g[:, 0], derivative, rtol=1e-4, atol=0)


def test_the_admittance_balances_and_tends_to_the_low_frequency_expansion(small):
    y = np.asarray(small.admittance)
    g, c = np.asarray(small.conductance), np.asarray(small.capacitance)
    # The current into the device through the contacts sums to zero: the
    # column sums of Y. Measured 1e-10 of the largest entry at 0.6 V and 1 GHz
    # (round-off of the factorization: the edge currents cancel in pairs); the
    # bound is 1e-8.
    column = np.abs(y[3, 1].sum(axis=0)).max()
    assert column <= 1e-8 * np.abs(y[3, 1]).max()
    # Y(w) = G + i w C + O(w^2): the next term is of relative size
    # 1.3e-3 (w C / G)^2 (measured at 1 MHz: 1.4e-5 for w C / G = 0.106,
    # scaling as w^2), so at 1 kHz (w C / G = 1.1e-4) 1.6e-11 of G in the real
    # part; the factorization's round-off, measured 6e-11 and 3e-11 for the real
    # and imaginary parts, dominates. The bound is 1e-9, 15 times the worst.
    omega = 2 * np.pi * SMALL_FREQUENCIES[0]
    low = y[3, 0]
    scale = np.abs(g[3]).max()
    assert np.abs(low.real - g[3]).max() <= 1e-9 * scale
    assert np.abs(low.imag - omega * c[3]).max() <= 1e-9 * omega * np.abs(c[3]).max()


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
    problem = gfem.DriftDiffusion(
        _doping(), bias={"anode": [0.0, 0.3]}, frequencies=[1e6, 1e9]
    )
    job = gfem.Job.from_json(gfem.Job(thin, problem).to_json(tmp_path / "job.json"))
    assert job.problem.doping == problem.doping
    assert job.problem.bias == problem.bias
    assert job.problem.frequencies == problem.frequencies
    result = job.run(out=tmp_path / "out")
    assert result.capacitance.shape == (2, 2, 2)
    assert result.admittance.shape == (2, 2, 2, 2)
    loaded = gfem.load_result(tmp_path / "out")
    assert type(loaded) is gfem.DriftDiffusionResult
    assert repr(loaded) == repr(result)
    ours = jax.tree_util.tree_flatten_with_path(result)[0]
    theirs = jax.tree_util.tree_flatten_with_path(loaded)[0]
    assert [p for p, _ in ours] == [p for p, _ in theirs]
    for (path, a), (_, b) in zip(ours, theirs, strict=True):
        np.testing.assert_array_equal(np.asarray(a), np.asarray(b), err_msg=str(path))
    assert loaded.contacts == result.contacts
    assert loaded._frequencies == (1e6, 1e9)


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


# --- Schottky and gate contacts, field saturation -----------------------------------

#: A mobility that keeps the carriers of a Schottky strip's bulk much faster
#: than the thermionic emission, $v_R/v_D \\approx 10^{-4}$: the electron
#: mobility is that of no real crystal, the hole mobility is silicon's.
FAST_ELECTRONS = 2000.0
HOLES = 0.045
BARRIER = 0.7


def _schottky_strip(path):
    """A 1e16 cm^-3 n-type strip, a Schottky anode and an ohmic cathode."""
    material = dataclasses.replace(
        SILICON, mobility=gfem.Mobility.constant(FAST_ELECTRONS, HOLES)
    )
    nodes = sc_cases.graded([0.0], fine=0.005, coarse=0.05, ratio=1.2, lo=0.0, hi=2.0)
    return _model(
        path,
        [("n", 0, 2)],
        nodes,
        boundaries=[
            gfem.Schottky("anode", barrier=BARRIER),
            gfem.Ohmic("cathode"),
        ],
        width=THIN,
        material=material,
    )


SCHOTTKY_VOLTAGES = [-1.0, -0.5, 0.0, 0.15, 0.3]


@pytest.fixture(scope="module")
def schottky(tmp_path_factory):
    """The Schottky strip solved at `SCHOTTKY_VOLTAGES`, and its model."""
    model = _schottky_strip(tmp_path_factory.mktemp("schottky") / "s.msh")
    doping = [gfem.Doping.uniform("n", dopant="donor", density=1e22)]
    problem = gfem.DriftDiffusion(doping, bias={"anode": SCHOTTKY_VOLTAGES})
    return model, _resolved(model, problem)


def test_a_schottky_diode_follows_the_thermionic_current(schottky):
    model, result = schottky
    voltages = SCHOTTKY_VOLTAGES
    current = np.asarray(result.current)
    area = _area(model)
    # n_{0B}: the electron density at the metal at equilibrium
    n0 = NI * np.exp((SILICON.intrinsic_level - BARRIER) / VT)
    saturation = sc.e * 2.2e4 * n0 * area
    closed = saturation * np.expm1(np.array(voltages) / VT)
    # The anode current is the thermionic flux itself, the cathode's the
    # reaction of its vertices: they cancel to the Newton stopping criterion
    # (1e-10 V_T on the quasi-Fermi potentials, which here fall by only 1e-7 V
    # along the strip, so the cathode's conductance times that error is a
    # relative 1e-5 of the current and an absolute 1e-18 A). Measured sums:
    # 0.2 saturation currents at most below 0.3 V, 1.4e-5 of the current at
    # 0.3 V; the bound is one saturation current plus 5e-5 of the current.
    assert np.all(
        np.abs(current.sum(axis=1)) <= saturation + 5e-5 * np.abs(current[:, 0])
    )
    nonzero = np.array(voltages) != 0.0
    error = np.abs(current[nonzero, 0] / closed[nonzero] - 1)
    # Measured 5.4e-6 at -1 V falling to 3e-7 at 0.3 V, the same on a mesh twice
    # as fine: what remains is the hole minority current (silicon's hole
    # mobility keeps it 1e-5 of the electron saturation) and v_R/v_D; the
    # bound is 3 times the worst, rounded up.
    assert np.max(error) <= 1.7e-5, error
    # at 0 V no current flows, to round-off of the thermionic terms
    assert abs(current[~nonzero, 0][0]) <= 1e-8 * saturation


def test_a_schottky_diode_capacitance_follows_the_depletion_form(schottky):
    model, result = schottky
    nd = 1e22
    n0 = NI * np.exp((SILICON.intrinsic_level - BARRIER) / VT)
    # the band bending of the equilibrium: n = N at the neutral edge, n_{0B}
    # at the metal
    built_in = VT * np.log(nd / n0)
    v = np.array(SCHOTTKY_VOLTAGES)
    closed = _area(model) * np.sqrt(sc.e * EPS * nd / (2 * (built_in - v - VT)))
    c = np.asarray(result.capacitance)
    # The form is the depletion approximation with the majority tail's V_T
    # (the edge smoothed over a Debye length, 41 nm at 1e16, of a depletion
    # region 0.2 to 0.5 um wide, narrowing toward forward bias). Measured
    # relative errors 5.5e-4, 1.2e-3, 1.4e-4, 9.6e-4, 8.4e-4 from -1 to 0.3 V;
    # the bound is 1.7 times the worst, and the mesh (5 nm at the metal)
    # changes none of them at this level.
    error = c[:, 0, 0] / closed - 1
    assert np.all(np.abs(error) <= 2e-3), error
    np.testing.assert_allclose(c[:, 1, 0], -c[:, 0, 0], rtol=1e-6)


def test_a_schottky_charge_is_the_metal_plate_with_the_capacitance_as_its_slope(
    schottky,
):
    model, result = schottky
    step = 1e-3
    k = SCHOTTKY_VOLTAGES.index(-1.0)
    around = _resolved(
        model,
        gfem.DriftDiffusion(
            [gfem.Doping.uniform("n", dopant="donor", density=1e22)],
            bias={"anode": [-1.0 - step, -1.0 + step]},
        ),
    )
    q = np.asarray(around.charge)[:, 0]
    slope = (q[1] - q[0]) / (2 * step)
    c = float(np.asarray(result.capacitance)[k, 0, 0])
    assert c > 0
    # The charge is the metal's, so C = dQ/dV > 0 (the space charge behind it
    # has the opposite sign). The central difference's truncation is
    # h^2/6 Q'''/Q' with Q ~ sqrt(V_bi - V - V_T), so Q'''/Q' = 3/(4 w^2)
    # <= 0.4 per V^2 for w >= 1.4 V: 7e-8 of C at h = 1 mV. The round-off is
    # that of the two solves (a relative 3e-14 of Q, which is about 1.5 V C,
    # over 2h): 5e-11 of C. What remains is the matrix's own level: measured
    # 1.6e-6 at h = 1 mV and 1.7e-6 at 0.5 mV, so not the difference's
    # truncation (that would fall 4 times): the quasi-static capacitance is
    # the slope of the charge the terminal current carries, which besides the
    # metal's charge holds the in-phase lag of the thermionic current through
    # the contact's carrier density, absent from the DC charge. The bound is
    # 1e-5 (6 times the measured), where the wrong-plate charge missed by 200
    # percent.
    assert slope == pytest.approx(c, rel=1e-5, abs=0)


# A p-type body under 10 nm of oxide and a gate, Poisson only in the oxide.
BODY_DENSITY = 1e23
OXIDE = 10e-9
WORK_FUNCTION = 4.6


def _closed_low_frequency(vgs, cox, eps):
    """The low-frequency capacitance (F/m^2) of the ideal MOS, depletion and
    inversion with the minority carriers in equilibrium with the body (the
    exact charge of the surface potential $\\psi_s$, solved from the gate
    voltage)."""
    from scipy.optimize import brentq

    npp = NI**2 / BODY_DENSITY
    ld = np.sqrt(eps * VT / (sc.e * BODY_DENSITY))
    b = 1 / VT

    def f(ps):
        return np.sqrt(
            (np.exp(-b * ps) + b * ps - 1)
            + npp / BODY_DENSITY * (np.exp(b * ps) - b * ps - 1)
        )

    def charge(ps):
        return -np.sign(ps) * np.sqrt(2) * eps * VT / ld * f(ps)

    # at flat band the charge is zero and the depletion capacitance is the
    # Debye one (the limit of the expression below)
    ps = (
        0.0
        if vgs == 0.0
        else brentq(lambda x: x - charge(x) / cox - vgs, -1.5, 1.5, xtol=1e-15)
    )
    if ps == 0.0:
        cd = eps / ld
    else:
        cd = (
            eps
            / (np.sqrt(2) * ld)
            * abs(1 - np.exp(-b * ps) + npp / BODY_DENSITY * (np.exp(b * ps) - 1))
            / f(ps)
        )
    return cox * cd / (cox + cd)


def _mos_nodes():
    h, body = 0.25e-3, [0.0]
    while body[-1] < 0.5:
        body.append(min(body[-1] + h, 0.5))
        h = min(h * 1.08, 5e-3)
    return np.concatenate([np.linspace(-0.01, 0, 11)[:-1], body])


#: The strong-inversion gate voltage above flat band of the high-frequency check.
MOS_HIGH = 2.0
#: The gate's central-difference step (V) of the low-frequency test: its
#: truncation, (dv/V_T)^2/6 of the curvature, is at most 2e-4.
MOS_STEP = 1e-3
#: The frequency (Hz) of the MOS admittance: far above the inversion layer's
#: generation rate for a 1 us lifetime, far below the dielectric relaxation.
MOS_FREQUENCY = 1e6


def _mos_model(path, nodes):
    """The MOS strip on ``nodes`` (um), written to ``path``.

    Returns the model and the flat-band and threshold gate voltages (V).
    """
    eps_si = SILICON.eps_r * sc.epsilon_0
    cox = 3.9 * sc.epsilon_0 / OXIDE
    # the flat-band gate voltage: work function minus the semiconductor's
    # Fermi level, both from the vacuum level
    vfb = (
        WORK_FUNCTION
        - SILICON.electron_affinity
        - SILICON.intrinsic_level
        - VT * np.arcsinh(BODY_DENSITY / (2 * NI))
    )
    phi_f = VT * np.log(BODY_DENSITY / NI)
    vth = 2 * phi_f + np.sqrt(2 * eps_si * sc.e * BODY_DENSITY * 2 * phi_f) / cox
    # lifetimes keep the depleted electron equation determined
    body = dataclasses.replace(
        SILICON,
        mobility=gfem.Mobility.constant(0.14, 0.045),
        electron_lifetime=1e-6,
        hole_lifetime=1e-6,
    )
    sc_cases.write_strip(path, nodes, [("ox", -0.01, 0), ("p", 0, 0.5)], width=THIN)
    mesh = gfem.Mesh.from_gmsh_cross_section(str(path), "um")
    model = gfem.Model(
        mesh,
        materials={"ox": gfem.Material(eps_r=3.9), "p": body},
        boundaries=[
            gfem.Gate("anode", work_function=WORK_FUNCTION),
            gfem.Ohmic("cathode"),
        ],
        excluded={"semiconductor": ["ox"]},
    )
    return model, vfb, vth


MOS_DOPING = [gfem.Doping.uniform("p", dopant="acceptor", density=BODY_DENSITY)]


@pytest.fixture(scope="module")
def mos(tmp_path_factory):
    """The MOS strip, its bias points and its solve.

    Each gate voltage of `mos_points` comes as the triplet ``g - dv, g, g + dv``
    (the central difference of the charge and the point itself), then the
    strong-inversion point 2 V above flat band.
    """
    path = tmp_path_factory.mktemp("mos") / "mos.msh"
    model, vfb, vth = _mos_model(path, _mos_nodes())
    gate = [-1.0, 0.0, 0.5, vth, vth + 1.5]
    bias = [vfb + g + s for g in gate for s in (-MOS_STEP, 0.0, MOS_STEP)]
    bias.append(vfb + MOS_HIGH)
    problem = gfem.DriftDiffusion(
        MOS_DOPING, bias={"anode": bias}, frequencies=[MOS_FREQUENCY]
    )
    return model, gate, vth, gfem.solve(model, problem)


def test_the_strong_inversion_charge_does_not_read_the_last_ulps_of_the_mesh(
    tmp_path,
):
    # The inversion layer's quasi-Fermi potential is tied to the body through
    # the depleted band only, a conductance 1e16 times below the layer's own,
    # so the Newton matrix is nearly singular along it: a solve that stopped
    # on its update there took round-off for a correction. Moving every node
    # by up to 4 ulp (seeds 3 and 8 moved the charge by 5e-13 and 1.3e-12 that
    # way) changes the geometry by 1e-15 relative; the solve stops within an
    # ulp of its state and the charge reads it to 1e-14 (spread measured over
    # 20 such meshes and the full bias table: 1.2e-14). The bound is 1e-13.
    charges = []
    for seed in (0, 3, 8):
        nodes = _mos_nodes()
        if seed:
            ulps = np.random.default_rng(seed).integers(-4, 5, len(nodes))
            nodes = nodes + ulps * np.spacing(nodes)
        model, vfb, vth = _mos_model(tmp_path / f"mos{seed}.msh", nodes)
        problem = gfem.DriftDiffusion(MOS_DOPING, bias={"anode": [vfb + vth + 1.5]})
        charges.append(float(np.asarray(gfem.solve(model, problem).charge)[0, 0]))
    np.testing.assert_allclose(charges, charges[0], rtol=1e-13, atol=0)


def test_the_mos_low_frequency_capacitance_follows_the_closed_form(mos):
    model, gate, _, result = mos
    eps_si, cox = SILICON.eps_r * sc.epsilon_0, 3.9 * sc.epsilon_0 / OXIDE
    charge = np.asarray(result.charge)[:, 0][:-1]
    area = _area(model)
    measured = (charge[2::3] - charge[::3]) / (2 * MOS_STEP) / area
    closed = np.array([_closed_low_frequency(g, cox, eps_si) for g in gate])
    # The gate charge is the image charge of the Poisson reaction, so a
    # positive gate on a depleted p body gains charge: C > 0. Measured
    # relative errors 4.8e-4, 1.8e-4, 1.6e-4, 8.7e-4, 8.1e-4 (accumulation,
    # flat band, depletion, threshold, threshold + 1.5 V): the central
    # difference over 2 mV (relative truncation (dv/V_T)^2/6 of the curvature,
    # at most 2e-4) and the 0.25 nm spacing at the oxide interface; the bound
    # is 2.3 times the worst.
    assert np.all(measured > 0)
    np.testing.assert_allclose(measured, closed, rtol=2e-3, atol=0)


def test_the_mos_quasi_static_capacitance_follows_the_low_frequency_curve(mos):
    model, gate, _, result = mos
    eps_si, cox = SILICON.eps_r * sc.epsilon_0, 3.9 * sc.epsilon_0 / OXIDE
    c = np.asarray(result.capacitance)[:, 0, 0][:-1][1::3] / _area(model)
    closed = np.array([_closed_low_frequency(g, cox, eps_si) for g in gate])
    # The quasi-static capacitance is the derivative that the central
    # difference of the test above approximates, without its truncation: what
    # remains is the 0.25 nm spacing at the oxide interface. Measured
    # relative errors 4.8e-4, 1.8e-4, 1.6e-4, 8.6e-4, 8.1e-4 (accumulation,
    # flat band, depletion, threshold, threshold + 1.5 V); the bound is the
    # curve's.
    np.testing.assert_allclose(c, closed, rtol=2e-3, atol=0)
    # The gate's $C_\mathrm{qs}$ is the derivative of its charge (a metal holds
    # no carriers to cross a boundary): Simpson's rule over each triplet is the
    # central difference of the charge to $(\Delta V)^4 C''''/(180\,C)$, which
    # is $(\Delta V/V_T)^4/180 = 1.2\times10^{-8}$ times $V_T^4 C''''/C$ (measured
    # $1.5\times10^{-9}$ in depletion, $4\times10^{-10}$ at threshold). Over 20
    # meshes perturbed by 4 ulp, the capacitance spreads by $4\times10^{-13}$ and
    # the charge by $1.2\times10^{-14}$; the bound 1e-8 is 6.7 times the largest
    # truncation.
    full = np.asarray(result.capacitance)[:, 0, 0][:-1]
    simpson = (full[::3] + 4 * full[1::3] + full[2::3]) / 6
    charge = np.asarray(result.charge)[:, 0][:-1]
    derivative = (charge[2::3] - charge[::3]) / (2 * MOS_STEP)
    np.testing.assert_allclose(derivative, simpson, rtol=1e-8, atol=0)
    # an ohmic body contact holds the opposite charge: the matrix sums to zero
    matrix = np.asarray(result.capacitance)
    np.testing.assert_allclose(matrix[:, 1, 0], -matrix[:, 0, 0], rtol=1e-6)


def test_the_mos_admittance_follows_the_depletion_and_inversion_limits(mos):
    model, _, _, result = mos
    eps_si, cox = SILICON.eps_r * sc.epsilon_0, 3.9 * sc.epsilon_0 / OXIDE
    area = _area(model)
    omega = 2 * np.pi * MOS_FREQUENCY
    c = np.asarray(result.admittance)[:, 0, 0, 0].imag / omega / area
    qs = np.asarray(result.capacitance)[:, 0, 0] / area
    # In depletion (0.5 V above flat band) nothing responds to the frequency:
    # the capacitance is the quasi-static one, up to the O(w^2) remainder and
    # the round-off of the factorization. Measured 3e-11; the bound is 1e-8.
    assert abs(c[3 * 2 + 1] / qs[3 * 2 + 1] - 1) <= 1e-8
    # In strong inversion the minority carriers (1 us lifetime) cannot follow
    # 1 MHz: the capacitance is that of the depletion region at its maximum
    # width, the textbook high-frequency minimum, from below. The textbook
    # value freezes the inversion charge and lets the width follow the surface
    # potential, which the full solution does not reproduce: measured 1.5 to
    # 2.4 % below it at 2 V; the lower bound is 5 %.
    phi_f = VT * np.log(BODY_DENSITY / NI)
    w_max = np.sqrt(2 * eps_si * 2 * phi_f / (sc.e * BODY_DENSITY))
    c_min = cox * (eps_si / w_max) / (cox + eps_si / w_max)
    assert 0.95 * c_min <= c[-1] <= c_min, c[-1] / c_min - 1
    # and sits far below the quasi-static curve, which the inversion layer follows
    assert c[-1] < 0.5 * qs[-1]


def _resistor(tmp_path, saturation_velocity, voltages, *, length=2.0):
    """The currents (A) and area of an n-type 1e17 cm^-3 resistor strip."""
    material = dataclasses.replace(
        SILICON,
        mobility=gfem.Mobility(
            mu_max=(0.14, 0.045),
            mu_min1=(0.14, 0.045),
            mu_min2=(0.14, 0.045),
            saturation_velocity=saturation_velocity,
        ),
    )
    nodes = sc_cases.graded([0.0], fine=0.01, coarse=0.1, ratio=1.2, lo=0.0, hi=length)
    model = _model(
        tmp_path / "r.msh", [("n", 0, length)], nodes, width=THIN, material=material
    )
    doping = [gfem.Doping.uniform("n", dopant="donor", density=DENSITY)]
    with warnings.catch_warnings():
        # the resistor's two contacts share their region on purpose
        warnings.simplefilter("ignore", UserWarning)
        result = gfem.solve(
            model, gfem.DriftDiffusion(doping, bias={"anode": voltages})
        )
    return np.asarray(result.current)[:, 0], _area(model)


def test_the_saturated_resistor_follows_the_velocity_field_law(tmp_path):
    voltages = [0.05, 0.5, 1.0]
    length = 2.0e-6
    vsat, beta = 1.07e5, 1.109
    current, area = _resistor(tmp_path, (vsat, vsat), voltages)
    field = np.array(voltages) / length
    mu0 = 0.14
    mu = mu0 / (1 + (mu0 * field / vsat) ** beta) ** (1 / beta)
    closed = sc.e * DENSITY * mu * field * area
    # In the neutral strip the field is uniform, $V/L$, and the electron
    # density is the doping, so the current is the closed form up to the
    # Newton stopping criterion (1e-10 V_T on the potentials) and the contact
    # accumulation layers. Measured relative errors 2.3e-7, 2.3e-8, 8.5e-9 at
    # 0.05, 0.5, 1 V; the bound is 4 times the worst.
    np.testing.assert_allclose(current, closed, rtol=1e-6, atol=0)
    # the saturation matters: measured 0.80 and 0.65 of the ohmic current at
    # 0.25 and 0.5 V/um
    ohmic = sc.e * DENSITY * mu0 * field * area
    assert current[1] < 0.85 * ohmic[1]
    assert current[2] < 0.7 * ohmic[2]


def test_a_huge_saturation_velocity_reproduces_the_unsaturated_current(tmp_path):
    voltages = [0.05, 0.5, 1.0]
    free, _ = _resistor(tmp_path, None, voltages)
    huge, _ = _resistor(tmp_path, (1e30, 1e30), voltages)
    # $(\\mu_0 F / v_{sat})^\\beta < 10^{-40}$ at these fields, so the factor
    # is exactly 1 in floating point and the two solves run the same
    # operations: measured difference 0; the bound allows round-off of a
    # different summation order on another platform (1e-12).
    np.testing.assert_allclose(huge, free, rtol=1e-12, atol=0)


def test_a_gate_on_a_carrier_region_raises(tmp_path):
    nodes = sc_cases.graded([0.0], fine=0.2, coarse=0.5, ratio=1.5, lo=-1, hi=1)
    with pytest.raises(ValueError, match="Gate on 'anode'"):
        _model(
            tmp_path / "g.msh",
            [("n", -1, 1)],
            nodes,
            boundaries=[gfem.Gate("anode", work_function=4.1), gfem.Ohmic("cathode")],
        )


def test_a_gate_over_regions_with_different_electron_affinities_raises(tmp_path):
    nodes = np.concatenate([np.linspace(-0.01, 0, 6)[:-1], np.linspace(0, 0.5, 26)])
    sc_cases.write_strip(
        tmp_path / "h.msh",
        nodes,
        [("ox", -0.01, 0), ("p", 0, 0.25), ("n", 0.25, 0.5)],
        width=THIN,
    )
    mesh = gfem.Mesh.from_gmsh_cross_section(str(tmp_path / "h.msh"), "um")
    other = dataclasses.replace(
        SILICON, electron_affinity=SILICON.electron_affinity + 0.1
    )
    model = gfem.Model(
        mesh,
        materials={"ox": gfem.Material(eps_r=3.9), "p": SILICON, "n": other},
        boundaries=[gfem.Gate("anode", work_function=4.6), gfem.Ohmic("cathode")],
        excluded={"semiconductor": ["ox"]},
    )
    with pytest.raises(ValueError, match="electron_affinity"):
        gfem.solve(model, gfem.DriftDiffusion(_doping(), bias={"anode": [0.0]}))


def test_a_linear_solver_other_than_direct_raises(tiny):
    options = gfem.SolverOptions(linear_solver="pmg_gmres")
    with pytest.raises(ValueError, match="linear_solver"):
        _solve(tiny, options=options)


@pytest.mark.parametrize("order", [1, 3])
def test_an_order_other_than_the_default_raises(tiny, order):
    options = gfem.SolverOptions(order=order)
    with pytest.raises(ValueError, match="order"):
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


def test_a_failing_small_signal_factorization_is_a_convergence_error(tiny, monkeypatch):
    # the DC solve factorizes as usual; only the small-signal matrix fails
    real_factor, real_call = dd._Factorization, dd.SmallSignal.__call__
    armed = []

    def factor(matrix):
        if armed:
            raise RuntimeError("singular")
        return real_factor(matrix)

    def call(self, u):
        armed.append(True)
        return real_call(self, u)

    monkeypatch.setattr(dd, "_Factorization", factor)
    monkeypatch.setattr(dd.SmallSignal, "__call__", call)
    with pytest.raises(dd.DriftDiffusionConvergenceError, match="small-signal"):
        _solve(tiny)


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
