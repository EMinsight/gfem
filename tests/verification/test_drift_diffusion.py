"""Drift-diffusion on a strip PN junction: the ohmic DC solve and its refusals.

The strip is the slab of a one-dimensional 1e17/1e17 cm^-3 junction, 2 um per
side, one element across, graded from 2.5 nm at the junction to 50 nm. Its
terminal currents and contact charges satisfy two exact identities of the
discretization (the contacts' weights partition unity; the Poisson stiffness
rows sum to zero), and its vertex values at the contacts are the closed forms
of an ohmic contact.
"""

import warnings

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


def _model(path, regions, nodes, *, boundaries=None):
    sc_cases.write_strip(path, nodes, regions)
    mesh = gfem.Mesh.from_gmsh_cross_section(str(path), "um")
    return gfem.Model(
        mesh,
        materials={name: SILICON for name, _, _ in regions},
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
        # reactions are minus the lumped charge. The contact charges are the
        # small difference of the large depletion charges (the device is
        # neutral), so the bound is relative to those: round-off of the
        # lumped sum is about 1e-16 of it and measured 2e-14 (the free
        # residuals' 1e-15 times the stiffness), so 1e-12 keeps a margin of 50.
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
    result = gfem.solve(
        model, gfem.DriftDiffusion(_doping(), bias={"anode": [0.0, 0.3]})
    )
    middle = _points(model, [0.0])
    # The intrinsic region between 1e17 sides is depleted at equilibrium, and
    # forward bias raises the carriers there; the doping there is exactly 0.
    assert float(result.doping.at(middle)[0]) == 0.0
    assert np.all(np.isfinite(np.asarray(result.potential(1).coefficients)))
    assert np.asarray(result.current)[1, 0] > 0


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
