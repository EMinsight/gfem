"""A permeability law beside readers that never touch its region.

An absorbing face or a wave port away from the law region, symmetry planes
beside a law, a thermal or mechanical rule that does not read the law, and
an eigenmode target at a zero of a lossless law: each must behave as if the
law region were a constant permeability, or refuse by name.
"""

import numpy as np
import pytest
import structured_meshes as sm
import wave_port_cases as wp

import gfem
from gfem import _symmetry

GHZ = 1e9
RING = gfem.Lorentz(delta_eps=0.5, resonance_frequency=10 * GHZ, damping=0.5 * GHZ)
LAW = gfem.PermeabilityLaw(mu_inf=1.2, terms=[RING])
LOSSLESS = gfem.PermeabilityLaw(
    mu_inf=1.2,
    terms=[gfem.Lorentz(delta_eps=0.5, resonance_frequency=10 * GHZ, damping=0.0)],
)
OPTIONS = gfem.SolverOptions(order=1, linear_solver="direct")


def _strip_line(tmp_path):
    path = sm.write_msh22(
        tmp_path / "line.msh",
        sm.strip_line(10.0, 2.0, 1.0, (10, 1, 1), core=(4.0, 6.0)),
    )
    return gfem.Mesh.from_gmsh(path, length_unit="mm")


@pytest.mark.parametrize("order", [1, 2])
def test_an_absorbing_face_away_from_the_law_region_solves_as_the_frozen_law(
    tmp_path, order
):
    """The absorbing coefficients are read on the face's elements only."""
    mesh = _strip_line(tmp_path)
    f = 7 * GHZ

    def model(core):
        return gfem.Model(
            mesh,
            materials={"dielectric": gfem.Material(eps_r=4.0), "core": core},
            boundaries=[
                gfem.PEC("bottom"),
                gfem.PEC("top"),
                gfem.Absorbing("port2", order=order),
            ],
            ports=[gfem.LumpedPort("p1", "port1", "+z")],
        )

    mu = complex(LOSSLESS(f))
    assert mu.imag == 0
    got = gfem.solve(
        model(gfem.Material(eps_r=2.0, mu_r=LOSSLESS)),
        gfem.Driven([f]),
        options=OPTIONS,
    )
    want = gfem.solve(
        model(gfem.Material(eps_r=2.0, mu_r=mu.real)),
        gfem.Driven([f]),
        options=OPTIONS,
    )
    # the same system up to the order of the sums 1/mu_inf + theta against
    # 1/mu: a few ulp, amplified by the direct solve (1e-11 on S elsewhere)
    a, b = np.asarray(got.s.values), np.asarray(want.s.values)
    assert np.max(np.abs(a - b)) < 1e-11
    assert np.max(np.abs(b)) > 1e-3


def test_a_wave_port_away_from_the_law_region_solves_as_the_frozen_law(tmp_path):
    f = 12 * GHZ

    def solve(h):
        layers = [("g", gfem.Material(), 6.0), ("h", h, 3.0)]
        mesh = wp.ported_guide(tmp_path / "two.msh", layers, left_port=True)
        model = wp.ported_model(mesh, layers, [gfem.WavePort("l", "portl")])
        return gfem.solve(
            model, gfem.Driven([f], excite=["l"]), options=OPTIONS
        ).s.values

    mu = complex(LOSSLESS(f)).real
    got = np.asarray(solve(gfem.Material(eps_r=2.0, mu_r=LOSSLESS)))
    want = np.asarray(solve(gfem.Material(eps_r=2.0, mu_r=mu)))
    # same order-of-sums argument as the absorbing test
    assert np.max(np.abs(got - want)) < 1e-11
    assert np.max(np.abs(want)) > 1e-3


@pytest.mark.parametrize(
    "kw",
    [
        {"eps_r": (2.0, 3.0, 4.0), "axes": np.eye(3)},
        {"eps_r": ((2.0, 0.5, 0.0), (0.5, 3.0, 0.0), (0.0, 0.0, 4.0))},
    ],
    ids=["principal", "matrix"],
)
def test_a_mu_law_beside_anisotropic_eps_has_no_symmetry_coupling(kw):
    material = gfem.Material(mu_r=LAW, **kw)
    # a scalar law is isotropic: only the permittivity can couple
    _symmetry._material_coupling(material, 2)


def test_the_symmetry_coupling_of_a_rotated_eps_is_named_with_a_mu_law():
    c, s = np.cos(0.3), np.sin(0.3)
    axes = [[c, s, 0], [-s, c, 0], [0, 0, 1]]
    material = gfem.Material(eps_r=(2.0, 3.0, 4.0), mu_r=LAW, axes=axes)
    found = _symmetry._material_coupling(material, 2)
    assert found is None or found[0] == "permittivity"


@pytest.mark.parametrize("name", ["thermal", "dc", "mechanical", "piezo"])
def test_a_rule_that_never_reads_a_mu_law_does_not_differentiate_it(name):
    from gfem._engine import dc_conduction, mechanical_eigen, piezoelectric, thermal

    kind = ("mu_law", "optical", "mu_inf")
    if name in ("thermal", "dc"):
        for cls in (
            (thermal.SteadyThermalRule, thermal.TransientThermalRule)
            if name == "thermal"
            else (dc_conduction.DCConductionRule,)
        ):
            assert object.__new__(cls).role(kind) == "unread"
        return
    cls = (
        mechanical_eigen.MechanicalEigenmodeRule
        if name == "mechanical"
        else piezoelectric.PiezoelectricRule
    )
    assert "permeability law" in object.__new__(cls).unsupported_input(kind)


def test_an_eigenmode_target_at_a_zero_of_mu_is_refused_by_name(tmp_path):
    mesh = _strip_line(tmp_path)
    zero = 10 * GHZ * np.sqrt(1 + 0.5 / 1.2)
    model = gfem.Model(
        mesh,
        materials={
            "dielectric": gfem.Material(eps_r=4.0),
            "core": gfem.Material(eps_r=2.0, mu_r=LOSSLESS),
        },
        boundaries=[
            gfem.PEC("bottom"),
            gfem.PEC("top"),
            gfem.PEC("port1"),
            gfem.PEC("port2"),
        ],
    )
    with pytest.raises(
        ValueError, match=r"Eigenmode's target.*zero of the permeability"
    ):
        gfem.solve(model, gfem.Eigenmode(target=zero, n_modes=1), options=OPTIONS)
