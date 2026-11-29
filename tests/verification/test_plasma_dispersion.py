"""The plasma-dispersion shift of a PN rib, against its exact re-solve.

The first-order shift reads the carrier-free mode once and weighs the law of
the carriers over its section. Three checks tie it down: a uniformly doped
neutral core, where the shift is the modal overlap of `gfem.free_carriers`
times the law at the doping; the reverse-biased rib of the recipe, against
`gfem.Model.with_carriers` and a mode re-solve, with the optical model on a
separate mesh; and the same rib on a second copy of the drift-diffusion mesh,
which takes the cross-mesh path and must give the same-mesh shift.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import scipy.constants as sc
import semiconductor_cases as cases
from finite_differences import assert_gradient_matches, assert_keeps_cells

import gfem
from gfem import _probe
from gfem._engine.plasma_dispersion import law_fields
from gfem._optical_shift import _section, _wave_port
from gfem.mesh import Mesh

F = cases.FREQUENCY
K0 = 2 * np.pi * F / sc.c
#: The recipe's coarse mesh (junction 50 nm within +-0.1 um, silicon 70 nm, oxide
#: 400 nm) and the finer one the first-order-against-exact check runs on.
COARSE = {"band": 0.1e-6, "h_silicon": 0.07e-6, "h_outer": 0.4e-6}
DD_NARROW = {"band": 0.1e-6, "h_silicon": 0.05e-6}


def _ned(n_cm3, p_cm3):
    """Nedeljkovic 1.55 um written out: (dn, dalpha in 1/m)."""
    dn = -(5.4e-22 * n_cm3**1.011 + 1.53e-18 * p_cm3**0.838)
    da = 8.88e-21 * n_cm3**1.167 + 5.84e-20 * p_cm3**1.109
    return dn, 100.0 * da


@pytest.fixture(scope="module")
def coarse_mesh():
    return cases.rib_mesh(0.05e-6, **COARSE)


@pytest.fixture(scope="module")
def coarse_dd(coarse_mesh):
    problem = gfem.DriftDiffusion(cases.rib_doping(), bias={"anode": [0.0, -4.0]})
    return gfem.solve(cases.rib_electrical(coarse_mesh), problem)


DENSITY = 1e24  # 1e18 cm^-3


@pytest.fixture(scope="module")
def neutral(coarse_mesh):
    """One ohmic contact, uniform doping: exactly neutral, ``n = N`` everywhere."""
    doping = [gfem.Doping.uniform(["rib", "slab"], dopant="donor", density=DENSITY)]
    electrical = cases.rib_electrical(coarse_mesh, contacts=("anode",))
    dd = gfem.solve(electrical, gfem.DriftDiffusion(doping, bias={"anode": 0.0}))
    return electrical, dd


def test_neutral_core_shift_is_the_overlap_times_the_law(coarse_mesh, neutral):
    electrical, dd = neutral
    density = DENSITY
    optical = cases.rib_optical(coarse_mesh, two_photon_absorption=8e-12)
    shift = gfem.plasma_dispersion_shift(optical, dd, port="wg", frequency=F)
    mode = gfem.solve(optical, gfem.PortMode("wg", F))
    overlap = gfem.free_carriers(optical, mode, regions=["rib", "slab"]).overlap[0]
    ni = electrical.materials["rib"].intrinsic_carrier_density
    dn, da = _ned(density * 1e-6, ni**2 / density * 1e-6)
    # Same integrand and quadrature in two separate mode solves of one model,
    # so they differ by the solves' round-off (~1e-12); the density differs from
    # the doping by (n_i/N)^2 ~ 1e-16 and the Newton residual (~1e-12 relative).
    assert float(shift.delta_n_eff[0]) == pytest.approx(float(overlap) * dn, rel=1e-7)
    assert float(shift.attenuation[0]) == pytest.approx(
        float(overlap) * da / 2, rel=1e-7
    )
    assert float(shift.phase_per_length[0]) == pytest.approx(
        K0 * float(shift.delta_n_eff[0]), rel=1e-14
    )


@pytest.fixture(scope="module")
def rib_pair():
    """The narrow-band rib, a 20 nm optical mesh, the shift and the re-solve."""
    mesh = cases.rib_mesh(0.01e-6, **DD_NARROW)
    problem = gfem.DriftDiffusion(cases.rib_doping(), bias={"anode": [0.0, -4.0]})
    dd = gfem.solve(cases.rib_electrical(mesh), problem)
    optical = cases.rib_optical(cases.rib_mesh(0.02e-6, **DD_NARROW))
    shift = gfem.plasma_dispersion_shift(optical, dd, port="wg", frequency=F)
    exact = [
        gfem.solve(
            optical.with_carriers(dd, point=k, frequency=F), gfem.PortMode("wg", F)
        )
        for k in (0, 1)
    ]
    return shift, [complex(np.asarray(r.n_eff).ravel()[0]) for r in exact]


def test_first_order_shift_matches_the_resolve_on_a_separate_mesh(rib_pair):
    shift, exact = rib_pair
    n0 = float(shift.n_eff)
    # Tolerance 1e-3. The first order drops terms of order |dn~|/n_0 ~ 6e-4 / 3.5
    # = 1.7e-4 of the shift (measured 0.8e-4 to 1.8e-4 at both points), and the
    # degree-4 means are the same on both sides; 1e-3 is five times the largest.
    for k, n_eff in enumerate(exact):
        # the carrier-free section is lossless, so the re-solved loss is all
        # carriers': Re delta gamma = -k0 Im n_eff
        assert float(shift.delta_n_eff[k]) == pytest.approx(n_eff.real - n0, rel=1e-3)
        assert float(shift.attenuation[k]) == pytest.approx(-K0 * n_eff.imag, rel=1e-3)
    # reverse bias depletes: the index rises and the loss falls
    assert shift.delta_n_eff[1] > shift.delta_n_eff[0]
    assert shift.attenuation[1] < shift.attenuation[0]


def test_second_copy_of_the_mesh_gives_the_same_mesh_shift(coarse_mesh, coarse_dd):
    copy = cases.rib_mesh(0.05e-6, **COARSE)
    assert copy._topology is not coarse_mesh._topology
    assert np.array_equal(np.asarray(copy.nodes), np.asarray(coarse_mesh.nodes))
    same = gfem.plasma_dispersion_shift(
        cases.rib_optical(coarse_mesh), coarse_dd, port="wg", frequency=F
    )
    cross = gfem.plasma_dispersion_shift(
        cases.rib_optical(copy), coarse_dd, port="wg", frequency=F
    )
    # The exact P1 mean and the degree-4 rule at located points are one number up
    # to the rule's round-off (~1e-16 per element, summed over ~1e3 elements)
    # and the two mode solves' round-off: 1e-10 holds both with margin.
    for name in ("delta_n_eff", "attenuation"):
        np.testing.assert_allclose(
            getattr(cross, name), getattr(same, name), rtol=1e-10
        )


def test_wavelength_and_law_are_checked(coarse_mesh, coarse_dd):
    optical = cases.rib_optical(coarse_mesh)
    for wavelength in (1.31e-6, 1.49e-6, 1.61e-6):
        with pytest.raises(ValueError, match=r"1\.50 to 1\.60 um"):
            optical.with_carriers(coarse_dd, point=0, frequency=sc.c / wavelength)
    with pytest.raises(ValueError, match="law must be one of"):
        optical.with_carriers(coarse_dd, point=0, frequency=F, law="drude")


def test_with_carriers_needs_a_point_for_several(coarse_mesh, coarse_dd):
    optical = cases.rib_optical(coarse_mesh)
    with pytest.raises(ValueError, match="2 bias points"):
        optical.with_carriers(coarse_dd, frequency=F)
    with pytest.raises(ValueError, match="from 0 to 1"):
        optical.with_carriers(coarse_dd, point=5, frequency=F)


def test_no_shared_region_name_is_refused(tmp_path, coarse_dd):
    cases.write_strip(
        tmp_path / "s.msh", [-1.0, 0.0, 1.0], [("left", -2, 0), ("right", 0, 2)]
    )
    mesh = gfem.Mesh.from_gmsh_cross_section(str(tmp_path / "s.msh"), "um")
    optical = gfem.Model(
        mesh,
        materials={r: gfem.Material(eps_r=12.0) for r in ("left", "right")},
        ports=[gfem.WavePort("wg", "front")],
    )
    with pytest.raises(ValueError, match="shares a name"):
        optical.with_carriers(coarse_dd, point=0, frequency=F)
    with pytest.raises(ValueError, match="shares a name"):
        gfem.plasma_dispersion_shift(optical, coarse_dd, port="wg", frequency=F)


def test_element_outside_the_support_is_refused(coarse_dd):
    wide = cases.rib_mesh(0.05e-6, half_width=2.2e-6, **COARSE)
    optical = cases.rib_optical(wide)
    with pytest.raises(ValueError, match="not defined"):
        optical.with_carriers(coarse_dd, point=0, frequency=F)
    with pytest.raises(ValueError, match="not defined"):
        gfem.plasma_dispersion_shift(optical, coarse_dd, port="wg", frequency=F)


@pytest.mark.parametrize(
    ("core", "match"),
    [
        ({"tan_delta": 1e-3}, "tan_delta"),
        ({"conductivity": 1.0}, "conductivity"),
        ({"eps_r": (12.0, 12.0, 12.5)}, "anisotropic"),
    ],
)
def test_lossy_or_anisotropic_carrier_region_is_refused(
    coarse_mesh, coarse_dd, core, match
):
    material = {"eps_r": cases.N_SI**2, **core}
    silicon = gfem.Material(**material)
    oxide = gfem.Material(eps_r=cases.N_OX**2)
    optical = gfem.Model(
        coarse_mesh,
        materials={"rib": silicon, "slab": silicon, "box": oxide, "clad": oxide},
        ports=[gfem.WavePort("wg", "front")],
    )
    with pytest.raises(NotImplementedError, match=match):
        optical.with_carriers(coarse_dd, point=0, frequency=F)
    with pytest.raises(NotImplementedError, match=match):
        gfem.plasma_dispersion_shift(optical, coarse_dd, port="wg", frequency=F)


def test_an_optical_material_with_a_mobility_takes_the_carriers(coarse_mesh, coarse_dd):
    # silicon_static carries a mobility, which an optical solve never reads
    def model(**extra):
        silicon = gfem.Material(eps_r=cases.N_SI**2, **extra)
        oxide = gfem.Material(eps_r=cases.N_OX**2)
        return gfem.Model(
            coarse_mesh,
            materials={"rib": silicon, "slab": silicon, "box": oxide, "clad": oxide},
            ports=[gfem.WavePort("wg", "front")],
        )

    plain = model().with_carriers(coarse_dd, point=0, frequency=F)
    mobile = model(mobility=gfem.Mobility.constant(0.14, 0.045)).with_carriers(
        coarse_dd, point=0, frequency=F
    )
    for region in ("rib", "slab"):
        # the same operations on the same inputs
        np.testing.assert_array_equal(
            np.asarray(mobile.materials[region].eps_r),
            np.asarray(plain.materials[region].eps_r),
        )


def test_permittivity_law_in_a_carrier_region_is_refused(coarse_mesh, coarse_dd):
    law = gfem.PermittivityLaw(terms=[gfem.Drude(plasma_frequency=3e12, damping=1e11)])
    silicon = gfem.Material(eps_r=law)
    oxide = gfem.Material(eps_r=cases.N_OX**2)
    optical = gfem.Model(
        coarse_mesh,
        materials={"rib": silicon, "slab": silicon, "box": oxide, "clad": oxide},
        ports=[gfem.WavePort("wg", "front")],
    )
    with pytest.raises(NotImplementedError, match="permittivity law"):
        optical.with_carriers(coarse_dd, point=0, frequency=F)


def test_the_rib_permittivity_matches_finite_differences(coarse_mesh, coarse_dd):
    # the carrier-free mode, n0 and the weights move with the rib's permittivity;
    # the carriers' law is the fixed one of the density. Fourth-order difference
    # at h = 4e-3 of the value: truncation ~ 1e2 (h/eps)^4 = 3e-8 and round-off
    # 1.5 delta eps / h = 4e-10 (delta = 1e-15 of one mode solve), both under
    # the 1e-6 gate
    def shift(eps):
        silicon = gfem.Material(eps_r=cases.N_SI**2)
        oxide = gfem.Material(eps_r=cases.N_OX**2)
        optical = gfem.Model(
            coarse_mesh,
            materials={
                "rib": gfem.MaterialField(eps_r=eps),
                "slab": silicon,
                "box": oxide,
                "clad": oxide,
            },
            ports=[gfem.WavePort("wg", "front")],
        )
        result = gfem.plasma_dispersion_shift(
            optical, coarse_dd, port="wg", frequency=F
        )
        return result.delta_n_eff[1]

    x = jnp.asarray(cases.N_SI**2)
    assert float(jax.grad(shift)(x)) != 0.0
    assert_gradient_matches(shift, x, [np.array(1.0)], step=4e-3 * cases.N_SI**2)


def test_the_rib_nodes_match_finite_differences_with_the_carriers_held(coarse_dd):
    # The optical model is a second read of the mesh (its own topology, equal
    # nodes), so the carriers are read at its degree-4 points, located in the
    # carriers' mesh, which stays where it is: the shift is exact for the
    # carriers held in space. A random in-plane direction moves every node but
    # the mesh's outer box, with unit displacement per node and a step of
    # h = 2e-10 m, 4e-3 of the 50 nm junction edge. Truncation h^4 J^(5)/30
    # dominates: measured 3e-9 at h = 2e-10, 2e-10 at 1e-10 and 4e-11 at 4e-11
    # (h^4 down to the round-off floor); round-off 1.5 delta J / (h |J'|) with
    # delta = 1e-15 of one mode solve, J = 4e-4 and |J'| = 7e2 per metre of
    # motion is 4e-12. Both are under the 1e-6 gate. At 6e-10 a point crosses
    # into the oxide, outside the carriers' support: the step stays small.
    # assert_keeps_cells checks every sampling point stays in its carriers'
    # tetrahedron at +-2h (a point crossing a face would jump the gradient).
    copy = cases.rib_mesh(0.05e-6, **COARSE)
    x0 = jnp.asarray(copy.nodes)
    topo = copy._topology
    optical = cases.rib_optical(copy)
    box = np.asarray(x0)
    low, high = box[:, :2].min(axis=0), box[:, :2].max(axis=0)
    outer = (
        (np.abs(box[:, 0] - low[0]) < 1e-12)
        | (np.abs(box[:, 0] - high[0]) < 1e-12)
        | (np.abs(box[:, 1] - low[1]) < 1e-12)
        | (np.abs(box[:, 1] - high[1]) < 1e-12)
    )
    d = np.random.default_rng(0).standard_normal(box.shape)
    d[:, 2] = 0.0
    d[outer] = 0.0
    step = 2e-10

    def shift(nodes):
        moved = optical.replace(mesh=Mesh(nodes, topo))
        result = gfem.plasma_dispersion_shift(moved, coarse_dd, port="wg", frequency=F)
        return result.delta_n_eff[1]

    tets = _section(optical, _wave_port(optical, "wg"))[1]
    carrying = np.concatenate([copy.elements("rib"), copy.elements("slab")])
    tets = tets[np.isin(tets, carrying)]
    field = law_fields(coarse_dd, 1, "nedeljkovic")[0]
    bary, _ = _probe.engine().tetrahedron_rule(4)

    def points(nodes):
        corners = np.asarray(nodes)[np.asarray(copy.tetrahedra)[tets]]
        return np.einsum("qk,nkd->nqd", bary, corners).reshape(-1, 3)

    assert_keeps_cells(field, points, box, d, step)
    assert float(jnp.sum(jax.grad(shift)(x0) * d)) != 0.0
    assert_gradient_matches(shift, x0, [d], step=step)
