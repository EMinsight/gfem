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
from gfem._optical_shift import _mode_weights, _section, _wave_port
from gfem.mesh import Mesh
from gfem.plasma_dispersion import _means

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
        ({"eps_r": (12.0, 12.0, 12.5)}, "anisotropic"),
    ],
)
def test_an_anisotropic_carrier_region_is_refused(coarse_mesh, coarse_dd, core, match):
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


# --- a lossy non-carrier region ------------------------------------------------------

#: A lossy cladding above the rib (loss tangent 0.05: Im n_eff of some 1e-3, far above
#: the solver's round-off and far from a leaky mode).
LOSS = 0.05


def _lossy_optical(mesh, loss):
    """The rib model with a cladding of loss tangent ``loss`` (a float or a tracer)."""
    silicon = gfem.Material(eps_r=cases.N_SI**2)
    oxide = gfem.Material(eps_r=cases.N_OX**2)
    clad = gfem.MaterialField(eps_r=jnp.asarray(cases.N_OX**2), tan_delta=loss)
    return gfem.Model(
        mesh,
        materials={"rib": silicon, "slab": silicon, "box": oxide, "clad": clad},
        ports=[gfem.WavePort("wg", "front")],
    )


def test_a_lossless_section_keeps_real_outputs(coarse_mesh, coarse_dd):
    shift = gfem.plasma_dispersion_shift(
        cases.rib_optical(coarse_mesh), coarse_dd, port="wg", frequency=F
    )
    assert np.isrealobj(np.asarray(shift.n_eff))
    assert "j" not in repr(shift)


def test_a_lossy_cladding_makes_n_eff_complex_and_the_shift_real(
    coarse_mesh, coarse_dd
):
    shift = gfem.plasma_dispersion_shift(
        _lossy_optical(coarse_mesh, LOSS), coarse_dd, port="wg", frequency=F
    )
    # e^{+i omega t}: a lossy mode decays, Im n_eff < 0
    assert np.iscomplexobj(np.asarray(shift.n_eff))
    assert np.asarray(shift.n_eff).imag < 0
    for field in (shift.delta_n_eff, shift.phase_per_length, shift.attenuation):
        assert np.isrealobj(np.asarray(field))
    assert "j" in repr(shift)
    # the conjugated weights of a lossless section are not what the lossy one
    # takes: on this very model the two weight sets differ by 5.8e-3 of their
    # norm (measured), gated at 1e-3, nine orders above the solver's round-off
    optical = _lossy_optical(coarse_mesh, LOSS)
    faces = _section(optical, _wave_port(optical, "wg"))[0]
    conjugated = _mode_weights(optical, "wg", F, None, faces, lossy=False)[2]
    unconjugated = _mode_weights(optical, "wg", F, None, faces, lossy=True)[2]
    relative = jnp.linalg.norm(unconjugated - conjugated) / jnp.linalg.norm(conjugated)
    assert relative > 1e-3


def _carrier_eps_model(mesh, dd, point, t):
    """The lossy model with ``t`` times the first-order carriers' permittivity.

    Each section element of the carrier regions gets
    :math:`\\varepsilon_e = n_{0,e}^2 + t\\,2 n_{0,e}\\Delta\\tilde n_e`, built
    here from the law's element means, independently of the shift's weights.
    """
    optical = _lossy_optical(mesh, LOSS)
    tets = _section(optical, _wave_port(optical, "wg"))[1]
    rows = np.isin(tets, np.concatenate([mesh.elements("rib"), mesh.elements("slab")]))
    dn, da = _means(dd, point, "nedeljkovic", optical, tets[rows], owner="test")
    delta = np.asarray(dn) - 0.5j * np.asarray(da) / K0
    n0 = cases.N_SI
    materials = dict(optical.materials)
    start = 0
    for region in ("rib", "slab"):
        elements = mesh.elements(region)
        eps = np.full(len(elements), n0**2, dtype=complex)
        inside = np.isin(tets[rows], elements)
        eps[np.searchsorted(elements, tets[rows][inside])] += t * 2 * n0 * delta[inside]
        start += int(inside.sum())
        materials[region] = gfem.MaterialField(eps_r=jnp.asarray(eps))
    assert start == int(rows.sum())
    return optical.replace(materials=materials)


def _n_eff(model):
    result = gfem.solve(model, gfem.PortMode("wg", F))
    return complex(np.asarray(result.gamma).ravel()[0] / (1j * K0))


def test_the_lossy_shift_equals_the_independent_mode_solves(coarse_mesh, coarse_dd):
    # Independent of the weights: full mode solves with the carrier regions'
    # section elements at eps + t 2 n0 dn~ (the carriers' law, scaled by t); the
    # derivative of n_eff at t = 0 is the first-order shift. A passive material
    # cannot take t < 0 (the imaginary part of eps would turn to gain), so the
    # difference is one-sided and Richardson-extrapolated: with the derivatives
    # n1, n2, n3 in t, D(s) = (n(s) - n(0)) / s = n1 + s n2 / 2 + s^2 n3 / 6 and
    # 2 D(s) - D(2 s) = n1 - s^2 n3 / 3 (the central difference's order). The
    # response is a series in t |dn~| / n0 ~ 1.7e-4 t, so n2 / n1 ~ 1e-5 (measured:
    # D(s) is off by 4.6e-7 relative at s = 0.1, linear in s) and the truncation
    # s^2 n3 / 3 is ~ 1e-9 relative (measured at s = 0.1 and 0.2, the larger
    # point: 4.2e-13 and 1.7e-12 absolute on the real part, 5e-14 and 1.9e-13
    # on the imaginary part, the s^2 law). Round-off: each solve is good to
    # delta ~ 1e-12 relative (separate solves differ by that across thread
    # counts), and the combination weighs the solves by 2 / s, 1.5 / s and
    # 1 / (2 s), so its round-off is under 5 delta |n| / s = 1.3e-10 absolute
    # at s = 0.1 (|n~_eff| = 2.57), i.e. 3.1e-7 of the smaller real part
    # (4.2e-4) and 5.3e-6 of the smaller imaginary part (2.5e-5). Gates 1e-6
    # (real) and 1e-5 (imaginary), above 2 x truncation + round-off at both
    # pairs (s, 2 s) = (0.1, 0.2) and (0.2, 0.4).
    shift = gfem.plasma_dispersion_shift(
        _lossy_optical(coarse_mesh, LOSS), coarse_dd, port="wg", frequency=F
    )
    for point in (0, 1):
        predicted = complex(shift.delta_n_eff[point], -shift.attenuation[point] / K0)
        free = _n_eff(_carrier_eps_model(coarse_mesh, coarse_dd, point, 0.0))
        values = {
            t: _n_eff(_carrier_eps_model(coarse_mesh, coarse_dd, point, t))
            for t in (0.1, 0.2, 0.4)
        }
        for s in (0.1, 0.2):
            derivative = 2 * (values[s] - free) / s - (values[2 * s] - free) / (2 * s)
            assert abs(derivative.real - predicted.real) < 1e-6 * abs(predicted.real)
            assert abs(derivative.imag - predicted.imag) < 1e-5 * abs(predicted.imag)


@pytest.mark.parametrize("name", ["delta_n_eff", "attenuation"])
def test_the_lossy_shift_gradient_in_the_cladding_loss_matches_finite_differences(
    coarse_mesh, coarse_dd, name
):
    def objective(loss):
        shift = gfem.plasma_dispersion_shift(
            _lossy_optical(coarse_mesh, loss), coarse_dd, port="wg", frequency=F
        )
        return getattr(shift, name)[1]

    # Fourth-order difference: truncation h^4 J^(5)/30, round-off 1.5 delta |J| / h
    # with delta ~ 1e-12 of one mode solve and |J| the complex shift (4.2e-4 in
    # the index, K0 times that in the attenuation). Relative to the derivative
    # (1.6e-6 in the index, 129 / m in the attenuation) the round-off bound at
    # h = 4e-3 is 9.7e-8 and 4.9e-9; the measured relative error at h = 4e-3,
    # 2e-3, 1e-3 stays at 1e-10 (index) and 3e-11 (attenuation), so the
    # truncation is under 2e-10 and both sit far below the 1e-6 gate.
    x = jnp.asarray(LOSS)
    # per unit loss tangent; measured |g| / |objective| 3.9e-3 (delta_n_eff)
    # and 1.3 (attenuation): the gate 1e-4 is a 39th of the smaller
    assert abs(float(jax.grad(objective)(x))) > 1e-4 * abs(float(objective(x)))
    assert_gradient_matches(objective, x, [np.array(1.0)], step=4e-3)


# --- a lossy carrier region -----------------------------------------------------

#: The carrier region's loss tangent: Im eps = 0.12, far above the carriers' own
#: 2 n0 |dn~| ~ 4e-3 per unit of the check's scale t, so both signs of t stay passive.
CARRIER_TAN = 0.01


def _lossy_carrier_optical(mesh, silicon=None):
    silicon = silicon or gfem.Material(eps_r=cases.N_SI**2, tan_delta=CARRIER_TAN)
    oxide = gfem.Material(eps_r=cases.N_OX**2)
    return gfem.Model(
        mesh,
        materials={"rib": silicon, "slab": silicon, "box": oxide, "clad": oxide},
        ports=[gfem.WavePort("wg", "front")],
    )


def test_a_lossy_carrier_region_makes_n_eff_complex_and_the_shift_real(
    coarse_mesh, coarse_dd
):
    shift = gfem.plasma_dispersion_shift(
        _lossy_carrier_optical(coarse_mesh), coarse_dd, port="wg", frequency=F
    )
    assert np.asarray(shift.n_eff).imag < 0
    for field in (shift.delta_n_eff, shift.phase_per_length, shift.attenuation):
        assert np.isrealobj(np.asarray(field))
    # the carriers lower the index and add loss
    assert float(shift.delta_n_eff[0]) < 0
    assert float(shift.attenuation[0]) > 0


def _lossy_carrier_model(mesh, dd, point, t):
    r"""The lossy-carrier model with ``t`` times the carriers' permittivity change.

    Each section element of the carrier regions gets
    :math:`\varepsilon_e = \tilde\varepsilon_0 + t\,2\tilde n_0\Delta\tilde n_e`
    with :math:`\tilde\varepsilon_0 = n_\mathrm{Si}^2(1 - i\tan\delta)`, written
    out here from the law's element means, independently of the shift's weights.
    """
    optical = _lossy_carrier_optical(mesh)
    tets = _section(optical, _wave_port(optical, "wg"))[1]
    rows = np.isin(tets, np.concatenate([mesh.elements("rib"), mesh.elements("slab")]))
    dn, da = _means(dd, point, "nedeljkovic", optical, tets[rows], owner="test")
    delta = np.asarray(dn) - 0.5j * np.asarray(da) / K0
    eps0 = cases.N_SI**2 * (1 - 1j * CARRIER_TAN)
    n0 = np.sqrt(eps0)
    materials = dict(optical.materials)
    for region in ("rib", "slab"):
        elements = mesh.elements(region)
        eps = np.full(len(elements), eps0, dtype=complex)
        inside = np.isin(tets[rows], elements)
        eps[np.searchsorted(elements, tets[rows][inside])] += t * 2 * n0 * delta[inside]
        materials[region] = gfem.MaterialField(eps_r=jnp.asarray(eps))
    return optical.replace(materials=materials)


def test_the_lossy_carrier_shift_equals_the_independent_mode_solves(
    coarse_mesh, coarse_dd
):
    shift = gfem.plasma_dispersion_shift(
        _lossy_carrier_optical(coarse_mesh), coarse_dd, port="wg", frequency=F
    )
    # Measured at t = 4, 2, 1 (the relative error, point 1 the larger): 8.2e-7,
    # 2.1e-7, 5.1e-8, the t^2 law of the central difference's truncation. At
    # t = 2 the truncation is 8.5e-11 absolute on the real part (4.2e-4) and
    # 7.7e-12 on the imaginary part (2.3e-5); the round-off bound delta |n| / t
    # with delta ~ 1e-12 (separate solves) is 1.7e-12 on both. Gates: 2 x
    # truncation + round-off, 1.8e-10 (real) and 2e-11 (imaginary), absolute.
    for point in (0, 1):
        predicted = complex(shift.delta_n_eff[point], -shift.attenuation[point] / K0)
        t = 2.0
        derivative = (
            _n_eff(_lossy_carrier_model(coarse_mesh, coarse_dd, point, t))
            - _n_eff(_lossy_carrier_model(coarse_mesh, coarse_dd, point, -t))
        ) / (2 * t)
        assert abs(derivative.real - predicted.real) < 1.8e-10
        assert abs(derivative.imag - predicted.imag) < 2e-11


def test_with_carriers_on_a_lossy_region_sets_the_square_of_the_complex_index(
    coarse_mesh, coarse_dd
):
    # eps = (n0~ + dn~)^2 with n0~ = sqrt(eps_r (1 - i tan)) and the loss moved
    # into eps_r, at every element of each carrier region: built here from the
    # element means of the law (the same operations as the model's: the same
    # numbers up to the round-off of the square, a few ulp).
    optical = _lossy_carrier_optical(coarse_mesh)
    doped = optical.with_carriers(coarse_dd, point=1, frequency=F)
    n0 = np.sqrt(cases.N_SI**2 * (1 - 1j * CARRIER_TAN))
    for region in ("rib", "slab"):
        material = doped.materials[region]
        assert material.tan_delta is None
        assert material.conductivity is None
        dn, da = _means(
            coarse_dd,
            1,
            "nedeljkovic",
            optical,
            coarse_mesh.elements(region),
            owner="test",
        )
        want = (n0 + np.asarray(dn) - 0.5j * np.asarray(da) / K0) ** 2
        np.testing.assert_allclose(np.asarray(material.eps_r), want, rtol=1e-13)


def test_the_lossy_carrier_resolve_agrees_with_the_shift_to_first_order(
    coarse_mesh, coarse_dd
):
    # a PortMode re-solve on the model with_carriers builds
    optical = _lossy_carrier_optical(coarse_mesh)
    shift = gfem.plasma_dispersion_shift(optical, coarse_dd, port="wg", frequency=F)
    n0 = complex(np.asarray(shift.n_eff))
    for point in (0, 1):
        exact = _n_eff(optical.with_carriers(coarse_dd, point=point, frequency=F)) - n0
        predicted = complex(shift.delta_n_eff[point], -shift.attenuation[point] / K0)
        # The first order drops the terms of order |dn~| / |n~_0| ~ 6e-4 / 3.5 =
        # 1.7e-4 of the shift (measured 1.05e-4 and 8.1e-5 at the two points);
        # the gate is 3e-4, 1.7 times that bound. The complex relative error
        # covers both parts (the imaginary part is 5e-2 of the real).
        assert abs(exact - predicted) < 3e-4 * abs(predicted)


#: A weakly lossy law of silicon's permittivity at F: eps_inf plus a Drude term
#: of 5e13 Hz (Re eps drops 0.02, Im eps = -3e-3 at F).
CARRIER_LAW = gfem.PermittivityLaw(
    eps_inf=cases.N_SI**2,
    terms=[gfem.Drude(plasma_frequency=5e13, damping=5e13)],
)


def _law_carrier_optical(mesh):
    silicon = gfem.Material(eps_r=CARRIER_LAW)
    oxide = gfem.Material(eps_r=cases.N_OX**2)
    return gfem.Model(
        mesh,
        materials={"rib": silicon, "slab": silicon, "box": oxide, "clad": oxide},
        ports=[gfem.WavePort("wg", "front")],
    )


def test_with_carriers_on_a_permittivity_law_region_evaluates_the_law_at_f(
    coarse_mesh, coarse_dd
):
    # eps = (n0~ + dn~)^2 with n0~ = sqrt(law(F)): built here from the law's
    # element means, the same operations as the model's (a few ulp of the square)
    optical = _law_carrier_optical(coarse_mesh)
    doped = optical.with_carriers(coarse_dd, point=1, frequency=F)
    n0 = np.sqrt(complex(CARRIER_LAW(F)))
    for region in ("rib", "slab"):
        material = doped.materials[region]
        assert material.tan_delta is None
        assert not isinstance(material.eps_r, gfem.PermittivityLaw)
        dn, da = _means(
            coarse_dd,
            1,
            "nedeljkovic",
            optical,
            coarse_mesh.elements(region),
            owner="test",
        )
        want = (n0 + np.asarray(dn) - 0.5j * np.asarray(da) / K0) ** 2
        np.testing.assert_allclose(np.asarray(material.eps_r), want, rtol=1e-13)


def test_the_law_carrier_resolve_agrees_with_the_shift_to_first_order(
    coarse_mesh, coarse_dd
):
    optical = _law_carrier_optical(coarse_mesh)
    shift = gfem.plasma_dispersion_shift(optical, coarse_dd, port="wg", frequency=F)
    n0 = complex(np.asarray(shift.n_eff))
    for point in (0, 1):
        exact = _n_eff(optical.with_carriers(coarse_dd, point=point, frequency=F)) - n0
        predicted = complex(shift.delta_n_eff[point], -shift.attenuation[point] / K0)
        # as the lossy-carrier check: the first order drops terms of order
        # |dn~| / |n~_0| ~ 1.7e-4 of the shift (measured 1.05e-4 and 8.1e-5);
        # gate 3e-4, 1.7 times that bound
        assert abs(exact - predicted) < 3e-4 * abs(predicted)


def test_a_blend_end_in_a_carrier_region_is_refused(coarse_mesh, coarse_dd):
    law = gfem.PermittivityLaw(terms=[gfem.Drude(plasma_frequency=3e12, damping=1e11)])
    blend = gfem.MaterialField.interpolate(
        np.full(len(coarse_mesh.elements("rib")), 0.5),
        gfem.Material(eps_r=law),
        gfem.Material(eps_r=cases.N_SI**2),
    )
    silicon = gfem.Material(eps_r=cases.N_SI**2)
    oxide = gfem.Material(eps_r=cases.N_OX**2)
    optical = gfem.Model(
        coarse_mesh,
        materials={"rib": blend, "slab": silicon, "box": oxide, "clad": oxide},
        ports=[gfem.WavePort("wg", "front")],
    )
    with pytest.raises(NotImplementedError, match=r"'rib'.*density blend"):
        optical.with_carriers(coarse_dd, point=0, frequency=F)
    with pytest.raises(NotImplementedError, match=r"'rib'.*density blend"):
        gfem.plasma_dispersion_shift(optical, coarse_dd, port="wg", frequency=F)
