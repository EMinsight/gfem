r"""The port mode on a designed section: a law-end density blend on a wave port face.

The section holds the blend's high-frequency limit in its permittivity and one
affine slot per blend part, so a blend at a uniform density must give the mode
of the material it stands for. The cases are the WR-90 guide of
`designed_section_cases`: its ``air`` region is a blend of two ends, one at
least a permittivity law.

Tolerances. The mode comes from a sparse shift-and-invert eigensolve with a
backward error of 1e-12 or less on this mesh, so two assemblies of one
operator (a blend's mass plus its parts, against the law itself) agree to the
eigensolve's error, not to round-off of one product. Observed on one platform:
1e-15 relative in the propagation constant and 1e-14 in the dispersion. The
comparisons allow ``1e-10`` for other BLAS and sparse-factorization orders.
"""

import dataclasses
import itertools
import math

import designed_section_cases as dc
import jax
import jax.numpy as jnp
import numpy as np
import pytest
import scipy.constants
from finite_differences import assert_gradient_matches, unit_directions

import gfem
from gfem._engine import cache, wave_ports
from gfem._engine.driven import DrivenRule
from gfem._line_section import line_section
from gfem._port_section import port_section
from gfem.shape import boundary_morph

C0 = scipy.constants.c
F = (9 * dc.GHZ, 10.5 * dc.GHZ, 12 * dc.GHZ)

#: Relative agreement of two assemblies of one operator: the eigensolve's
#: backward error (1e-12 at most) times the conditioning of the guide's mesh
#: seen by the mode (at most ~1e2), over a factor 1e-2 for the sum of two
#: positive terms: 1e-10 bounds it with a decade of margin.
ASSEMBLY_RTOL = 1e-10


def _relative(a, b):
    return np.abs(np.asarray(a) - np.asarray(b)) / np.abs(np.asarray(b))


def _constant_equivalent(material):
    return dc.guide_model(material)


# --- the section is the end material at an end density ------------------------


@pytest.mark.parametrize("scheme", dc.SCHEMES)
@pytest.mark.parametrize("density", [0.0, 1.0])
def test_a_face_blend_at_an_end_density_is_its_end_material(scheme, density):
    mesh = dc.guide_mesh()
    # a lossy constant end beside a law end: both kinds of part at once
    void = gfem.Material(eps_r=2.0, tan_delta=0.01)
    solid = gfem.Material(eps_r=dc.LORENTZ_B)
    field = dc.blend(dc.uniform(mesh, density), void, solid, scheme)
    got = dc.modes(dc.guide_model(field, mesh), F)
    end = void if density == 0.0 else solid
    want = dc.modes(dc.guide_model(end, mesh), F)
    assert _relative(got.gamma, want.gamma).max() <= ASSEMBLY_RTOL
    assert _relative(got.n_g, want.n_g).max() <= ASSEMBLY_RTOL


# --- a linear blend of Lorentz ends is one law ---------------------------------


def _scaled(law, weight):
    (term,) = law.terms
    return (
        weight * law.eps_inf,
        dataclasses.replace(term, delta_eps=weight * term.delta_eps),
    )


def test_a_uniform_linear_blend_of_two_lorentz_ends_is_one_law():
    mesh = dc.guide_mesh()
    rho = 0.3
    # eps = (1 - rho)(a_inf + chi_a) + rho (b_inf + chi_b): one law whose
    # eps_inf adds the ends' and whose terms are the two scaled ones
    (inf_a, term_a), (inf_b, term_b) = (
        _scaled(dc.LORENTZ_A, 1 - rho),
        _scaled(dc.LORENTZ_B, rho),
    )
    one = gfem.PermittivityLaw(eps_inf=inf_a + inf_b, terms=[term_a, term_b])
    field = dc.blend(dc.uniform(mesh, rho), dc.LORENTZ_A, dc.LORENTZ_B, "linear")
    got = dc.modes(dc.guide_model(field, mesh), F)
    want = dc.modes(dc.guide_model(gfem.Material(eps_r=one), mesh), F)
    assert _relative(got.n_eff, want.n_eff).max() <= ASSEMBLY_RTOL
    assert _relative(got.n_g, want.n_g).max() <= ASSEMBLY_RTOL
    # beta_2 is a second derivative of the same series: one more order of the
    # series' coefficients (each a sum of the same terms) costs a decade
    assert _relative(got.beta_2, want.beta_2).max() <= 10 * ASSEMBLY_RTOL


# --- the index scheme at one frequency is a constant section -------------------


@pytest.mark.parametrize("frequency", [9.5 * dc.GHZ, 11.5 * dc.GHZ])
def test_an_index_blend_is_the_constant_section_of_its_permittivity_at_each_frequency(
    frequency,
):
    mesh = dc.guide_mesh()
    rho = 0.4
    # n - i kappa blends linearly, on the branch kappa >= 0: the permittivity
    # of the blend is written out from the Lorentz formula, not from the field
    index = [
        np.sqrt(dc.lorentz(law, frequency) + 0j) for law in (dc.LORENTZ_A, dc.LORENTZ_B)
    ]
    index = [-n if n.imag > 0 else n for n in index]
    eps = ((1 - rho) * index[0] + rho * index[1]) ** 2
    field = dc.blend(dc.uniform(mesh, rho), dc.LORENTZ_A, dc.LORENTZ_B, "index")
    got = dc.modes(dc.guide_model(field, mesh), [frequency])
    constant = gfem.Material(eps_r=eps.real, tan_delta=-eps.imag / eps.real)
    want = dc.modes(dc.guide_model(constant, mesh), [frequency])
    # the lossy constant carries tan delta through a product that rounds once
    assert _relative(got.gamma, want.gamma).max() <= ASSEMBLY_RTOL


# --- the exact frequency derivatives follow differences ------------------------


def _gamma(model, frequency):
    return complex(dc.modes(model, [frequency]).gamma[0])


def test_the_frequency_derivative_of_a_face_blend_matches_differences():
    mesh = dc.guide_mesh()
    field = dc.blend(dc.random_density(mesh), dc.LORENTZ_A, dc.LORENTZ_B, "index")
    model = dc.guide_model(field, mesh)
    f0 = 10 * dc.GHZ
    # Five-point central difference of order four in f: the truncation is
    # h^4 F^(5) / 30 for F = gamma(f). F is analytic away from the guide's cutoff
    # (6.56 GHz, a square-root branch point of gamma at distance d = 3.4 GHz
    # from f0) and the Lorentz poles (20 GHz and further), so Cauchy's bound
    # F^(5)/F' <= 4!/d^4 gives a relative truncation of at most
    # (4!/30)(h/d)^4 = 0.8 (h/d)^4 = 3.7e-8 at h = f0/200 (measured 2e-10; it
    # falls by 16 per halving of h, as h^4 does). Round-off is gamma's
    # eigensolve error (1e-12 at most, 1e-15 observed) over h/f0 = 5e-3:
    # 2e-10 at most. The tolerance 1e-7 bounds their sum.
    h = f0 / 200
    g = {k: _gamma(model, f0 + k * h) for k in (-2, -1, 1, 2)}
    dgamma_df = (g[-2] - 8 * g[-1] + 8 * g[1] - g[2]) / (12 * h)
    n_g = (C0 / 1j) * dgamma_df / (2 * math.pi)
    exact = complex(dc.modes(model, [f0]).n_g[0])
    assert abs(n_g - exact) / abs(exact) <= 1e-7
    # beta_2 is (1/c) d n_g / d omega
    ng = {k: complex(dc.modes(model, [f0 + k * h]).n_g[0]) for k in (-2, -1, 1, 2)}
    dng_df = (ng[-2] - 8 * ng[-1] + 8 * ng[1] - ng[2]) / (12 * h)
    beta_2 = dng_df / (2 * math.pi * C0)
    exact_2 = complex(dc.modes(model, [f0]).beta_2[0])
    # one more derivative of F: the same bound with n_g' = F''/..., whose
    # fifth derivative the Cauchy estimate scales by a factor 5 more (the
    # exponent of d grows by one order of 1/d, times h/d at most): below
    # 5 * 3.7e-8 = 2e-7 (measured 5e-8); the round-off of n_g (1e-12 at
    # most) over h/f0 is 2e-10. The tolerance 1e-6 bounds their sum.
    assert abs(beta_2 - exact_2) / abs(exact_2) <= 1e-6


# --- the elements off the face are not read ------------------------------------


def test_the_port_mode_reads_a_law_blend_away_from_its_face():
    mesh = dc.guide_mesh()
    rho = dc.random_density(mesh)
    face = dc.face_elements(mesh)
    assert face.any()
    assert (~face).any()
    other = np.where(face, rho, 1.0 - rho)
    reads = [
        dc.modes(
            dc.guide_model(dc.blend(r, dc.LORENTZ_A, dc.LORENTZ_B, "index"), mesh), F
        )
        for r in (rho, other)
    ]
    # the section holds the same triangles' material: the same operator
    assert _relative(reads[1].gamma, reads[0].gamma).max() <= 1e-12
    # and the face's density does enter
    moved = np.where(face, 1.0 - rho, rho)
    third = dc.modes(
        dc.guide_model(dc.blend(moved, dc.LORENTZ_A, dc.LORENTZ_B, "index"), mesh), F
    )
    assert _relative(third.gamma, reads[0].gamma).max() >= 1e-3


# --- refusals -------------------------------------------------------------------


def test_a_face_blend_element_with_non_positive_real_permittivity_raises():
    mesh = dc.guide_mesh()
    rho = np.zeros(len(mesh.elements("air")))
    rho[np.flatnonzero(dc.face_elements(mesh))[0]] = 1.0
    field = dc.blend(rho, gfem.Material(), gfem.Material(eps_r=dc.DRUDE), "linear")
    with pytest.raises(ValueError, match=r"region 'air'.*Re eps"):
        dc.modes(dc.guide_model(field, mesh), F)


def test_a_lossless_pole_of_a_face_blend_end_raises():
    mesh = dc.guide_mesh()
    pole = gfem.PermittivityLaw(
        eps_inf=2.0,
        terms=[
            gfem.Lorentz(delta_eps=1.0, resonance_frequency=10.5 * dc.GHZ, damping=0.0)
        ],
    )
    field = dc.blend(dc.uniform(mesh, 0.5), gfem.Material(), gfem.Material(eps_r=pole))
    with pytest.raises(ValueError, match=r"lossless pole.*region 'air'"):
        dc.modes(dc.guide_model(field, mesh), F)


def test_an_absorbing_edge_beside_a_face_blend_raises():
    mesh = dc.guide_mesh()
    field = dc.blend(dc.uniform(mesh, 0.5), dc.LORENTZ_A, dc.LORENTZ_B)
    model = dc.guide_model(field, mesh, boundaries=[gfem.Absorbing("walls")])
    with pytest.raises(
        NotImplementedError, match=r"Absorbing surface 'walls'.*region 'air'.*blend"
    ):
        dc.modes(model, F)


def test_a_layer_grid_away_from_the_line_port_leaves_the_mode(tmp_path):
    # core2 touches port2 only: p1's line section never reads its pixels
    import line_port_cases as lp

    mesh = gfem.Mesh.from_gmsh(lp.write_guide(tmp_path / "guide.msh"), length_unit="mm")
    grid = gfem.design.LayerGrid(mesh, "core2", pitch=0.5e-3)

    def model(value):
        rho = grid.to_elements(np.full(grid.shape, value))
        core2 = gfem.MaterialField.interpolate(
            rho, gfem.Material(), gfem.Material(eps_r=4.0)
        )
        return gfem.Model(
            mesh,
            materials={
                "clad": gfem.Material(),
                "core1": gfem.Material(eps_r=2.0),
                "core2": core2,
            },
            boundaries=[gfem.PEC("side")],
            ports=[gfem.WavePort("p1", "port1"), gfem.WavePort("p2", "port2")],
        )

    problem = gfem.PortMode("p1", lp.FREQUENCY, polarization="Ez")
    a, b = (gfem.solve(model(v), problem, options=dc.OPTIONS) for v in (0.2, 0.8))
    # the same section, hence the same operator: the eigensolve's own error
    assert _relative(a.gamma, b.gamma).max() <= ASSEMBLY_RTOL


# --- the section ---------------------------------------------------------------


def test_a_face_blend_section_round_trips_through_a_job_file(tmp_path):
    mesh = dc.guide_mesh()
    field = dc.blend(dc.random_density(mesh), dc.LORENTZ_A, dc.LORENTZ_B, "index")
    model = dc.guide_model(field, mesh)
    problem = gfem.PortMode("p1", F)
    result = gfem.Job(model, problem, dc.OPTIONS).run(tmp_path / "out")
    again = gfem.load_result(tmp_path / "out")
    a, b = result.e_field._space.section, again.e_field._space.section
    assert [r for r, _ in b.blends] == [r for r, _ in a.blends] == ["air"]
    assert b.blends[0][1] == a.blends[0][1]
    # the codec writes and reads the same float bits: equality, not a tolerance
    np.testing.assert_array_equal(b.blend_index, a.blend_index)
    np.testing.assert_array_equal(b.blend_rho, a.blend_rho)
    np.testing.assert_array_equal(np.asarray(b.eps_nn), np.asarray(a.eps_nn))
    np.testing.assert_array_equal(np.asarray(again.gamma), np.asarray(result.gamma))
    points = np.array([[5e-3, 5e-3, 0.0], [15e-3, 5e-3, 0.0]])
    np.testing.assert_array_equal(
        np.asarray(again.e_field.at(points)), np.asarray(result.e_field.at(points))
    )


def test_the_section_holds_the_blend_limit_and_reads_the_blend_at_a_frequency():
    mesh = dc.guide_mesh()
    rho = dc.random_density(mesh)
    field = dc.blend(rho, dc.LORENTZ_A, dc.LORENTZ_B, "linear")
    model = dc.guide_model(field, mesh)
    section = port_section(model, model.ports[0])
    # stored: the eps_inf limit; at a frequency: the blend of the ends
    on_face = np.flatnonzero(dc.face_elements(mesh))
    assert len(section.blends) == 1
    assert (np.asarray(section.blend_index) == 0).all()
    f = 10 * dc.GHZ
    eps_tt, eps_nn = section.eps_at(f)
    w = np.asarray(section.blend_rho)
    want = (1 - w) * dc.lorentz(dc.LORENTZ_A, f) + w * dc.lorentz(dc.LORENTZ_B, f)
    np.testing.assert_allclose(eps_nn, want, rtol=1e-14)
    np.testing.assert_allclose(eps_tt[:, 0, 0], want, rtol=1e-14)
    np.testing.assert_allclose(section.eps_nn.real, (1 - w) * 2.0 + w * 4.0, rtol=1e-14)
    assert len(on_face) > 0


# --- a driven solve reads the same section ---------------------------------------


@pytest.mark.parametrize("density", [0.0, 1.0])
def test_a_driven_solve_with_a_blend_on_a_wave_port_face_is_its_end_material(density):
    mesh = dc.guide_mesh()
    field = dc.blend(dc.uniform(mesh, density), dc.LORENTZ_A, dc.LORENTZ_B, "linear")
    problem = gfem.Driven(frequency=np.array(F))
    got = gfem.solve(
        dc.guide_model(field, mesh, ports=("p1", "p2")), problem, options=dc.OPTIONS
    )
    end = dc.LORENTZ_A if density == 0.0 else dc.LORENTZ_B
    want = gfem.solve(
        dc.guide_model(gfem.Material(eps_r=end), mesh, ports=("p1", "p2")),
        problem,
        options=dc.OPTIONS,
    )
    # one direct solve of two assemblies of one operator: backward error
    # ~1e-14 times the condition of the 3D curl-curl system (~1e3 here) on
    # S of order 1
    np.testing.assert_allclose(
        np.asarray(got.s.values), np.asarray(want.s.values), rtol=0, atol=1e-9
    )


# --- the pencil's series ---------------------------------------------------------


def test_the_series_of_a_blend_part_is_its_scalar_to_third_order():
    from gfem._engine.port_mode import BlendPartScalar, PortModeSpace

    mesh = dc.guide_mesh()
    # a lossy constant end beside a law end gives the three parts of the
    # index scheme: void, solid and cross
    field = dc.blend(
        dc.uniform(mesh, 0.4),
        gfem.Material(eps_r=2.0, tan_delta=0.02),
        gfem.Material(eps_r=dc.LORENTZ_B),
        "index",
    )
    model = dc.guide_model(field, mesh)
    space = PortModeSpace(port_section(model, model.ports[0]), 2)
    scalars = [e for e in space.pencil.extra if isinstance(e, BlendPartScalar)]
    assert [s.part.name for s in scalars] == ["void", "solid", "cross"]
    scale = space.section.scale
    k0 = 2 * math.pi * 10 * dc.GHZ / C0 * scale
    for scalar in scalars:
        c = scalar.taylor(k0)
        np.testing.assert_allclose(c[0], scalar(k0), rtol=1e-14)
        # The truncation of a series to third order leaves c_4 h^4 + O(h^5):
        # halving h divides the error by 16 (by 8 or 32 if c_3 or c_4's order
        # were wrong). h = k0/20 keeps the error (~1e-6 of the value) far above
        # round-off (1e-16) and the O(h^5) correction below 10 percent.
        errors = []
        for h in (k0 / 20, k0 / 40):
            series = sum(c[n] * h**n for n in range(4))
            errors.append(abs(scalar(k0 + h) - series))
        if scalar.part.name == "void":
            # a constant end: -k0^2 times a constant is a polynomial of degree
            # two, which the series holds exactly up to round-off
            assert max(errors) <= 1e-14 * abs(scalar(k0))
            continue
        assert 13 <= errors[0] / errors[1] <= 19
        # and the slope is the series' first coefficient
        np.testing.assert_allclose(scalar.slope(k0), c[1], rtol=1e-12)


# --- the density gradient ---------------------------------------------------------

#: The voltage path of the guide's face: wall to wall across the narrow side at
#: x = 7 mm. Z_PV is a path integral of the mode's field, smooth in the mesh
#: only while the path crosses no element corner as the mesh moves: x = 9.1 mm
#: and 16 mm do (the difference of Z_PV along a wall displacement breaks at the
#: first step), 7 mm does not (the four differences of a probe along a
#: direction agree to 1e-3 relative, a smooth function).
PATH = ((7.0e-3, 0.0, 0.0), (7.0e-3, 10.16e-3, 0.0))
#: Points on the face (m), inside its elements, where the field is read.
POINTS = np.array([[9.1e-3, 3.3e-3, 0.0], [14.2e-3, 6.1e-3, 0.0]])
#: The mode's backward error, tight so the differences see the gradient.
TIGHT = dataclasses.replace(dc.OPTIONS, port_mode_tolerance=1e-12)


def _functional(result, frequencies, scale):
    """``Im gamma / k0``, the impedance and the field energy at the points.

    The field term is the squared modulus, which does not depend on the phase
    of the mode; ``scale`` brings it to order one.
    """
    k0 = 2 * math.pi * jnp.asarray(frequencies) / C0
    value = jnp.sum((result.gamma / k0).imag)
    value += jnp.sum(result.Z_PV.real / 100.0)
    value += jnp.sum(jnp.abs(result.e_field.at(POINTS)) ** 2) / scale
    return value


def _blend_objective(mesh, frequencies, scheme):
    problem = gfem.PortMode("p1", frequencies)

    def solve(p):
        field = dc.blend(p, dc.LORENTZ_A, dc.LORENTZ_B, scheme)
        model = dc.guide_model(field, mesh, voltage_path=PATH)
        return gfem.solve(model, problem, options=TIGHT)

    base = solve(jnp.asarray(dc.uniform(mesh, 0.5)))
    scale = float(jnp.sum(jnp.abs(base.e_field.at(POINTS)) ** 2))
    return lambda p: _functional(solve(p), frequencies, scale)


@pytest.mark.parametrize("frequencies", [(10 * dc.GHZ,), F], ids=["f1", "f3"])
@pytest.mark.parametrize("scheme", ["linear", "simp", "index"])
def test_the_density_gradient_of_a_face_blend_matches_differences(scheme, frequencies):
    mesh = dc.guide_mesh()
    objective = _blend_objective(mesh, frequencies, scheme)
    rho = jnp.asarray(dc.random_density(mesh))
    face = dc.face_elements(mesh)
    rng = np.random.default_rng(3)
    # directions on the face's elements: the others are read by no mode
    directions = []
    for full in unit_directions(rng, rho.shape, 3):
        on_face = full * face
        directions.append(on_face / np.linalg.norm(on_face))
    grad = np.asarray(jax.grad(objective)(rho))
    assert np.abs(grad[face]).max() > 0
    # the elements behind the face are not read: an exact zero
    assert np.abs(grad[~face]).max() == 0
    # Fourth-order difference at h = 1e-2 along a unit direction over the
    # face's 44 elements: a unit step moves each density by at most h, and
    # the objective is a smooth function of the density of scale 1 (the
    # ends' permittivities differ by about 2, the guide is far from cutoff),
    # so the truncation h^4 J^(5) / 30 is below 1e-8 J'; the round-off is
    # the mode's backward error 1e-12 times 1.5 / h, 2e-10 relative to J,
    # and J' along a unit direction is about 1e-1 J, so about 2e-9 relative
    # at most. Measured: 2e-11 to 6e-12 for h from 2.5e-3 to 2e-2, flat in h,
    # so round-off, not truncation. The gate 1e-8 is that bound with a margin
    # of 5, and 30 times the measured error.
    assert_gradient_matches(objective, rho, directions, step=1e-2, rel=1e-8, grad=grad)


# --- the node and the bend gradients beside a blend ---------------------------------

#: The guide's width (m): its x = A side wall is the moving one.
WIDTH = 22.86e-3


def test_the_node_gradient_beside_a_face_blend_matches_differences():
    mesh = dc.guide_mesh()
    field = dc.blend(dc.random_density(mesh), dc.LORENTZ_A, dc.LORENTZ_B, "index")
    model = dc.guide_model(field, mesh, voltage_path=PATH, ports=("p1", "p2"))
    # the side wall moves, the ports' faces slide along it
    morph = boundary_morph(
        model,
        "walls",
        where=lambda x: x[:, 0] > WIDTH - 1e-9,
        sliding_ports=("p1", "p2"),
    )
    f0 = (10 * dc.GHZ,)
    problem = gfem.PortMode("p1", f0)

    def objective(t):
        result = gfem.solve(model.replace(mesh=morph(t)), problem, options=TIGHT)
        k0 = 2 * math.pi * f0[0] / C0
        return (result.gamma[0] / k0).imag + result.Z_PV[0].real / 100.0

    t = jnp.zeros(morph.n_params)
    rng = np.random.default_rng(4)
    # Fourth-order difference at h = 2e-5 m of the wall's total displacement
    # (a unit direction over the wall's nodes): 9e-4 of the guide's width, so
    # the truncation (h/A)^4 J^(5)/J' is below 1e-12 for an objective of the
    # width's scale, and the round-off is the mode's backward error 1e-12
    # times 1.5 / (h/A) = 1.7e-9 relative to J, against J' ~ J by a
    # directional derivative of order one: 2e-9 at most, and the gate 1e-8
    # keeps a margin of 5 over it.
    assert_gradient_matches(
        objective, t, unit_directions(rng, t.shape, 3), step=2e-5, rel=1e-8
    )


def test_the_bend_radius_gradient_beside_a_blend_matches_differences():
    mesh = dc.guide_mesh()
    field = dc.blend(dc.random_density(mesh), dc.LORENTZ_A, dc.LORENTZ_B, "linear")
    model = dc.guide_model(field, mesh)
    f0 = 10 * dc.GHZ
    radius = 30e-3

    def objective(r):
        bend = gfem.Bend(r, outward="+x", at=(WIDTH / 2, 0.0, 0.0))
        problem = gfem.PortMode("p1", (f0,), bend=bend)
        return jnp.imag(gfem.solve(model, problem, options=TIGHT).gamma[0])

    # the step is 1e-3 of the distance from the bend's axis to the nearest
    # wall (30 mm - 11.43 mm): the truncation (h/rho)^4 is 1e-12 and the
    # round-off 1.5 * eps * |gamma| / (h |f'|), with gamma 4.4e2, f' of order
    # gamma / rho and the mode's backward error eps = 1e-12, is 1e-7 at most.
    # Measured 5e-12 to 7e-11 for h from 5e-6 to 5e-5 m: the gate 1e-8 sits
    # 100 times over it, and the bound above is its worst case.
    rho = radius - WIDTH / 2
    assert_gradient_matches(
        objective, jnp.asarray(radius), [1.0], step=1e-3 * rho, rel=1e-8
    )


# --- the driven problem on the same blend ------------------------------------------


def test_a_driven_s_gradient_with_a_blend_on_the_measuring_face_matches_differences():
    mesh = dc.guide_mesh()
    problem = gfem.Driven(frequency=np.array([9 * dc.GHZ, 11 * dc.GHZ]))

    def objective(p):
        field = dc.blend(p, dc.LORENTZ_A, dc.LORENTZ_B, "index")
        model = dc.guide_model(field, mesh, ports=("p1", "p2"))
        s = gfem.solve(model, problem, options=TIGHT).s.values
        return jnp.sum(jnp.abs(s) ** 2) + jnp.sum(jnp.real((0.3 - 0.7j) * s))

    rho = jnp.asarray(dc.random_density(mesh))
    rng = np.random.default_rng(6)
    # One direct solve of the 3D system: backward error ~1e-14 times its
    # condition number (~1e3), so a relative noise of 1e-11 in each sample,
    # times 1.5 / h = 150 at h = 1e-2, and J' about 1e-1 J along a unit
    # direction: 2e-8 at most, measured 3e-10 (flat for h from 5e-3 to 5e-2).
    # The gate 1e-7 is the bound with a margin of 5.
    assert_gradient_matches(
        objective, rho, unit_directions(rng, rho.shape, 3), step=1e-2, rel=1e-7
    )


# --- the kept port couplings follow the density -----------------------------------


def test_kept_ports_rebuild_when_the_blend_density_changes(monkeypatch):
    mesh = dc.guide_mesh()
    face = dc.face_elements(mesh)
    sweeps = []
    real = wave_ports.swept_once

    def spy(*args, **kwargs):
        sweeps.append(1)
        return real(*args, **kwargs)

    monkeypatch.setattr(wave_ports, "swept_once", spy)
    cache._DISCRETIZATIONS.clear()
    base = dc.random_density(mesh)
    problem = gfem.Driven(frequency=np.array([10 * dc.GHZ]))

    def kept(rho):
        field = dc.blend(rho, dc.LORENTZ_A, dc.LORENTZ_B, "linear")
        model = dc.guide_model(field, mesh, ports=("p1", "p2"))
        rule = DrivenRule(model, problem, dc.OPTIONS)
        rule.system(model)
        return cache.cached(rule.operator(model).built).ports

    first = kept(base)
    n = len(sweeps)
    assert n == 2  # one port mode sweep per wave port surface
    assert kept(base) is first
    assert len(sweeps) == n
    # a density off both faces is read by no port mode: the couplings stay
    # (the elements behind port2's face are that port's own: keep the density
    # of every element with a face on either port plane)
    nodes = np.asarray(mesh.nodes)
    tets = np.asarray(mesh.volume_elements)[mesh.elements("air")]
    z = nodes[tets][:, :, 2]
    touching = ((z <= 1e-9).sum(axis=1) >= 3) | ((z >= z.max() - 1e-9).sum(axis=1) >= 3)
    interior = base.copy()
    interior[~touching] = 0.3
    assert kept(interior) is first
    assert len(sweeps) == n
    # a density on port1's face changes its section: both couplings rebuild
    moved = base.copy()
    moved[face] = np.clip(moved[face] + 0.1, 0.0, 1.0)
    second = kept(moved)
    assert second is not first
    assert len(sweeps) == 2 * n


# --- a law blend at an Ez line port -------------------------------------------

#: The slab's line port frequencies (Hz), around 1.55 um.
LINE_F = (190 * dc.THZ, dc.SLAB_FREQUENCY, 200 * dc.THZ)

#: Relative agreement of two assemblies of one line operator: the 1D
#: problem's eigensolve backward error (1e-12 at most) times the conditioning
#: of the slab's line mesh seen by the mode (at most ~1e2), over a factor
#: 1e-2 for the sum of two positive terms: 1e-10 bounds it with a decade of
#: margin, as for the face.
LINE_RTOL = 1e-10


@pytest.fixture(scope="module")
def slab(tmp_path_factory):
    return dc.slab_mesh(tmp_path_factory.mktemp("slab"))


@pytest.mark.parametrize("scheme", dc.SCHEMES)
@pytest.mark.parametrize("density", [0.0, 1.0])
def test_a_line_blend_at_an_end_density_is_its_end_material(slab, scheme, density):
    # a lossy constant end beside a law end: both kinds of part at once
    void = gfem.Material(eps_r=2.0, tan_delta=0.01)
    solid = gfem.Material(eps_r=dc.SLAB_B)
    field = dc.blend(dc.uniform_in(slab, "core", density), void, solid, scheme)
    got = dc.slab_modes(dc.slab_model(field, slab), LINE_F)
    end = void if density == 0.0 else solid
    want = dc.slab_modes(dc.slab_model(end, slab), LINE_F)
    assert _relative(got.gamma, want.gamma).max() <= LINE_RTOL
    assert _relative(got.n_g, want.n_g).max() <= LINE_RTOL


def test_a_uniform_line_blend_of_two_lorentz_ends_is_one_law(slab):
    rho = 0.3
    # eps = (1 - rho)(a_inf + chi_a) + rho (b_inf + chi_b): one law whose
    # eps_inf adds the ends' and whose terms are the two scaled ones
    (inf_a, term_a), (inf_b, term_b) = (
        _scaled(dc.SLAB_A, 1 - rho),
        _scaled(dc.SLAB_B, rho),
    )
    one = gfem.PermittivityLaw(eps_inf=inf_a + inf_b, terms=[term_a, term_b])
    field = dc.blend(dc.uniform_in(slab, "core", rho), dc.SLAB_A, dc.SLAB_B, "linear")
    got = dc.slab_modes(dc.slab_model(field, slab), LINE_F)
    want = dc.slab_modes(dc.slab_model(gfem.Material(eps_r=one), slab), LINE_F)
    assert _relative(got.n_eff, want.n_eff).max() <= LINE_RTOL
    assert _relative(got.n_g, want.n_g).max() <= LINE_RTOL
    # beta_2 is a second derivative of the same series: one more order of the
    # series' coefficients costs a decade
    assert _relative(got.beta_2, want.beta_2).max() <= 10 * LINE_RTOL


def test_the_line_section_holds_the_blend_limit_and_reads_the_blend_at_a_frequency(
    slab,
):
    from gfem._line_section import line_section

    rho = dc.random_in(slab, "core")
    field = dc.blend(rho, dc.SLAB_A, dc.SLAB_B, "linear")
    model = dc.slab_model(field, slab)
    section = line_section(model, model.ports[0])
    assert [r for r, _ in section.blends] == ["core"]
    on = np.asarray(section.blend_index) == 0
    assert on.any()
    assert not on.all()  # the clad is no blend
    w = np.asarray(section.blend_rho)
    f = dc.SLAB_FREQUENCY
    want = (1 - w) * dc.lorentz(dc.SLAB_A, f) + w * dc.lorentz(dc.SLAB_B, f)
    np.testing.assert_allclose(section.eps_at(f)[on], want[on], rtol=1e-14)
    np.testing.assert_allclose(
        section.eps[on].real, ((1 - w) * 2.0 + w * 3.0)[on], rtol=1e-14
    )
    # the clad segments keep their constant permittivity
    np.testing.assert_array_equal(section.eps_at(f)[~on], section.eps[~on])


def test_an_hz_line_port_refuses_a_law_blend(slab):
    field = dc.blend(dc.uniform_in(slab, "core", 0.5), dc.SLAB_A, dc.SLAB_B)
    model = dc.slab_model(field, slab)
    with pytest.raises(
        NotImplementedError, match=r"region 'core'.*Hz line port.*Ez polarization"
    ):
        dc.slab_modes(model, dc.SLAB_FREQUENCY, "Hz")


def test_an_absorbing_end_beside_a_line_blend_raises(slab):
    # the line's ends are in the cladding: put the blend there
    field = dc.blend(dc.uniform_in(slab, "clad", 0.5), dc.SLAB_A, dc.SLAB_B)
    model = dc.slab_model(
        gfem.Material(eps_r=4.0), slab, clad=field, boundaries=[gfem.Absorbing("outer")]
    )
    with pytest.raises(
        NotImplementedError, match=r"absorbing end.*region 'clad'.*blend"
    ):
        dc.slab_modes(model, dc.SLAB_FREQUENCY)


def test_a_line_blend_element_with_non_positive_real_permittivity_raises(slab):
    field = dc.blend(dc.uniform_in(slab, "core", 0.5), dc.SLAB_A, dc.SLAB_METAL)
    with pytest.raises(ValueError, match=r"region 'core'.*Re eps"):
        dc.slab_modes(dc.slab_model(field, slab), dc.SLAB_FREQUENCY)


def test_a_line_blend_section_round_trips_through_a_job_file(slab, tmp_path):
    field = dc.blend(dc.random_in(slab, "core"), dc.SLAB_A, dc.SLAB_B, "index")
    model = dc.slab_model(field, slab)
    problem = gfem.PortMode("p1", dc.SLAB_FREQUENCY, polarization="Ez")
    result = gfem.Job(model, problem, dc.OPTIONS).run(tmp_path / "out")
    again = gfem.load_result(tmp_path / "out")
    a, b = result.e_field._space.section, again.e_field._space.section
    assert [r for r, _ in b.blends] == [r for r, _ in a.blends] == ["core"]
    assert b.blends[0][1] == a.blends[0][1]
    # the codec writes and reads the same float bits: equality, not a tolerance
    np.testing.assert_array_equal(b.blend_index, a.blend_index)
    np.testing.assert_array_equal(b.blend_rho, a.blend_rho)
    np.testing.assert_array_equal(b.eps, a.eps)
    np.testing.assert_array_equal(np.asarray(again.gamma), np.asarray(result.gamma))
    points = np.array([[0.0, 0.05e-6], [0.0, 0.3e-6]])
    np.testing.assert_array_equal(
        np.asarray(again.e_field.at(points)), np.asarray(result.e_field.at(points))
    )


# --- the density gradient of a line blend --------------------------------------

LINE_POINTS = np.array([[0.0, 0.05e-6], [0.0, 0.3e-6]])


def _line_functional(result, frequencies, scale):
    """``gamma / k0`` (real and imaginary parts) and the field energy at points.

    The field term is the squared modulus, which does not depend on the phase
    of the mode; ``scale`` brings it to order one.
    """
    k0 = 2 * math.pi * jnp.asarray(frequencies) / C0
    value = jnp.sum((result.gamma / k0).imag) + jnp.sum((result.gamma / k0).real)
    value += jnp.sum(jnp.abs(result.e_field.at(LINE_POINTS)) ** 2) / scale
    return value


@pytest.mark.parametrize(
    "frequencies", [(dc.SLAB_FREQUENCY,), LINE_F], ids=["f1", "f3"]
)
@pytest.mark.parametrize("scheme", ["linear", "simp", "index"])
def test_the_density_gradient_of_a_line_blend_matches_differences(
    slab, scheme, frequencies
):
    problem = gfem.PortMode("p1", frequencies, polarization="Ez")
    options = dataclasses.replace(dc.OPTIONS, port_mode_tolerance=1e-12)

    def solve(p):
        field = dc.blend(p, dc.SLAB_A, dc.SLAB_B, scheme)
        return gfem.solve(dc.slab_model(field, slab), problem, options=options)

    base = solve(jnp.asarray(dc.uniform_in(slab, "core", 0.5)))
    scale = float(jnp.sum(jnp.abs(base.e_field.at(LINE_POINTS)) ** 2))

    def objective(p):
        return _line_functional(solve(p), frequencies, scale)

    rho = jnp.asarray(dc.random_in(slab, "core"))
    beside = dc.line_elements(slab, "core")
    rng = np.random.default_rng(3)
    # directions on the elements beside the line: the others are read by no mode
    directions = []
    for full in unit_directions(rng, rho.shape, 3):
        on_line = full * beside
        directions.append(on_line / np.linalg.norm(on_line))
    grad = np.asarray(jax.grad(objective)(rho))
    assert np.abs(grad[beside]).max() > 0
    # the elements away from the line are not read: an exact zero
    assert np.abs(grad[~beside]).max() == 0
    # Fourth-order difference along a unit direction over the line's
    # elements: a unit step moves each density by at most h, and the
    # objective is a smooth function of the density of scale 1. The
    # truncation h^4 J^(5) / 30 is largest for simp, whose weight rho^3
    # steepens the objective at the low densities (0.2) of the draw: measured
    # relative errors of 2e-6, 1e-7, 8e-9, 7e-10 at h = 2e-2, 1e-2, 5e-3,
    # 2.5e-3, a factor 16 per halving, so truncation; at h = 2.5e-3 it is
    # below 1e-9 for every scheme. The round-off is the mode's backward error
    # 1e-12 times 1.5 / h relative to J' (about 1e-1 J along a unit
    # direction), 6e-9 at most; measured 1e-10 to 6e-11, flat in h from 5e-3
    # to 1.25e-3. The gate 1e-8 is the larger of the two bounds, at least 15
    # times the measured error.
    assert_gradient_matches(
        objective, rho, directions, step=2.5e-3, rel=1e-8, grad=grad
    )


def test_a_driven_s_gradient_with_a_blend_at_the_line_port_matches_differences(slab):
    problem = gfem.Driven(frequency=np.array([dc.SLAB_FREQUENCY]), polarization="Ez")

    def objective(p):
        field = dc.blend(p, dc.SLAB_A, dc.SLAB_B, "linear")
        model = gfem.Model(
            slab,
            materials={"core": field, "clad": gfem.Material()},
            ports=[gfem.WavePort("p1", "port1"), gfem.WavePort("p2", "port2")],
        )
        s = gfem.solve(model, problem, options=dc.OPTIONS).s.values
        return jnp.abs(s[0, 1, 0]) ** 2 + jnp.abs(s[0, 0, 0]) ** 2

    rho = jnp.asarray(dc.random_in(slab, "core"))
    directions = unit_directions(np.random.default_rng(1), rho.shape, 2)
    # Fourth-order difference at h = 1e-2 along a unit direction over every
    # element of the region (both ports read the blend): the objective is a
    # smooth function of scale 1, so the truncation h^4 J^(5) / 30 is below
    # 3e-10 J' for J^(5) of the order of J'; the direct solves' round-off is
    # 1e-14 relative, 1.5e-12 over h. Measured 2e-11 to 4e-11, flat in h from
    # 1e-2 to 5e-3, so round-off. The gate 1e-8 is a margin of 250.
    assert_gradient_matches(objective, rho, directions, step=1e-2, rel=1e-8)


# --- a layer grid at a line port -----------------------------------------------


@pytest.mark.parametrize("polarization", ["Ez", "Hz"])
def test_a_uniform_layer_grid_at_a_line_port_is_its_constant_section(
    slab, polarization
):
    # the bilinear map of a uniform pixel array is that value (weights sum to
    # one: round-off 1e-16), so the per-point coefficients are the constant
    # section's and the operators differ by round-off only; LINE_RTOL bounds
    # the eigensolve's backward error as for the blends above
    void, solid = gfem.Material(), gfem.Material(eps_r=4.0, tan_delta=0.01)
    field = dc.grid_field(slab, void, solid, 0.3)
    got = dc.slab_modes(dc.slab_model(field, slab), LINE_F, polarization)
    # linear scheme: eps = (1 - rho) eps_void + rho eps_solid
    same = gfem.Material(eps_r=1.0 + 0.3 * 3.0, tan_delta=0.3 * 4.0 * 0.01 / 1.9)
    want = dc.slab_modes(dc.slab_model(same, slab), LINE_F, polarization)
    assert _relative(got.gamma, want.gamma).max() <= LINE_RTOL
    assert _relative(got.n_g, want.n_g).max() <= LINE_RTOL


#: The slab meshes of the convergence check: core cells of at most these
#: sizes (um), each half the last.
CONVERGENCE_H = (0.055, 0.0275, 0.01375)


def test_a_layer_grid_line_mode_converges_to_the_sampled_coefficient(tmp_path):
    # Reference: the same order-2 space on the same segments with
    # eps(rho(y)) integrated exactly (cut at the pixel centres and the core's
    # edges). The line port samples rho at the 3-point rule, which cannot see
    # the slope jumps of the bilinear density at the pixel centres: the
    # integral errs by O(h^2) per jump (a jump of slope times h^2 times the
    # eigenfunction squared) and there are as many jumps as pixels, whatever h.
    # The eigenvalue error is then second order: each halving divides it by
    # 3.1 and 3.4 as measured, and the check asks for 2.5 (a first-order rule
    # would give 2). The eigensolve's error (1e-12) and the reference's
    # round-off (1e-15) are far below the errors compared (1e-5 at least).
    errors = []
    for h in CONVERGENCE_H:
        mesh = dc.slab_mesh_at(tmp_path, h)
        grid = dc.slab_grid(mesh)
        column = 0.5 + 0.4 * np.sin(2 * np.pi * (grid.y - grid.y[0]) / np.ptp(grid.y))
        pixels = np.tile(column[:, None], (1, grid.shape[1]))
        field = dc.grid_field(
            mesh,
            gfem.Material(),
            gfem.Material(eps_r=4.0),
            lambda _grid, pixels=pixels: pixels,
        )
        model = dc.slab_model(field, mesh)
        got = complex(dc.slab_modes(model, dc.SLAB_FREQUENCY).n_eff[0])
        section = line_section(model, model.ports[0])
        half = 0.22e-6 / 2

        def eps_at(y, grid=grid, column=column, half=half):
            return np.where(np.abs(y) < half, 1 + 3 * np.interp(y, grid.y, column), 1.0)

        knots = np.concatenate([grid.y, [-half, half]])
        want = dc.analytic_ez_n_eff(section, dc.SLAB_FREQUENCY, eps_at, knots)
        errors.append(abs(got - want) / want)
    assert errors[-1] <= 2e-5  # measured 6.5e-6
    for coarse, fine in itertools.pairwise(errors):
        assert coarse / fine >= 2.5


@pytest.mark.parametrize("scheme", dc.SCHEMES)
@pytest.mark.parametrize("density", [0.0, 1.0])
def test_a_law_end_layer_grid_at_an_ez_line_port_is_its_end_material(
    slab, scheme, density
):
    # as the per-element blend: a lossy constant end beside a law end
    void = gfem.Material(eps_r=2.0, tan_delta=0.01)
    solid = gfem.Material(eps_r=dc.SLAB_B)
    field = dc.grid_field(slab, void, solid, density, scheme)
    got = dc.slab_modes(dc.slab_model(field, slab), LINE_F)
    end = void if density == 0.0 else solid
    want = dc.slab_modes(dc.slab_model(end, slab), LINE_F)
    assert _relative(got.gamma, want.gamma).max() <= LINE_RTOL
    assert _relative(got.n_g, want.n_g).max() <= LINE_RTOL


def test_a_law_end_layer_grid_reads_the_blend_at_a_frequency(slab):
    # the section's permittivity at a frequency is the envelope of the blend
    # over the samples: for a uniform density, the blend itself
    model = dc.slab_model(dc.grid_field(slab, dc.SLAB_A, dc.SLAB_B, 0.3), slab)
    section = line_section(model, model.ports[0])
    on = np.asarray(section.grid_index) == 0
    assert on.any()
    assert not on.all()
    f = dc.SLAB_FREQUENCY
    want = 0.7 * dc.lorentz(dc.SLAB_A, f) + 0.3 * dc.lorentz(dc.SLAB_B, f)
    np.testing.assert_allclose(section.eps_at(f)[on], want, rtol=1e-12)


def test_a_law_end_layer_grid_with_non_positive_real_permittivity_raises(slab):
    field = dc.grid_field(slab, dc.SLAB_A, dc.SLAB_METAL, 0.5, "linear")
    with pytest.raises(ValueError, match=r"region 'core'.*Re eps"):
        dc.slab_modes(dc.slab_model(field, slab), dc.SLAB_FREQUENCY)


def test_an_hz_line_port_refuses_a_law_end_layer_grid(slab):
    field = dc.grid_field(slab, dc.SLAB_A, dc.SLAB_B, 0.5)
    with pytest.raises(
        NotImplementedError, match=r"region 'core'.*layer-grid.*Hz line port.*Ez"
    ):
        dc.slab_modes(dc.slab_model(field, slab), dc.SLAB_FREQUENCY, "Hz")


def test_an_hz_line_port_refuses_a_conductive_layer_grid_and_ez_reads_it(slab):
    # sigma = 5e4 S/m on both ends: the Hz mode would drop it silently
    metal = gfem.Material(eps_r=dc.SLAB_B, conductivity=5e4)
    field = dc.grid_field(slab, metal, metal, 0.5)
    model = dc.slab_model(field, slab)
    with pytest.raises(
        NotImplementedError, match=r"region 'core'.*conductivity.*Hz line port.*Ez"
    ):
        dc.slab_modes(model, dc.SLAB_FREQUENCY, "Hz")
    # Ez keeps the loss: the grid equals the uniform conductive material
    got = dc.slab_modes(model, LINE_F)
    want = dc.slab_modes(dc.slab_model(metal, slab), LINE_F)
    assert _relative(got.gamma, want.gamma).max() <= LINE_RTOL
    assert np.all(np.imag(got.gamma) != 0)


def test_an_absorbing_end_on_a_layer_grid_raises(slab):
    # the line's ends are in the cladding: put the grid there
    field = dc.grid_field(
        slab, gfem.Material(), gfem.Material(eps_r=2.0), 0.5, region="clad"
    )
    model = dc.slab_model(
        gfem.Material(eps_r=4.0), slab, clad=field, boundaries=[gfem.Absorbing("outer")]
    )
    with pytest.raises(
        NotImplementedError, match=r"absorbing end.*region 'clad'.*layer-grid"
    ):
        dc.slab_modes(model, dc.SLAB_FREQUENCY)


# --- the pixel gradient of a layer grid at a line port --------------------------

_GRID_CASES = {
    "ez-constant": (
        "Ez",
        gfem.Material(),
        gfem.Material(eps_r=4.0, tan_delta=0.01),
        "simp",
    ),
    "ez-law": ("Ez", dc.SLAB_A, dc.SLAB_B, "linear"),
    "hz-constant": (
        "Hz",
        gfem.Material(),
        gfem.Material(eps_r=4.0, tan_delta=0.01),
        "linear",
    ),
}


@pytest.mark.parametrize("case", _GRID_CASES)
def test_the_pixel_gradient_of_a_line_port_mode_matches_differences(slab, case):
    polarization, void, solid, scheme = _GRID_CASES[case]
    grid = dc.slab_grid(slab)
    problem = gfem.PortMode("p1", LINE_F, polarization=polarization)
    options = dataclasses.replace(dc.OPTIONS, port_mode_tolerance=1e-12)

    def solve(pixels):
        field = dc.grid_field(slab, void, solid, lambda _g: pixels, scheme)
        return gfem.solve(dc.slab_model(field, slab), problem, options=options)

    rng = np.random.default_rng(7)
    pixels = jnp.asarray(rng.uniform(0.2, 0.8, grid.shape))

    def objective(p):
        result = solve(p)
        # the Hz line port's field is the magnetic one
        field = result.e_field if polarization == "Ez" else result.h_field
        k0 = 2 * math.pi * jnp.asarray(LINE_F) / C0
        value = jnp.sum((result.gamma / k0).imag) + jnp.sum((result.gamma / k0).real)
        return value + jnp.sum(jnp.abs(field.at(LINE_POINTS)) ** 2) / scale

    base = solve(pixels)
    base_field = base.e_field if polarization == "Ez" else base.h_field
    scale = float(jnp.sum(jnp.abs(base_field.at(LINE_POINTS)) ** 2))
    grad = np.asarray(jax.grad(objective)(pixels))
    assert np.abs(grad).max() > 0
    directions = unit_directions(rng, pixels.shape, 3)
    # Fourth-order differences along unit directions over every pixel: the
    # objective is a smooth function of scale 1 in the pixel densities, as for
    # the per-element blend (truncation h^4 J^(5) / 30, round-off 1.5 e / h
    # with e the mode's backward error 1e-12), whose step 2.5e-3 and gate
    # 1e-8 are kept: a unit direction spreads over the 1e2 pixels, so each
    # moves by 1e-1 h at most and the truncation is smaller.
    assert_gradient_matches(
        objective, pixels, directions, step=2.5e-3, rel=1e-8, grad=grad
    )


def _driven_slab(mesh, core, polarization):
    problem = gfem.Driven(
        frequency=np.array([dc.SLAB_FREQUENCY]), polarization=polarization
    )
    model = gfem.Model(
        mesh,
        materials={"core": core, "clad": gfem.Material()},
        ports=[gfem.WavePort("p1", "port1"), gfem.WavePort("p2", "port2")],
    )
    return gfem.solve(model, problem, options=dc.OPTIONS).s.values[0]


@pytest.mark.parametrize("polarization", ["Ez", "Hz"])
def test_a_driven_solve_with_a_uniform_layer_grid_at_a_line_port_is_its_constant_one(
    slab, polarization
):
    # a uniform pixel array is that value at every point (the weights sum to
    # one, round-off 1e-16), so the grid's operators are the constant
    # section's up to round-off; the direct solves agree to their 1e-12
    # backward error over the conditioning of the slab (1e2): 1e-9 relative
    # to the largest entry
    void, solid = gfem.Material(), gfem.Material(eps_r=4.0, tan_delta=0.01)
    field = dc.grid_field(slab, void, solid, 0.3)
    same = gfem.Material(eps_r=1.0 + 0.3 * 3.0, tan_delta=0.3 * 4.0 * 0.01 / 1.9)
    got = _driven_slab(slab, field, polarization)
    want = _driven_slab(slab, same, polarization)
    assert np.abs(got - want).max() <= 1e-9 * np.abs(want).max()


@pytest.mark.parametrize("polarization", ["Ez", "Hz"])
def test_a_driven_s_gradient_with_a_layer_grid_at_a_line_port_matches_differences(
    slab, polarization
):
    grid = dc.slab_grid(slab)
    void, solid = gfem.Material(), gfem.Material(eps_r=4.0, tan_delta=0.01)

    def objective(pixels):
        field = dc.grid_field(slab, void, solid, lambda _g: pixels, "simp")
        s = _driven_slab(slab, field, polarization)
        return jnp.abs(s[0, 1]) ** 2 + jnp.abs(s[0, 0]) ** 2

    rng = np.random.default_rng(2)
    pixels = jnp.asarray(rng.uniform(0.2, 0.8, grid.shape))
    directions = unit_directions(rng, pixels.shape, 2)
    # Fourth-order differences at h = 5e-3 along unit directions over every
    # pixel (both ports and the core's area read the grid): the objective is
    # a smooth function of scale 1; as for the blend, truncation h^4 J^(5)/30
    # is below 1e-9 J' for simp at h = 2.5e-3 to 5e-3, and the direct solves'
    # round-off is 1e-14 relative, 3e-12 over h.
    assert_gradient_matches(objective, pixels, directions, step=5e-3, rel=1e-8)
