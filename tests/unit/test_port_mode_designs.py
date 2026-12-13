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
import math

import designed_section_cases as dc
import jax
import jax.numpy as jnp
import numpy as np
import pytest
import scipy.constants

import gfem
from finite_differences import assert_gradient_matches, unit_directions
from gfem._port_section import port_section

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


def test_a_layer_grid_refuses_the_port_mode(tmp_path):
    # the line port's layer grid is read by a later change: until then the
    # solve refuses it up front, beside the per-element blends it admits
    import line_port_cases as lp

    mesh = gfem.Mesh.from_gmsh(lp.write_guide(tmp_path / "guide.msh"), length_unit="mm")
    grid = gfem.design.LayerGrid(mesh, "core1", pitch=0.5e-3)
    rho = grid.to_elements(np.full(grid.shape, 0.5))
    core = gfem.MaterialField.interpolate(
        rho, gfem.Material(), gfem.Material(eps_r=4.0)
    )
    model = gfem.Model(
        mesh,
        materials={
            "clad": gfem.Material(),
            "core1": core,
            "core2": gfem.Material(),
        },
        boundaries=[gfem.PEC("side")],
        ports=[gfem.WavePort("p1", "port1"), gfem.WavePort("p2", "port2")],
    )
    with pytest.raises(NotImplementedError, match=r"Region 'core1'.*layer-grid"):
        gfem.solve(
            model,
            gfem.PortMode("p1", lp.FREQUENCY, polarization="Ez"),
            options=dc.OPTIONS,
        )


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

#: The voltage path of the guide's face: wall to wall across the narrow side,
#: inside the elements (off a mesh edge, 9.1 mm from the side wall).
PATH = ((9.1e-3, 0.0, 0.0), (9.1e-3, 10.16e-3, 0.0))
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
    for d in unit_directions(rng, rho.shape, 3):
        d = d * face
        directions.append(d / np.linalg.norm(d))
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
    # and J' along a unit direction is about 1e-1 J, so about 2e-9 relative.
    # The default gate of 1e-6 bounds both with margin.
    assert_gradient_matches(objective, rho, directions, step=1e-2, grad=grad)
