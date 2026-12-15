r"""Bent 2D line port modes: the body-of-revolution pencil on the line.

The 2D rectangle with the line port ``bottom`` is the section of a bent
parallel-plate guide: Ez is the TE10 mode of the WR-90 H-plane bend (PEC at
both ends of the line), Hz the TEM-like mode of the E-in-plane line (PEC walls,
Hz natural). Their exact Bessel roots are those of the 3D bend cases; the
closed slab and the radius derivatives are 50-digit `mpmath` roots of the
matching determinants.

The gates are twice the measured error rounded up to 1, 2 or 5 (measured at
the discretization used here, order 3 on 8 segments, unless stated), and every
measured error is at least 1e3 times the round-off, so they hold on any BLAS.
"""

from __future__ import annotations

import math
import warnings

import bend_cases as bc
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from finite_differences import derivative
from rect2d import write_rect

import gfem
from gfem._line_section import line_section, line_section_key

ORDER = 3
OPTIONS = gfem.SolverOptions(order=ORDER, threads=1)


@pytest.fixture(scope="module")
def wr90(tmp_path_factory):
    return bc.line_port_model(tmp_path_factory.mktemp("lb") / "wr90.msh", bc.WR90_A)


@pytest.fixture(scope="module")
def wr90_fine(tmp_path_factory):
    path = tmp_path_factory.mktemp("lb") / "wr90_fine.msh"
    return bc.line_port_model(path, bc.WR90_A, nx=16)


@pytest.fixture(scope="module")
def hline(tmp_path_factory):
    return bc.line_port_model(tmp_path_factory.mktemp("lb") / "hz.msh", bc.LINE_A)


@pytest.fixture(scope="module")
def slab(tmp_path_factory):
    return bc.slab_line_model(tmp_path_factory.mktemp("lb") / "slab.msh")


def _solve(model, frequency, bend, polarization, options=OPTIONS):
    problem = gfem.PortMode(
        "p1", np.atleast_1d(frequency), bend=bend, polarization=polarization
    )
    return gfem.solve(model, problem, options=options)


# --- the exact references ----------------------------------------------------------


@pytest.mark.parametrize("radius", sorted(bc.WR90))
def test_the_ez_line_bend_matches_the_wr90_bessel_mode(wr90, radius):
    result = _solve(wr90, bc.WR90_F, bc.line_port_bend(radius, bc.WR90_A), "Ez")
    nu, n_g, beta_2 = bc.WR90[radius]
    got = bc.nu_of(result, radius * 1e-3)
    # measured 3.2e-7 (R = 20 mm, the tightest bend), 2.4e-7 for n_g and
    # 5.3e-6 for beta_2
    assert abs(got - nu) <= 1e-6 * nu
    assert abs(complex(result.n_g[0]) - n_g) <= 1e-6 * n_g
    assert abs(complex(result.beta_2[0]) - beta_2) <= 2e-5 * abs(beta_2)
    # the line has no loss: the pencil is real, so gamma^2 is real and gamma
    # imaginary to the round-off of the complex eigen-solve, about 1e-15 of
    # |gamma| on any BLAS (measured below 1e-23); the gate leaves 1e3 above it.
    # The bend's dB is -(10 pi / ln 10) R Re gamma, at most 13.6 nu 1e-12 =
    # 7e-11 dB at these nu (<= 5): gate 1e-9
    assert abs(complex(result.gamma[0]).real) <= 1e-12 * abs(complex(result.gamma[0]))
    assert abs(float(result.bend_loss[0])) <= 1e-9


@pytest.mark.parametrize("radius", sorted(bc.LINE))
def test_the_hz_line_bend_matches_the_parallel_plate_bessel_mode(hline, radius):
    result = _solve(hline, bc.LINE_F, bc.line_port_bend(radius, bc.LINE_A), "Hz")
    got = bc.nu_of(result, radius * 1e-3)
    # measured 2.5e-8 at R = 10 mm
    assert abs(got - bc.LINE[radius]) <= 1e-7 * bc.LINE[radius]


@pytest.mark.parametrize("polarization", ["Ez", "Hz"])
def test_a_closed_slab_with_interfaces_matches_the_four_by_four_determinant(
    slab, polarization
):
    # the interfaces of eps_r make the weight w = 1/eps_r jump in Hz and the
    # pairing weight w/h vary: this is what splits the stiffness from B
    result = _solve(slab, bc.SLAB_F, bc.slab_bend(5.0), polarization)
    got = bc.nu_of(result, 5e-6)
    ref = bc.CLOSED_SLAB_NU[polarization]
    # measured 3.4e-9 (Ez) and 6.2e-9 (Hz)
    assert abs(got - ref) <= {"Ez": 1e-8, "Hz": 2e-8}[polarization] * ref


def test_a_bent_line_sweep_follows_the_exact_modes_between_its_exact_solves(wr90):
    freqs = bc.WR90_F * np.array([0.98, 1.0, 1.02])
    bend = bc.line_port_bend(30.0, bc.WR90_A)
    swept = _solve(wr90, freqs, bend, "Ez")
    for i, f in enumerate(freqs):
        alone = _solve(wr90, f, bend, "Ez")
        # the reduced basis reproduces the exact solve to the port-mode
        # tolerance of the sweep (1e-8 by default), checked on gamma itself
        np.testing.assert_allclose(swept.gamma[i], alone.gamma[0], rtol=1e-8)


# --- derivatives -------------------------------------------------------------------


def _gamma_by_radius(  # noqa: PLR0917
    model, a, frequency, polarization, order, outward="+x", at=None
):
    """Im gamma of the bend through ``at`` (mm along x, the centre ``a / 2``)."""
    options = gfem.SolverOptions(order=order, threads=1)
    x = (a / 2 if at is None else at) * 1e-3

    def im_gamma(radius):
        bend = gfem.Bend(radius, outward=outward, at=(x, 0.0, 0.0))
        return jnp.imag(_solve(model, frequency, bend, polarization, options).gamma[0])

    return im_gamma


@pytest.mark.parametrize(
    ("radius", "model", "a", "frequency", "polarization", "reference", "gate"),
    [
        # order 5 on 16 segments (Ez) and 8 segments (Hz): measured 3.2e-11
        # and 2.4e-10 of the exact derivative; the radii are the tightest bends
        # (the largest errors), gates twice the measured error rounded up
        (
            20.0,
            "wr90_fine",
            bc.WR90_A,
            bc.WR90_F,
            "Ez",
            bc.LINE_DGAMMA_DR_EZ[20.0],
            1e-10,
        ),
        (10.0, "hline", bc.LINE_A, bc.LINE_F, "Hz", bc.LINE_DGAMMA_DR_HZ[10.0], 5e-10),
    ],
)
def test_the_radius_gradient_matches_the_implicit_derivative_of_the_root(  # noqa: PLR0917
    request, radius, model, a, frequency, polarization, reference, gate
):
    model = request.getfixturevalue(model)
    f = _gamma_by_radius(model, a, frequency, polarization, 5)
    grad = float(jax.grad(f)(radius * 1e-3))
    assert abs(grad - reference) <= gate * abs(reference)


@pytest.mark.parametrize(
    ("radius", "model", "a", "frequency", "polarization"),
    [
        (20.0, "wr90", bc.WR90_A, bc.WR90_F, "Ez"),
        (10.0, "hline", bc.LINE_A, bc.LINE_F, "Hz"),
    ],
)
def test_the_radius_gradient_matches_a_central_difference_of_the_solve(  # noqa: PLR0917
    request, radius, model, a, frequency, polarization
):
    model = request.getfixturevalue(model)
    f = _gamma_by_radius(model, a, frequency, polarization, ORDER)
    r0 = radius * 1e-3
    grad = float(jax.grad(f)(r0))
    # fourth-order difference, step 3e-3 R: the truncation (h/R)^4 of the
    # derivative's fifth-order term is measured 1.3e-9 of J' (1.4e-11 at 1e-3 R,
    # slope 4 in h); the round-off 1.5 delta |J| / h is 4e-11 of J' for a
    # relative noise delta = 1e-15 of the solve. Gate 1e-8.
    fd = derivative(f, r0, 1.0, 3e-3 * r0)
    assert abs(grad - fd) <= 1e-8 * abs(grad)


def _bent_eps_gradient(model, polarization, tan_delta, *, bend):
    n = {r: len(model.mesh.elements(r)) for r in ("left", "right")}
    shape = {r: jnp.linspace(0.6, 1.4, k) for r, k in n.items()}

    def im_gamma(p):
        materials = {
            r: gfem.MaterialField(
                eps_r=1.0 + p * shape[r],
                tan_delta=jnp.full(n[r], tan_delta),
            )
            for r in n
        }
        moved = model.replace(materials=materials)
        return jnp.imag(_solve(moved, bc.WR90_F, bend, polarization).gamma[0])

    return im_gamma


@pytest.mark.parametrize("polarization", ["Ez", "Hz"])
@pytest.mark.parametrize("tan_delta", [0.0, 0.05])
def test_the_permittivity_gradient_of_a_bent_line_matches_differences(
    wr90, polarization, tan_delta
):
    # the cotangent of w reads the stiffness with h and the pairing with 1/h;
    # the Hz chain through 1/eps(omega) acts on both alike
    bend = bc.line_port_bend(30.0, bc.WR90_A)
    f = _bent_eps_gradient(wr90, polarization, tan_delta, bend=bend)
    p0 = jnp.asarray(0.5)
    grad = float(jax.grad(f)(p0))
    # fourth-order difference, step 0.01: the truncation of the fifth-order term
    # falls as h^4 (measured 2.8e-9 of J' at 0.01, 1.7e-10 at 0.005) and the
    # round-off 1.5 delta |J| / h is 3e-13 of J' for delta = 1e-15; gate 1e-8
    fd = derivative(f, p0, 1.0, 0.01)
    assert grad != 0.0
    assert abs(grad - fd) <= 1e-8 * abs(grad)


def test_the_permeability_gradient_of_a_bent_ez_line_matches_differences(wr90):
    bend = bc.line_port_bend(30.0, bc.WR90_A)
    n = {r: len(wr90.mesh.elements(r)) for r in ("left", "right")}
    shape = {r: jnp.linspace(0.6, 1.4, k) for r, k in n.items()}

    def im_gamma(p):
        materials = {
            r: gfem.MaterialField(mu_r=1.0 + p * shape[r], eps_r=jnp.ones(n[r]))
            for r in n
        }
        moved = wr90.replace(materials=materials)
        return jnp.imag(_solve(moved, bc.WR90_F, bend, "Ez").gamma[0])

    p0 = jnp.asarray(0.3)
    grad = float(jax.grad(im_gamma)(p0))
    # step 0.01: truncation measured 2.8e-9 of J' (slope 4 in h), round-off 3e-13
    fd = derivative(im_gamma, p0, 1.0, 0.01)
    assert abs(grad - fd) <= 1e-8 * abs(grad)


def test_the_arc_point_and_the_radius_gradients_share_the_axis(wr90):
    # nu depends on the axis at.outward - R alone, and gamma = i nu / R per
    # unit length of the arc of radius R: gamma(R, x) = i nu(R - x) / R, so
    # d_x gamma + d_R gamma = -gamma / R exactly
    x0 = bc.WR90_A / 2 * 1e-3
    radius = 30e-3

    def gamma_of(r, x):
        bend = gfem.Bend(r, outward="+x", at=(x, 0.0, 0.0))
        return jnp.imag(_solve(wr90, bc.WR90_F, bend, "Ez").gamma[0])

    d_radius, d_point = (
        float(g) for g in jax.grad(gamma_of, argnums=(0, 1))(radius, x0)
    )
    gamma = float(gamma_of(radius, x0))
    # both gradients come from one adjoint pass of the same discrete problem:
    # they agree to its round-off (solver polish 1e-12 of the eigenvalue)
    np.testing.assert_allclose(d_point + d_radius, -gamma / radius, rtol=1e-9)


def test_a_lorentz_core_matches_its_constant_permittivity_bent_hz_line(tmp_path):
    f = bc.LINE_F
    law = gfem.PermittivityLaw(
        eps_inf=2.0,
        terms=[gfem.Lorentz(delta_eps=2.0, resonance_frequency=4 * f, damping=0.1 * f)],
    )
    w, w0, g = (2 * math.pi * x for x in (f, 4 * f, 0.1 * f))
    eps = 2.0 + 2.0 * w0**2 / (w0**2 - w**2 + 1j * g * w)
    mesh = gfem.Mesh.from_gmsh(
        write_rect(tmp_path / "r.msh", bc.LINE_A, bc.LINE_A / 4, 8, 1),
        length_unit="mm",
    )

    def model(material):
        return gfem.Model(
            mesh,
            materials={"left": material, "right": material},
            boundaries=[gfem.PEC("east"), gfem.PEC("west")],
            ports=[gfem.WavePort("p1", "bottom")],
        )

    bend = bc.line_port_bend(20.0, bc.LINE_A)
    by_law = _solve(model(gfem.Material(eps_r=law)), f, bend, "Hz")
    constant = gfem.Material(eps_r=eps.real, tan_delta=-eps.imag / eps.real)
    by_value = _solve(model(constant), f, bend, "Hz")
    # the same discretization through two op sequences: the law's 1/eps(omega)
    # scalar and the conductive group's, equal to the round-off of the
    # pencil's assembly (1e-13) times the conditioning of the shift (1e2)
    np.testing.assert_allclose(by_law.gamma, by_value.gamma, rtol=1e-10)


# --- refusals and warnings ---------------------------------------------------------


def test_an_absorbing_end_refuses_a_bent_line(tmp_path):
    mesh = gfem.Mesh.from_gmsh(
        write_rect(tmp_path / "r.msh", 10.0, 2.5, 8, 1), length_unit="mm"
    )
    model = gfem.Model(
        mesh,
        materials={"left": gfem.Material(), "right": gfem.Material()},
        boundaries=[gfem.Absorbing("east"), gfem.PEC("west")],
        ports=[gfem.WavePort("p1", "bottom")],
    )
    with pytest.raises(NotImplementedError, match="no Absorbing end"):
        _solve(model, bc.LINE_F, bc.line_port_bend(20.0, 10.0), "Ez")


def test_a_symmetry_plane_cutting_the_line_refuses_a_bend(tmp_path):
    mesh = gfem.Mesh.from_gmsh(
        write_rect(tmp_path / "r.msh", 10.0, 2.5, 8, 2, half=True),
        length_unit="mm",
    )
    model = gfem.Model(
        mesh,
        materials={"left": gfem.Material()},
        boundaries=[gfem.PEC("west")],
        ports=[gfem.WavePort("p1", "bottom")],
        symmetry_planes=gfem.SymmetryPlane("x", "PMC", position=5e-3),
    )
    with pytest.raises(NotImplementedError, match="symmetry plane cuts"):
        _solve(model, bc.LINE_F, bc.line_port_bend(20.0, 10.0), "Ez")


@pytest.mark.parametrize("outward", ["+y", "z", (1.0, 1.0, 0.0)])
def test_outward_must_lie_along_the_line(wr90, outward):
    bend = gfem.Bend(0.02, outward=outward, at=(bc.WR90_A / 2 * 1e-3, 0.0, 0.0))
    with pytest.raises(ValueError, match="does not lie along the line port"):
        _solve(wr90, bc.WR90_F, bend, "Ez")


def test_the_arc_point_must_lie_on_the_line(wr90):
    bend = gfem.Bend(0.02, outward="+x", at=(0.0114, 1e-3, 0.0))
    with pytest.raises(ValueError, match="off the line of the port"):
        _solve(wr90, bc.WR90_F, bend, "Ez")


def test_the_arc_point_s_z_is_ignored(wr90):
    one = _solve(wr90, bc.WR90_F, bc.line_port_bend(30.0, bc.WR90_A), "Ez")
    bend = gfem.Bend(0.03, outward="+x", at=(bc.WR90_A / 2 * 1e-3, 0.0, 5e-3))
    other = _solve(wr90, bc.WR90_F, bend, "Ez")
    # the z is dropped before the section, so both solves build the same
    # pencil; two separate solves may still differ by a few ulps (threading,
    # BLAS dispatch), far below a 1e-14 relative change (about 50 ulps)
    np.testing.assert_allclose(one.gamma, other.gamma, rtol=1e-14)


def test_a_bend_that_reaches_its_axis_names_the_minimum_h(wr90):
    # the line extends 11.43 mm inward of the centre: R = 10 mm puts the axis inside
    with pytest.raises(ValueError, match=r"minimum of h = 1 \+ xi/R is -0\.143"):
        _solve(wr90, bc.WR90_F, bc.line_port_bend(10.0, bc.WR90_A), "Ez")


# --- an arc off the line's centre --------------------------------------------------

#: The arc's distance from the line's centre, mm: with R = 10 mm the axis falls
#: inside the line on one side (11.43 + 5 > 10) and outside it on the other.
OFF = 5.0


def _off_centre(sign: float, outward: str = "-x") -> gfem.Bend:
    return gfem.Bend(
        0.01, outward=outward, at=((bc.WR90_A / 2 + sign * OFF) * 1e-3, 0.0, 0.0)
    )


def test_an_off_centre_arc_with_outward_minus_t_is_accepted(wr90):
    # outward -x, arc at x_a = 16.43 mm: xi = -(x - x_a) runs from -6.43 mm (the
    # +x wall) to 16.43 mm (the -x wall), so h = 1 + xi/R lies in
    # [0.357, 2.643], the axis 3.57 mm beyond the +x wall
    section = line_section(wr90, wr90.ports[0], bend=_off_centre(+1.0))
    lo, hi = section.bend_h_range()
    # the nodes and the point carry the rounding of their decimal mm values
    # (1e-16 of 22.86 mm), so h within 1e-14: gate 1e-12
    a, r = bc.WR90_A, 10.0
    np.testing.assert_allclose(
        (lo, hi), (1 - (a / 2 - OFF) / r, 1 + (a / 2 + OFF) / r), rtol=0, atol=1e-12
    )


def test_an_off_centre_arc_that_puts_the_axis_in_the_line_is_refused(wr90):
    # outward -x, arc at 6.43 mm: the axis, R inward of the arc, is at 16.43 mm
    # inside the line; the +x wall at 22.86 mm has xi = -16.43 mm, so h falls
    # to 1 - 16.43/10 there
    with pytest.raises(ValueError, match=r"minimum of h = 1 \+ xi/R is -0\.643"):
        _solve(wr90, bc.WR90_F, _off_centre(-1.0), "Ez")


def test_an_off_centre_arc_matches_its_mirror_image(wr90):
    # the line and its uniform mesh are symmetric about the centre: the arc at
    # centre + OFF with outward -x is the mirror image of the arc at
    # centre - OFF with outward +x, so the two gammas are equal
    minus = _solve(wr90, bc.WR90_F, _off_centre(+1.0), "Ez")
    plus = _solve(wr90, bc.WR90_F, _off_centre(-1.0, "+x"), "Ez")
    # the mirrored pencils agree to the rounding of the mirrored node
    # coordinates and of the assembly order, a few ulps of their entries; the
    # simple, well-separated eigenvalue of the definite pencil moves by about
    # as much (measured 1.2e-15), so 1e-12 leaves 1e3 for any BLAS
    np.testing.assert_allclose(minus.gamma, plus.gamma, rtol=1e-12)


def test_the_radius_gradient_of_an_off_centre_arc_matches_differences(wr90):
    at = bc.WR90_A / 2 + OFF
    f = _gamma_by_radius(wr90, bc.WR90_A, bc.WR90_F, "Ez", ORDER, "-x", at)
    r0 = 10e-3
    grad = float(jax.grad(f)(r0))
    # fourth-order difference, step 3e-3 R: the truncation is measured 3.3e-10
    # of J' (2.2e-11 at 1.5e-3 R, slope 4 in h); the round-off 1.5 delta |J| / h
    # is 2e-15 of J' for delta = 1e-15 (|J| / (h J') = 1.1). The samples keep
    # h_min = 1 - 6.43 / R(1 -+ 0.006) within 1% of 0.357. Gate 1e-8
    fd = derivative(f, r0, 1.0, 3e-3 * r0)
    assert abs(grad - fd) <= 1e-8 * abs(grad)


def test_a_negative_outward_flips_the_distance(wr90):
    # outward -x puts the axis on the +x side: the mode is the mirror image
    result = _solve(wr90, bc.WR90_F, bc.line_port_bend(30.0, bc.WR90_A, "-x"), "Ez")
    nu = bc.nu_of(result, 30e-3)
    # the guide is symmetric about its centre: the axis on the other side
    # gives the same angular order as the exact root of `WR90`
    assert abs(nu - bc.WR90[30.0][0]) <= 1e-6 * bc.WR90[30.0][0]


def test_the_overlap_of_a_bent_line_mode_is_refused(wr90):
    result = _solve(wr90, bc.WR90_F, bc.line_port_bend(30.0, bc.WR90_A), "Ez")
    with pytest.raises(NotImplementedError, match="bent line port"):
        gfem.kerr_nonlinearity(wr90, result)


def test_the_per_segment_weights_of_a_bent_line_are_refused(wr90):
    from gfem._engine.line_mode import LineModeSpace

    bend = bc.line_port_bend(30.0, bc.WR90_A)
    section = line_section(
        wr90, wr90.ports[0], bend=gfem.Bend(bend.radius, outward="+x", at=bend.at)
    )
    space = LineModeSpace(section, ORDER, "Ez")
    with pytest.raises(NotImplementedError, match="weight_values"):
        _ = space.weight_values
    with pytest.raises(NotImplementedError, match="segment_weights"):
        space.segment_weights()


def test_nodes_of_a_bent_line_have_no_derivative(wr90):
    bend = bc.line_port_bend(30.0, bc.WR90_A)

    def f(scale):
        mesh = wr90.mesh.with_nodes(wr90.mesh.nodes * scale)
        model = wr90.replace(mesh=mesh)
        return jnp.imag(_solve(model, bc.WR90_F, bend, "Ez").gamma[0])

    with pytest.raises(gfem.NonDifferentiableError, match="bent line port"):
        jax.grad(f)(jnp.asarray(1.0))


def test_a_bent_line_has_its_own_section_key(wr90):
    port = wr90.ports[0]
    bend = bc.line_port_bend(30.0, bc.WR90_A)
    straight = line_section_key(wr90, port)
    bent = line_section_key(wr90, port, bend)
    assert bent != straight
    assert bent != line_section_key(wr90, port, bc.line_port_bend(31.0, bc.WR90_A))
    assert bent == line_section_key(wr90, port, bc.line_port_bend(30.0, bc.WR90_A))


def test_an_outer_pmc_end_warns_and_an_outer_pec_end_is_silent(tmp_path):
    pmc = bc.line_port_model(tmp_path / "pmc.msh", bc.WR90_A, wall="pmc")
    with pytest.warns(gfem.UnabsorbedBendWarning, match="outer end"):
        _solve(pmc, bc.WR90_F, bc.line_port_bend(30.0, bc.WR90_A), "Ez")
    pec = bc.line_port_model(tmp_path / "pec.msh", bc.WR90_A)
    with warnings.catch_warnings():
        warnings.simplefilter("error", gfem.UnabsorbedBendWarning)
        _solve(pec, bc.WR90_F, bc.line_port_bend(30.0, bc.WR90_A), "Ez")
