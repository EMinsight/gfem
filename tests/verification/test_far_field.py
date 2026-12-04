r"""The far field against closed forms, at order 3 (T31 at order 4).

- T11: a Hertzian dipole in vacuum (:math:`h = \lambda/6`, a
  :math:`\lambda/3` layer): its pattern :math:`F = k^2 p_\perp
  e^{ik\hat r\cdot r_0}/(4\pi\varepsilon_0)`, the intensity integrated over
  the sphere against the radiated power, the peak directivity 1.5; and a
  dipole of moment :math:`p(\hat x - i\hat y)` (two crossed dipoles in
  quadrature), right-hand circular along :math:`+z`: axial ratio 1.
- T12: a dipole above a PEC and a PMC ground plane, normal and tangential,
  against image theory: the far field of the dipole and its image.
- T30: dipoles over a glass half-space, the pattern above (direct and
  Fresnel-reflected) and below (transmitted, past the critical angle too)
  against the closed form `free_space_cases.half_space_far_field`, and the
  intensity integrated over both half-spaces against the radiated power.
- T31: dipoles over a glass slab on a perfect conductor (one guided mode),
  the upper pattern against the closed form of the slab's Airy reflection
  and its integrated intensity.
- T32: a lossless block on the glass, lit by a TM wave from the top and a TE
  wave from the glass past the critical angle: the radar cross section
  integrated over the sphere against the scattered power.

Pattern errors are the largest :math:`|F_h - F|` over the directions,
relative to the largest :math:`|F|`. Measured (order 3, about 60 000
unknowns): T11 pattern 2.2e-3, integrated intensity against the radiated
power -6e-6, directivity +0.01 %, axial ratio 1.002. A third of a
wavelength of layer reflects 6e-4 to 1e-3 of the pattern.
"""

import math

import free_space_cases as fsc
import numpy as np
import pml_cases as pc
import pytest

import gfem

pytestmark = pytest.mark.verification

OPTIONS = gfem.SolverOptions(order=3, linear_solver="direct")
P = 1e-30
EPS0 = 1 / (fsc.MU0 * fsc.C0**2)
R0 = np.array([0.47, 0.53, 0.56]) * fsc.UM


def _box(path, sides=pc.SIDES, surface=None):
    return pc.box(path, sides=sides, thickness=2 / 6, cells=6, surface=surface)


def _model(mesh, **kwargs):
    air = gfem.Material()
    return gfem.Model(
        mesh,
        materials={"air": air, "pml": air},
        pml=gfem.PML("pml"),
        background=air,
        **kwargs,
    )


def _sphere(n=8):
    """Gauss-Legendre in cos(theta) times uniform phi: exact for the patterns."""
    x, w = np.polynomial.legendre.leggauss(n)
    phi = np.arange(2 * n) * math.pi / n
    weights = w[:, None] * np.full(2 * n, math.pi / n)[None, :]
    return np.arccos(x)[:, None], phi[None, :], weights


def _basis(theta, phi):
    theta, phi = np.broadcast_arrays(theta, phi)
    st, ct, sp, cp = np.sin(theta), np.cos(theta), np.sin(phi), np.cos(phi)
    rhat = np.stack([st * cp, st * sp, ct], -1)
    that = np.stack([ct * cp, ct * sp, -st], -1)
    phat = np.stack([-sp, cp, 0 * phi], -1)
    return rhat, that, phat


def _dipoles_far_field(rhat, moments_and_positions):
    """The closed-form amplitude of point dipoles in vacuum, ``(..., 3)``."""
    out = 0
    for moment, r in moments_and_positions:
        p = np.asarray(moment, complex)
        perp = p - rhat * (rhat @ p)[..., None]
        out = out + perp * np.exp(1j * fsc.K0 * rhat @ r)[..., None]
    return fsc.K0**2 / (4 * math.pi * EPS0) * out


def _pattern_error(ff, theta, phi, exact):
    _, that, phat = _basis(theta, phi)
    error = np.hypot(
        np.abs(np.asarray(ff.e_theta[0]) - np.sum(exact * that, -1)),
        np.abs(np.asarray(ff.e_phi[0]) - np.sum(exact * phat, -1)),
    )
    return error.max() / np.linalg.norm(exact, axis=-1).max()


@pytest.fixture(scope="module")
def vacuum(tmp_path_factory):
    mesh = gfem.Mesh.from_gmsh(_box(tmp_path_factory.mktemp("t11") / "box.msh"))
    model = _model(mesh)
    dipoles = [
        gfem.ElectricDipole("z", position=R0, moment=(0, 0, P)),
        gfem.ElectricDipole("c", position=R0, moment=(P, -1j * P, 0)),
    ]
    problem = gfem.Driven(fsc.F0, sources=dipoles, keep_fields=True)
    return model, gfem.solve(model, problem, options=OPTIONS)


def test_t11_a_hertzian_dipole_radiates_its_closed_form_pattern(vacuum):
    model, result = vacuum
    theta, phi, weights = _sphere()
    ff = gfem.far_field(result, "z", theta, phi, model=model)
    exact = _dipoles_far_field(_basis(theta, phi)[0], [((0, 0, P), R0)])
    assert _pattern_error(ff, theta, phi, exact) < 5e-3
    total = float(np.sum(np.asarray(ff.intensity[0]) * weights))
    # a ratio: pytest.approx's default abs=1e-12 W would swallow powers of 1e-15
    # W. Measured 2026-12-03 on MN5, order 3, 6 cells per um: +5.9e-6; the gate
    # is the pattern's
    assert total / float(ff.radiated_power[0]) == pytest.approx(1.0, rel=5e-3)
    # the peak at theta = pi/2
    peak = gfem.far_field(result, "z", math.pi / 2, 0.3, model=model)
    assert float(peak.directivity[0]) == pytest.approx(1.5, rel=1e-2)


def test_t11_a_quadrature_pair_radiates_circular_polarization(vacuum):
    model, result = vacuum
    ff = gfem.far_field(result, "c", 0.0, 0.0, model=model)
    assert float(ff.axial_ratio[0]) == pytest.approx(1.0, abs=1e-2)
    assert abs(complex(ff.e_left[0])) < 5e-3 * abs(complex(ff.e_right[0]))


@pytest.fixture(scope="module")
def grounded(tmp_path_factory):
    path = _box(
        tmp_path_factory.mktemp("t12") / "ground.msh",
        sides=("-x", "+x", "-y", "+y", "+z"),
        surface=lambda c: "ground" if abs(c[2]) < 1e-9 else "",
    )
    return gfem.Mesh.from_gmsh(path)


@pytest.mark.parametrize(("wall", "sign"), [(gfem.PEC, 1), (gfem.PMC, -1)])
def test_t12_a_ground_plane_adds_the_image_of_the_dipole(grounded, wall, sign):
    model = _model(grounded, boundaries=[wall("ground")])
    r0 = np.array([0.47, 0.53, 0.21]) * fsc.UM
    image_r = r0 * np.array([1, 1, -1])
    dipoles = [
        gfem.ElectricDipole("v", position=r0, moment=(0, 0, P)),
        gfem.ElectricDipole("h", position=r0, moment=(P, 0, 0)),
    ]
    problem = gfem.Driven(fsc.F0, sources=dipoles, keep_fields=True)
    result = gfem.solve(model, problem, options=OPTIONS)
    theta, phi, _ = _sphere()
    theta = theta[theta[:, 0] < math.pi / 2]  # the half-space above the plane
    rhat = _basis(theta, phi)[0]
    for d in dipoles:
        p = np.real(np.asarray(d.moment))
        # over a perfect conductor the image moment is (-px, -py, pz)
        image_p = sign * np.array([-p[0], -p[1], p[2]])
        exact = _dipoles_far_field(rhat, [(p, r0), (image_p, image_r)])
        ff = gfem.far_field(result, d.name, theta, phi, model=model)
        assert _pattern_error(ff, theta, phi, exact) < 1e-2, d.name


# --- over a background stack -------------------------------------------------------


def _half_errors(ff, theta, phi, exact):
    """The pattern error above and below the horizon, each over its own peak."""
    _, that, phat = _basis(theta, phi)
    error = np.hypot(
        np.abs(np.asarray(ff.e_theta[0]) - np.sum(exact * that, -1)),
        np.abs(np.asarray(ff.e_phi[0]) - np.sum(exact * phat, -1)),
    )
    peak = np.linalg.norm(exact, axis=-1)
    up = np.broadcast_to(theta < math.pi / 2, error.shape)
    return {
        half: error[mask].max() / peak[mask].max()
        for half, mask in (("above", up), ("below", ~up))
        if mask.any()
    }


STACK_AT = np.array([0.47, 0.53, 0.71]) * fsc.UM
DIPOLE_MOMENTS = {
    "z": (0, 0, P),
    "x": (P, 0, 0),
    "tilted": (0.6 * P, -0.3 * P, 0.8 * P),
}


def _dipoles(position):
    return [
        gfem.ElectricDipole(name, position=position, moment=moment)
        for name, moment in DIPOLE_MOMENTS.items()
    ]


@pytest.fixture(scope="module")
def half_space(tmp_path_factory):
    model = fsc.half_space_model(tmp_path_factory.mktemp("t30") / "half.msh")
    problem = gfem.Driven(fsc.F0, sources=_dipoles(STACK_AT), keep_fields=True)
    return model, gfem.solve(model, problem, options=OPTIONS)


#: Pattern error of each half-space against its own peak, the largest over
#: the z, x and tilted dipoles. Measured 2026-12-03 on MN5, order 3, 6 cells
#: per um, PML 2/6 um, 24 polar nodes (8 per segment) x 16 azimuths: 3.84e-3 (z, above;
#: below 2.8e-3, x 1.3e-3 and 2.0e-3). Gate 2.6 x measured: three times would
#: pass 1.1e-2, and a pattern within 1 % of its peak is the verification
#: tier's standard.
T30_PATTERN_GATE = 1e-2
#: The integral of U (24 nodes per segment, 4 azimuths) against the radiated
#: power. Measured 2026-12-03, order 3, same mesh: -8.2e-4 (z), -3.2e-4 (x),
#: -3.8e-4 (tilted), of which the closed form's own quadrature is 3e-4 at 24
#: nodes. Gate 3 x measured, half of T11's 5e-3.
T30_POWER_GATE = 2.5e-3


def test_t30_a_dipole_over_glass_radiates_its_fresnel_pattern(half_space):
    model, result = half_space
    theta, phi, _ = fsc.split_sphere(8)
    rhat = _basis(theta, phi)[0]
    worst = {}
    for name, moment in DIPOLE_MOMENTS.items():
        ff = gfem.far_field(result, name, theta, phi, model=model)
        exact = fsc.half_space_far_field(
            rhat,
            STACK_AT,
            np.asarray(moment, float),
            interface=fsc.STACK_INTERFACE,
            eps=fsc.GLASS.eps_r,
        )
        for half, error in _half_errors(ff, theta, phi, exact).items():
            worst[name, half] = float(error)
    assert max(worst.values()) < T30_PATTERN_GATE, worst


def test_t30_the_intensity_over_glass_integrates_to_the_radiated_power(half_space):
    model, result = half_space
    # U holds the azimuthal harmonics 0-2 of a dipole's pattern: 4 azimuths
    # integrate it exactly
    theta, phi, weights = fsc.split_sphere(24, azimuths=4)
    errors = {}
    for name in DIPOLE_MOMENTS:
        ff = gfem.far_field(result, name, theta, phi, model=model)
        total = float(np.sum(np.asarray(ff.intensity[0]) * weights))
        errors[name] = total / float(ff.radiated_power[0]) - 1
    assert max(abs(e) for e in errors.values()) < T30_POWER_GATE, errors


# --- T31: a slab on a perfect conductor ---------------------------------------------

SLAB_AT = np.array([0.47, 0.53, fsc.SLAB_THICKNESS + 0.21]) * fsc.UM
T31_MOMENTS = {"z": (0, 0, P), "x": (P, 0, 0)}
#: Order 4: the pattern error is the order's, not the slab's. Measured
#: 2026-12-03 on MN5, 6 cells per um, PML 2/6 um, z dipole: 6.0e-3 at order 3,
#: unchanged (6.1e-3) with the slab split into 2, 3 or 4 cells or a 1/2 um
#: PML, 3.5e-3 with 9 cells per um in the air; 2.1e-4 at order 4, 8.3e-6 at
#: order 5. Order 4 solves in 17 s at 8 threads (7 GB), order 3 in 5 s.
T31_OPTIONS = gfem.SolverOptions(order=4, linear_solver="direct")


@pytest.fixture(scope="module")
def grounded_slab(tmp_path_factory):
    model = fsc.grounded_slab_model(tmp_path_factory.mktemp("t31") / "slab.msh")
    dipoles = [
        gfem.ElectricDipole(name, position=SLAB_AT, moment=moment)
        for name, moment in T31_MOMENTS.items()
    ]
    problem = gfem.Driven(fsc.F0, sources=dipoles, keep_fields=True)
    return model, gfem.solve(model, problem, options=T31_OPTIONS)


def _slab_reference(rhat, moment):
    return fsc.half_space_far_field(
        rhat,
        SLAB_AT,
        np.asarray(moment, float),
        interface=fsc.SLAB_THICKNESS * fsc.UM,
        eps=None,
        slab=(fsc.SLAB.eps_r, fsc.SLAB_THICKNESS * fsc.UM),
    )


#: Upper pattern of the grounded slab over its peak, 8 polar nodes of the
#: upper segment x 16 azimuths. Measured 2026-12-03 on MN5, order 4, 6 cells per
#: um, PML 2/6 um: 2.1e-4 (z), 1.4e-4 (x). Gate 3 x measured.
T31_PATTERN_GATE = 6.5e-4
#: The upper intensity integral against the closed form's (the same
#: quadrature on both). Measured 2026-12-03, order 4, same mesh: +1.5e-4 (z),
#: -1.2e-5 (x). Gate 3 x measured.
T31_POWER_GATE = 5e-4


def test_t31_a_dipole_over_a_grounded_slab_radiates_its_airy_pattern(grounded_slab):
    model, result = grounded_slab
    theta, phi, _ = fsc.split_sphere(8)
    theta = theta[theta[:, 0] < math.pi / 2]
    rhat = _basis(theta, phi)[0]
    worst = {}
    for name, moment in T31_MOMENTS.items():
        ff = gfem.far_field(result, name, theta, phi, model=model)
        exact = _slab_reference(rhat, moment)
        worst[name] = float(_pattern_error(ff, theta, phi, exact))
    assert max(worst.values()) < T31_PATTERN_GATE, worst


def test_t31_the_intensity_above_a_grounded_slab_is_the_closed_forms(grounded_slab):
    model, result = grounded_slab
    theta, phi, weights = fsc.split_sphere(16, azimuths=4)
    up = theta[:, 0] < math.pi / 2
    theta, weights = theta[up], weights[up]
    rhat = _basis(theta, phi)[0]
    eta0 = fsc.MU0 * fsc.C0
    errors, guided = {}, {}
    for name, moment in T31_MOMENTS.items():
        ff = gfem.far_field(result, name, theta, phi, model=model)
        exact = _slab_reference(rhat, moment)
        closed = float(np.sum(np.sum(np.abs(exact) ** 2, -1) / (2 * eta0) * weights))
        total = float(np.sum(np.asarray(ff.intensity[0]) * weights))
        errors[name] = total / closed - 1
        guided[name] = 1 - closed / float(ff.radiated_power[0])
    assert max(abs(e) for e in errors.values()) < T31_POWER_GATE, errors
    # the slab guides a TM0 mode: the radiated power exceeds what the upper
    # half-space carries by 70 % (z) and 8 % (x) measured, 160 x the power
    # gate or more
    assert min(guided.values()) > 0, guided


# --- T32: a block on glass -----------------------------------------------------------

#: The radar cross section integrated over the sphere over the scattered
#: power, TM from the top at 40 degrees and TE from the glass at 50 degrees
#: (past the critical angle). Measured 2026-12-03 on MN5, order 3, 6 cells per
#: um, PML 2/6 um: +4.5e-4 (TM), +4.4e-4 (TE), the quadrature (9e-4 on the
#: closed form at 16 nodes per segment) and the flux's discretization.
#: Gate 3 x measured.
T32_GATE = 1.5e-3


@pytest.fixture(scope="module")
def glass_block(tmp_path_factory):
    model = fsc.half_space_model(tmp_path_factory.mktemp("t32") / "b.msh", block=True)
    waves = [
        gfem.PlaneWave(
            "tm", theta=math.pi - math.radians(40), phi=0.3, polarization="TM"
        ),
        gfem.PlaneWave("te", theta=math.radians(50), phi=0.3, polarization="TE"),
    ]
    problem = gfem.Driven(fsc.F0, sources=waves, keep_fields=True)
    return model, gfem.solve(model, problem, options=OPTIONS)


def test_t32_a_block_on_glass_scatters_what_its_far_field_carries(glass_block):
    model, result = glass_block
    theta, phi, weights = fsc.split_sphere(16, azimuths=8)
    errors = {}
    for name in ("tm", "te"):
        ff = gfem.far_field(result, name, theta, phi, model=model)
        integrated = float(np.sum(np.asarray(ff.rcs[0]) * weights)) / (4 * math.pi)
        scattering = float(gfem.cross_sections(result, name, model=model).scattering[0])
        errors[name] = integrated / scattering - 1
    assert max(abs(e) for e in errors.values()) < T32_GATE, errors
