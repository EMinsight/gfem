"""Source declarations: plane waves, Gaussian beams, user incident fields, dipoles.

The direction and polarization rules are checked against vectors written out
by hand (the propagation direction in spherical angles from +z, TM along
theta-hat, TE along phi-hat, IEEE handedness under exp(+iwt)); the
constructors' refusals by their messages.
"""

import math

import jax
import numpy as np
import pytest
import structured_meshes as sm

import gfem
from gfem._sources import polarization_vector, propagation_basis

S2 = math.sqrt(0.5)


# --- direction and polarization ---------------------------------------------------


@pytest.mark.parametrize(
    ("theta", "phi", "k", "tm", "te"),
    [
        # along +z: TM along (cos phi, sin phi, 0), TE along z x that
        (0.0, 0.0, (0, 0, 1), (1, 0, 0), (0, 1, 0)),
        (0.0, math.pi / 2, (0, 0, 1), (0, 1, 0), (-1, 0, 0)),
        # along -z: TM along -(cos phi, sin phi, 0)
        (math.pi, 0.0, (0, 0, -1), (-1, 0, 0), (0, 1, 0)),
        # along +x: TM along -z, TE along +y
        (math.pi / 2, 0.0, (1, 0, 0), (0, 0, -1), (0, 1, 0)),
        # along +y: TE along -x
        (math.pi / 2, math.pi / 2, (0, 1, 0), (0, 0, -1), (-1, 0, 0)),
        # 45 deg in the xz plane, going up
        (math.pi / 4, 0.0, (S2, 0, S2), (S2, 0, -S2), (0, 1, 0)),
    ],
)
def test_the_propagation_basis_is_the_spherical_one(theta, phi, k, tm, te):
    k_hat, theta_hat, phi_hat = propagation_basis(theta, phi)
    np.testing.assert_allclose(k_hat, k, atol=1e-15)
    np.testing.assert_allclose(theta_hat, tm, atol=1e-15)
    np.testing.assert_allclose(phi_hat, te, atol=1e-15)


def test_the_basis_is_right_handed_and_orthonormal_in_every_direction():
    rng = np.random.default_rng(0)
    for theta, phi in zip(
        rng.uniform(0, np.pi, 20), rng.uniform(-7, 7, 20), strict=True
    ):
        k_hat, theta_hat, phi_hat = propagation_basis(theta, phi)
        np.testing.assert_allclose(np.cross(theta_hat, phi_hat), k_hat, atol=1e-15)
        frame = np.array([theta_hat, phi_hat, k_hat])
        np.testing.assert_allclose(frame @ frame.T, np.eye(3), atol=1e-15)
        # TE is z x kappa, kappa the in-plane direction (the Floquet TE reference)
        kappa = np.array([np.cos(phi), np.sin(phi), 0.0])
        np.testing.assert_allclose(phi_hat, np.cross([0, 0, 1], kappa), atol=1e-15)


def test_te_and_tm_are_the_basis_vectors():
    _, theta_hat, phi_hat = propagation_basis(0.7, 0.3)
    np.testing.assert_allclose(polarization_vector(0.7, 0.3, "TM"), theta_hat)
    np.testing.assert_allclose(polarization_vector(0.7, 0.3, "TE"), phi_hat)


def test_rcp_is_theta_minus_i_phi_over_root_two():
    k_hat, theta_hat, phi_hat = propagation_basis(0.7, 0.3)
    rcp = polarization_vector(0.7, 0.3, "RCP")
    lcp = polarization_vector(0.7, 0.3, "LCP")
    np.testing.assert_allclose(rcp, (theta_hat - 1j * phi_hat) * S2, atol=1e-15)
    np.testing.assert_allclose(lcp, (theta_hat + 1j * phi_hat) * S2, atol=1e-15)
    # IEEE: with the thumb along k, the real field Re(e exp(+iwt)) turns
    # counterclockwise (right hand) for RCP, clockwise for LCP
    for e, sign in ((rcp, 1), (lcp, -1)):
        now, later = np.real(e), np.real(e * np.exp(0.1j))
        assert sign * np.dot(np.cross(now, later), k_hat) > 0


def test_rcp_going_down_is_x_plus_i_y():
    # the Floquet recipe's check: at k = -z, (x + iy)/sqrt(2) is right-handed
    rcp = polarization_vector(math.pi, 0.0, "RCP")
    np.testing.assert_allclose(rcp, -np.array([1, 1j, 0]) * S2, atol=1e-15)


def test_a_jones_pair_is_normalized():
    e = polarization_vector(0.7, 0.3, (3.0, 4j))
    _, theta_hat, phi_hat = propagation_basis(0.7, 0.3)
    np.testing.assert_allclose(e, 0.6 * theta_hat + 0.8j * phi_hat, atol=1e-15)
    np.testing.assert_allclose(
        polarization_vector(0.7, 0.3, (1, -1j)), polarization_vector(0.7, 0.3, "RCP")
    )


# --- constructors -------------------------------------------------------------------


def test_a_plane_wave_keeps_its_parameters():
    wave = gfem.PlaneWave("x", theta=0.5, phi=0.25, polarization=(1, 1j), amplitude=2j)
    assert wave.name == "x"
    assert (wave.theta, wave.phi) == (0.5, 0.25)
    assert wave.polarization == (1 + 0j, 1j)
    assert wave.amplitude == 2j
    plain = gfem.PlaneWave("y", theta=0.0, polarization="TM")
    assert (plain.phi, plain.amplitude) == (0.0, 1.0)
    assert repr(plain) == "PlaneWave('y', theta=0.0, phi=0.0, polarization='TM')"


@pytest.mark.parametrize(
    ("kwargs", "error", "match"),
    [
        ({"theta": -0.1}, ValueError, r"theta must be in \[0, pi\]"),
        ({"theta": 3.2}, ValueError, r"theta must be in \[0, pi\]"),
        ({"theta": math.nan}, ValueError, "theta must be finite"),
        ({"phi": math.inf}, ValueError, "phi must be finite"),
        ({"polarization": "s"}, ValueError, "'TE', 'TM', 'RCP', 'LCP' or a Jones"),
        ({"polarization": (1, 2, 3)}, ValueError, "Jones pair"),
        ({"polarization": (0, 0)}, ValueError, "Jones pair .* is zero"),
        ({"polarization": (1, math.nan)}, ValueError, "Jones pair .* finite"),
        ({"amplitude": math.inf}, ValueError, "amplitude must be finite"),
        ({"amplitude": "big"}, ValueError, "amplitude must be a complex number"),
    ],
)
def test_a_plane_wave_refuses_bad_parameters(kwargs, error, match):
    args = {"theta": 0.0, "polarization": "TE"} | kwargs
    with pytest.raises(error, match=match):
        gfem.PlaneWave("x", **args)


@pytest.mark.parametrize("name", [None, 3, ""])
def test_a_source_needs_a_name(name):
    with pytest.raises(TypeError, match=r"PlaneWave.name must be a non-empty string"):
        gfem.PlaneWave(name, theta=0.0, polarization="TE")


def test_a_traced_angle_is_not_differentiable():
    def build(theta):
        gfem.PlaneWave("x", theta=theta, polarization="TE")
        return theta

    with pytest.raises(gfem.NonDifferentiableError, match=r"PlaneWave.theta"):
        jax.grad(build)(0.3)


def test_a_gaussian_beam_keeps_its_parameters():
    beam = gfem.GaussianBeam(
        "fiber", waist=5.2e-6, focus=(1e-6, 0, 2e-6), theta=3.0, polarization="TE"
    )
    assert (beam.waist, beam.focus, beam.theta, beam.phi) == (
        5.2e-6,
        (1e-6, 0.0, 2e-6),
        3.0,
        0.0,
    )
    assert beam.polarization == "TE"
    centred = gfem.GaussianBeam("b", waist=1e-6, theta=0.0, polarization="RCP")
    assert centred.focus == (0.0, 0.0, 0.0)
    assert "waist=1e-06" in repr(centred)


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"waist": 0.0}, "waist must be > 0 m"),
        ({"waist": -1.0}, "waist must be > 0 m"),
        ({"focus": (0, 0)}, "focus must be 3 coordinates"),
        ({"focus": (0, 0, math.inf)}, "focus must be 3 finite coordinates"),
        ({"theta": 4.0}, r"theta must be in \[0, pi\]"),
    ],
)
def test_a_gaussian_beam_refuses_bad_parameters(kwargs, match):
    args = {"waist": 1e-6, "theta": 0.0, "polarization": "TE"} | kwargs
    with pytest.raises(ValueError, match=match):
        gfem.GaussianBeam("b", **args)


# --- LaguerreGaussianBeam --------------------------------------------------------


def test_a_laguerre_gaussian_beam_keeps_its_parameters():
    beam = gfem.LaguerreGaussianBeam(
        "v",
        waist=1e-6,
        focus=(1e-6, 0, 2e-6),
        theta=3.0,
        phi=0.5,
        charge=-2,
        polarization="LCP",
    )
    assert (beam.waist, beam.focus, beam.theta, beam.phi) == (
        1e-6,
        (1e-6, 0.0, 2e-6),
        3.0,
        0.5,
    )
    assert (beam.charge, beam.polarization) == (-2, "LCP")
    assert isinstance(beam.charge, int)
    assert repr(beam) == (
        "LaguerreGaussianBeam('v', waist=1e-06, focus=(1e-06, 0.0, 2e-06), "
        "theta=3.0, phi=0.5, charge=-2, polarization='LCP')"
    )


def test_a_laguerre_gaussian_beam_defaults_to_no_charge_at_the_origin():
    beam = gfem.LaguerreGaussianBeam("v", waist=1e-6, theta=0.0, polarization="TE")
    assert (beam.charge, beam.focus, beam.phi) == (0, (0.0, 0.0, 0.0), 0.0)


def test_a_numpy_integer_is_a_charge():
    beam = gfem.LaguerreGaussianBeam(
        "v", waist=1e-6, theta=0.0, charge=np.int64(3), polarization="TE"
    )
    assert beam.charge == 3
    assert type(beam.charge) is int


@pytest.mark.parametrize("polarization", ["radial", "azimuthal"])
def test_the_vector_polarizations_are_the_beams_own(polarization):
    beam = gfem.LaguerreGaussianBeam(
        "v", waist=1e-6, theta=0.0, polarization=polarization
    )
    assert beam.polarization == polarization


@pytest.mark.parametrize(
    ("kwargs", "error", "match"),
    [
        ({"waist": 0.0}, ValueError, "LaguerreGaussianBeam.waist must be > 0 m"),
        ({"focus": (0, 0)}, ValueError, "focus must be 3 coordinates"),
        ({"theta": 4.0}, ValueError, r"theta must be in \[0, pi\]"),
        ({"charge": True}, TypeError, "charge must be an integer"),
        ({"charge": 1.0}, TypeError, "charge must be an integer"),
        ({"charge": 1.5}, TypeError, "charge must be an integer"),
        ({"charge": "1"}, TypeError, "charge must be an integer"),
        ({"charge": 21}, ValueError, r"at most 20 in magnitude .*got 21"),
        ({"charge": -21}, ValueError, r"at most 20 in magnitude .*got -21"),
        (
            {"charge": 1, "polarization": "radial"},
            ValueError,
            "'radial' needs charge=0, got charge=1",
        ),
        (
            {"charge": -3, "polarization": "azimuthal"},
            ValueError,
            "'azimuthal' needs charge=0, got charge=-3",
        ),
        (
            {"polarization": "s"},
            ValueError,
            "'TE', 'TM', 'RCP', 'LCP', 'radial', 'azimuthal' or a Jones",
        ),
        ({"polarization": (0, 0)}, ValueError, "Jones pair .* is zero"),
    ],
)
def test_a_laguerre_gaussian_beam_refuses_bad_parameters(kwargs, error, match):
    args = {"waist": 1e-6, "theta": 0.0, "polarization": "TE"} | kwargs
    with pytest.raises(error, match=match):
        gfem.LaguerreGaussianBeam("v", **args)


def test_the_largest_charge_is_accepted():
    for charge in (-20, 20):
        beam = gfem.LaguerreGaussianBeam(
            "v", waist=1e-6, theta=0.0, charge=charge, polarization="TM"
        )
        assert beam.charge == charge


@pytest.mark.parametrize("name", [None, 3, ""])
def test_a_laguerre_gaussian_beam_needs_a_name(name):
    with pytest.raises(TypeError, match=r"LaguerreGaussianBeam.name must be"):
        gfem.LaguerreGaussianBeam(name, waist=1e-6, theta=0.0, polarization="TE")


@pytest.mark.parametrize("parameter", ["waist", "theta", "phi", "charge"])
def test_a_traced_parameter_of_a_laguerre_gaussian_beam_is_not_differentiable(
    parameter,
):
    base = {"waist": 1e-6, "theta": 0.3, "phi": 0.1, "charge": 1}

    def build(x):
        gfem.LaguerreGaussianBeam("v", **(base | {parameter: x}), polarization="TE")
        return x

    with pytest.raises(
        gfem.NonDifferentiableError, match=rf"LaguerreGaussianBeam.{parameter}"
    ):
        jax.grad(build)(float(base[parameter]))


def test_a_traced_focus_or_jones_pair_is_not_differentiable():
    def focus(x):
        gfem.LaguerreGaussianBeam(
            "v", waist=1e-6, focus=(0, 0, x), theta=0.0, polarization="TE"
        )
        return x

    def pair(x):
        gfem.LaguerreGaussianBeam("v", waist=1e-6, theta=0.0, polarization=(1, x))
        return x

    with pytest.raises(gfem.NonDifferentiableError, match="focus"):
        jax.grad(focus)(0.0)
    with pytest.raises(gfem.NonDifferentiableError, match="polarization"):
        jax.grad(pair)(1.0)


@pytest.mark.parametrize("polarization", ["radial", "azimuthal"])
def test_a_gaussian_beam_points_to_the_laguerre_gaussian_one_for_a_vector_beam(
    polarization,
):
    with pytest.raises(ValueError, match=r"gfem\.LaguerreGaussianBeam\(.*charge=0"):
        gfem.GaussianBeam("b", waist=1e-6, theta=0.0, polarization=polarization)


def test_a_plane_wave_keeps_refusing_the_vector_polarizations():
    with pytest.raises(ValueError, match="'TE', 'TM', 'RCP', 'LCP' or a Jones"):
        gfem.PlaneWave("w", theta=0.0, polarization="radial")


def test_the_reference_intensity_needs_a_model_with_a_background(tmp_path):
    beam = gfem.LaguerreGaussianBeam("v", waist=1e-6, theta=0.0, polarization="TE")
    with pytest.raises(TypeError, match=r"LaguerreGaussianBeam 'v' reads its medium"):
        beam.reference_intensity(1e14, model="no")
    path = sm.write_msh22(
        tmp_path / "a.msh", sm.plate(1.0, 1.0, (("a", 1.0),), (1, 1, 1))
    )
    bare = gfem.Model(gfem.Mesh.from_gmsh(path), materials={"a": gfem.Material()})
    with pytest.raises(ValueError, match=r"LaguerreGaussianBeam 'v' travels in"):
        beam.reference_intensity(1e14, model=bare)


def test_the_charge_phase_constant_is_stated_beside_the_bloch_phase():
    assert gfem.conventions.CHARGE_PHASE.startswith("exp(-i")
    assert "CHARGE_PHASE" in gfem.conventions.__all__


# --- BesselBeam ------------------------------------------------------------------


def _bessel(**kwargs):
    args = {"cone_angle": 0.3, "theta": 0.0, "polarization": "TE"} | kwargs
    return gfem.BesselBeam("b", **args)


def test_a_bessel_beam_keeps_its_parameters():
    beam = gfem.BesselBeam(
        "b",
        cone_angle=0.3,
        center=(1e-6, 0, 2e-6),
        theta=3.0,
        phi=0.5,
        charge=-2,
        polarization="LCP",
        amplitude=2j,
    )
    assert (beam.cone_angle, beam.center, beam.theta, beam.phi) == (
        0.3,
        (1e-6, 0.0, 2e-6),
        3.0,
        0.5,
    )
    assert (beam.charge, beam.polarization, beam.amplitude) == (-2, "LCP", 2j)
    assert isinstance(beam.charge, int)
    assert repr(beam) == (
        "BesselBeam('b', cone_angle=0.3, center=(1e-06, 0.0, 2e-06), theta=3.0, "
        "phi=0.5, charge=-2, polarization='LCP', amplitude=2j)"
    )


def test_a_bessel_beam_defaults_to_no_charge_at_the_origin_with_unit_amplitude():
    beam = _bessel()
    assert (beam.charge, beam.center, beam.phi, beam.amplitude) == (
        0,
        (0.0, 0.0, 0.0),
        0.0,
        1.0,
    )
    assert "amplitude" not in repr(beam)


def test_a_numpy_integer_is_a_bessel_charge():
    beam = _bessel(charge=np.int64(3))
    assert beam.charge == 3
    assert type(beam.charge) is int


@pytest.mark.parametrize("polarization", ["radial", "azimuthal"])
def test_a_bessel_beam_takes_the_vector_polarizations(polarization):
    assert _bessel(polarization=polarization).polarization == polarization


@pytest.mark.parametrize(
    ("kwargs", "error", "match"),
    [
        ({"cone_angle": 0.0}, ValueError, r"cone_angle must lie in the open interval"),
        ({"cone_angle": math.pi / 2}, ValueError, r"open interval \(0, pi/2\)"),
        ({"cone_angle": -0.1}, ValueError, "cone_angle must lie"),
        ({"cone_angle": float("nan")}, ValueError, "BesselBeam.cone_angle"),
        ({"center": (0, 0)}, ValueError, "center must be 3 coordinates"),
        ({"theta": 4.0}, ValueError, r"theta must be in \[0, pi\]"),
        ({"amplitude": float("inf")}, ValueError, "amplitude must be finite"),
        ({"charge": True}, TypeError, "charge must be an integer"),
        ({"charge": 1.0}, TypeError, "charge must be an integer"),
        ({"charge": "1"}, TypeError, "charge must be an integer"),
        (
            {"charge": 1, "polarization": "radial"},
            ValueError,
            "'radial' needs charge=0, got charge=1",
        ),
        (
            {"charge": -3, "polarization": "azimuthal"},
            ValueError,
            "'azimuthal' needs charge=0, got charge=-3",
        ),
        (
            {"polarization": "s"},
            ValueError,
            "'TE', 'TM', 'RCP', 'LCP', 'radial', 'azimuthal' or a Jones",
        ),
        ({"polarization": (0, 0)}, ValueError, "Jones pair .* is zero"),
    ],
)
def test_a_bessel_beam_refuses_bad_parameters(kwargs, error, match):
    with pytest.raises(error, match=match):
        _bessel(**kwargs)


def test_a_bessel_beam_has_no_charge_bound():
    # the field is a Bessel function of the charge's order, accurate at any one
    assert _bessel(charge=200).charge == 200


@pytest.mark.parametrize("name", [None, 3, ""])
def test_a_bessel_beam_needs_a_name(name):
    with pytest.raises(TypeError, match=r"BesselBeam.name must be"):
        gfem.BesselBeam(name, cone_angle=0.3, theta=0.0, polarization="TE")


@pytest.mark.parametrize(
    "parameter", ["cone_angle", "theta", "phi", "charge", "amplitude"]
)
def test_a_traced_parameter_of_a_bessel_beam_is_not_differentiable(parameter):
    base = {"cone_angle": 0.3, "theta": 0.3, "phi": 0.1, "charge": 1, "amplitude": 1.0}

    def build(x):
        gfem.BesselBeam("b", **(base | {parameter: x}), polarization="TE")
        return x

    with pytest.raises(gfem.NonDifferentiableError, match=rf"BesselBeam.{parameter}"):
        jax.grad(build)(float(base[parameter]))


def test_a_traced_center_or_jones_pair_of_a_bessel_beam_is_not_differentiable():
    def center(x):
        gfem.BesselBeam(
            "b", cone_angle=0.3, center=(0, 0, x), theta=0.0, polarization="TE"
        )
        return x

    def pair(x):
        gfem.BesselBeam("b", cone_angle=0.3, theta=0.0, polarization=(1, x))
        return x

    with pytest.raises(gfem.NonDifferentiableError, match="center"):
        jax.grad(center)(0.0)
    with pytest.raises(gfem.NonDifferentiableError, match="polarization"):
        jax.grad(pair)(1.0)


def _wave(points, frequency):
    return np.zeros((len(points), 3), complex) + frequency * 0


def test_an_incident_field_shows_its_function_by_qualified_name():
    field = gfem.IncidentField("mine", _wave)
    assert field.function is _wave
    assert repr(field) == f"IncidentField('mine', function={__name__}._wave)"


def test_an_incident_field_needs_a_function():
    with pytest.raises(TypeError, match=r"IncidentField.function must be callable"):
        gfem.IncidentField("mine", np.zeros(3))


def test_dipoles_keep_position_and_moment():
    p = gfem.ElectricDipole("d", position=(0, 0, 5e-8), moment=(0, 0, 1e-30))
    assert p.position == (0.0, 0.0, 5e-8)
    assert p.moment == (0j, 0j, 1e-30 + 0j)
    m = gfem.MagneticDipole("m", position=(1, 2, 3), moment=(1, 1j, 0))
    assert m.moment == (1 + 0j, 1j, 0j)
    assert repr(m) == (
        "MagneticDipole('m', position=(1.0, 2.0, 3.0), moment=((1+0j), 1j, 0j))"
    )


@pytest.mark.parametrize("cls", [gfem.ElectricDipole, gfem.MagneticDipole])
@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"position": (0, 0)}, "position must be 3 coordinates"),
        ({"position": (0, 0, math.nan)}, "position must be 3 finite coordinates"),
        ({"moment": (1, 0)}, "moment must be 3 components"),
        ({"moment": (1, 0, math.inf)}, "moment must be 3 finite components"),
    ],
)
def test_a_dipole_refuses_bad_parameters(cls, kwargs, match):
    args = {"position": (0, 0, 0), "moment": (0, 0, 1)} | kwargs
    with pytest.raises(ValueError, match=f"{cls.__name__}.{match}"):
        cls("d", **args)


def test_a_traced_dipole_moment_is_not_differentiable():
    def build(p):
        gfem.ElectricDipole("d", position=(0, 0, 0), moment=(0, 0, p))
        return p

    with pytest.raises(gfem.NonDifferentiableError, match=r"ElectricDipole.moment"):
        jax.grad(build)(1.0)


# --- Driven(sources=...) ------------------------------------------------------------

WAVE = gfem.PlaneWave("x", theta=0.0, polarization="TM")
DIPOLE = gfem.ElectricDipole("d", position=(0, 0, 0), moment=(0, 0, 1e-30))


def test_driven_takes_one_source_or_a_sequence_in_order():
    assert gfem.Driven(5e9, sources=WAVE).sources == (WAVE,)
    assert gfem.Driven(5e9, sources=[DIPOLE, WAVE]).sources == (DIPOLE, WAVE)
    assert gfem.Driven(5e9).sources == ()


def test_excite_none_still_means_every_port_beside_sources():
    assert gfem.Driven(5e9, sources=WAVE).excite is None


def test_no_excited_port_is_accepted_with_sources():
    problem = gfem.Driven(5e9, excite=(), sources=DIPOLE)
    assert problem.excite == ()


def test_no_excited_port_and_no_source_is_refused():
    with pytest.raises(ValueError, match=r"nothing to excite.*sources="):
        gfem.Driven(5e9, excite=())


def test_a_non_source_is_refused():
    with pytest.raises(TypeError, match=r"Driven.sources takes .*PlaneWave.*got str"):
        gfem.Driven(5e9, sources="x")
    with pytest.raises(TypeError, match=r"Driven.sources takes .*got LumpedPort"):
        gfem.Driven(5e9, sources=[WAVE, gfem.LumpedPort("p", "s", "+z")])


def test_source_names_are_unique():
    twin = gfem.ElectricDipole("x", position=(0, 0, 0), moment=(1, 0, 0))
    with pytest.raises(ValueError, match=r"Driven.sources names 'x' twice"):
        gfem.Driven(5e9, sources=[WAVE, twin])


def test_a_source_named_like_an_excited_port_is_refused():
    with pytest.raises(ValueError, match="'x' names both an excited port and a source"):
        gfem.Driven(5e9, excite="x", sources=WAVE)


def test_sources_refuse_a_bloch_wave_vector():
    with pytest.raises(NotImplementedError, match=r"sources.*wave_vector.*periodic"):
        gfem.Driven(5e9, sources=DIPOLE, wave_vector=(0, 0, 0))


@pytest.mark.parametrize(
    "incident",
    [
        WAVE,
        gfem.GaussianBeam("b", waist=1e-6, theta=0.0, polarization="TE"),
        gfem.LaguerreGaussianBeam(
            "l", waist=1e-6, theta=0.0, charge=1, polarization="RCP"
        ),
        gfem.BesselBeam("c", cone_angle=0.3, theta=0.0, charge=1, polarization="RCP"),
        gfem.IncidentField("f", _wave),
    ],
)
def test_the_adaptive_sweep_takes_an_incident_field(incident):
    problem = gfem.Driven([5e9, 6e9], sweep="adaptive", sources=[DIPOLE, incident])
    assert problem.sources == (DIPOLE, incident)


def test_the_adaptive_sweep_takes_dipoles():
    problem = gfem.Driven([5e9, 6e9], sweep="adaptive", sources=DIPOLE)
    assert problem.sources == (DIPOLE,)


def test_sources_refuse_a_2d_polarization():
    with pytest.raises(NotImplementedError, match=r"sources.*3D.*2D"):
        gfem.Driven(5e9, sources=DIPOLE, polarization="Ez")


def test_a_driven_problem_with_sources_shows_them():
    assert "sources=(PlaneWave('x'" in repr(gfem.Driven(5e9, sources=WAVE))


# --- at gfem.solve: what the model shows ------------------------------------------


def _line(tmp_path, *, periodic=False, background=None):
    edges = tuple(np.linspace(0, s, n + 1) for s, n in ((4.0, 2), (2.0, 2), (1.0, 1)))
    path = sm.write_msh22(tmp_path / "line.msh", sm.periodic_cell(edges))
    boundaries = [gfem.PEC("z_min"), gfem.PEC("z_max")]
    if periodic:
        boundaries.append(gfem.Periodic(("y_min", "y_max")))
    return gfem.Model(
        gfem.Mesh.from_gmsh(path, length_unit="mm"),
        materials={"cell": gfem.Material()},
        boundaries=boundaries,
        ports=[
            gfem.LumpedPort("p1", "x_min", "+z"),
            gfem.LumpedPort("p2", "x_max", "+z"),
        ],
        background=background,
    )


def test_a_source_named_like_a_port_is_refused_at_solve(tmp_path):
    clash = gfem.ElectricDipole("p2", position=(1e-3, 1e-3, 5e-4), moment=(0, 0, 1))
    with pytest.raises(ValueError, match="'p2' names both a port of the model and a"):
        gfem.solve(_line(tmp_path), gfem.Driven(5e9, excite="p1", sources=clash))


def test_an_incident_field_needs_a_background(tmp_path):
    with pytest.raises(ValueError, match=r"PlaneWave 'x'.*Model\(background="):
        gfem.solve(_line(tmp_path), gfem.Driven(5e9, sources=WAVE))


def test_sources_refuse_a_periodic_pair(tmp_path):
    model = _line(tmp_path, periodic=True)
    with pytest.raises(NotImplementedError, match=r"ElectricDipole 'd'.*periodic"):
        gfem.solve(model, gfem.Driven(5e9, sources=DIPOLE))


# --- source_fields -----------------------------------------------------------------


@pytest.mark.parametrize("value", [0, 1, "False", None, np.bool_(False)])
def test_source_fields_takes_true_or_false(value):
    with pytest.raises(TypeError, match=r"Driven.source_fields takes True or False"):
        gfem.Driven(5e9, sources=DIPOLE, source_fields=value)


def test_source_fields_false_without_a_source_is_refused():
    with pytest.raises(ValueError, match=r"source_fields=False.*no source.*sources="):
        gfem.Driven(5e9, source_fields=False)


def test_an_adaptive_incident_field_is_refused_by_source_fields_false():
    with pytest.raises(
        NotImplementedError, match=r"reads port waves by reciprocity.*sweep='uniform'"
    ):
        gfem.Driven(
            (5e9, 6e9, 7e9), sources=WAVE, sweep="adaptive", source_fields=False
        )


def test_source_fields_defaults_to_true():
    assert gfem.Driven(5e9, sources=DIPOLE).source_fields is True
