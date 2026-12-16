r"""The far field: its amplitude, IEEE 145 outputs, ground planes and refusals.

Coarse boxes (order 2, :math:`h = \lambda/4`) in a perfectly matched
layer: a Hertzian dipole's pattern is within a few percent of its closed
form there; the closed-form gates live in
tests/verification/test_far_field.py.
"""

import math

import free_space_cases as fsc
import jax.numpy as jnp
import numpy as np
import pml_cases
import pytest
import scipy.constants as const

import gfem

ORDER2 = gfem.SolverOptions(order=2, linear_solver="direct")
P = 1e-30
#: A generic point inside the cube, off every face of the grid, m.
INSIDE = np.array([0.47, 0.53, 0.56]) * fsc.UM


@pytest.fixture(scope="module")
def box(tmp_path_factory):
    return gfem.Mesh.from_gmsh(
        fsc.dipole_box(tmp_path_factory.mktemp("far") / "box.msh")
    )


def _vacuum(mesh, **kwargs):
    kwargs.setdefault("background", gfem.Material())
    return gfem.Model(
        mesh,
        materials={"air": gfem.Material(), "pml": gfem.Material()},
        pml=gfem.PML("pml"),
        **kwargs,
    )


@pytest.fixture(scope="module")
def dipole(box):
    model = _vacuum(box)
    source = gfem.ElectricDipole("d", position=INSIDE, moment=(0, 0, P))
    problem = gfem.Driven(fsc.F0, sources=source, keep_fields=True)
    return model, gfem.solve(model, problem, options=ORDER2)


def test_a_hertzian_dipole_radiates_its_closed_form_pattern(dipole):
    model, result = dipole
    theta = np.linspace(0.1, math.pi - 0.1, 7)
    phi = np.linspace(0.0, 2 * math.pi, 5)[:, None]
    ff = gfem.far_field(result, "d", theta, phi, model=model)
    # F = k^2 / (4 pi eps0) p sin(theta) (-theta_hat) e^{i k r.r0}
    rhat = np.stack(
        np.broadcast_arrays(
            np.sin(theta) * np.cos(phi), np.sin(theta) * np.sin(phi), np.cos(theta)
        ),
        axis=-1,
    )
    phase = np.exp(1j * fsc.K0 * rhat @ INSIDE)
    eps0 = 1 / (fsc.MU0 * fsc.C0**2)
    exact = -(fsc.K0**2) / (4 * math.pi * eps0) * P * np.sin(theta) * phase
    assert ff.e_theta.shape == (1, 5, 7)
    peak = np.abs(exact).max()
    # order 2 at lambda/4: 5 % of the peak measured
    np.testing.assert_allclose(ff.e_theta[0], exact, atol=8e-2 * peak)
    np.testing.assert_allclose(ff.e_phi[0], 0.0, atol=8e-2 * peak)


def _sphere(n=16):
    """Gauss-Legendre in cos(theta) times a uniform phi grid: weights sum to 4 pi."""
    x, w = np.polynomial.legendre.leggauss(n)
    phi = np.arange(2 * n) * math.pi / n
    theta = np.arccos(x)[:, None]
    weights = w[:, None] * np.full(2 * n, math.pi / n)[None, :]
    return theta, phi[None, :], weights


#: The intensity integrated over the sphere (16 x 32 nodes) over the radiated
#: power. Measured 2026-12-03, order 2, 4 cells per um, PML 1/2 um: +7.1e-3,
#: the same to three digits at 24 and 32 nodes, so the pattern's
#: discretization, not the quadrature. Gate 2e-2, 2.8 x measured.
INTENSITY_GATE = 2e-2


def test_the_intensity_integrates_to_the_radiated_power(dipole):
    model, result = dipole
    theta, phi, weights = _sphere()
    ff = gfem.far_field(result, "d", theta, phi, model=model)
    total = float(np.sum(np.asarray(ff.intensity[0]) * weights))
    radiated = float(ff.radiated_power[0])
    # ratios: pytest.approx's default abs=1e-12 W would swallow powers of 1e-15 W
    assert total / radiated == pytest.approx(1.0, rel=INTENSITY_GATE)
    # the residual flux through a lossless layer is the emitted power: one
    # bilinear form of the solved field, equal up to the direct solve's
    # residual (1.4e-15 apart measured 2026-12-03); gate 1e-8
    emitted = float(result.emitted_power["d"][0])
    assert radiated / emitted == pytest.approx(1.0, rel=1e-8)
    directivity = np.asarray(ff.directivity[0])
    assert directivity.max() == pytest.approx(1.5, rel=3e-2)
    assert float(np.sum(directivity * weights)) == pytest.approx(4 * math.pi, rel=3e-2)
    # a dipole has no mismatch: gain = realized gain, efficiency 1 (lossless)
    np.testing.assert_allclose(ff.gain, ff.realized_gain)
    assert float(ff.radiation_efficiency[0]) == pytest.approx(1.0, rel=1e-8)


def _image_pattern(rhat, r0, p, sign):
    """The closed-form amplitude of a dipole and its image in the plane z = 0.

    ``sign`` = +1 over a perfect conductor (image moment (-px, -py, pz)), -1
    over a perfect magnetic wall.
    """
    eps0 = 1 / (fsc.MU0 * fsc.C0**2)
    image_p = sign * np.array([-p[0], -p[1], p[2]])
    image_r = np.array([r0[0], r0[1], -r0[2]])
    out = 0
    for q, r in ((np.asarray(p), r0), (image_p, image_r)):
        perp = q - rhat * (rhat @ q)[..., None]
        out = out + perp * np.exp(1j * fsc.K0 * rhat @ r)[..., None]
    return fsc.K0**2 / (4 * math.pi * eps0) * out


@pytest.fixture(scope="module")
def grounded(tmp_path_factory):
    path = pml_cases.box(
        tmp_path_factory.mktemp("ground") / "ground.msh",
        sides=("-x", "+x", "-y", "+y", "+z"),
        thickness=0.5,
        cells=4,
        surface=lambda c: "ground" if abs(c[2]) < 1e-9 else "",
    )
    return gfem.Mesh.from_gmsh(path)


@pytest.mark.parametrize(("wall", "sign"), [(gfem.PEC, 1), (gfem.PMC, -1)])
def test_a_ground_plane_adds_the_image_of_the_dipole(grounded, wall, sign):
    model = _vacuum(grounded, boundaries=[wall("ground")])
    r0 = np.array([0.47, 0.53, 0.21]) * fsc.UM
    dipoles = [
        gfem.ElectricDipole("v", position=r0, moment=(0, 0, P)),
        gfem.ElectricDipole("h", position=r0, moment=(P, 0, 0)),
    ]
    problem = gfem.Driven(fsc.F0, sources=dipoles, keep_fields=True)
    result = gfem.solve(model, problem, options=ORDER2)
    theta = np.linspace(0.05, math.pi / 2, 6)
    phi = np.linspace(0.0, 2 * math.pi, 5)[:, None]
    for d in dipoles:
        ff = gfem.far_field(result, d.name, theta, phi, model=model)
        _, that, phat = _basis(theta, phi)
        exact = _image_pattern(_basis(theta, phi)[0], r0, np.asarray(d.moment), sign)
        peak = np.linalg.norm(exact, axis=-1).max()
        error = np.hypot(
            np.abs(ff.e_theta[0] - np.sum(exact * that, -1)),
            np.abs(ff.e_phi[0] - np.sum(exact * phat, -1)),
        ).max()
        # order 2 at lambda/4: 4.5-9 % of the peak measured
        assert error < 0.15 * peak


def _basis(theta, phi):
    theta, phi = np.broadcast_arrays(theta, phi)
    st, ct, sp, cp = np.sin(theta), np.cos(theta), np.sin(phi), np.cos(phi)
    rhat = np.stack([st * cp, st * sp, ct], -1)
    that = np.stack([ct * cp, ct * sp, -st], -1)
    phat = np.stack([-sp, cp, 0 * phi], -1)
    return rhat, that, phat


def test_a_direction_below_the_ground_plane_is_refused(grounded):
    model = _vacuum(grounded, boundaries=[gfem.PEC("ground")])
    r0 = np.array([0.47, 0.53, 0.21]) * fsc.UM
    dipole = gfem.ElectricDipole("v", position=r0, moment=(0, 0, P))
    problem = gfem.Driven(fsc.F0, sources=dipole, keep_fields=True)
    result = gfem.solve(model, problem, options=ORDER2)
    with pytest.raises(ValueError, match=r"PEC ground plane.*below it"):
        gfem.far_field(result, "v", 2.0, 0.0, model=model)


# --- Q5: a lumped-port-fed strip dipole --------------------------------------------


def _strip_surface(c):
    """A strip in the plane x = 0.5 um, y in [0.5, 2/3]: its arms and its feed."""
    eps = 1e-9
    if abs(c[0] - 0.5) > eps or not 0.5 < c[1] < 4 / 6:
        return ""
    if 3 / 6 < c[2] < 4 / 6:
        return "feed"
    return "wire" if 1 / 6 < c[2] < 5 / 6 else ""


@pytest.fixture(scope="module")
def strip(tmp_path_factory):
    path = pml_cases.box(
        tmp_path_factory.mktemp("strip") / "strip.msh",
        sides=pml_cases.SIDES,
        thickness=2 / 6,
        cells=6,
        # two vacuum regions, so that the strip lies on their interface
        volume=lambda c: (
            ("air" if c[0] < 0.5 else "right") if ((c > 0) & (c < 1)).all() else "pml"
        ),
        surface=_strip_surface,
    )
    vacuum = gfem.Material()
    model = gfem.Model(
        gfem.Mesh.from_gmsh(path),
        materials={"air": vacuum, "right": vacuum, "pml": vacuum},
        pml=gfem.PML("pml"),
        background=vacuum,
        boundaries=[gfem.PEC("wire")],
        ports=[gfem.LumpedPort("p1", "feed", "+z", resistance=50.0)],
    )
    problem = gfem.Driven(fsc.F0, keep_fields=True)
    return model, gfem.solve(model, problem, options=ORDER2)


def test_a_port_fed_antenna_meets_the_ieee_145_identities(strip):
    model, result = strip
    theta, phi, weights = _sphere()
    ff = gfem.far_field(result, "p1", theta, phi, model=model)
    radiated = float(ff.radiated_power[0])
    total = float(np.sum(np.asarray(ff.intensity[0]) * weights))
    assert total == pytest.approx(radiated, rel=1e-2)
    s11 = complex(result.s["p1", "p1"][0])
    accepted = 1 - abs(s11) ** 2
    assert float(ff.accepted_power[0]) == pytest.approx(accepted, rel=1e-12)
    # lossless: every accepted watt radiates. A lumped port's S comes from
    # its voltage and current, which the discrete power balance meets only to
    # the discretization: 3.3 % at order 2 here, 3.1 % at order 3
    assert float(ff.radiation_efficiency[0]) == pytest.approx(1.0, abs=5e-2)
    # the radiated power is the residual flux through every enclosing side
    pml = -float(gfem.power_flow(result.e_field(fsc.F0), "pml", model=model))
    assert radiated == pytest.approx(pml, rel=1e-10)
    # the port is fed 1 W: the realized gain is 4 pi U
    np.testing.assert_allclose(
        ff.realized_gain, 4 * math.pi * np.asarray(ff.intensity), rtol=1e-14
    )
    np.testing.assert_allclose(
        ff.gain, 4 * math.pi * np.asarray(ff.intensity) / accepted, rtol=1e-12
    )


def test_a_circular_dipole_radiates_circular_polarization_along_its_axis(box):
    model = _vacuum(box)
    # p = P (x - i y): the quadrature pair, right-hand circular along +z
    source = gfem.ElectricDipole("c", position=INSIDE, moment=(P, -1j * P, 0))
    problem = gfem.Driven(fsc.F0, sources=source, keep_fields=True)
    result = gfem.solve(model, problem, options=ORDER2)
    ff = gfem.far_field(result, "c", 0.0, 0.0, model=model)
    # order 2 at lambda/4: 1.11 measured; the verification tier holds the 1 %
    # gate, at order 3
    assert float(ff.axial_ratio[0]) == pytest.approx(1.0, abs=0.2)
    assert abs(complex(ff.e_left[0])) < 0.1 * abs(complex(ff.e_right[0]))
    # the other hand: p = P (x + i y)
    flipped = gfem.ElectricDipole("l", position=INSIDE, moment=(P, 1j * P, 0))
    problem = gfem.Driven(fsc.F0, sources=flipped, keep_fields=True)
    left = gfem.far_field(
        gfem.solve(model, problem, options=ORDER2), "l", 0.0, 0.0, model=model
    )
    assert abs(complex(left.e_right[0])) < 0.1 * abs(complex(left.e_left[0]))


# --- refusals -----------------------------------------------------------------------


def _split_volume(c):
    if not ((c > 0) & (c < 1)).all():
        return "pml"
    return "air" if c[0] < 0.5 else "right"


@pytest.fixture(scope="module")
def split(tmp_path_factory):
    """The box with its cube split at x = 0.5 um into "air" and "right"."""
    path = fsc.dipole_box(
        tmp_path_factory.mktemp("split") / "split.msh", cells=4, volume=_split_volume
    )
    return gfem.Mesh.from_gmsh(path)


def _split_solve(mesh, right=None, position=INSIDE, **kwargs):
    vacuum = gfem.Material()
    model = gfem.Model(
        mesh,
        materials={"air": vacuum, "pml": vacuum, "right": right or vacuum},
        pml=gfem.PML("pml"),
        **({"background": vacuum} | kwargs),
    )
    dipole = gfem.ElectricDipole("d", position=position, moment=(0, 0, P))
    problem = gfem.Driven(fsc.F0, sources=dipole, keep_fields=True)
    return model, gfem.solve(model, problem, options=ORDER2)


def test_far_field_needs_the_background(split):
    model, result = _split_solve(split, background=None)
    with pytest.raises(ValueError, match=r"Model\(background="):
        gfem.far_field(result, "d", 0.0, 0.0, model=model)


def test_far_field_refuses_a_lossy_exterior_or_layer(split):
    model, result = _split_solve(split)
    lossy = model.replace(background=gfem.Material(tan_delta=0.1))
    with pytest.raises(NotImplementedError, match="lossy exterior"):
        gfem.far_field(result, "d", 0.0, 0.0, model=lossy)
    layered = model.replace(
        background=gfem.Background(
            [gfem.Material(tan_delta=0.1), gfem.Material()], interfaces=[0.5 * fsc.UM]
        )
    )
    with pytest.raises(NotImplementedError, match=r"lossy exterior.*layer 0.*bottom"):
        gfem.far_field(result, "d", 0.0, 0.0, model=layered)
    # the top half-space too; a lossy finite layer is not refused (the
    # lossy-layer tests solve those)
    top = model.replace(
        background=gfem.Background(
            [gfem.Material(), gfem.Material(tan_delta=0.1)], interfaces=[0.5 * fsc.UM]
        )
    )
    with pytest.raises(NotImplementedError, match=r"lossy exterior.*layer 1.*top"):
        gfem.far_field(result, "d", 0.0, 0.0, model=top)


def test_far_field_refuses_a_layer_that_is_not_the_exterior_medium(split):
    model, result = _split_solve(split, right=gfem.Material(eps_r=2.0))
    # the default layer touches the PML on the right too
    with pytest.raises(ValueError, match=r"region 'right'.*not the exterior medium"):
        gfem.far_field(result, "d", 0.0, 0.0, model=model)


def test_far_field_refuses_a_design_in_its_layer(split):
    n = len(split.elements("right"))
    design = gfem.MaterialField(eps_r=np.ones(n))
    model, result = _split_solve(split, right=design)
    with pytest.raises(ValueError, match="design region 'right'"):
        gfem.far_field(result, "d", 0.0, 0.0, model=model)


def _core(c, lo=0.25):
    """A side clear of the layer: x in (lo, 0.5) um, y and z in (lo, 1 - lo)."""
    u = c / fsc.UM
    return (
        (u[:, 0] > lo)
        & (u[:, 0] < 0.5)
        & ((u[:, 1:] > lo) & (u[:, 1:] < 1 - lo)).all(axis=1)
    )


def test_far_field_refuses_a_source_outside_the_side(split):
    model, result = _split_solve(split, position=np.array([0.8, 0.53, 0.56]) * fsc.UM)
    with pytest.raises(ValueError, match=r"dipole 'd'.* outside the far-field layer"):
        gfem.far_field(result, "d", 0.0, 0.0, model=model, side=_core)


def test_far_field_refuses_a_source_in_its_layer(split):
    # the core side's outside layer holds x in [0.5, 0.75] um
    model, result = _split_solve(split, position=np.array([0.6, 0.53, 0.56]) * fsc.UM)
    with pytest.raises(ValueError, match=r"dipole 'd'.* in the far-field layer"):
        gfem.far_field(result, "d", 0.0, 0.0, model=model, side=_core)


def test_far_field_refuses_a_side_whose_layer_is_the_pml(box):
    model = _vacuum(box)
    with pytest.raises(ValueError, match="holds the PML region 'pml'"):
        _far_side(model, "air")


def _far_side(model, side):
    dipole = gfem.ElectricDipole("d", position=INSIDE, moment=(0, 0, P))
    problem = gfem.Driven(fsc.F0, sources=dipole, keep_fields=True)
    result = gfem.solve(model, problem, options=ORDER2)
    return gfem.far_field(result, "d", 0.0, 0.0, model=model, side=side)


def test_far_field_refuses_a_closed_model(split):
    vacuum = gfem.Material()
    model = gfem.Model(
        split,
        materials={"air": vacuum, "pml": vacuum, "right": vacuum},
        background=vacuum,
    )
    dipole = gfem.ElectricDipole("d", position=INSIDE, moment=(0, 0, P))
    problem = gfem.Driven(fsc.F0, sources=dipole, keep_fields=True)
    result = gfem.solve(model, problem, options=ORDER2)
    with pytest.raises(ValueError, match="no PML layer and no Absorbing face"):
        gfem.far_field(result, "d", 0.0, 0.0, model=model)


def test_far_field_refuses_a_port_in_its_layer(strip):
    model, result = strip
    # a side ending at x = 0.5 um has the strip and its feed on its surface
    with pytest.raises(
        ValueError, match=r"(PEC surface|LumpedPort 'p1') .*far-field layer"
    ):
        gfem.far_field(
            result, "p1", 0.0, 0.0, model=model, side=lambda c: _core(c, 1 / 6)
        )


def test_far_field_needs_a_kept_field_of_a_column(box):
    model = _vacuum(box)
    dipole = gfem.ElectricDipole("d", position=INSIDE, moment=(0, 0, P))
    result = gfem.solve(model, gfem.Driven(fsc.F0, sources=dipole), options=ORDER2)
    with pytest.raises(ValueError, match="keep_fields=True"):
        gfem.far_field(result, "d", 0.0, 0.0, model=model)
    with pytest.raises(KeyError, match="neither an excited port nor a source"):
        gfem.far_field(result, "x", 0.0, 0.0, model=model)


def test_far_field_outputs_belong_to_their_column(dipole):
    model, result = dipole
    ff = gfem.far_field(result, "d", [0.3, 0.5], 0.0, model=model)
    with pytest.raises(ValueError, match="radar cross section is a plane wave's"):
        _ = ff.rcs
    with pytest.raises(ValueError, match="do not broadcast"):
        gfem.far_field(result, "d", [0.1, 0.2], [0.0, 0.1, 0.2], model=model)


# --- a plane wave's scatterer -------------------------------------------------------


@pytest.fixture(scope="module")
def block(tmp_path_factory):
    """A lossless dielectric cube (0.25-0.75 um) in the box, lit along +z."""

    def volume(c):
        if not ((c > 0) & (c < 1)).all():
            return "pml"
        return "block" if ((c > 0.25) & (c < 0.75)).all() else "air"

    path = fsc.dipole_box(
        tmp_path_factory.mktemp("block") / "block.msh", cells=4, volume=volume
    )
    vacuum = gfem.Material()
    model = gfem.Model(
        gfem.Mesh.from_gmsh(path),
        materials={"air": vacuum, "pml": vacuum, "block": gfem.Material(eps_r=2.0)},
        pml=gfem.PML("pml"),
        background=vacuum,
    )
    wave = gfem.PlaneWave("w", theta=0.0, phi=0.0, polarization="TM", amplitude=2.0)
    problem = gfem.Driven(fsc.F0, sources=wave, keep_fields=True)
    return model, gfem.solve(model, problem, options=ORDER2)


#: The block's cross sections over the scattered power (the residual flux over
#: the incident intensity). Measured 2026-12-03, order 2, 4 cells per um, PML
#: 1/2 um: the radar cross section integrated over the sphere (16 x 32 nodes)
#: -1.24e-2, the same at 24 and 32 nodes, and the extinction of the forward
#: amplitude -9.4e-3: the far field's discretization. Gate 3e-2, 2.4 x and
#: 3.2 x measured.
OPTICAL_THEOREM_GATE = 3e-2


def test_a_lossless_scatterer_meets_the_optical_theorem(block):
    model, result = block
    theta, phi, weights = _sphere()
    ff = gfem.far_field(result, "w", theta, phi, model=model)
    e0 = 2.0
    intensity = e0**2 / (2 * float(ff.impedance[0, 0]))
    # the scattered power: the residual flux, and the radar cross section
    scattering = float(ff.radiated_power[0]) / intensity
    integrated = float(np.sum(np.asarray(ff.rcs[0]) * weights)) / (4 * math.pi)
    # ratios: pytest.approx's default abs=1e-12 would swallow areas of ~3e-13 m2
    assert integrated / scattering == pytest.approx(1.0, rel=OPTICAL_THEOREM_GATE)
    # extinction from the forward amplitude (theta = 0: TM is along +x)
    forward = gfem.far_field(result, "w", 0.0, 0.0, model=model)
    extinction = -4 * math.pi / fsc.K0 * float(np.imag(forward.e_theta[0])) / e0
    assert extinction / scattering == pytest.approx(1.0, rel=OPTICAL_THEOREM_GATE)


# --- over a background stack -------------------------------------------------------

#: The interface of the half-space cases, um (a grid plane of the cells = 4 mesh).
INTERFACE = 0.5 * fsc.UM
#: Dipoles over the interface, 0.21 um above it (z normal, x tangential).
STACK_AT = np.array([0.47, 0.53, 0.71]) * fsc.UM
STACK_CELLS, STACK_PML = 6, 1 / 3
AIR = gfem.Material()
#: name: (lower material, closed form's eps and mu).
HALF_SPACES = {
    "glass": gfem.Material(eps_r=2.25),
    "magnetic": gfem.Material(eps_r=1.125, mu_r=2.0),
}


def _stack_volume(c):
    layer = "lower" if c[2] < 0.5 else "air"
    return layer if ((c > 0) & (c < 1)).all() else f"pml_{layer}"


@pytest.fixture(scope="module", params=list(HALF_SPACES))
def half_space(request, tmp_path_factory):
    """A z and an x dipole above a half-space (the same index 1.5 either way)."""
    lower = HALF_SPACES[request.param]
    path = pml_cases.box(
        tmp_path_factory.mktemp("stack") / "half.msh",
        pml_cases.SIDES,
        thickness=STACK_PML,
        cells=STACK_CELLS,
        volume=_stack_volume,
    )
    model = gfem.Model(
        gfem.Mesh.from_gmsh(path),
        materials={
            "lower": lower,
            "air": AIR,
            "pml_lower": lower,
            "pml_air": AIR,
        },
        pml=gfem.PML(["pml_lower", "pml_air"]),
        background=gfem.Background([lower, AIR], interfaces=[INTERFACE]),
    )
    dipoles = [
        gfem.ElectricDipole("v", position=STACK_AT, moment=(0, 0, P)),
        gfem.ElectricDipole("h", position=STACK_AT, moment=(P, 0, 0)),
    ]
    problem = gfem.Driven(fsc.F0, sources=dipoles, keep_fields=True)
    return model, gfem.solve(model, problem, options=ORDER2), lower


def _reference(rhat, moment, lower):
    return fsc.half_space_far_field(
        rhat,
        STACK_AT,
        np.asarray(moment, float),
        interface=INTERFACE,
        eps=lower.eps_r,
        mu=lower.mu_r,
    )


def _split_angles(n):
    """Polar angles above and below the grid, off the plane and the axis."""
    up = np.linspace(0.05, math.pi / 2 - 0.05, n)
    return up, math.pi - up[::-1]


#: Error of the pattern relative to each half-space's peak. Measured
#: 2026-12-03, order 2, 6 cells per um, PML 2/6 um (glass, magnetic): 4.5 %,
#: 3.9 % at the worst of (z, x dipole) x (above, below). On 4 cells per um
#: (PML 0.5 um) the same case measured up to 15.5 % (glass), so the pattern
#: is mesh-limited, like the image test's 4.5-9 %. Gate 1.7 x measured.
PATTERN_GATE = 0.08


def test_a_dipole_over_a_half_space_radiates_its_fresnel_pattern(half_space):
    model, result, lower = half_space
    phi = np.linspace(0.0, 2 * math.pi, 5)[:, None]
    worst = {}
    for name, moment in (("v", (0, 0, P)), ("h", (P, 0, 0))):
        for half, theta in zip(("above", "below"), _split_angles(6), strict=True):
            ff = gfem.far_field(result, name, theta, phi, model=model)
            rhat, that, phat = _basis(theta, phi)
            exact = _reference(rhat, moment, lower)
            peak = np.linalg.norm(exact, axis=-1).max()
            error = np.hypot(
                np.abs(ff.e_theta[0] - np.sum(exact * that, -1)),
                np.abs(ff.e_phi[0] - np.sum(exact * phat, -1)),
            ).max()
            worst[name, half] = error / peak
    assert max(worst.values()) < PATTERN_GATE, worst


#: Integral of U (16 Gauss-Legendre nodes per segment of the sphere split at
#: the horizon and the critical angle, 32 azimuths) over the radiated power.
#: Measured 2026-12-03, order 2, 6 cells per um (glass: z, x dipole; magnetic:
#: z, x dipole): +0.33 %, +0.11 %, +0.13 %, +0.26 %. Those are the pattern's
#: discretization (the quadrature of the closed form is 9e-4 at 16 nodes).
#: Gate 1 %, 3 x measured.
POWER_GATE = 1e-2


def test_the_intensity_over_a_half_space_integrates_to_the_radiated_power(half_space):
    model, result, _ = half_space
    theta, phi, weights = fsc.split_sphere(16)
    errors = {}
    for name in ("v", "h"):
        ff = gfem.far_field(result, name, theta, phi, model=model)
        total = float(np.sum(np.asarray(ff.intensity[0]) * weights))
        radiated = float(ff.radiated_power[0])
        errors[name] = total / radiated - 1
        # a lossless layer: the residual flux is the emitted power (a ratio:
        # pytest.approx's default abs=1e-12 W would swallow powers of 1e-15 W)
        emitted = float(result.emitted_power[name][0])
        # the residual flux and the emitted power are one bilinear form of the
        # solved field, equal up to the direct solve's relative residual:
        # condition number (<= 1e6 here) times 2.2e-16 = 2e-10; gate 1e-8
        assert radiated / emitted == pytest.approx(1.0, abs=1e-8)
    assert max(abs(e) for e in errors.values()) < POWER_GATE, errors


def test_the_impedance_of_a_direction_is_its_half_spaces(half_space):
    model, result, lower = half_space
    theta = np.array([0.4, math.pi / 2, 2.5])
    ff = gfem.far_field(result, "v", theta, 0.3, model=model)
    eta0 = const.mu_0 * const.c
    air = eta0
    low = eta0 * math.sqrt(lower.mu_r / lower.eps_r)
    # the horizon reads the top layer; the same square root and product, so
    # rounding only: 3 operations of 1.1e-16 each, gate 1e-14
    np.testing.assert_allclose(ff.impedance, [air, air, low], rtol=1e-14)
    assert ff.impedance.shape == (3,)
    # exact grazing is assigned, not computed
    assert complex(ff.e_theta[0, 1]) == 0
    assert complex(ff.e_phi[0, 1]) == 0


def _peak_difference(a, b):
    """The largest vector difference of two amplitudes over their peak."""
    scale = np.hypot(np.abs(a.e_theta), np.abs(a.e_phi)).max()
    return float(
        np.hypot(np.abs(a.e_theta - b.e_theta), np.abs(a.e_phi - b.e_phi)).max() / scale
    )


#: Two layers of one material, on the stack path, against the homogeneous
#: path: the same physics, summed differently. Per-layer phases (at most 13
#: rad, 1.5e-15 each) over a cancelling sum (at most 1e2) make 1e-13 at worst;
#: gate 1e-10 of the peak. Measured 2026-12-03 (order 2, 4 cells per um):
#: 7.2e-16 for the dipole in a box, 6.7e-16 for the PEC ground against its
#: image. Any mapping, sign or permeability slip in the stack path is O(1).
IDENTITY_GATE = 1e-10
STACK_OF_AIR = gfem.Background([AIR, AIR], interfaces=[INTERFACE])


def test_a_stack_of_one_material_equals_the_homogeneous_far_field(dipole):
    model, result = dipole
    # off the horizon, where the stack path assigns zero
    theta = np.linspace(0.1, math.pi - 0.1, 8)
    phi = np.linspace(0.0, 2 * math.pi, 5)[:, None]
    plain = gfem.far_field(result, "d", theta, phi, model=model)
    stack = gfem.far_field(
        result, "d", theta, phi, model=model.replace(background=STACK_OF_AIR)
    )
    difference = _peak_difference(plain, stack)
    assert difference < IDENTITY_GATE
    # one medium on both paths: the same impedance operations, rounding only
    # (3 operations of 1.1e-16), gate 1e-14
    np.testing.assert_allclose(stack.impedance, plain.impedance, rtol=1e-14)
    # the same side flux of the same solve, the stack only changes the sums of
    # the far-field phases: the identity gate above
    np.testing.assert_allclose(
        stack.radiated_power, plain.radiated_power, rtol=IDENTITY_GATE
    )


@pytest.fixture(scope="module", params=["PEC", "PMC"])
def grounded_dipole(request, grounded):
    wall = getattr(gfem, request.param)
    model = _vacuum(grounded, boundaries=[wall("ground")])
    r0 = np.array([0.47, 0.53, 0.21]) * fsc.UM
    dipoles = [
        gfem.ElectricDipole("v", position=r0, moment=(0, 0, P)),
        gfem.ElectricDipole("h", position=r0, moment=(P, 0, 0)),
    ]
    problem = gfem.Driven(fsc.F0, sources=dipoles, keep_fields=True)
    return request.param, model, gfem.solve(model, problem, options=ORDER2)


def test_a_stack_over_a_ground_equals_the_image_far_field(grounded_dipole):
    kind, model, result = grounded_dipole
    if kind != "PEC":
        pytest.skip("the stack's ground plane is a perfect conductor")
    stacked = model.replace(
        background=gfem.Background([AIR, AIR], interfaces=[INTERFACE], ground=0.0)
    )
    theta = np.linspace(0.05, 1.5, 7)
    phi = np.linspace(0.0, 2 * math.pi, 5)[:, None]
    worst = 0.0
    for name in ("v", "h"):
        image = gfem.far_field(result, name, theta, phi, model=model)
        stack = gfem.far_field(result, name, theta, phi, model=stacked)
        worst = max(worst, _peak_difference(image, stack))
    assert worst < IDENTITY_GATE


# --- refusals over a stack ---------------------------------------------------------


def test_far_field_refuses_a_layer_off_the_stack(split):
    model, result = _split_solve(split)
    # the 'air' region lies below 0.75 um, where the stack says glass
    off = model.replace(
        background=gfem.Background(
            [gfem.Material(eps_r=2.25), AIR], interfaces=[0.75 * fsc.UM]
        )
    )
    with pytest.raises(ValueError, match=r"region 'air'.*layer 0 \(z from -inf to 7"):
        gfem.far_field(result, "d", 0.0, 0.0, model=off)


def test_far_field_refuses_a_pmc_wall_over_a_stack(grounded_dipole):
    kind, model, result = grounded_dipole
    if kind != "PMC":
        pytest.skip("the PEC wall is the undeclared-ground case")
    stacked = model.replace(background=STACK_OF_AIR)
    with pytest.raises(NotImplementedError, match=r"PMC wall"):
        gfem.far_field(result, "v", 0.5, 0.0, model=stacked)


def test_far_field_refuses_an_undeclared_ground_under_a_stack(grounded_dipole):
    kind, model, result = grounded_dipole
    if kind != "PEC":
        pytest.skip("the PMC wall is the unsupported-wall case")
    stacked = model.replace(background=STACK_OF_AIR)
    with pytest.raises(ValueError, match=r"Background\(ground="):
        gfem.far_field(result, "v", 0.5, 0.0, model=stacked)


def test_a_direction_below_a_stack_ground_plane_is_refused(grounded_dipole):
    kind, model, result = grounded_dipole
    if kind != "PEC":
        pytest.skip("the stack's ground plane is a perfect conductor")
    stacked = model.replace(
        background=gfem.Background([AIR, AIR], interfaces=[INTERFACE], ground=0.0)
    )
    with pytest.raises(ValueError, match=r"PEC ground plane.*below it"):
        gfem.far_field(result, "v", 2.0, 0.0, model=stacked)


def test_far_field_refuses_traced_stack_planes(half_space):
    import jax

    model, result, lower = half_space

    def objective(height):
        background = gfem.Background([lower, AIR], interfaces=[height])
        ff = gfem.far_field(
            result, "v", 0.5, 0.0, model=model.replace(background=background)
        )
        return jnp.abs(ff.e_theta[0])

    with pytest.raises(gfem.NonDifferentiableError, match="planes"):
        jax.grad(objective)(INTERFACE)


def test_the_radar_cross_section_is_a_power_ratio_over_a_stack():
    # F = 1 V in two half-spaces, E_0 = 2 V/m from the layer of impedance 100 ohm:
    # sigma = 4 pi U / I_inc with U = |F|^2 / (2 eta), I_inc = E_0^2 / (2 eta_in)
    eta = np.array([[100.0, 250.0]])
    ff = gfem.FarField(
        frequency=(1e14,),
        theta=np.zeros(2),
        phi=np.zeros(2),
        e_theta=jnp.ones((1, 2), complex),
        e_phi=jnp.zeros((1, 2), complex),
        radiated_power=jnp.ones(1),
        accepted_power=None,
        incident_power=None,
        incident_amplitude=jnp.array([2.0]),
        impedance=eta[0],
        _incident_impedance=100.0,
    )
    expected = 4 * math.pi * (1 / (2 * eta[0])) / (4 / (2 * 100.0))
    # the same ratio by other operations: about 6 roundings of 1.1e-16 each
    # (square, quotient, products), so under 1e-15; gate 1e-14
    np.testing.assert_allclose(ff.rcs[0], expected, rtol=1e-14)


# --- a plane wave's scatterer over a substrate --------------------------------------

#: Incidence 40 degrees from the top; from the glass at 50 degrees, past
#: the critical angle (41.8 degrees) of the glass/air interface.
TOP_WAVE = math.pi - math.radians(40)
GLASS_WAVE = math.radians(50)


def _block_volume(c):
    layer = "lower" if c[2] < 0.5 else "air"
    if not ((c > 0) & (c < 1)).all():
        return f"pml_{layer}"
    if ((c[:2] > 0.25) & (c[:2] < 0.75)).all() and 0.5 < c[2] < 0.75:
        return "block"
    return layer


@pytest.fixture(scope="module")
def glass_block(tmp_path_factory):
    """A lossless block (eps 4) on glass, lit from the top and from the glass."""
    glass = HALF_SPACES["glass"]
    path = pml_cases.box(
        tmp_path_factory.mktemp("glassblock") / "block.msh",
        pml_cases.SIDES,
        thickness=STACK_PML,
        cells=STACK_CELLS,
        volume=_block_volume,
    )
    model = gfem.Model(
        gfem.Mesh.from_gmsh(path),
        materials={
            "lower": glass,
            "air": AIR,
            "block": gfem.Material(eps_r=4.0),
            "pml_lower": glass,
            "pml_air": AIR,
        },
        pml=gfem.PML(["pml_lower", "pml_air"]),
        background=gfem.Background([glass, AIR], interfaces=[INTERFACE]),
    )
    waves = [
        gfem.PlaneWave("tm", theta=TOP_WAVE, phi=0.3, polarization="TM"),
        gfem.PlaneWave("te", theta=GLASS_WAVE, phi=0.3, polarization="TE"),
    ]
    problem = gfem.Driven(fsc.F0, sources=waves, keep_fields=True)
    return model, gfem.solve(model, problem, options=ORDER2)


#: The radar cross section integrated over the sphere (16 Gauss-Legendre
#: nodes per segment of the sphere split at the horizon and the critical
#: angle, 32 azimuths) over the scattered power, per wave; the incident
#: impedance is the layer the wave comes from. Measured 2026-12-03, order 2,
#: 6 cells per um, PML 2/6 um: 0.9951 and 0.9959 (TM from the top at 40
#: degrees, TE from the glass at 50 degrees). Both sides read the same
#: discrete field, so the gap is the quadrature (9e-4 on the closed form) and
#: the flux's discretization. Gate 1.5 %, 3 x measured.
SCATTERING_GATE = 1.5e-2


@pytest.mark.parametrize("name", ["tm", "te"])
def test_a_block_on_glass_scatters_what_its_far_field_carries(glass_block, name):
    model, result = glass_block
    theta, phi, weights = fsc.split_sphere(16)
    ff = gfem.far_field(result, name, theta, phi, model=model)
    integrated = float(np.sum(np.asarray(ff.rcs[0]) * weights)) / (4 * math.pi)
    scattering = float(gfem.cross_sections(result, name, model=model).scattering[0])
    # a ratio: pytest.approx's default abs=1e-12 would swallow areas of ~1e-13 m2
    assert integrated / scattering == pytest.approx(1.0, rel=SCATTERING_GATE)
