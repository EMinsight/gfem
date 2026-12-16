r"""`far_field` over a stack with lossy finite layers.

The far-field layer's amplitude is the layer integral of the stack's own test
field (`gfem._transfer_matrix.StackWave.partial_waves`), weighed by
$1/\mu_r$ only, so a layer with ``tan_delta`` or ``conductivity`` enters
through its complex permittivity in the test field alone. The gates compare
it with two independent closed forms: the Airy reflection of a lossy grounded
slab and the reciprocity point form with the field of `StackWave`.
Coarse boxes (order 2, 6 cells per um) in a perfectly matched layer.
"""

import math

import free_space_cases as fsc
import numpy as np
import pml_cases
import pytest
import scipy.constants as const

import gfem
from gfem._transfer_matrix import StackWave, layer_index

ORDER2 = gfem.SolverOptions(order=2, linear_solver="direct")
P = 1e-30
AIR = gfem.Material()
UM = fsc.UM
#: A slab of index 1.5 and a loss tangent of 0.1: it absorbs a visible share
#: of what the dipole emits, in the guided mode and in the space waves.
LOSSY_SLAB = gfem.Material(eps_r=2.25, tan_delta=0.1)
#: The slab's complex permittivity in gfem's $e^{+i\omega t}$ convention.
LOSSY_SLAB_EPS = 2.25 * (1 - 0.1j)
SLAB_AT = np.array([0.47, 0.53, fsc.SLAB_THICKNESS + 0.21]) * UM


def _basis(theta, phi):
    theta, phi = np.broadcast_arrays(theta, phi)
    st, ct, sp, cp = np.sin(theta), np.cos(theta), np.sin(phi), np.cos(phi)
    rhat = np.stack([st * cp, st * sp, ct], -1)
    that = np.stack([ct * cp, ct * sp, -st], -1)
    phat = np.stack([-sp, cp, 0 * phi], -1)
    return rhat, that, phat


def _pattern_error(ff, theta, phi, exact):
    """The largest vector error over the peak of the closed form."""
    _, that, phat = _basis(theta, phi)
    error = np.hypot(
        np.abs(np.asarray(ff.e_theta[0]) - np.sum(exact * that, -1)),
        np.abs(np.asarray(ff.e_phi[0]) - np.sum(exact * phat, -1)),
    )
    return float(error.max() / np.linalg.norm(exact, axis=-1).max())


# --- (a) a dipole over a lossy grounded slab ---------------------------------------

MOMENTS = {"z": (0, 0, P), "x": (P, 0, 0)}


@pytest.fixture(scope="module")
def lossy_slab(tmp_path_factory):
    model = fsc.grounded_slab_model(
        tmp_path_factory.mktemp("lossy_slab") / "slab.msh", LOSSY_SLAB
    )
    dipoles = [
        gfem.ElectricDipole(name, position=SLAB_AT, moment=moment)
        for name, moment in MOMENTS.items()
    ]
    problem = gfem.Driven(fsc.F0, sources=dipoles, keep_fields=True)
    return model, gfem.solve(model, problem, options=ORDER2)


def _airy(rhat, moment):
    return fsc.half_space_far_field(
        rhat,
        SLAB_AT,
        np.asarray(moment, float),
        interface=fsc.SLAB_THICKNESS * UM,
        eps=None,
        slab=(LOSSY_SLAB_EPS, fsc.SLAB_THICKNESS * UM),
    )


#: Upper pattern of the lossy slab over its peak (8 polar nodes of the upper
#: segment x 16 azimuths). Measured 2026-12-16, order 2, 6 cells per um, PML
#: 2/6 um: 4.6e-2 (z dipole), 1.6e-2 (x dipole), the order's pattern error
#: (the lossless slab measures 6e-3 at order 3 and 2e-4 at order 4). Gate
#: 1.7 x measured.
PATTERN_GATE = 8e-2


def test_a_dipole_over_a_lossy_grounded_slab_radiates_its_airy_pattern(lossy_slab):
    model, result = lossy_slab
    theta, phi, _ = fsc.split_sphere(8)
    theta = theta[theta[:, 0] < math.pi / 2]
    rhat = _basis(theta, phi)[0]
    worst = {}
    for name, moment in MOMENTS.items():
        ff = gfem.far_field(result, name, theta, phi, model=model)
        worst[name] = _pattern_error(ff, theta, phi, _airy(rhat, moment))
    assert max(worst.values()) < PATTERN_GATE, worst


#: The upper intensity integral against the closed form's (the same
#: quadrature on both). Measured 2026-12-16, order 2, same mesh: -3.7e-3 (z),
#: -1.3e-2 (x). Gate 4e-2, 3 x the larger.
POWER_GATE = 4e-2


@pytest.fixture(scope="module")
def lossless_slab(tmp_path_factory):
    """The same slab without loss, on the same mesh and dipoles."""
    model = fsc.grounded_slab_model(
        tmp_path_factory.mktemp("lossless_slab") / "slab.msh", fsc.SLAB
    )
    dipoles = [
        gfem.ElectricDipole(name, position=SLAB_AT, moment=moment)
        for name, moment in MOMENTS.items()
    ]
    problem = gfem.Driven(fsc.F0, sources=dipoles, keep_fields=True)
    return model, gfem.solve(model, problem, options=ORDER2)


def _space_share(model, result, name, *, theta, phi, weights):
    r""":math:`\oint U\,d\Omega / P_\mathrm{rad}` of the column."""
    ff = gfem.far_field(result, name, theta, phi, model=model)
    total = float(np.sum(np.asarray(ff.intensity[0]) * weights))
    return total / float(ff.radiated_power[0])


#: The lossy slab's share of the power that reaches space, relative to the
#: lossless slab's on the same mesh, dipole and quadrature: lower by at least
#: this fraction. Measured 2026-12-16 (order 2, 6 cells per um): lossy 0.287
#: (z) and 0.817 (x), lossless 0.315 and 0.901, so the deficit is 9.1 % and
#: 9.3 % (the rest of the radiated power is guided or absorbed). The two
#: shares carry the same discretization, which largely cancels; the intensity
#: integral alone is off by up to 1.3e-2 against the closed form (above), so
#: a gate of 4 % is 3 x that error and 2.3 x below the measured deficit.
SHARE_DEFICIT = 0.04


def test_the_intensity_over_a_lossy_slab_leaves_the_absorbed_power(
    lossy_slab, lossless_slab
):
    model, result = lossy_slab
    theta, phi, weights = fsc.split_sphere(16, azimuths=4)
    up = theta[:, 0] < math.pi / 2
    theta, weights = theta[up], weights[up]
    rhat = _basis(theta, phi)[0]
    eta0 = fsc.MU0 * fsc.C0
    errors, share, lossless = {}, {}, {}
    for name, moment in MOMENTS.items():
        ff = gfem.far_field(result, name, theta, phi, model=model)
        exact = _airy(rhat, moment)
        closed = float(np.sum(np.sum(np.abs(exact) ** 2, -1) / (2 * eta0) * weights))
        total = float(np.sum(np.asarray(ff.intensity[0]) * weights))
        errors[name] = total / closed - 1
        share[name] = total / float(ff.radiated_power[0])
        lossless[name] = _space_share(
            *lossless_slab, name, theta=theta, phi=phi, weights=weights
        )
    assert max(abs(e) for e in errors.values()) < POWER_GATE, errors
    for name in MOMENTS:
        assert share[name] < (1 - SHARE_DEFICIT) * lossless[name], (share, lossless)


# --- (b) a dipole over a lossy film on glass ----------------------------------------

#: Glass below 1/3 um, a lossy film up to 1/2 um (a loss tangent and a
#: conductivity, so both ways of losing power are read), air above. The planes
#: lie on the 1/6 um grid of the mesh.
FILM = gfem.Material(eps_r=4.0, tan_delta=0.2, conductivity=2e3)
GLASS = fsc.GLASS
FILM_PLANES = [UM / 3, UM / 2]
FILM_STACK = gfem.Background([GLASS, FILM, AIR], interfaces=FILM_PLANES)
FILM_AT = np.array([0.47, 0.53, 0.71]) * UM


def _film_layer(c):
    return "glass" if c[2] < 1 / 3 else "film" if c[2] < 1 / 2 else "air"


def _film_volume(c):
    layer = _film_layer(c)
    return layer if ((c > 0) & (c < 1)).all() else f"pml_{layer}"


@pytest.fixture(scope="module")
def lossy_film(tmp_path_factory):
    path = pml_cases.box(
        tmp_path_factory.mktemp("lossy_film") / "film.msh",
        pml_cases.SIDES,
        thickness=fsc.STACK_PML,
        cells=fsc.STACK_CELLS,
        volume=_film_volume,
    )
    materials = {"glass": GLASS, "film": FILM, "air": AIR}
    model = gfem.Model(
        gfem.Mesh.from_gmsh(path),
        materials=materials | {f"pml_{k}": v for k, v in materials.items()},
        pml=gfem.PML(tuple(f"pml_{k}" for k in materials)),
        background=FILM_STACK,
    )
    dipoles = [
        gfem.ElectricDipole(name, position=FILM_AT, moment=moment)
        for name, moment in MOMENTS.items()
    ]
    problem = gfem.Driven(fsc.F0, sources=dipoles, keep_fields=True)
    return model, gfem.solve(model, problem, options=ORDER2)


def _reciprocity(background, theta, phi, moment, r0):
    r"""$\hat q\cdot F$ for $\hat q = \hat\theta, \hat\phi$, from `StackWave`."""
    out = np.zeros((*np.shape(theta), 2), complex)
    for index in np.ndindex(*np.shape(theta)):
        for column, jones in enumerate(((1.0, 0.0), (0.0, -1.0))):
            wave = gfem.PlaneWave(
                "w",
                theta=math.pi - theta[index],
                phi=phi[index] + math.pi,
                polarization=jones,
            )
            w = StackWave(background, wave, fsc.F0).electric(np.atleast_2d(r0))[0]
            out[(*index, column)] = (
                fsc.OMEGA0**2 * const.mu_0 / (4 * math.pi) * np.asarray(moment) @ w
            )
    return out


#: Pattern of the film stack against the reciprocity point form, over the
#: peak, in both half-spaces. Measured 2026-12-16, order 2, 6 cells per um,
#: PML 2/6 um: 4.1e-2 (z dipole), 2.4e-2 (x dipole), the order's pattern error
#: (the lossless glass case measures 4.5 %). Gate 1.7 x the larger.
FILM_GATE = 7e-2


def test_a_dipole_over_a_lossy_film_matches_the_reciprocity_point_form(lossy_film):
    model, result = lossy_film
    up = np.linspace(0.05, math.pi / 2 - 0.05, 6)
    theta = np.concatenate([up, math.pi - up[::-1]])
    phi = np.linspace(0.0, 2 * math.pi, 5)[:-1]
    theta, phi = np.broadcast_arrays(theta[:, None], phi[None, :])
    worst = {}
    for name, moment in MOMENTS.items():
        ff = gfem.far_field(result, name, theta, phi, model=model)
        exact = _reciprocity(FILM_STACK, theta, phi, moment, FILM_AT)
        got = np.stack([np.asarray(ff.e_theta[0]), np.asarray(ff.e_phi[0])], -1)
        worst[name] = float(np.abs(got - exact).max() / np.abs(exact).max())
    assert max(worst.values()) < FILM_GATE, worst


# --- (c) the partial waves of a lossy stack -----------------------------------------

#: Glass, a film with a loss tangent, a conducting layer, air.
LAYERED = gfem.Background(
    [GLASS, gfem.Material(eps_r=4.0, tan_delta=0.2), FILM, AIR],
    interfaces=[0.0, 0.2 * UM, 0.45 * UM],
)
GROUNDED = gfem.Background(
    [gfem.Material(eps_r=4.0, tan_delta=0.2), AIR],
    interfaces=[0.15 * UM],
    ground=-0.1 * UM,
)


#: The batched solve and `StackWave` build the same 2n x 2n systems (n = 4 and
#: 2 here) and solve them in a different order: the difference is round-off
#: of the solve (condition number times 1.1e-16) and of the phases (at most
#: 10 rad, 1.1e-15 each). Measured 2026-12-16: 1.3e-15 (free), 1.4e-15
#: (grounded). Gate 1e-12, 700 x measured, a margin for platforms whose LAPACK
#: orders the elimination differently; a wrong sign of the loss or branch of
#: the wavenumber is O(1e-2) or more.
PARTIAL_GATE = 1e-12


@pytest.mark.parametrize("background", [LAYERED, GROUNDED], ids=["free", "grounded"])
def test_the_partial_waves_of_a_lossy_stack_are_the_stack_wave_fields(background):
    rng = np.random.default_rng(7)
    grounded = background.ground is not None
    theta = np.array([0.3, 1.1, 1.5] if grounded else [0.3, 1.1, 2.0, 2.9])
    phi = np.array([0.4, 2.0, 5.0] if grounded else [0.4, 2.0, 3.3, 5.0])
    points = np.c_[
        rng.uniform(-0.5, 0.5, (40, 2)) * UM,
        rng.uniform(-0.1 if grounded else -0.3, 0.6, 40) * UM,
    ]
    layers = layer_index(background, points[:, 2])
    waves = StackWave.partial_waves(background, fsc.F0, theta, phi)
    got = waves.electric(points, layers)
    worst = 0.0
    for d, (t, ph) in enumerate(zip(theta, phi, strict=True)):
        for column, jones in enumerate(((1.0, 0.0), (0.0, -1.0))):
            wave = gfem.PlaneWave(
                "w", theta=math.pi - t, phi=ph + math.pi, polarization=jones
            )
            exact = StackWave(background, wave, fsc.F0).electric(points)
            error = np.abs(got[d, :, :, column] - exact).max() / np.abs(exact).max()
            worst = max(worst, float(error))
    assert worst < PARTIAL_GATE, worst
