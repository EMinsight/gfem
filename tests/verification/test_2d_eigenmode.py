r"""`gfem.Eigenmode` on a 2D mesh against closed forms.

A 20 mm x 10 mm rectangle with PEC walls has the cutoffs
$f_{mn} = \frac{c}{2}\sqrt{(m/a)^2 + (n/b)^2}$, with $m, n \ge 1$ for $E_z$
and $(m, n) \ne (0, 0)$ for $H_z$. A uniform loss tangent $\tan\delta$ scales
every mode's permittivity, so $Q = 1/(2\sin(\arctan(\tan\delta)/2))$ for
every mode. A first-order `Absorbing` east wall at normal incidence is the
Robin condition $\partial_x u = -\mathrm{i}k u$ (with $u = E_z$ or $H_z$),
whose roots follow from the transverse eigenfunction
$\cos(n\pi y/b)$ and a wave $\cos(k_x x)$ in the box. A cavity filled with a
lossless `gfem.PermittivityLaw` resonates at the real root of
$\omega^2\varepsilon(\omega) = c^2 k_{mn}^2$. A half section with a symmetry
plane holds the modes of its mirrored full section that have the plane's
parity.
"""

import cmath
import math

import numpy as np
import pytest
import scipy.constants as const
from rect2d import write_rect
from scipy.optimize import brentq

import gfem

A, B = 20e-3, 10e-3
OPTIONS = gfem.SolverOptions(order=2)
PEC = tuple(gfem.PEC(s) for s in ("bottom", "east", "top", "west"))
POLARIZATIONS = ["Ez", "Hz"]


def mesh_of(directory, nx):
    path = write_rect(directory / f"rect{nx}.msh", 20.0, 10.0, nx, nx // 2)
    return gfem.Mesh.from_gmsh(path, length_unit="mm")


@pytest.fixture(scope="module")
def meshes(tmp_path_factory):
    directory = tmp_path_factory.mktemp("rects")
    return {nx: mesh_of(directory, nx) for nx in (8, 16, 32)}


def cutoffs(pol, count):
    """The lowest ``count`` cutoff frequencies of the PEC rectangle, sorted."""
    found = []
    for m in range(8):
        for n in range(8):
            if (m == 0 or n == 0) if pol == "Ez" else (m == 0 and n == 0):
                continue
            found.append(const.c / 2 * math.hypot(m / A, n / B))
    return np.array(sorted(found)[:count])


def box(mesh, *, boundaries=PEC, left=None, right=None):
    return gfem.Model(
        mesh,
        materials={"left": left or gfem.Material(), "right": right or gfem.Material()},
        boundaries=boundaries,
    )


def frequencies(model, pol, target, n_modes):
    problem = gfem.Eigenmode(target=target, n_modes=n_modes, polarization=pol)
    result = gfem.solve(model, problem, options=OPTIONS)
    return result, np.sort(np.asarray(result.frequency).real)


@pytest.mark.parametrize("pol", POLARIZATIONS)
def test_a_pec_rectangle_matches_the_cavity_frequencies(meshes, pol):
    ref = cutoffs(pol, 4)
    _, f = frequencies(box(meshes[16]), pol, 0.95 * ref[0], 4)
    # order-2 discretization error on 16 x 8 cells, measured 2.9e-4 (Ez) and
    # 3.4e-5 (Hz) on the fourth mode; the bound leaves a factor 3
    np.testing.assert_allclose(f, ref, rtol=1e-3)


@pytest.mark.parametrize("pol", POLARIZATIONS)
def test_the_error_falls_as_h_to_the_2p(meshes, pol):
    ref = cutoffs(pol, 1)[0]
    err = {}
    for nx in (8, 16):
        _, f = frequencies(box(meshes[nx]), pol, 0.95 * ref, 1)
        err[nx] = abs(f[0] / ref - 1)
    # an order p = 2 element converges the frequency as h^(2p) = h^4: halving
    # h divides the error by 16 (measured 15.2 and 15.9); the exponent is read
    # within +-0.5 for the higher-order terms that pollute two coarse meshes
    slope = math.log2(err[8] / err[16])
    assert 3.5 < slope < 4.5, slope


def _uniform_q(tan):
    # eps(1 - i tan) puts omega at omega0 / sqrt(1 - i tan): Q = |w| / (2 Im w)
    return 1 / (2 * math.sin(math.atan(tan) / 2))


@pytest.mark.parametrize("pol", POLARIZATIONS)
def test_a_uniform_loss_tangent_gives_its_q(meshes, pol):
    tan = 0.01
    lossy = gfem.Material(eps_r=2.0, tan_delta=tan)
    model = box(meshes[16], left=lossy, right=lossy)
    result, _ = frequencies(model, pol, 0.95 * cutoffs(pol, 1)[0] / math.sqrt(2), 3)
    # exact in the discrete space (the loss only rescales the shifted
    # pencil), up to the eigen solver's tolerance: measured 2e-13, bound 1e-8
    np.testing.assert_allclose(np.asarray(result.q), _uniform_q(tan), rtol=1e-8)


@pytest.mark.parametrize("pol", POLARIZATIONS)
def test_half_lossy_q_matches_the_bulk_participations(meshes, pol):
    tan = 0.01
    model = box(
        meshes[16],
        left=gfem.Material(eps_r=2.0, tan_delta=tan),
        right=gfem.Material(),
    )
    result, _ = frequencies(model, pol, 0.95 * cutoffs(pol, 1)[0] / 1.2, 3)
    # first-order perturbation: 1/Q = tan * p_left, with p the electric
    # energy share of the lossy half. The neglected terms are O(tan^2) =
    # 1e-4 relative; measured 3e-5, bound 1e-3
    p_left = np.asarray(result.bulk_participation["left"])
    np.testing.assert_allclose(1 / np.asarray(result.q), tan * p_left, rtol=1e-3)
    assert np.all((p_left > 0) & (p_left < 1))


def _wall_root(pol, k_start, orders):
    """The root of the first-order east wall nearest ``k_start``, in 1/m."""

    def residual(k, n):
        ky = n * math.pi / B
        kx = cmath.sqrt(k * k - ky * ky)
        if pol == "Ez":
            return kx * cmath.cos(kx * A) + 1j * k * cmath.sin(kx * A)
        return -kx * cmath.sin(kx * A) + 1j * k * cmath.cos(kx * A)

    best = None
    for n in orders:
        z = complex(k_start)
        for _ in range(60):
            h = 1e-6 * abs(z)  # central difference of an analytic function
            slope = (residual(z + h, n) - residual(z - h, n)) / (2 * h)
            if slope == 0 or not cmath.isfinite(slope):
                break  # this transverse order has no root near the start
            z -= residual(z, n) / slope
        if not cmath.isfinite(z):
            continue
        if best is None or abs(z - k_start) < abs(best - k_start):
            best = z
    return best


@pytest.mark.parametrize("pol", POLARIZATIONS)
def test_a_first_order_absorbing_wall_matches_the_1d_root(meshes, pol):
    boundaries = (
        gfem.PEC("bottom"),
        gfem.PEC("top"),
        gfem.PEC("west"),
        gfem.Absorbing("east"),
    )
    model = box(meshes[32], boundaries=boundaries)
    target = const.c / (2 * B) * 1.3
    result, _ = frequencies(model, pol, target, 3)
    # Ez has no n = 0 transverse profile; Hz does
    orders = (1, 2) if pol == "Ez" else (0, 1, 2)
    # a mode with Q < 1 is a root the 1D family does not have (for Hz the
    # n = 0 residual -kx sin + i k cos has no finite root): it is returned,
    # not filtered, and compared only when Q >= 2
    resonances = [
        complex(w) / const.c
        for w, q in zip(np.asarray(result.omega), np.asarray(result.q), strict=True)
        if q >= 2
    ]
    assert len(resonances) >= 2
    for k in resonances:
        root = _wall_root(pol, k, orders)
        # order-2 error on 32 x 16 cells, measured 2e-5 at most; bound 1e-4
        assert abs(k - root) / abs(root) < 1e-4, (k, root)
        assert k.imag > 0  # the open wall radiates: a damped time dependence


# --- permittivity laws -----------------------------------------------------------

#: A lossless Lorentz law with its resonance (60 GHz) far above the modes
#: (4 to 9 GHz here): eps(f) = 2 + 1.5 / (1 - (f / 60 GHz)^2), real and smooth.
LAW = gfem.PermittivityLaw(
    eps_inf=2.0,
    terms=[gfem.Lorentz(delta_eps=1.5, resonance_frequency=60e9, damping=0.0)],
)
#: The lowest mode of each polarization: (m, n) with the cutoff of `cutoffs`.
FIRST_MODE = {"Ez": (1, 1), "Hz": (1, 0)}


@pytest.mark.parametrize("pol", POLARIZATIONS)
def test_a_law_filled_cavity_matches_the_dispersion_root(meshes, pol):
    m, n = FIRST_MODE[pol]
    k = math.pi * math.hypot(m / A, n / B)

    def residual(f):
        # the law's public evaluation, real on the real axis (lossless)
        return (2 * math.pi * f) ** 2 * complex(LAW(f)).real - (const.c * k) ** 2

    # eps(f) > 0 on the bracket (it grows to the pole at 60 GHz), so the
    # residual changes sign once, at the cavity's frequency
    root = brentq(residual, 1e9, 40e9, xtol=1.0, rtol=1e-14)
    material = gfem.Material(eps_r=LAW)
    model = box(meshes[16], left=material, right=material)
    result, _ = frequencies(model, pol, root, 1)
    f = float(np.asarray(result.frequency)[0])
    # the empty cavity sits at 16.8 / 7.5 GHz, so a law ignored or misweighted
    # moves the root by tens of percent. The order-2 error of
    # the 16 x 8 mesh is measured 3.3e-5 (Ez) and 8.7e-7 (Hz); bound 1e-4
    np.testing.assert_allclose(f, root, rtol=1e-4)
    # a lossless law has no loss: Q = Re(omega) / (2 Im(omega)) is infinite when
    # the solve returns Im(omega) = 0 exactly, and otherwise only round-off
    # leaves an imaginary part, about eps = 2.2e-16 of |omega|, so Q > 1 / (2 eps)
    # = 2.3e15 (measured 4.2e22 on one platform). A loss of 1e-12 relative in
    # eps already gives Q = 1e12, so the bound still catches any real loss.
    assert np.all(np.asarray(result.q) > 1e12)
    shares = np.asarray(result.bulk_participation["left"])[0]
    shares += np.asarray(result.bulk_participation["right"])[0]
    # the two regions' shares add to the whole energy (round-off)
    np.testing.assert_allclose(shares, 1.0, rtol=1e-12)


# --- second-order absorbing wall ---------------------------------------------------


def _wall_root_second_order(pol, k_start, orders):
    r"""The root of the second-order east wall nearest ``k_start``, in 1/m.

    The operator's ``absorbing order 2`` piece adds
    $\frac{1}{2\mathrm{i}k}\int_\Gamma \partial_t u\,\partial_t v$ to the wall's
    $\mathrm{i}k\int_\Gamma u v$ (vacuum: both weights are 1). The natural condition
    is therefore $\partial_n u + \mathrm{i}k u - \frac{1}{2\mathrm{i}k}\partial_t^2 u
    = 0$, and the transverse profile $\partial_t^2 u = -k_y^2 u$ turns it into
    $\partial_x u = -\mathrm{i}(k - k_y^2/(2k))\,u$ on $x = a$: the first-order
    wall with $k$ replaced by $k_\mathrm{eff}$ in its right-hand side only.
    """

    def residual(k, n):
        ky = n * math.pi / B
        keff = k - ky * ky / (2 * k)
        kx = cmath.sqrt(k * k - ky * ky)
        if pol == "Ez":
            return kx * cmath.cos(kx * A) + 1j * keff * cmath.sin(kx * A)
        return -kx * cmath.sin(kx * A) + 1j * keff * cmath.cos(kx * A)

    best = None
    for n in orders:
        z = complex(k_start)
        for _ in range(60):
            h = 1e-6 * abs(z)  # central difference of an analytic function
            slope = (residual(z + h, n) - residual(z - h, n)) / (2 * h)
            if slope == 0 or not cmath.isfinite(slope):
                break
            z -= residual(z, n) / slope
        if not cmath.isfinite(z):
            continue
        if best is None or abs(z - k_start) < abs(best - k_start):
            best = z
    return best


@pytest.mark.parametrize("pol", POLARIZATIONS)
def test_a_second_order_absorbing_wall_matches_the_1d_root(meshes, pol):
    boundaries = (
        gfem.PEC("bottom"),
        gfem.PEC("top"),
        gfem.PEC("west"),
        gfem.Absorbing("east", order=2),
    )
    model = box(meshes[32], boundaries=boundaries)
    target = const.c / (2 * B) * 1.3
    result, _ = frequencies(model, pol, target, 3)
    orders = (1, 2) if pol == "Ez" else (0, 1, 2)
    resonances = [
        complex(w) / const.c
        for w, q in zip(np.asarray(result.omega), np.asarray(result.q), strict=True)
        if q >= 2
    ]
    assert len(resonances) >= 2
    for k in resonances:
        root = _wall_root_second_order(pol, k, orders)
        # order-2 error on 32 x 16 cells, measured 1.8e-5 at most (Ez) and
        # 1.2e-5 (Hz); the same bound as the first-order wall, 1e-4
        assert abs(k - root) / abs(root) < 1e-4, (k, root)
        assert k.imag > 0


# --- symmetry planes ---------------------------------------------------------------

#: 20 x 7 mm: no two modes of the first few share a frequency, so each mode
#: of the half has one partner in the full section.
HALF_A, HALF_B, HALF_NX, HALF_NY = 20.0, 7.0, 16, 6
#: The plane x = a / 2, in m.
PLANE = 0.5 * HALF_A * 1e-3


@pytest.fixture(scope="module")
def mirrored(tmp_path_factory):
    directory = tmp_path_factory.mktemp("mirrored")
    full = write_rect(
        directory / "full.msh", HALF_A, HALF_B, HALF_NX, HALF_NY, mirror=True
    )
    half = write_rect(
        directory / "half.msh", HALF_A, HALF_B, HALF_NX, HALF_NY, half=True
    )
    return (
        gfem.Mesh.from_gmsh(full, length_unit="mm"),
        gfem.Mesh.from_gmsh(half, length_unit="mm"),
    )


@pytest.mark.parametrize("wall", ["PMC", "PEC"])
@pytest.mark.parametrize("pol", POLARIZATIONS)
def test_a_half_section_gives_the_full_section_modes(mirrored, pol, wall):
    full_mesh, half_mesh = mirrored
    walls = tuple(gfem.PEC(s) for s in ("bottom", "top", "west"))
    vacuum = {"left": gfem.Material()}
    full = gfem.Model(
        full_mesh,
        materials={**vacuum, "right": gfem.Material()},
        boundaries=(*walls, gfem.PEC("east")),
    )
    half = gfem.Model(
        half_mesh,
        materials=vacuum,
        boundaries=walls,
        symmetry_planes=gfem.SymmetryPlane("x", wall, position=PLANE),
    )
    # a target under the first mode of either parity
    first = const.c / 2 * math.hypot(1 / (HALF_A * 1e-3), 0)
    target = 0.9 * first * (math.hypot(1, HALF_A / HALF_B) if pol == "Ez" else 1)
    problem = gfem.Eigenmode
    r_full = gfem.solve(
        full, problem(target=target, n_modes=6, polarization=pol), options=OPTIONS
    )
    r_half = gfem.solve(
        half, problem(target=target, n_modes=2, polarization=pol), options=OPTIONS
    )
    get = "e_field" if pol == "Ez" else "h_field"
    f_full, f_half = np.asarray(r_full.frequency), np.asarray(r_half.frequency)
    points = np.array([[0.004, 0.003], [0.0095, 0.005], [0.0021, 0.0012]])
    for j in range(2):
        i = int(np.argmin(abs(f_full - f_half[j])))
        # the half's operator is the invariant subspace of the full one: the
        # frequencies differ by the eigen solver's backward error
        # (SolverOptions.eigen_tolerance 1e-10) at most; measured 1e-15
        np.testing.assert_allclose(f_half[j], f_full[i], rtol=1e-10)
        # the half's region holds the whole device (its image included): its
        # share is the full section's two regions' sum, 1, to round-off
        half_share = float(r_half.bulk_participation["left"][j])
        full_share = float(r_full.bulk_participation["left"][i]) + float(
            r_full.bulk_participation["right"][i]
        )
        np.testing.assert_allclose(half_share, full_share, rtol=0, atol=1e-12)
        # the field magnitudes at points of the half (1 J/m is the full
        # device's); the mode is known to a relative gap of 5e-2 (the full
        # spectrum's nearest frequency), so the eigenvector carries 1e-10 /
        # 5e-2 at most: bound 1e-8 of the peak, measured 1e-14
        half_at = np.abs(np.asarray(getattr(r_half, get)(j).at(points)))
        full_at = np.abs(np.asarray(getattr(r_full, get)(i).at(points)))
        np.testing.assert_allclose(half_at, full_at, rtol=0, atol=1e-8 * full_at.max())
