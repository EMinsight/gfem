r"""`gfem.Eigenmode` on a 2D mesh against closed forms.

A 20 mm x 10 mm rectangle with PEC walls has the cutoffs
$f_{mn} = \frac{c}{2}\sqrt{(m/a)^2 + (n/b)^2}$, with $m, n \ge 1$ for $E_z$
and $(m, n) \ne (0, 0)$ for $H_z$. A uniform loss tangent $\tan\delta$ scales
every mode's permittivity, so $Q = 1/(2\sin(\arctan(\tan\delta)/2))$ for
every mode. A first-order `Absorbing` east wall at normal incidence is the
Robin condition $\partial_x u = -\mathrm{i}k u$ (with $u = E_z$ or $H_z$),
whose roots follow from the transverse eigenfunction
$\cos(n\pi y/b)$ and a wave $\cos(k_x x)$ in the box.
"""

import cmath
import math

import numpy as np
import pytest
import scipy.constants as const
from rect2d import write_rect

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
