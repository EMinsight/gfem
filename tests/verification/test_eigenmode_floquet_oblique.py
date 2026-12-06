r"""Floquet ports in an eigenmode problem under a Bloch wave vector.

Cell: F1's mesh (a $\varepsilon_r = 12$ slab of thickness $h = 0.3\,\mu$m
between two air half-spaces, Floquet faces on both ends) at in-plane wave
vector $(k_t, 0, 0)$. In a laterally uniform slab each diffraction order is
its own channel, with in-plane wave number $|k_t - m\,2\pi/a|$: its leaky
resonances are the zeros of the slab's transfer determinant at that wave
number, with $k_z$ continued to complex frequency (the outgoing branch),
found here by Newton from a closed form that shares no code with the solver.

Tolerances. The error of a root against the exact one is the finite element
error of the cell (deterministic: it does not change with the BLAS or the
factorization path); each gate against an exact pole is about ten times the
error measured on the reference platform, derived at the constant it guards.
Two solves that differ by the sign of $k_t$, or by $k_t = 0$ against none,
run the same operations on mirrored or identical data: they differ by the
refinement's round-off, $\eta\,\kappa$ with $\eta = 10^{-12}$ the backward
error the eigenvalue is converged to and $\kappa \lesssim 10^2$ the
eigenvalue's conditioning at these Q (measured $10^{-15}|\omega|$).
"""

import dataclasses
import math
import warnings

import jax
import jax.numpy as jnp
import numpy as np
import periodic_cases as pc
import pytest
import scipy.constants as const

import gfem
from gfem._eigen.operator import EigenOperator
from gfem._engine import driven
from gfem._engine.eigen import floquet_eigen_ports

jax.config.update("jax_enable_x64", True)

C0 = const.c
H = pc.F1_H * 1e-6
A = pc.F1_A * 1e-6
G = 2 * math.pi / A
EPS = 12.0
N = math.sqrt(EPS)
#: the slab's second Fabry-Perot order at normal incidence, Hz
TARGET = 2 * C0 / (2 * N * H)
KT_SMALL = 2e6
CELLS = (2, 3, 8, 3)


def _den(f, kt, pol):
    """The slab's determinant between two air half-spaces at in-plane ``kt``."""
    k0 = 2 * np.pi * f / C0

    def admittance(eps):
        kz = np.sqrt(complex(k0**2 * eps - kt**2))
        return kz, (kz if pol == "TE" else k0**2 * eps / kz)

    e, h = 1.0 + 0j, admittance(1.0)[1]
    kz, y = admittance(EPS)
    c, s = np.cos(kz * H), np.sin(kz * H)
    e, h = c * e + 1j * s * h / y, 1j * y * s * e + c * h
    return h + admittance(1.0)[1] * e


def _pole(guess, kt, pol):
    f = complex(guess)
    for _ in range(100):
        d = 1e-7 * abs(f)
        step = _den(f, kt, pol) / (
            (_den(f + d, kt, pol) - _den(f - d, kt, pol)) / (2 * d)
        )
        f -= step
        if abs(step) < 1e-15 * abs(f):
            break
    return f


def _channel_pole(kt, pol, m):
    """The ``m``-th slab resonance of a channel of in-plane wave number ``kt``."""
    k0 = math.sqrt((m * math.pi / H) ** 2 + kt**2) / N
    return _pole(k0 * C0 / (2 * math.pi) * (1 + 0.05j), kt, pol)


def _model(mesh, eps=EPS):
    if isinstance(eps, float):
        slab = gfem.Material(eps_r=eps)
    else:  # a design field traced by JAX
        field = gfem.MaterialField.uniform("slab", gfem.Material(eps_r=EPS))
        slab = dataclasses.replace(field, eps_r=eps)
    return gfem.Model(
        mesh,
        materials={"sub": gfem.Material(), "slab": slab, "air": gfem.Material()},
        boundaries=[
            gfem.Periodic(("x_min", "x_max")),
            gfem.Periodic(("y_min", "y_max")),
        ],
        ports=pc.f1_ports(),
    )


def _solve(model, target, wave_vector, *, order, n_modes, options=None):
    options = options or gfem.SolverOptions(
        order=order, linear_solver="direct", eigen_tolerance=1e-12
    )
    problem = gfem.Eigenmode(target=target, n_modes=n_modes, wave_vector=wave_vector)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return gfem.solve(model, problem, options=options)


def _hertz(result):
    return np.asarray(result.omega) / (2 * np.pi)


def _nearest_error(f, exact):
    return float(np.min(np.abs(f - exact)) / abs(exact))


@pytest.fixture(scope="module")
def mesh(tmp_path_factory):
    return pc.f1_mesh(tmp_path_factory.mktemp("slab"), cells=CELLS)


@pytest.fixture(scope="module")
def coarse(mesh):
    """Order 2 at +kt, -kt, kt = 0 and no wave vector: cheap, and the same FEM."""
    model = _model(mesh)
    return {
        w: _hertz(_solve(model, TARGET, w, order=2, n_modes=3))
        for w in ((KT_SMALL, 0.0, 0.0), (-KT_SMALL, 0.0, 0.0), (0.0, 0.0, 0.0), None)
    }


def test_small_kt_roots_are_the_slabs_exact_poles_at_order_2(coarse):
    f = coarse[(KT_SMALL, 0.0, 0.0)]
    for pol in ("TE", "TM"):
        exact = _pole(TARGET * (1 + 0.1j), KT_SMALL, pol)
        # measured 3.7e-3 (TE) and 3.2e-3 (TM): the order-2 element's error;
        # the gate is ten times the larger
        assert _nearest_error(f, exact) <= 4e-2, pol


def _matched(f, other):
    """``max_j min_i |f_j - other_i| / |f_j|``: every root of ``f`` is in ``other``."""
    return max(float(np.min(np.abs(x - other)) / abs(x)) for x in f)


def test_the_roots_do_not_depend_on_the_sign_of_kt(coarse):
    # T(-k_t) = T(k_t)^T (reciprocity: U(-k_t) is the conjugate of U(k_t), the
    # same C), so the two have the same eigenvalues; two different
    # computations agree to eta * kappa = 1e-12 * 1e2 = 1e-10 at worst (module
    # doc), measured 1.5e-15 |omega|. The gate 1e-9 is 10x the worst case.
    d = _matched(coarse[(KT_SMALL, 0.0, 0.0)], coarse[(-KT_SMALL, 0.0, 0.0)])
    assert d <= 1e-9, d


def test_zero_wave_vector_is_no_wave_vector(coarse):
    # the general (two-sided) path at k_t = 0 against the symmetric one:
    # the same roots to the refinement's round-off (measured 1e-15)
    d = _matched(coarse[(0.0, 0.0, 0.0)], coarse[None])
    assert d <= 1e-9, d


@pytest.mark.slow
def test_small_kt_roots_are_the_slabs_exact_poles_at_order_3(mesh):
    f = _hertz(_solve(_model(mesh), TARGET, (KT_SMALL, 0.0, 0.0), order=3, n_modes=3))
    for pol in ("TE", "TM"):
        exact = _pole(TARGET * (1 + 0.1j), KT_SMALL, pol)
        # measured 1.4e-5 (TE) and 2.0e-5 (TM) on this mesh; about ten times
        # the larger. At 34 s it is past the 30 s the fast tier allows.
        assert _nearest_error(f, exact) <= 2e-4, pol


def test_an_order_opening_above_the_target_is_modelled_at_the_search_top(mesh):
    # a loose order tolerance leaves the declared (0, 0) order out of the table
    # at the target (it opens 0.8 % above it), and in at the search's top
    model = _model(mesh)
    options = gfem.SolverOptions(
        order=2, linear_solver="direct", floquet_order_tolerance=0.9
    )
    op = driven.driven_operator(model, 2, wave_vector=(9.4e6, 0.0, 0.0))
    kwargs = {"target": 445e12, "wave_vector": (9.4e6, 0.0, 0.0), "options": options}
    at_target = floquet_eigen_ports(model, op, **kwargs)
    at_top = floquet_eigen_ports(model, op, top=1.25 * 445e12, **kwargs)
    for low, high in zip(at_target, at_top, strict=True):
        assert (0, 0) not in [
            o for (o, _), m in zip(low.term.orders, low.term.modelled, strict=True) if m
        ]
        assert (0, 0) in [
            o
            for (o, _), m in zip(high.term.orders, high.term.modelled, strict=True)
            if m
        ]


def test_a_root_above_an_opening_that_lies_above_the_target_is_the_exact_pole(mesh):
    # kt = 9.4e6: the (0, 0) channel opens at 448.5 THz, its TE m = 3 resonance
    # lies at 450.1 + 2.7i THz above it, and the target (445 THz) is below the
    # opening. The loose tolerance leaves (0, 0) out of a table built at the
    # target; the table at the search's top models it. With the table at the
    # target the solve stops at its seed bound; with it, the root is found at
    # 2.5e-3 (order 2, the element's error; the gate is about ten times it).
    kt = 9.4e6
    options = gfem.SolverOptions(
        order=2,
        linear_solver="direct",
        eigen_tolerance=1e-12,
        floquet_order_tolerance=0.9,
    )
    f = _hertz(
        _solve(
            _model(mesh),
            445e12,
            (kt, 0.0, 0.0),
            order=2,
            n_modes=10,
            options=options,
        )
    )
    exact = _channel_pole(kt, "TE", 3)
    assert exact.real > kt * C0 / (2 * math.pi)  # above the opening
    error = _nearest_error(f, exact)
    assert error <= 3e-2, error


def test_a_root_that_keeps_crossing_a_cut_is_dropped_with_a_warning(mesh, monkeypatch):
    model = _model(mesh)
    options = gfem.SolverOptions(order=2, linear_solver="direct", eigen_tolerance=1e-12)
    wave_vector = (KT_SMALL, 0.0, 0.0)
    base = _hertz(
        _solve(model, TARGET, wave_vector, order=2, n_modes=3, options=options)
    )
    victim = base[0]
    cut = (((0, 0), "TE"), 2 * np.pi * 280e12)

    def crossing(self, first, last):  # noqa: ARG001
        k = 2 * np.pi * victim * self.scale / C0
        return cut if abs(last - k) <= 1e-6 * abs(k) else None

    monkeypatch.setattr(EigenOperator, "crossing", crossing)
    problem = gfem.Eigenmode(target=TARGET, n_modes=3, wave_vector=wave_vector)
    with pytest.warns(UserWarning, match="crossed the Wood anomaly") as caught:
        result = gfem.solve(model, problem, options=options)
    f = _hertz(result)
    assert len(f) == 3
    assert np.min(np.abs(f - victim)) > 1e-6 * abs(victim)
    messages = [str(w.message) for w in caught if "Wood anomaly" in str(w.message)]
    assert len(messages) == 1
    assert "Floquet order (0, 0)" in messages[0]


# --- slow tier ----------------------------------------------------------------

KT_CROSS = 8e6


@pytest.mark.slow
def test_roots_across_the_wood_anomalies_are_the_channels_exact_poles(tmp_path_factory):
    # kt = 8e6: the (-1, 0) channel opens at 367.8 THz and the (0, 0) channel at
    # 381.7 THz, both below the target (447 THz); one root of each channel and
    # polarization. Measured 1.2e-4 (0,0) TE m=3, 1.2e-4 (-1,0) TE m=3 and
    # 1.8e-4 (-1,0) TM m=2 at order 3 on 3 lateral cells; the gate is 5e-4.
    mesh = pc.f1_mesh(tmp_path_factory.mktemp("slab"), cells=(3, 3, 8, 3))
    f = _hertz(_solve(_model(mesh), 447e12, (KT_CROSS, 0.0, 0.0), order=3, n_modes=4))
    channels = {"(0,0)": KT_CROSS, "(-1,0)": abs(KT_CROSS - G)}
    cases = (("(0,0)", "TE", 3), ("(-1,0)", "TE", 3), ("(-1,0)", "TM", 2))
    for channel, pol, m in cases:
        exact = _channel_pole(channels[channel], pol, m)
        error = _nearest_error(f, exact)
        assert error <= 5e-4, (channel, pol, m, error)


@pytest.mark.slow
def test_the_oblique_frequency_gradient_matches_central_differences(tmp_path_factory):
    mesh = pc.f1_mesh(tmp_path_factory.mktemp("slab"), cells=(2, 3, 6, 3))
    problem = gfem.Eigenmode(target=447e12, n_modes=1, wave_vector=(KT_CROSS, 0.0, 0.0))
    options = gfem.SolverOptions(order=2, linear_solver="direct", eigen_tolerance=1e-12)

    def omega(eps):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return gfem.solve(_model(mesh, eps), problem, options=options).omega[0]

    def parts(eps):
        w = omega(eps)
        return jnp.stack([w.real, w.imag])

    jac = jax.jacrev(parts)(EPS)
    grad = complex(jac[0]) + 1j * complex(jac[1])
    h = 1e-2
    fd = (complex(omega(EPS + h)) - complex(omega(EPS - h))) / (2 * h)
    err = abs(grad - fd) / abs(fd)
    print(f"oblique eps-gradient: relative error {err:.3e} at h={h}")  # noqa: T201
    # The root scales as eps^(-1/2) (measured |w| / |dw/deps| = L = 24.0 = 2
    # eps), so w''' / w' = 3.75 / eps^2 and the truncation of the central
    # difference, h^2 w''' / (6 w'), is 4.3e-7 at h = 1e-2 (measured 4.1e-7).
    # Round-off: each w is converged to eta kappa |w| with eta = eigen_tolerance
    # = 1e-12 and kappa <~ 1e2, so the difference errs by 0.7 eta kappa L / h =
    # 1.7e-7 relative to |dw/deps| (worst case; the refinement overshoots to
    # about 1e-15), and the adjoint's own error is eta kappa = 1e-10. The sum
    # is at most 6e-7, under the gate of 1e-6 by a factor 1.7. The step cannot
    # grow: the nearest root to the target is another one at eps = 12.05 (Im w
    # jumps from 3.5e13 to 4.3e12 rad/s), at 12.02 for a four-point stencil,
    # and the seed solve fails at 12.2.
    assert err <= 1e-6, (grad, fd, err)


def test_the_group_velocity_is_nan_under_floquet_ports(mesh):
    # the band velocity leaves out the Floquet term's derivative with respect
    # to the wave vector, so it reads NaN rather than a wrong number
    result = _solve(_model(mesh), TARGET, (KT_SMALL, 0.0, 0.0), order=1, n_modes=1)
    assert result.v_g is not None
    assert np.all(np.isnan(np.asarray(result.v_g)))
