"""`gfem.quantum.dressed_modes`, mesh free.

Inputs follow pyEPR's tutorial convention where a test reproduces one of its
stored outputs: ``E_J / h`` in GHz and the zero-point flux ``phi`` of each
mode, turned into what gfem takes (``omega`` in rad/s, the signed junction
participation ``p = 2 E_J phi^2 / (hbar omega)`` and ``L_J = phi_0^2 / E_J``).
"""

import functools
import math

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import scipy.constants as const
from finite_differences import assert_gradient_matches, derivative, unit_directions

import gfem
from gfem import quantum

TWO_PI = 2 * math.pi
PHI_0 = const.hbar / (2 * const.e)  # reduced flux quantum


def _inputs(f_ghz, phi, ej_ghz):
    """``(omega, participation, inductance)`` from pyEPR's ``f``, ``phi``, ``E_J``."""
    f = np.asarray(f_ghz, float) * 1e9
    phi = np.asarray(phi, float)
    ej = const.h * ej_ghz * 1e9
    p = np.sign(phi) * 2 * ej * phi**2 / (const.h * f)
    return TWO_PI * f, p, PHI_0**2 / ej


def _mhz(x):
    return np.asarray(x) / TWO_PI / 1e6


def _ghz(x):
    return np.asarray(x) / TWO_PI / 1e9


# --- pyEPR Tutorial 6 --------------------------------------------------------


def _one_transmon():
    ej, ec = 20.0, 0.3
    return _inputs([math.sqrt(8 * ej * ec)], [(2 * ec / ej) ** 0.25], ej)


def _two_modes():
    return _inputs([5.5, 7.0], [0.2, 0.02], 20.0)


def test_one_transmon_reproduces_pyepr_tutorial_6():
    omega, p, lj = _one_transmon()
    dressed = quantum.dressed_modes(omega, p, inductance=lj, levels=15)
    assert _ghz(dressed.omega[0]) == pytest.approx(6.6135, rel=1e-3)
    assert -_mhz(dressed.anharmonicity[0]) == pytest.approx(336.9, rel=1e-3)


def test_two_modes_reproduce_pyepr_tutorial_6():
    omega, p, lj = _two_modes()
    dressed = quantum.dressed_modes(omega, p, inductance=lj)
    assert -_mhz(dressed.anharmonicity[0]) == pytest.approx(15.89, rel=3e-3)
    assert -_mhz(dressed.dispersive_shift[0, 1]) == pytest.approx(0.308, rel=3e-3)
    assert _ghz(dressed.omega[0]) == pytest.approx(5.4839, rel=3e-3)


def test_regression_pin_of_the_probe_digits():
    # A pin of a direct diagonalization (exact cosine), not evidence.
    omega, p, lj = _one_transmon()
    one = quantum.dressed_modes(omega, p, inductance=lj, levels=15)
    assert _ghz(one.omega[0]) == pytest.approx(6.61345, abs=5e-6)
    assert _mhz(one.anharmonicity[0]) == pytest.approx(-336.876, abs=5e-4)
    omega, p, lj = _two_modes()
    two = quantum.dressed_modes(omega, p, inductance=lj)
    assert _mhz(two.anharmonicity[0]) == pytest.approx(-15.885, abs=5e-4)
    assert _mhz(two.dispersive_shift[0, 1]) == pytest.approx(-0.3075, abs=5e-5)
    assert _ghz(two.omega[0]) == pytest.approx(5.48391, abs=5e-6)


# --- first order -------------------------------------------------------------


def test_first_order_is_the_closed_form():
    omega = np.array([2 * np.pi * 5.9e9, 2 * np.pi * 7.1e9, 2 * np.pi * 9.3e9])
    p = np.array([0.9, -0.02, 0.003])
    lj = 9e-9
    ej = PHI_0**2 / lj / const.hbar
    out = quantum.dressed_modes(omega, p, inductance=lj, method="first_order")
    for m in range(3):
        k_mm = omega[m] ** 2 * p[m] ** 2 / (4 * ej)
        assert out.anharmonicity[m] == pytest.approx(-k_mm / 2, rel=1e-12)
        assert out.dispersive_shift[m, m] == pytest.approx(-k_mm / 2, rel=1e-12)
        lamb = -sum(omega[m] * omega[n] * abs(p[m] * p[n]) for n in range(3)) / (8 * ej)
        assert out.lamb_shift[m] == pytest.approx(lamb, rel=1e-12)
        assert out.omega[m] == pytest.approx(omega[m] + lamb, rel=1e-12)
        for n in range(3):
            if n != m:
                k = omega[m] * omega[n] * abs(p[m] * p[n]) / (4 * ej)
                assert out.dispersive_shift[m, n] == pytest.approx(-k, rel=1e-12)
    assert out.overlap is None


def test_first_order_anharmonicity_of_one_mode_is_minus_e_c():
    lj, c = 10e-9, 80e-15
    omega = 1 / math.sqrt(lj * c)
    out = quantum.dressed_modes([omega], [1.0], inductance=lj, method="first_order")
    e_c = const.e**2 / (2 * c)
    assert out.anharmonicity[0] == pytest.approx(-e_c / const.hbar, rel=1e-12)


def test_diagonalization_tends_to_first_order_as_the_flux_vanishes():
    omega, p, lj = _two_modes()

    def gap(s, read):
        full = quantum.dressed_modes(omega, p * s**2, inductance=lj)
        first = quantum.dressed_modes(
            omega, p * s**2, inductance=lj, method="first_order"
        )
        return abs(float(read(full) / read(first)) - 1)

    # The relative gap is O(phi^2): it falls by 4 per halving of the flux scale s,
    # down to where round-off takes over (s of about 1/32 here).
    chi = lambda d: d.dispersive_shift[0, 1]  # noqa: E731
    alpha = lambda d: d.anharmonicity[0]  # noqa: E731
    for read, scales in ((chi, (0.25, 0.125)), (alpha, (0.125, 0.0625))):
        for s in scales:
            assert gap(s, read) / gap(s / 2, read) == pytest.approx(4, rel=0.1)


# --- a transmon and a resonator, exactly solved ------------------------------

EJ_GHZ = 20.0
L_J = PHI_0**2 / (const.h * EJ_GHZ * 1e9)
C_Q = const.e**2 / (2 * const.h * 0.25e9)  # E_C / h = 250 MHz
C_G = 5e-15


# Squared angular frequencies are near 1e21 (rad/s)^2. The derivative of `eigh`
# in JAX 0.8.3 forms 1 / (1 + w_j - w_i) as ((1 + w_j) - w_i): at that size
# 1 + w_j rounds to w_j, the diagonal is 1 / 0, and the eigenvectors'
# derivatives are NaN. The eigenproblem is solved in units of 2^70 (rad/s)^2
# instead, a power of two so that the rescaling is exact.
_W2_UNIT = 2.0**70


def _eigh_rad2(a):
    """`jnp.linalg.eigh` of a symmetric ``a`` in (rad/s)^2; eigenvalues in (rad/s)^2."""
    w2, y = jnp.linalg.eigh((a + a.T) / (2 * _W2_UNIT))
    return w2 * _W2_UNIT, y


def _circuit(lj, f_r, c_q=C_Q):
    """Linear modes of a junction LC capacitively coupled to a 50 ohm LC resonator.

    Returns ``omega`` (rad/s, ascending) and the signed junction participation:
    the junction's share of each mode's inductive energy, signed by its flux.
    """
    c_r = 1 / (TWO_PI * f_r * 50.0)
    l_r = 50.0 / (TWO_PI * f_r)
    c = jnp.array([[c_q + C_G, -C_G], [-C_G, c_r + C_G]])
    k = jnp.diag(jnp.stack([1 / lj, jnp.asarray(1 / l_r)]))
    lc = jnp.linalg.cholesky(c)
    a = jnp.linalg.solve(lc, jnp.linalg.solve(lc, k).T)
    w2, y = _eigh_rad2(a)
    v = jnp.linalg.solve(lc.T, y)
    p = jnp.sign(v[0]) * (v[0] ** 2 / lj) / jnp.einsum("im,ij,jm->m", v, k, v)
    return jnp.sqrt(w2), p


def test_the_circuit_participation_is_the_inductance_sensitivity():
    _, p = _circuit(L_J, 7.0e9)
    sens = jax.jit(jax.jacrev(lambda x: jnp.log(_circuit(jnp.exp(x), 7.0e9)[0])))(
        jnp.log(L_J)
    )
    np.testing.assert_allclose(np.abs(p), -2 * np.asarray(sens), rtol=1e-10)
    assert float(jnp.sum(jnp.abs(p))) == pytest.approx(1.0, abs=1e-10)


def test_twelve_levels_are_converged():
    omega, p = _circuit(L_J, 7.0e9)
    a = quantum.dressed_modes(omega, p, inductance=L_J, levels=12)
    b = quantum.dressed_modes(omega, p, inductance=L_J, levels=16)
    np.testing.assert_allclose(a.anharmonicity, b.anharmonicity, rtol=1e-4)
    assert float(a.dispersive_shift[0, 1]) == pytest.approx(
        float(b.dispersive_shift[0, 1]), rel=1e-5
    )


def test_a_transmon_below_its_resonator_has_negative_shifts():
    omega, p = _circuit(L_J, 7.0e9)
    d = quantum.dressed_modes(omega, p, inductance=L_J)
    assert np.all(np.asarray(d.anharmonicity) < 0)
    assert np.all(np.asarray(d.lamb_shift) < 0)
    assert np.all(np.asarray(d.dispersive_shift) < 0)
    np.testing.assert_array_equal(d.dispersive_shift, d.dispersive_shift.T)
    np.testing.assert_array_equal(np.diagonal(d.dispersive_shift), d.anharmonicity)
    np.testing.assert_allclose(d.lamb_shift, d.omega - omega, rtol=1e-12)
    assert 0.5 < float(d.overlap) <= 1.0
    # One junction: the signs of the participations cancel.
    flipped = quantum.dressed_modes(omega, -p, inductance=L_J)
    np.testing.assert_allclose(flipped.dispersive_shift, d.dispersive_shift, rtol=1e-12)


def test_complex_omega_uses_its_real_part():
    omega, p = _circuit(L_J, 7.0e9)
    d = quantum.dressed_modes(omega, p, inductance=L_J)
    lossy = quantum.dressed_modes(omega + 1j * omega / 1e5, p, inductance=L_J)
    np.testing.assert_array_equal(lossy.dispersive_shift, d.dispersive_shift)


# --- first derivatives -------------------------------------------------------

#: Scales that make every input of order one, at the 7 GHz circuit.
_OMEGA, _P = _circuit(L_J, 7.0e9)
_X0 = np.ones(5)


def _from_x(x):
    """``(omega, participation, inductance)`` at ``x * (omega, 0.9 p, L_J)``.

    The participations are scaled down so that a difference step keeps them in
    [-1, 1].
    """
    return x[:2] * _OMEGA, x[2:4] * 0.9 * _P, x[4] * L_J


_OUTPUTS = {
    "dispersive_shift": lambda d: d.dispersive_shift[0, 1],
    "anharmonicity": lambda d: d.anharmonicity[0],
    "lamb_shift": lambda d: d.lamb_shift[1],
    "omega": lambda d: d.omega[0],
}


def _objective(read, levels=8, method="diagonalization"):
    def f(x):
        omega, p, lj = _from_x(x)
        out = quantum.dressed_modes(
            omega, p, inductance=lj, levels=levels, method=method
        )
        return read(out) / TWO_PI / 1e6  # MHz

    return f


@pytest.mark.parametrize("output", list(_OUTPUTS))
def test_gradient_matches_fourth_order_differences(output):
    # Steps: the frequencies are 6 detunings away from zero, so they take a
    # smaller step than the participations and the inductance.
    f = _objective(_OUTPUTS[output])
    grad = jax.grad(f)(jnp.asarray(_X0))
    random = unit_directions(np.random.default_rng(10), (5,), 3)
    # 3e-8: macOS's arm64 build lands at 1.4e-8 on the dispersive shift
    assert_gradient_matches(f, jnp.asarray(_X0), random, step=3e-4, rel=3e-8, grad=grad)
    axes = [np.eye(5)[i] for i in (2, 3, 4)]
    assert_gradient_matches(f, jnp.asarray(_X0), axes, step=1e-3, rel=1e-8, grad=grad)


def _chi_by_eigh(x, levels=8):
    """The dispersive shift with `jnp.linalg.eigh` differentiated directly (MHz)."""
    omega, p, lj = _from_x(x)
    ej = PHI_0**2 / lj / const.hbar
    phi = jnp.sign(p) * jnp.sqrt(jnp.abs(p) * omega / (2 * ej))
    a = np.diag(np.sqrt(np.arange(1.0, levels)), 1)
    eye = np.eye(levels)
    ops = [np.kron(a, eye), np.kron(eye, a)]
    x_op = sum(phi[m] * (ops[m] + ops[m].T) for m in range(2))
    lam, u = jnp.linalg.eigh(x_op)
    cos = (u * (jnp.cos(lam) - 1 + lam**2 / 2)) @ u.T
    h = sum(omega[m] * ops[m].T @ ops[m] for m in range(2)) - ej * cos
    w, v = jnp.linalg.eigh(h)
    level = [w[jnp.argmax(v[i] ** 2)] for i in (0, 1, levels, levels + 1)]
    return (level[3] - level[1] - level[2] + level[0]) / TWO_PI / 1e6


def test_gradient_equals_differentiating_eigh():
    got = jax.grad(_objective(_OUTPUTS["dispersive_shift"]))(jnp.asarray(_X0))
    want = jax.jit(jax.grad(_chi_by_eigh))(jnp.asarray(_X0))
    assert float(jax.jit(_chi_by_eigh)(jnp.asarray(_X0))) == pytest.approx(
        float(_objective(_OUTPUTS["dispersive_shift"])(_X0)), rel=1e-10
    )
    np.testing.assert_allclose(
        got, want, rtol=1e-7, atol=1e-7 * float(jnp.max(jnp.abs(want)))
    )


def test_forward_mode_equals_reverse_mode():
    f = _objective(_OUTPUTS["dispersive_shift"])
    np.testing.assert_allclose(
        jax.jacfwd(f)(jnp.asarray(_X0)), jax.jacrev(f)(jnp.asarray(_X0)), rtol=1e-10
    )


def test_gradient_is_finite_and_right_at_equal_zero_point_fluxes():
    # phi_m^2 is proportional to p_m omega_m: equal products give equal phi_m.
    omega = TWO_PI * np.array([6.0e9, 7.0e9])
    p = np.array([0.1 * 7 / 6, 0.1])
    lj = 10e-9

    def f(x):
        out = quantum.dressed_modes(
            x[:2] * omega, x[2:4] * p, inductance=x[4] * lj, levels=8
        )
        return out.dispersive_shift[0, 1] / TWO_PI / 1e6

    grad = jax.grad(f)(jnp.asarray(_X0))
    assert np.all(np.isfinite(grad))
    assert_gradient_matches(
        f,
        jnp.asarray(_X0),
        [np.eye(5)[i] for i in range(5)],
        step=1e-3,
        rel=1e-7,
        grad=grad,
    )


def test_jit_and_vmap_return_dressed_modes():
    run = jax.jit(quantum.dressed_modes, static_argnames=("levels", "method"))
    out = run(_OMEGA, _P, inductance=L_J, levels=8)
    assert isinstance(out, quantum.DressedModes)
    eager = quantum.dressed_modes(_OMEGA, _P, inductance=L_J, levels=8)
    np.testing.assert_allclose(out.dispersive_shift, eager.dispersive_shift, rtol=1e-9)
    batch = jax.vmap(
        lambda lj: (
            quantum.dressed_modes(_OMEGA, _P, inductance=lj, levels=8).dispersive_shift
        )
    )(jnp.array([L_J, 1.01 * L_J]))
    np.testing.assert_allclose(batch[0], eager.dispersive_shift, rtol=1e-9)


# --- second derivatives ------------------------------------------------------


def _fd_hessian(grad, x, steps):
    """Central differences of a gradient: ``H[j, i] = d grad_j / d x_i``.

    Fourth-order stencils at ``steps[i]`` and ``2 steps[i]``, combined by
    Richardson extrapolation into a sixth-order one. The error is the
    truncation ``u**6`` plus the rounding of the gradient over the step,
    ``1.65 delta / u``, in units of the step scale ``steps[i] = scale[i] u``
    (``delta`` the gradient's relative rounding); the caller derives ``u`` from
    both.
    """

    def d4(i, s):
        e = np.zeros(x.size)
        e[i] = s
        e = jnp.asarray(e)
        out = -grad(x + 2 * e) + 8 * grad(x + e) - 8 * grad(x - e) + grad(x - 2 * e)
        return out / (12 * s)

    cols = [(16 * d4(i, steps[i]) - d4(i, 2 * steps[i])) / 15 for i in range(x.size)]
    return np.stack([np.asarray(c) for c in cols], axis=-1)


#: The relative rounding of a gradient through the diagonalization, an upper
#: bound on the measured value (1.1e-12 against the differentiated
#: eigensolver; the eigensolver's error over the smallest gap, eps |H| / gap).
_GRADIENT_ROUNDING = 1e-10

#: ``u = (1.65 delta / 6)**(1/7)`` minimizes ``u**6 + 1.65 delta / u``, the
#: error of `_fd_hessian` in units of each coordinate's scale, when the seventh
#: derivative is of order one in those units.
_HESSIAN_U = (1.65 * _GRADIENT_ROUNDING / 6) ** (1 / 7)

#: The error that bound allows, as a fraction of the largest scaled entry, times
#: 10 for the constant of the seventh derivative (measured error 1.2e-8 at this
#: step, truncation-dominated, against 6.2e-8 here).
_HESSIAN_REL = 10 * (_HESSIAN_U**6 + 1.65 * _GRADIENT_ROUNDING / _HESSIAN_U)

#: Scale of each coordinate of ``_X0`` over which the objective changes by order
#: one: the two frequencies sit 0.85 GHz (0.13 of the 6.5 GHz mean) from the
#: nearest bare level of the same parity, so the second derivative with respect
#: to them varies over about 0.1; the participations and the inductance are
#: smooth over 1.
_SCALE = np.array([0.1, 0.1, 1.0, 1.0, 1.0])


@functools.cache
def _reference_hessian():
    f = _objective(_OUTPUTS["dispersive_shift"])
    return _fd_hessian(jax.jit(jax.grad(f)), jnp.asarray(_X0), _SCALE * _HESSIAN_U)


def _assert_hessian(got, want, rel, scale=_SCALE):
    """Equal to ``rel`` of the largest entry, in each coordinate's scale."""
    s = scale[:, None] * scale[None, :]
    got = np.asarray(got) * s
    want = want * s
    np.testing.assert_allclose(got, want, rtol=0, atol=rel * np.max(np.abs(want)))


_COMPOSITIONS = {
    "hessian": jax.hessian,
    "hessian(jit)": lambda f: jax.hessian(jax.jit(f)),
    "jit(hessian)": lambda f: jax.jit(jax.hessian(f)),
    "jacrev(jacrev)": lambda f: jax.jacrev(jax.jacrev(f)),
    "jacrev(jacfwd)": lambda f: jax.jacrev(jax.jacfwd(f)),
    "jacfwd(jacfwd)": lambda f: jax.jacfwd(jax.jacfwd(f)),
}


@pytest.mark.parametrize("compose", list(_COMPOSITIONS))
def test_the_hessian_matches_differences_of_the_gradient(compose):
    f = _objective(_OUTPUTS["dispersive_shift"])
    hess = _COMPOSITIONS[compose](f)(jnp.asarray(_X0))
    _assert_hessian(hess, _reference_hessian(), _HESSIAN_REL)


#: Two computations of the same second derivative through other operations (the
#: transposed order, another composition, a product with a direction): each
#: sums terms divided by the gaps of the used levels, the smallest of which is
#: 1e-2 of the spectral radius, so the round-off is a few eps over 1e-2, 1e-13
#: of the largest entry (measured 1e-14); 1e-11 leaves a factor 100.
_SAME_HESSIAN = 1e-11


def test_a_hessian_vector_product_is_the_hessian_times_the_direction():
    f = _objective(_OUTPUTS["dispersive_shift"])
    x = jnp.asarray(_X0)
    direction = jnp.asarray(unit_directions(np.random.default_rng(12), (5,), 1)[0])
    _, hvp = jax.jvp(jax.grad(f), (x,), (direction,))
    want = jax.hessian(f)(x) @ direction
    np.testing.assert_allclose(
        hvp, want, rtol=0, atol=_SAME_HESSIAN * float(np.max(np.abs(want)))
    )


def test_the_hessian_is_symmetric_and_vmaps():
    f = _objective(_OUTPUTS["dispersive_shift"])
    x = jnp.asarray(_X0)
    hess = np.asarray(jax.hessian(f)(x))
    largest = np.max(np.abs(hess))
    np.testing.assert_allclose(hess, hess.T, rtol=0, atol=_SAME_HESSIAN * largest)
    batch = jax.vmap(jax.hessian(f))(jnp.stack([x, x]))
    np.testing.assert_allclose(batch[0], hess, rtol=0, atol=_SAME_HESSIAN * largest)


def test_a_third_derivative_raises():
    f = _objective(_OUTPUTS["dispersive_shift"])
    x = jnp.asarray(_X0)
    for third in (
        jax.jacfwd(jax.hessian(f)),
        jax.jacrev(jax.hessian(f)),
        jax.jit(jax.jacfwd(jax.hessian(f))),
        jax.jacfwd(jax.jacfwd(jax.jacfwd(f))),
    ):
        with pytest.raises(gfem.NonDifferentiableError, match="second order only"):
            third(x)


def test_a_gradient_held_by_stop_gradient_can_be_differentiated():
    f = _objective(_OUTPUTS["dispersive_shift"])

    def g(x):
        return f(x) + jnp.dot(jax.lax.stop_gradient(jax.grad(f)(x)), x)

    x = jnp.asarray(_X0)
    # The gradient is that of f plus the held gradient: twice the gradient of
    # f. The two sides are compiled differently, so each carries the gradient's
    # own rounding: _GRADIENT_ROUNDING relative to the largest entry.
    got = np.asarray(jax.grad(g)(x))
    want = 2 * np.asarray(jax.grad(f)(x))
    np.testing.assert_allclose(
        got, want, rtol=0, atol=_GRADIENT_ROUNDING * np.max(np.abs(want))
    )


def test_first_order_has_a_finite_hessian():
    hess = jax.jit(
        jax.hessian(_objective(_OUTPUTS["dispersive_shift"], method="first_order"))
    )(jnp.asarray(_X0))
    assert np.all(np.isfinite(hess))
    assert np.any(hess != 0)


def test_a_gradient_through_overlap_raises():
    def f(x):
        omega, p, lj = _from_x(x)
        return quantum.dressed_modes(omega, p, inductance=lj, levels=8).overlap

    with pytest.raises(gfem.NonDifferentiableError, match="overlap"):
        jax.grad(f)(jnp.asarray(_X0))
    with pytest.raises(gfem.NonDifferentiableError, match="overlap"):
        jax.jit(jax.grad(f))(jnp.asarray(_X0))
    # Forward mode cannot tell a read tangent from a discarded one: it is NaN.
    assert np.all(np.isnan(jax.jacfwd(f)(jnp.asarray(_X0))))


# --- refusals ----------------------------------------------------------------


def test_straddling_modes_raise_a_mode_label_error():
    omega, p = _circuit(L_J, 5.8e9)
    with pytest.raises(gfem.ModeLabelError, match=r"by 0\.3[56]\d") as info:
        quantum.dressed_modes(omega, p, inductance=L_J)
    assert "first_order' is not a remedy" in str(info.value)
    assert "leave the hybridized mode out" in str(info.value)


def test_the_label_check_survives_jit_when_only_the_dispersive_shift_is_read():
    omega, p = _circuit(L_J, 5.8e9)
    chi = jax.jit(
        lambda o, q: quantum.dressed_modes(o, q, inductance=L_J).dispersive_shift
    )
    with pytest.raises(jax.errors.JaxRuntimeError, match="ModeLabelError"):
        np.asarray(chi(omega, p))


def test_a_zero_participation_is_refused():
    with pytest.raises(ValueError, match="exactly zero"):
        quantum.dressed_modes(_OMEGA, _P.at[1].set(0.0), inductance=L_J)
    with pytest.raises(ValueError, match="exactly zero"):
        quantum.dressed_modes(
            _OMEGA, _P.at[1].set(0.0), inductance=L_J, method="first_order"
        )
    run = jax.jit(
        lambda q: quantum.dressed_modes(_OMEGA, q, inductance=L_J).dispersive_shift
    )
    with pytest.raises(jax.errors.JaxRuntimeError, match="exactly zero"):
        np.asarray(run(_P.at[1].set(0.0)))


def test_the_dimension_cap_is_refused():
    omega = TWO_PI * np.array([5e9, 6e9, 7e9, 8e9])
    p = np.array([0.9, 0.01, 0.01, 0.01])
    with pytest.raises(
        ValueError, match=r"20736.*MAX_DIMENSION = 2000.*fewer modes or lower"
    ):
        quantum.dressed_modes(omega, p, inductance=L_J)
    # The closed forms build no Hilbert space.
    quantum.dressed_modes(omega, p, inductance=L_J, method="first_order")


@pytest.mark.parametrize(
    ("omega", "p", "kwargs", "match"),
    [
        (_OMEGA, np.stack([_P, _P]), {}, "one inductance per junction"),
        (_OMEGA, np.stack([_P, _P]).reshape(2, 2, 1), {}, "or 2-D"),
        (_OMEGA, np.ones((2, 0)), {"inductance": np.ones(0)}, "no junction"),
        (_OMEGA, _P, {"inductance": np.array([L_J, L_J])}, "inductance must be"),
        (_OMEGA, np.stack([_P, _P], 1), {"inductance": np.ones(3)}, "one inductance"),
        (_OMEGA, np.array([[0.6, 0.6], [0.1, 0.1]]), {"inductance": np.ones(2)}, "sum"),
        (_OMEGA, np.zeros((2, 2)), {"inductance": np.ones(2)}, "exactly zero"),
        (_OMEGA, _P[:1], {}, "same nonzero length"),
        (_OMEGA, _P, {"levels": 2}, "at least 3"),
        (_OMEGA, _P, {"levels": (8, 8, 8)}, "one int per mode"),
        (_OMEGA, _P, {"method": "second_order"}, "method must be one of"),
        (_OMEGA, _P, {"inductance": -L_J}, "inductance must be"),
        (-_OMEGA, _P, {}, "positive real part"),
        (_OMEGA, 2 * _P / _P[0], {}, r"\[-1, 1\]"),
        (_OMEGA.at[0].set(np.nan), _P, {}, "finite"),
    ],
)
def test_bad_arguments_raise_value_error(omega, p, kwargs, match):
    kwargs = {"inductance": L_J, **kwargs}
    with pytest.raises(ValueError, match=match):
        quantum.dressed_modes(omega, p, **kwargs)


def test_mode_label_error_is_public():
    assert gfem.ModeLabelError is gfem.errors.ModeLabelError
    assert issubclass(gfem.ModeLabelError, RuntimeError)
    assert "ModeLabelError" in gfem.__all__
    assert "quantum" in gfem.__all__
    assert quantum.MAX_DIMENSION == 2000


# --- several junctions -------------------------------------------------------
#
# The references are circuits of capacitively coupled nodes, each with its own
# junction. Their linear modes give a signed participation matrix exactly; a
# direct diagonalization in each node's own Fock basis (the exact cosine of each
# junction on its node's flux, coupled by the inverse capacitance matrix) shares
# no participation, no sign and no mode with `dressed_modes`.

#: Round-off unit of a double.
EPS = np.finfo(float).eps


def _node_circuit(ej_ghz, ec_ghz, cc, readout):
    """Capacitance matrix and inductances of coupled junction nodes (a readout).

    Node 0 and 1 are junctions of ``E_J / h`` and ``E_C / h`` in GHz joined by
    ``cc``; the optional third node is a 50 ohm, 7.5 GHz readout on node 0
    through 5 fF.
    """
    ls = [PHI_0**2 / (const.h * e * 1e9) for e in ej_ghz]
    cs = [const.e**2 / (2 * const.h * e * 1e9) for e in ec_ghz]
    if not readout:
        return jnp.array([[cs[0] + cc, -cc], [-cc, cs[1] + cc]]), jnp.array(ls)
    c_r, l_r = 1 / (TWO_PI * 7.5e9 * 50.0), 50.0 / (TWO_PI * 7.5e9)
    cg = 5e-15
    c = jnp.array(
        [
            [cs[0] + cc + cg, -cc, -cg],
            [-cc, cs[1] + cc, 0.0],
            [-cg, 0.0, c_r + cg],
        ]
    )
    return c, jnp.array([*ls, l_r])


def _normal_modes(c, ls):
    """``omega`` (ascending) and the signed participation of nodes 0 and 1.

    ``p_mj`` is node ``j``'s share of mode ``m``'s inductive energy, signed by
    its flux. Differentiable (Cholesky and `eigh` of a symmetric matrix).
    """
    k = jnp.diag(1 / ls)
    lc = jnp.linalg.cholesky(c)
    a = jnp.linalg.solve(lc, jnp.linalg.solve(lc, k).T)
    w2, y = _eigh_rad2(a)
    v = jnp.linalg.solve(lc.T, y)  # v^T C v = 1, so the mode's energy is w2
    p = jnp.stack([jnp.sign(v[j]) * (v[j] ** 2 / ls[j]) / w2 for j in (0, 1)], axis=1)
    return jnp.sqrt(w2), p, ls[:2]


def _local_basis(c, ls, dims):
    """Transition frequencies, anharmonicities and ZZ by direct diagonalization.

    Each node is a Fock oscillator of frequency ``sqrt(Ci_jj / L_j)`` (``Ci`` the
    inverse capacitance matrix), coupled by ``Ci_jk Q_j Q_k`` (the charges); the
    junction's cosine is the exact one of the node's flux. Two nodes only.
    """
    ci = np.linalg.inv(np.asarray(c))
    ls = np.asarray(ls)
    w_loc = np.sqrt(np.diag(ci) / ls)
    z = np.sqrt(ls * np.diag(ci))
    qz = np.sqrt(const.hbar / (2 * z))  # zero-point charge
    fz = np.sqrt(const.hbar * z / 2) / PHI_0  # reduced zero-point flux
    a = [np.diag(np.sqrt(np.arange(1.0, d)), 1) for d in dims]
    eye = [np.eye(d) for d in dims]

    def emb(op, i):
        return np.kron(op, eye[1]) if i == 0 else np.kron(eye[0], op)

    h = sum(w_loc[i] * emb(a[i].T @ a[i], i) for i in range(2))
    y = [a[i].T - a[i] for i in range(2)]  # Q_i = i qz_i y_i
    h = h - (ci[0, 1] / const.hbar) * qz[0] * qz[1] * emb(y[0], 0) @ emb(y[1], 1)
    for j in range(2):
        xi, u = np.linalg.eigh(a[j] + a[j].T)
        arg = fz[j] * xi
        cosine = (u * (np.cos(arg) - 1 + arg**2 / 2)) @ u.T
        h = h - (PHI_0**2 / ls[j] / const.hbar) * emb(cosine, j)
    e, v = np.linalg.eigh(h)

    def level(*occ):
        return e[int(np.argmax(v[np.ravel_multi_index(occ, dims)] ** 2))]

    e0 = level(0, 0)
    one = [level(1, 0) - e0, level(0, 1) - e0]
    alpha = [level(2, 0) - e0 - 2 * one[0], level(0, 2) - e0 - 2 * one[1]]
    return np.array(one), np.array(alpha), level(1, 1) - e0 - one[0] - one[1]


def _two_transmons(cc=1e-15):
    c, ls = _node_circuit((20.0, 16.0), (0.25, 0.25), cc, readout=False)
    return c, ls


def test_two_coupled_transmons_match_the_local_basis():
    c, ls = _two_transmons()
    omega, p, lj = _normal_modes(c, ls)
    dressed = quantum.dressed_modes(omega, p, inductance=lj, levels=(20, 20))
    one, alpha, zz = _local_basis(c, ls, (20, 20))
    # Mode m is the node it is nearest to in frequency.
    perm = [int(np.argmin(np.abs(np.asarray(dressed.omega) - x))) for x in one]
    assert sorted(perm) == [0, 1]
    # Truncation dominates: the two routes truncate differently, and each one's
    # change from 20 to 24 levels is 1.1e-7 in chi, so their difference is below
    # 2.3e-7 (measured 2.9e-8); rtol 3e-7 holds the bound. The dressed
    # frequencies converge faster (2e-12 at 20 levels): 2e-11 is ten times that.
    # Round-off is below 1e-14 (eps * sum(levels * omega) / omega).
    np.testing.assert_allclose(dressed.dispersive_shift[0, 1], zz, rtol=3e-7)
    np.testing.assert_allclose(
        np.asarray(dressed.anharmonicity)[perm], alpha, rtol=3e-7
    )
    np.testing.assert_allclose(np.asarray(dressed.omega)[perm], one, rtol=2e-11)
    # First order is blind to signs: ZZ of the first order is -3.185 MHz against
    # -3.678 MHz; the diagonalization sees them (below).
    assert _mhz(zz) == pytest.approx(-3.678, abs=2e-3)


def test_one_flipped_entry_misses_the_local_basis():
    # The reference sees the relative signs: with one entry of the matrix flipped,
    # ZZ goes from -3.678 MHz to -9.674 MHz, and the comparison fails by more than
    # half of the reference's value (a margin of 7x over the 50 % asked).
    c, ls = _two_transmons()
    omega, p, lj = _normal_modes(c, ls)
    _, _, zz = _local_basis(c, ls, (20, 20))
    flipped = quantum.dressed_modes(
        omega, p.at[0, 0].multiply(-1), inductance=lj, levels=(20, 20)
    )
    assert abs(float(flipped.dispersive_shift[0, 1]) - zz) > 0.5 * abs(zz)
    first = quantum.dressed_modes(omega, p, inductance=lj, method="first_order")
    other = quantum.dressed_modes(
        omega, p.at[0, 0].multiply(-1), inductance=lj, method="first_order"
    )
    np.testing.assert_array_equal(first.dispersive_shift, other.dispersive_shift)


def _reference3():
    """Two coupled junction nodes and a readout: ``(omega, P, L)``, 3 x 2."""
    c, ls = _node_circuit((20.0, 16.0), (0.25, 0.25), 1e-15, readout=True)
    omega, p, lj = _normal_modes(c, ls)
    return np.asarray(omega), np.asarray(p), np.asarray(lj)


_OMEGA3, _P3, _LJ3 = _reference3()


def test_the_reference_participation_matrix():
    assert _P3.shape == (3, 2)
    assert np.all(np.abs(_P3).sum(axis=1) <= 1 + 1e-12)
    assert _ghz(_OMEGA3) == pytest.approx([5.618, 6.092, 7.464], abs=2e-3)


def test_row_and_column_flips_change_nothing():
    levels = (8, 8, 5)
    base = quantum.dressed_modes(_OMEGA3, _P3, inductance=_LJ3, levels=levels)
    # A flip is a parity of a mode or the evenness of the cosine: exact in the
    # truncated basis, so only round-off remains. Its size is eps times the
    # largest energy, sum(levels * omega) = 8e11 rad/s, times a few operations;
    # 100 eps sum(levels * omega) = 2e-2 rad/s (measured 1.2e-11 relative,
    # chi >= 2e4 rad/s, so < 3e-7 rad/s).
    atol = 100 * EPS * float(np.dot(levels, _OMEGA3))
    for rows, cols in [
        ([-1, 1, 1], [1, 1]),
        ([1, -1, 1], [1, 1]),
        ([1, 1, 1], [1, -1]),
        ([-1, 1, -1], [-1, 1]),
    ]:
        flipped = quantum.dressed_modes(
            _OMEGA3,
            _P3 * np.array(rows)[:, None] * np.array(cols),
            inductance=_LJ3,
            levels=levels,
        )
        for name in ("omega", "lamb_shift", "anharmonicity", "dispersive_shift"):
            np.testing.assert_allclose(
                getattr(flipped, name), getattr(base, name), rtol=0, atol=atol
            )
    # One entry's sign is physical.
    one = quantum.dressed_modes(
        _OMEGA3, _P3.copy() * [[-1, 1], [1, 1], [1, 1]], inductance=_LJ3, levels=levels
    )
    assert (
        abs(float(one.dispersive_shift[0, 1] / base.dispersive_shift[0, 1]) - 1) > 0.1
    )


def _uncoupled():
    omega = TWO_PI * np.array([6.0e9, 6.001e9])  # distinct: equal ones mix in eigh
    return omega, np.array([[0.0, 1.0], [1.0, 0.0]]), np.array([10e-9, 11e-9])


def test_uncoupled_transmons_have_no_dispersive_shift():
    omega, p, lj = _uncoupled()
    levels = 15
    both = quantum.dressed_modes(omega, p, inductance=lj, levels=levels)
    # Round-off of a level is a few eps times the largest energy,
    # sum(levels * omega) = 1.1e12 rad/s: 4 eps of it, 1e-3 rad/s (measured
    # 5e-5), against chi_12 of order 1e9 were the modes coupled.
    bound = 4 * EPS * levels * float(np.sum(omega))
    assert abs(float(both.dispersive_shift[0, 1])) <= bound
    # Each mode alone, on its own junction: the one-junction call. Round-off of
    # the 225-level and the 15-level diagonalizations: four eps of the energy
    # 1.1e12 rad/s over the shifts (Lamb shifts 2.0e9 and 1.8e9 rad/s,
    # anharmonicities 2.2e9 and 2.0e9) is 5e-13; measured 6e-14; 1e-12 is twice
    # the bound.
    for m in range(2):
        col = int(np.argmax(np.abs(p[m])))
        alone = quantum.dressed_modes(
            omega[m : m + 1], p[m : m + 1, col], inductance=lj[col], levels=levels
        )
        np.testing.assert_allclose(
            both.anharmonicity[m], alone.anharmonicity[0], rtol=1e-12
        )
        np.testing.assert_allclose(both.lamb_shift[m], alone.lamb_shift[0], rtol=1e-12)


def test_one_column_equals_the_one_junction_call():
    omega, p, lj = _OMEGA3[:2], _P3[:2, :1], _LJ3[:1]
    one = quantum.dressed_modes(omega, p[:, 0], inductance=lj[0], levels=(8, 8))
    col = quantum.dressed_modes(omega, p, inductance=lj, levels=(8, 8))
    # The same operations after the internal reshape; 1e-12 allows a different
    # reduction order.
    for name in ("omega", "lamb_shift", "anharmonicity", "dispersive_shift"):
        np.testing.assert_allclose(getattr(col, name), getattr(one, name), rtol=1e-12)


def test_first_order_sums_the_junctions_as_pyepr_does():
    # pyEPR's CHI_O1 = 1/4 Om PJ EJ^-1 PJ^T Om (GHz, MHz) and f_1 = f - sum(CHI)/2.
    f_ghz = np.array([5.9, 7.1, 8.3])
    p = np.array([[0.6, -0.2], [-0.03, 0.04], [0.002, -0.001]])
    lj = np.array([9e-9, 12e-9])
    ej_ghz = PHI_0**2 / lj / const.h / 1e9
    om, pj = np.diag(f_ghz), np.abs(p)
    chi_o1 = 0.25 * om @ pj @ np.linalg.inv(np.diag(ej_ghz)) @ pj.T @ om * 1000.0
    f1 = f_ghz - 0.5 * chi_o1.sum(axis=1) / 1000.0
    half = chi_o1.copy()
    np.fill_diagonal(half, np.diagonal(half) / 2)
    out = quantum.dressed_modes(
        TWO_PI * f_ghz * 1e9, p, inductance=lj, method="first_order"
    )
    # A sum of products of the same numbers in another order: a few eps; 1e-12
    # leaves room (measured 4e-16).
    np.testing.assert_allclose(-_mhz(out.dispersive_shift), half, rtol=1e-12)
    np.testing.assert_allclose(_ghz(out.omega), f1, rtol=1e-12)


def test_the_diagonalization_tends_to_first_order_with_two_junctions():
    def gap(s, read):
        full = quantum.dressed_modes(
            _OMEGA3, _P3 * s**2, inductance=_LJ3, levels=(8, 8, 5)
        )
        first = quantum.dressed_modes(
            _OMEGA3, _P3 * s**2, inductance=_LJ3, method="first_order"
        )
        return abs(float(read(full) / read(first)) - 1)

    # O(phi^2): the gap falls by 4 per halving of the flux scale s, until
    # round-off takes over (measured 4.08 and 4.02 for chi_01).
    chi = lambda d: d.dispersive_shift[0, 1]  # noqa: E731
    alpha = lambda d: d.anharmonicity[0]  # noqa: E731
    for read, scales in ((chi, (0.25, 0.125)), (alpha, (0.125, 0.0625))):
        for s in scales:
            assert gap(s, read) / gap(s / 2, read) == pytest.approx(4, rel=0.1)


# --- several junctions: first derivatives ------------------------------------

_X3 = np.ones(3 + 6 + 2)


def _from_x3(x):
    """``(omega, P, L)`` at ``x * (omega, 0.9 P, L)``; 0.9 keeps row sums below 1."""
    return x[:3] * _OMEGA3, x[3:9].reshape(3, 2) * 0.9 * _P3, x[9:] * _LJ3


_OUTPUTS3 = {
    "dispersive_shift": lambda d: d.dispersive_shift[0, 1],
    "anharmonicity": lambda d: d.anharmonicity[1],
    "omega": lambda d: d.omega[2],
}


def _objective3(read, p0=None, method="diagonalization", levels=(8, 8, 5)):
    def f(x):
        omega, p, lj = _from_x3(x)
        p = p if p0 is None else p0
        out = quantum.dressed_modes(
            omega, p, inductance=lj, levels=levels, method=method
        )
        return read(out) / TWO_PI / 1e6  # MHz

    return f


@pytest.mark.parametrize(
    ("output", "rel"),
    [("dispersive_shift", 3e-8), ("anharmonicity", 1e-8), ("omega", 1e-9)],
)
def test_several_junction_gradient_matches_fourth_order_differences(output, rel):
    # The tolerances follow the one-junction test (3e-8 for the dispersive shift,
    # whose measured error is 1.6e-8: 4th-order truncation h^4 f5 / 30 at
    # h = 3e-4 is negligible, round-off 1.5 eps |H| / (h |chi|) and the
    # differences' own noise dominate); alpha and omega are smoother, measured
    # 1.7e-9 and 6.9e-12.
    f = _objective3(_OUTPUTS3[output])
    x0 = jnp.asarray(_X3)
    grad = jax.grad(f)(x0)
    directions = unit_directions(np.random.default_rng(11), x0.shape, 3)
    assert_gradient_matches(f, x0, directions, step=3e-4, rel=rel, grad=grad)


def test_several_junction_forward_equals_reverse_mode():
    f = _objective3(_OUTPUTS3["dispersive_shift"])
    # The same linear map by two sweeps: a few eps times the condition of the
    # Jacobian (measured 1.4e-13); 1e-10 leaves three orders.
    np.testing.assert_allclose(
        jax.jacfwd(f)(jnp.asarray(_X3)), jax.jacrev(f)(jnp.asarray(_X3)), rtol=1e-10
    )


def test_the_circuit_gradient_through_the_signed_matrix():
    def zz_dressed(log_cc):
        c, ls = _node_circuit(
            (20.0, 16.0), (0.25, 0.25), jnp.exp(log_cc), readout=False
        )
        omega, p, lj = _normal_modes(c, ls)
        out = quantum.dressed_modes(omega, p, inductance=lj, levels=(20, 20))
        return out.dispersive_shift[0, 1] / TWO_PI / 1e3  # kHz

    def zz_local(log_cc):
        c, ls = _node_circuit(
            (20.0, 16.0), (0.25, 0.25), float(np.exp(log_cc)), readout=False
        )
        return _local_basis(c, ls, (20, 20))[2] / TWO_PI / 1e3

    x = float(np.log(1e-15))
    grad = float(jax.grad(zz_dressed)(x))
    # Fourth-order difference of the local-basis reference. Truncation
    # h^4 f5 / 30 is 3e-10 at h = 1e-2 (f varies on the scale 1 of ln C_c);
    # round-off 1.5 eps |H| / (h |ZZ|) with |H| = 1.5e12 rad/s and
    # |ZZ| = 2.3e7 rad/s is 2e-9. The two routes' own truncation of the Fock
    # basis dominates (3e-8 measured at 20 levels, 7.6e-7 at 16, 2.8e-9 at 24):
    # 3e-7 is ten times the 20-level value.
    h = 1e-2
    f = [zz_local(x + k * h) for k in (-2, -1, 1, 2)]
    fd = (8 * (f[2] - f[1]) - (f[3] - f[0])) / (12 * h)
    assert grad == pytest.approx(fd, rel=3e-7)


#: Two junctions, three modes: the Hessian of the dispersive shift (11 inputs,
#: every coordinate varying over a scale of order one in ``_X3``'s units). The
#: reference is `_fd_hessian` of the gradient at u = 1e-3: the truncation is
#: 1e-8 of the largest entry (measured; 1e-2 gives 3e-2 and 3e-3 gives 8e-6,
#: so the error falls faster than u**6 where the frequencies set the scale),
#: the rounding 1.65 delta / u with delta = 1e-12, the gradient's measured
#: rounding, is 1.7e-9. The bound is ten times their sum.
_U3 = 1e-3
_HESSIAN3_REL = 10 * (1e-8 + 1.65 * 1e-12 / _U3)


@functools.cache
def _reference_hessian3():
    f = _objective3(_OUTPUTS3["dispersive_shift"])
    return _fd_hessian(jax.jit(jax.grad(f)), jnp.asarray(_X3), np.full(11, _U3))


@pytest.mark.parametrize("compose", list(_COMPOSITIONS))
def test_the_several_junction_hessian_matches_differences_of_the_gradient(compose):
    f = _objective3(_OUTPUTS3["dispersive_shift"])
    hess = _COMPOSITIONS[compose](f)(jnp.asarray(_X3))
    _assert_hessian(hess, _reference_hessian3(), _HESSIAN3_REL, np.ones(11))


# --- several junctions: zeros ------------------------------------------------


def _with_zero():
    return _P3.copy() * np.array([[0.0, 1.0], [1.0, 1.0], [1.0, 1.0]])


def test_a_zero_entry_gives_a_finite_value():
    out = quantum.dressed_modes(
        _OMEGA3, _with_zero(), inductance=_LJ3, levels=(8, 8, 5)
    )
    assert np.all(np.isfinite(out.dispersive_shift))
    first = quantum.dressed_modes(
        _OMEGA3, _with_zero(), inductance=_LJ3, method="first_order"
    )
    assert np.all(np.isfinite(first.dispersive_shift))


def test_a_row_of_zeros_is_refused():
    p = _P3 * np.array([[1.0, 1.0], [0.0, 0.0], [1.0, 1.0]])
    for method in ("diagonalization", "first_order"):
        with pytest.raises(ValueError, match=r"mode 1.*exactly zero"):
            quantum.dressed_modes(_OMEGA3, p, inductance=_LJ3, method=method)
    run = jax.jit(
        lambda q: quantum.dressed_modes(_OMEGA3, q, inductance=_LJ3).dispersive_shift
    )
    with pytest.raises(jax.errors.JaxRuntimeError, match="exactly zero"):
        np.asarray(run(p))


@pytest.mark.parametrize("method", ["diagonalization", "first_order"])
def test_a_zero_row_is_refused_as_a_zero_row_under_a_derivative(method):
    # A mode that couples to no junction is the caller's mistake, not a
    # derivative at a kink: the row message wins over the entry message, with
    # one junction (a 1-D participation) and with several.
    one = np.array([0.3, 0.0])
    many = _P3 * np.array([[1.0, 1.0], [0.0, 0.0], [1.0, 1.0]])
    for omega, p, lj in (
        (_OMEGA3[:2], one, _LJ3[0]),
        (_OMEGA3, many, _LJ3),
    ):

        def f(q, omega=omega, lj=lj):
            out = quantum.dressed_modes(
                omega, q, inductance=lj, levels=(6, 6, 4)[: len(omega)], method=method
            )
            return out.dispersive_shift[0, 1]

        with pytest.raises(ValueError, match="exactly zero at every junction"):
            jax.grad(f)(jnp.asarray(p))
        with pytest.raises(ValueError, match="exactly zero at every junction"):
            jax.jacfwd(f)(jnp.asarray(p))


def test_a_traced_zero_row_is_refused_by_first_order_under_jit():
    p = _P3 * np.array([[1.0, 1.0], [0.0, 0.0], [1.0, 1.0]])
    run = jax.jit(
        lambda q: (
            quantum.dressed_modes(
                _OMEGA3, q, inductance=_LJ3, method="first_order"
            ).dispersive_shift
        )
    )
    with pytest.raises(jax.errors.JaxRuntimeError, match="exactly zero"):
        np.asarray(run(p))


@pytest.mark.parametrize("p0", [3e-6, 1e-10])
def test_the_first_order_third_derivative_of_a_small_entry_is_zero(p0):
    # The first-order shift is linear in |p_mj| of one entry, so every higher
    # derivative in it vanishes; they come out as zero up to the product of the
    # tangents, with no division by the entry (the root of a small entry has
    # derivatives of order p**(-5/2)).
    p = _P3.copy()
    p[0, 0] = p0

    def chi(x):
        out = quantum.dressed_modes(
            _OMEGA3,
            jnp.asarray(p).at[0, 0].set(x),
            inductance=_LJ3,
            method="first_order",
        )
        return out.dispersive_shift[0, 1] / TWO_PI / 1e6  # MHz

    x = jnp.asarray(p0)
    first = float(jax.grad(chi)(x))
    assert first != 0
    third = jax.jacfwd(jax.jacfwd(jax.grad(chi)))(x)
    # Exactly zero by construction (|p| is differentiated as sign(p) dp); 1e-12
    # of the first derivative covers a platform whose product rule leaves a few eps.
    assert abs(float(third)) <= 1e-12 * abs(first)


@pytest.mark.parametrize("method", ["diagonalization", "first_order"])
def test_a_derivative_at_a_zero_entry_is_refused(method):
    p0 = _with_zero()

    def f(p):
        out = quantum.dressed_modes(
            _OMEGA3, p, inductance=_LJ3, levels=(8, 8, 5), method=method
        )
        return out.dispersive_shift[0, 1]

    with pytest.raises(gfem.NonDifferentiableError, match="mode 0 at junction 0"):
        jax.grad(f)(jnp.asarray(p0))
    with pytest.raises(gfem.NonDifferentiableError, match="infinite slope or a kink"):
        jax.jacfwd(f)(jnp.asarray(p0))
    with pytest.raises(jax.errors.JaxRuntimeError, match="NonDifferentiableError"):
        np.asarray(jax.jit(jax.grad(f))(jnp.asarray(p0)))


@pytest.mark.parametrize(
    ("method", "directions", "rel"),
    [
        # Inputs whose derivative of chi_01 is not zero: omega_0, omega_1,
        # omega_2 and the two inductances move the diagonalized shift; the
        # closed form -K_01 does not depend on omega_2, nor on the inductance of
        # junction 0, where mode 0 has no participation.
        ("diagonalization", (0, 1, 2, 9, 10), 3e-8),
        # The closed form is a product of the frequencies over the inductance:
        # the difference's truncation h^4 f5 / 30 is below 1e-13 at h = 3e-4 and
        # the rounding 1.5 eps |f| / h (|f| = 3 MHz) is 3e-12 of 3 MHz, 1e-12
        # of the derivative (measured 5e-13); 1e-10 leaves a factor of 100.
        ("first_order", (0, 1, 10), 1e-10),
    ],
)
def test_the_other_inputs_differentiate_at_a_zero_entry(method, directions, rel):
    # `participation` held fixed: omega and inductance have finite exact
    # derivatives there. Fourth-order differences at h = 3e-4, with two errors
    # that add:
    # - truncation h^4 f5 / 30, relative to the derivative: measured 9e-9 to
    #   1.2e-8 on omega_0, omega_1 and omega_2 (1.1e-6 and 1.2e-6 at
    #   h = 1e-3, the h^4 law holding between the two steps), 2e-10 and 2e-9 on
    #   the inductances; `rel` is 3e-8, 2.4 times the largest.
    # - round-off 1.5 delta / h, absolute. Each of the four levels in
    #   chi_01 = E_11 - E_10 - E_01 + E_00 carries the round-off of the
    #   junction cosines cos(x) - 1 + x^2 / 2, matrix entries of order one
    #   cancelling, times E_J: delta = 4 eps sum_j E_J,j (here in MHz) = 3.2e-11
    #   MHz, so 1.6e-7 MHz after the step. That is 3e-9 of the derivatives on
    #   omega_0 and omega_1 (50 MHz), 2e-8 on the inductance of junction 1
    #   (6.98 MHz) and 5e-6 on omega_2, which barely moves chi_01
    #   (0.033 MHz); measured errors are 4e-7 and 4e-7 MHz on the first two,
    #   1e-9 on the inductances, 4e-10 on omega_2, within the sum.
    f = _objective3(_OUTPUTS3["dispersive_shift"], p0=_with_zero(), method=method)
    x0 = jnp.asarray(_X3)
    grad = jax.grad(f)(x0)
    assert np.all(np.isfinite(grad[np.r_[:3, 9:11]]))
    h = 3e-4
    delta = 4 * EPS * float(np.sum(PHI_0**2 / _LJ3 / const.hbar)) / TWO_PI / 1e6
    for i in directions:
        assert float(grad[i]) != 0  # a direction that checks something
        fd = derivative(f, x0, np.eye(11)[i], h)
        assert abs(float(grad[i]) - fd) <= rel * abs(float(grad[i])) + 1.5 * delta / h


# --- the order of the modes --------------------------------------------------

_C_Q, _C_R, _C_G, _L_R = 100e-15, 400e-15, 4e-15, 1.37e-9
_TARGET = TWO_PI * 5.5e9


def _solve_like(l_j):
    """Two coupled oscillators' modes, nearest the target first, as a solve."""
    c = jnp.array([[_C_Q + _C_G, -_C_G], [-_C_G, _C_R + _C_G]])
    k = jnp.diag(jnp.stack([1 / l_j, jnp.asarray(1 / _L_R)]))
    lc = jnp.linalg.cholesky(c)
    a = jnp.linalg.solve(lc, jnp.linalg.solve(lc, k).T)
    w2, y = _eigh_rad2(a)
    v = jnp.linalg.solve(lc.T, y)
    omega = jnp.sqrt(w2)
    p = jnp.sign(v[0]) * (v[0] ** 2 / l_j) / w2
    order = jnp.argsort(jnp.abs(jax.lax.stop_gradient(omega) - _TARGET))
    return omega[order], p[order]


def _qubit_first(omega, p):
    """The mode of the largest junction participation first."""
    order = jnp.argsort(-jnp.abs(jax.lax.stop_gradient(p)))
    return omega[order], p[order]


def test_ordering_by_participation_keeps_the_qubit_first_past_a_crossing():
    l_j = 4.5e-9  # the qubit has crossed the readout: the solve returns it second
    omega, p = _solve_like(l_j)
    by_target = quantum.dressed_modes(omega, p, inductance=l_j)
    by_what = quantum.dressed_modes(*_qubit_first(omega, p), inductance=l_j)
    assert abs(_mhz(by_target.anharmonicity[0])) < 1  # the readout's
    assert abs(_mhz(by_what.anharmonicity[0])) > 100  # the qubit's


def test_the_gradient_through_the_reorder_is_exact():
    def chi(l_j):
        modes = quantum.dressed_modes(*_qubit_first(*_solve_like(l_j)), inductance=l_j)
        return modes.dispersive_shift[0, 1] / TWO_PI / 1e6

    for l_j in (8e-9, 4.5e-9):
        want = float(_fourth_order(chi, l_j, 1e-3 * l_j))
        # The order is a set of integers constant near l_j, so the gather adds
        # nothing: grad against a fourth-order difference at h = 1e-3 l_j, whose
        # truncation (h / scale)^4 / 30 is below 1e-9 for a variation scale of
        # l_j / 10, and whose round-off 1.5 eps |H| / (h |chi|) is 4e-9. The
        # measured agreement is 1.1e-8 (second-order differences at h = 1e-5 l_j);
        # 1e-6 leaves a margin for the platforms' libm.
        assert float(jax.grad(chi)(l_j)) == pytest.approx(want, rel=1e-6)
        assert float(jax.jit(jax.grad(chi))(l_j)) == pytest.approx(want, rel=1e-6)


def _fourth_order(f, x, h):
    s = [float(f(x + k * h)) for k in (-2, -1, 1, 2)]
    return (8 * (s[2] - s[1]) - (s[3] - s[0])) / (12 * h)


# --- second derivatives near a degeneracy -------------------------------------

#: The crossing ``E(2_q) = E(1_r)`` of a transmon (6.0769 GHz, zero-point flux
#: 0.2795) and a readout, found by bisection on the readout frequency (GHz),
#: opposite parity: no coupling in exact arithmetic. The readout sits 1e-7 GHz
#: above the crossing: a gap of 6e2 rad/s (the bisection's own gap, 6.4e-4 rad/s,
#: is set by rounding, 2.3 eps of the largest level), well inside the refusal
#: threshold yet 1e6 times above rounding.
_CROSSING_GHZ = 11.970079415358 + 1e-7
_EJ_RAD = TWO_PI * 20e9  # E_J / hbar of a 20 GHz junction


def _crossing_inputs():
    phi = np.array([0.2795, 0.0212])
    omega = TWO_PI * 1e9 * np.array([6.0769, _CROSSING_GHZ])
    return omega, 2 * _EJ_RAD * phi**2 / omega, PHI_0**2 / (const.hbar * _EJ_RAD)


def test_a_second_derivative_at_a_level_crossing_is_refused():
    omega, p, lj = _crossing_inputs()

    def alpha(w):
        out = quantum.dressed_modes(w, p, inductance=lj, levels=12)
        return out.anharmonicity[0]

    w = jnp.asarray(omega)
    # The gradient is finite (and the label check passes).
    assert np.all(np.isfinite(jax.grad(alpha)(w)))
    # The threshold is sqrt(eps) of the largest level, 1.85e4 rad/s; the levels
    # are 6e2 rad/s apart, a factor 30 inside it.
    for hess in (jax.hessian(alpha), jax.jit(jax.hessian(alpha))):
        with pytest.raises(
            jax.errors.JaxRuntimeError, match="no second derivative here"
        ):
            hess(w)
    # First order differentiates there to any order.
    first = lambda w: quantum.dressed_modes(  # noqa: E731
        w, p, inductance=lj, levels=12, method="first_order"
    ).anharmonicity[0]
    assert np.all(np.isfinite(jax.hessian(first)(w)))


def test_a_repeat_among_unused_levels_does_not_enter_the_second_derivative():
    # H(t) = diag(e) + t0 A + t1 B + t0 t1 C, with the eigenvalue 5 twice among
    # the levels that are not used (the used ones are 0, 1 and 2.5): the second
    # derivative divides by the gaps of the used levels only, so it is finite,
    # where differentiating the eigendecomposition gives NaN.
    rng = np.random.default_rng(5)
    a, b, c = (jnp.asarray((m + m.T) / 2) for m in rng.standard_normal((3, 12, 12)))
    e = jnp.array([0, 1, 2.5, 5, 5, 7, 8, 9.5, 11, 12, 13.5, 15.0])
    k = jnp.arange(3)
    names = ("level 0", "level 1", "level 2")

    def levels(t):
        pot = jnp.diag(e) + t[0] * a + t[1] * b + t[0] * t[1] * c
        vals, vecs = jnp.linalg.eigh(jax.lax.stop_gradient(pot))
        gap = (vals[k][:, None] - vals[None, :]).at[k, k].set(jnp.inf)
        return quantum._dressing(
            names,
            jnp.zeros(1),
            pot,
            vecs[:, k],
            jnp.zeros((3, 12, 1)),
            vecs,
            gap,
            jnp.max(jnp.abs(vals)),
        )

    t0 = jnp.zeros(2)
    assert np.linalg.eigvalsh(np.asarray(jnp.diag(e)))[3] == 5.0  # exactly repeated
    # The gradient's round-off is a few eps of the level scale 15 over gaps of 1
    # or more: delta = 1e-15. The truncation falls as u**6 (measured 2e-11 at
    # u = 3e-3 and 3.6e-9 at 7e-3, a seventh-derivative constant of 3e4), and the
    # rounding 1.65 delta / u is 5e-13 at u = 3e-3. 1e-9 leaves a factor of 40
    # over the measured 2.2e-11.
    u, rel = 3e-3, 1e-9
    want = _fd_hessian(jax.jit(jax.jacrev(levels)), t0, np.full(2, u))
    for compose in _COMPOSITIONS.values():
        _assert_hessian(compose(levels)(t0), want, rel, np.ones(2))
