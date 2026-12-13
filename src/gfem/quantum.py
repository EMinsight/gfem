r"""Dressed modes of one or several junctions on the solved linear modes.

One or several junctions, each of linear inductance :math:`L_J`, turn the
linear modes of an eigenmode solve into the dressed modes of a superconducting
circuit. From the modes' angular frequencies :math:`\omega_m` and their signed
junction participation :math:`p_m` (`gfem.EigenmodeResult.participation` of the
junction's `LumpedPort`; one column per junction for several), `dressed_modes`
returns the dressed frequencies, Lamb shifts, anharmonicities and dispersive
shifts::

    modes = gfem.solve(model, gfem.Eigenmode(target=5e9, n_modes=2))
    dressed = gfem.quantum.dressed_modes(
        modes.omega, modes.participation["junction"], inductance=L_J
    )
    chi = dressed.dispersive_shift[0, 1]  # rad/s

Every output is a signed angular frequency in rad/s, a difference of
transition frequencies (see the "Quantum metrics" section of
`gfem.conventions`).
"""

from __future__ import annotations

import dataclasses
import functools
import math
from collections.abc import Sequence
from typing import Any, Literal, NamedTuple, get_args

import jax
import jax.numpy as jnp
import numpy as np
import scipy.constants as const
from jax.custom_derivatives import SymbolicZero
from jax.extend.core import Primitive
from jax.interpreters import ad, batching, mlir
from jax.typing import ArrayLike

from gfem._checks import is_traced
from gfem._pytree import register_fields
from gfem.errors import ModeLabelError, NonDifferentiableError

__all__ = ["MAX_DIMENSION", "DressedModes", "Method", "dressed_modes"]

#: The largest Hilbert-space dimension, the product of ``levels`` over the
#: modes, that `dressed_modes` diagonalizes.
MAX_DIMENSION = 2000

#: How `dressed_modes` computes the levels: ``"diagonalization"`` of the
#: junction cosine in a truncated Fock basis, or the ``"first_order"`` closed
#: forms.
Method = Literal["diagonalization", "first_order"]

#: The reduced flux quantum ``hbar / (2 e)``, Wb.
_PHI_0 = const.hbar / (2 * const.e)

#: A second derivative is refused when a used level lies within this fraction of
#: the largest level magnitude of another level: the eigenvector perturbation's
#: rounding is about ``eps * scale / gap``, so at the threshold the Hessian keeps
#: about ``sqrt(eps)`` relative accuracy, that of the first derivative.
_GAP_TOLERANCE = math.sqrt(np.finfo(np.float64).eps)

_THIRD_ORDER = (
    "gfem.quantum.dressed_modes is differentiable to second order only: its "
    "second derivative uses first-order eigenvector perturbation. Use "
    "method='first_order', which differentiates to any order."
)

_NEAR_DEGENERATE = (
    "gfem.quantum.dressed_modes has no second derivative here: the level "
    "labelled {state} lies {gap:.3g} rad/s from another level, within "
    "{tol:.3g} rad/s (the square root of machine precision times the largest "
    "level), and its second derivative divides by that gap. First derivatives "
    "are unaffected. Move the levels apart, or use method='first_order', which "
    "differentiates to any order."
)

_ZERO_ENTRY = (
    "gfem.quantum.dressed_modes: the participation of mode {m} at junction {j} is "
    "exactly zero; the dressed modes have no derivative with respect to it (its "
    "zero-point flux has an infinite slope or a kink there). Differentiate with "
    "respect to the other inputs only, or leave the junction or mode out where it "
    "is decoupled."
)

_OVERLAP = (
    "DressedModes.overlap has no derivative: it is the largest overlap of a dressed "
    "level with a Fock state, read for its value (how close the modes are to "
    "hybridizing), not differentiated. Wrap it in jax.lax.stop_gradient to use it "
    "in a differentiated function."
)


@dataclasses.dataclass(frozen=True, eq=False)
class DressedModes:
    """The dressed modes of the junctions on the solved linear modes.

    Every array is in the input mode order, in rad/s, and is a difference of
    the levels :math:`E` of the junction Hamiltonian (:math:`E(0)` the ground
    state, :math:`E(1_m)` one photon in mode :math:`m`).

    Attributes:
        omega: ``(n,)`` dressed transition frequency :math:`E(1_m) - E(0)`.
        lamb_shift: ``(n,)`` ``omega`` minus the real part of the input
            ``omega``; negative for a transmon.
        anharmonicity: ``(n,)`` :math:`E(2_m) - 2 E(1_m) + E(0)`, the second
            transition frequency minus the first; negative for a transmon.
        dispersive_shift: ``(n, n)`` symmetric,
            :math:`E(1_m 1_n) - E(1_m) - E(1_n) + E(0)`: the full shift of
            mode :math:`n`'s frequency per photon in mode :math:`m`. Its diagonal is
            ``anharmonicity``.
        overlap: The smallest overlap, in (1/2, 1], of a used level (the
            ground state, ``1_m``, ``2_m``, ``1_m 1_n``) with the Fock state
            it is labelled by; ``None`` for ``method="first_order"``. It has
            no derivative: a gradient through it raises
            `gfem.NonDifferentiableError`.
    """

    omega: jax.Array
    lamb_shift: jax.Array
    anharmonicity: jax.Array
    dispersive_shift: jax.Array
    overlap: jax.Array | None = None


register_fields(
    DressedModes,
    ("omega", "lamb_shift", "anharmonicity", "dispersive_shift", "overlap"),
)


def dressed_modes(
    omega: ArrayLike,
    participation: ArrayLike,
    *,
    inductance: ArrayLike,
    levels: int | Sequence[int] = 12,
    method: Method = "diagonalization",
) -> DressedModes:
    r"""The dressed modes of one or several junctions on the given linear modes.

    The model is one cosine potential per junction, with
    :math:`E_{J,j} = (\hbar / 2e)^2 / L_{J,j}`, on top of the solved linear
    modes; the Hamiltonian, the output definitions and their signs are in
    `gfem.conventions`, under "Quantum metrics". It is built on ``levels`` Fock
    states per mode, with one exact cosine (not a Taylor series) per junction.
    Each level used is labelled by its largest overlap with a bare Fock state.

    The participation of mode :math:`m` in junction :math:`j` enters through the
    zero-point flux
    :math:`\varphi_{mj} = \mathrm{sign}(p_{mj}) \sqrt{|p_{mj}|}
    \sqrt{\hbar \omega_m / (2 E_{J,j})}`. Flipping the signs of a whole row (a
    mode's parity) or of a whole column (the cosine is even) changes no output.
    The signs of the entries of one row relative to each other are physical:
    with one junction there is one column and they cancel, with several
    they do not, so pass `gfem.EigenmodeResult.participation` of each junction's
    port as it is. ``method="first_order"`` ignores the signs.

    ``method="first_order"`` returns the closed forms instead, with
    :math:`K_{mn} = \sum_j \hbar \omega_m \omega_n |p_{mj} p_{nj}| /
    (4 E_{J,j})`: ``dispersive_shift`` :math:`= -K` off the diagonal,
    ``anharmonicity`` :math:`= -K_{mm} / 2`, ``lamb_shift``
    :math:`= -\frac{1}{2} \sum_n K_{mn}`, ``omega``
    :math:`= \mathrm{Re}\,\omega +` ``lamb_shift``. It is for
    comparison with published first-order numbers: it overestimates or
    underestimates the dispersive shift by about :math:`3 \alpha / \Delta` (with
    one junction, a qubit and a resonator: 1.5 to 1.9 times at ordinary
    detunings, never changing its sign; two coupled transmons give
    :math:`-3.185` MHz at first order against :math:`-3.678` MHz
    diagonalized, a ratio of 0.87).

    Validity:

    - The model is the junctions' cosines on the solved linear modes. It has
      no charge dispersion: it is for the transmon regime.
    - It uses :math:`\mathrm{Re}\,\omega` only, so it is meaningful for
      :math:`Q \gg 1`. For a lossy mode the signs are those of the real part
      of the port voltages, meaningful while each junction's voltage is close
      to in phase or in antiphase with the others, which holds for
      :math:`Q \gg 1`.
    - Modes not passed in (not solved, or not selected) contribute no Lamb
      shift and no dispersive shift.
    - The solve's qubit frequency is the linearized one: the dressed
      frequency is lower by about :math:`|\alpha|`.
    - Labels need an overlap above 1/2 (`gfem.ModeLabelError` otherwise).
    - ``inductance`` must be the value the solve used; pass the same traced
      value to the `gfem.LumpedPort` to get the derivative through the
      solve. gfem cannot detect two different values passed to the two
      places.
    - A square ``participation`` passed transposed (one row per junction)
      cannot be detected: each column is one junction's participation of
      every mode.
    - The solve returns modes by distance to `gfem.Eigenmode.target`; order
      them by what they are, for example by junction participation, before
      reading an index. The output follows the input mode order.

    Differentiation: first and second derivatives with respect to ``omega``,
    ``participation`` and ``inductance`` are exact, in every composition of
    forward and reverse mode (`jax.grad`, `jax.jvp`, `jax.hessian`,
    `jax.jacfwd`, `jax.jacrev`), under `jax.jit` and `jax.vmap`; ``levels`` and
    ``method`` are static. A second derivative of ``method="diagonalization"``
    raises `gfem.NonDifferentiableError` (as ``jax.errors.JaxRuntimeError``
    under a transformation) when a used level lies within
    :math:`\sqrt{\epsilon}\,\max_i |E_i|` of another level, :math:`\epsilon`
    the machine precision: it divides by that gap, and first derivatives are
    unaffected. A third derivative raises at trace time.
    ``method="first_order"`` differentiates to any order. A derivative with
    respect to ``participation`` while it holds an exact zero entry raises
    `gfem.NonDifferentiableError` in both methods: the zero-point flux has an
    infinite slope or a kink there (differentiate with respect to the other
    inputs, which stay finite, or leave the junction out). A reverse-mode
    gradient through ``overlap`` raises `gfem.NonDifferentiableError`; its
    forward-mode tangent is NaN.

    Args:
        omega: ``(n,)`` angular frequencies of the linear modes, rad/s;
            complex values are accepted and their real part is used.
        participation: ``(n,)`` signed participation of each mode in one
            junction, as ``EigenmodeResult.participation[port]``; or
            ``(n, n_junctions)``, row :math:`m` the mode :math:`m`, column
            :math:`j` the junction :math:`j`, each column such a vector, for
            example ``jnp.stack([modes.participation[j] for j in ports],
            axis=1)``. An entry may be zero (a mode that does not touch that
            junction); a row zero at every junction may not (leave the mode
            out). Each row's :math:`\sum_j |p_{mj}|` is at most 1.
        inductance: The junctions' linear inductance, H: the values given to
            their `gfem.LumpedPort`; a number for a 1-D ``participation``,
            else ``(n_junctions,)``, one per column.
        levels: Fock levels per mode, one int for all modes or one per
            mode, each at least 3.
        method: ``"diagonalization"`` or ``"first_order"``.

    Returns:
        The dressed modes, in the input mode order.

    Raises:
        ValueError: ``omega`` is not 1-D, or ``participation`` is not
            ``(n,)`` or ``(n, n_junctions)`` with ``n_junctions >= 1``; their
            ``n`` differ; ``inductance`` is not one number for a 1-D
            ``participation`` or ``(n_junctions,)`` for a 2-D one; a
            ``levels`` entry is below 3 or a ``levels`` sequence has the
            wrong length; the product of ``levels`` exceeds
            `MAX_DIMENSION`; ``method`` is unknown. For concrete inputs also:
            a non-finite value, :math:`\mathrm{Re}\,\omega \le 0`,
            ``inductance <= 0``, a participation of magnitude above 1 or a
            row sum of magnitudes above 1 (to 1e-12), a row exactly zero at
            every junction (traced, it is refused by the host check below).
        gfem.NonDifferentiableError: A derivative with respect to
            ``participation`` that holds an exact zero entry (traced, it
            arrives as ``jax.errors.JaxRuntimeError``); a second derivative
            when a used level lies within :math:`\sqrt{\epsilon}\max_i |E_i|`
            of another level (the same); a third derivative.
        gfem.ModeLabelError: A used level's largest overlap with a Fock
            state is 1/2 or less. Under a JAX transformation it arrives, like
            a traced zero row's `ValueError`, as
            ``jax.errors.JaxRuntimeError`` with the class name and message.
    """
    if method not in get_args(Method):
        raise ValueError(f"method must be one of {get_args(Method)}, got {method!r}.")
    n = _check_shapes(omega, participation, inductance)
    dims = _dims(levels, n)
    if method == "diagonalization" and math.prod(dims) > MAX_DIMENSION:
        raise ValueError(
            f"dressed_modes: the Hilbert space of {n} modes at levels {dims} has "
            f"dimension {math.prod(dims)}, above gfem.quantum.MAX_DIMENSION = "
            f"{MAX_DIMENSION}; select fewer modes or lower levels."
        )
    traced = is_traced((omega, participation, inductance))
    if not traced:
        _check_values(omega, participation, inductance)
    w = jnp.real(jnp.asarray(omega))
    p = jnp.asarray(participation).reshape(n, -1)  # (n_modes, n_junctions)
    ej = _PHI_0**2 / jnp.asarray(inductance).reshape(-1) / const.hbar  # rad/s
    # sign(p) sqrt|p|, whose derivative at an exact zero is refused: outside the
    # jitted levels, so that an eager derivative raises directly.
    if method == "first_order":
        # Only |p| enters, a product of it with the frequencies: no root, so
        # that its higher derivatives stay exact for a small entry.
        return _first_order(w, jnp.abs(_guarded(p)), ej, traced)
    return _diagonalized(w, _signed_root(p), ej, dims, traced)


# --- argument checks ---------------------------------------------------------


def _check_shapes(
    omega: ArrayLike, participation: ArrayLike, inductance: ArrayLike
) -> int:
    p_shape, w_shape, l_shape = (
        np.shape(participation),
        np.shape(omega),
        np.shape(inductance),
    )
    if len(p_shape) not in (1, 2):
        raise ValueError(
            "participation must be 1-D (one junction) or 2-D (n_modes, "
            f"n_junctions), got shape {p_shape}."
        )
    if len(p_shape) == 2 and p_shape[1] == 0:
        raise ValueError(
            f"participation has no junction column, got shape {p_shape}; leave the "
            "call out or give one column per junction."
        )
    if len(w_shape) != 1 or w_shape[0] == 0 or w_shape[0] != p_shape[0]:
        raise ValueError(
            "omega (n,) and participation ((n,) or (n, n_junctions)) must have the "
            "same nonzero length n (one row per mode), got shapes "
            f"{w_shape} and {p_shape}."
        )
    if l_shape != p_shape[1:]:
        what = (
            "one number (H)"
            if len(p_shape) == 1
            else "one inductance per junction, the columns of participation"
        )
        raise ValueError(
            f"inductance must be {what}: shape {p_shape[1:]} for participation of "
            f"shape {p_shape}, got shape {l_shape}."
        )
    return w_shape[0]


def _dims(levels: int | Sequence[int], n: int) -> tuple[int, ...]:
    dims = (levels,) * n if isinstance(levels, int | np.integer) else tuple(levels)
    if len(dims) != n:
        raise ValueError(
            f"levels must be one int or one int per mode ({n}), got {levels!r}."
        )
    if any(not isinstance(d, int | np.integer) or d < 3 for d in dims):
        raise ValueError(
            "every levels entry must be an int of at least 3 (a two-photon state "
            f"must exist), got {levels!r}."
        )
    return tuple(int(d) for d in dims)


def _check_values(
    omega: ArrayLike, participation: ArrayLike, inductance: ArrayLike
) -> None:
    w, p, lj = np.asarray(omega), np.asarray(participation), np.asarray(inductance)
    if not np.all(np.isfinite(w)) or np.any(np.real(w) <= 0):
        raise ValueError(f"omega must be finite with a positive real part, got {w!r}.")
    if (
        not np.isrealobj(p)
        or not np.all(np.isfinite(p))
        or np.any(np.abs(p) > 1 + 1e-12)
    ):
        raise ValueError(
            "participation must be finite real values in [-1, 1] (to 1e-12), "
            f"got {p!r}."
        )
    if not np.isrealobj(lj) or not np.all(np.isfinite(lj)) or np.any(lj <= 0):
        raise ValueError(
            f"inductance must be finite numbers > 0 (H), one per junction, got {lj!r}."
        )
    rows = np.abs(p.reshape(p.shape[0], -1)).sum(axis=1)
    if np.any(rows > 1 + 1e-12):
        raise ValueError(
            "the sum of |participation| over the junctions of each mode must be "
            f"at most 1 (to 1e-12), got {rows!r}: a junction's share of a mode's "
            "inductive energy cannot exceed it in total. Is a port given twice?"
        )
    _check_rows(p.reshape(p.shape[0], -1))


def _check_rows(p: np.ndarray) -> None:
    """Refuse a mode (row) whose participation is exactly zero at every junction."""
    zero = np.flatnonzero(~np.any(p != 0, axis=1))
    if zero.size:
        raise ValueError(
            f"participation of mode {int(zero[0])} is exactly zero at every "
            "junction: it contributes nothing. Leave the mode out (it does not "
            "couple to any junction)."
        )


def _check_entries(p: np.ndarray) -> None:
    """Refuse a derivative while an entry is exactly zero.

    A mode (row) that is zero at every junction is the caller's mistake, not a
    kink, and is reported as such first.
    """
    _check_rows(p)
    zero = np.argwhere(p == 0)
    if zero.size:
        m, j = (int(i) for i in zero[0])
        raise NonDifferentiableError(_ZERO_ENTRY.format(m=m, j=j))


# --- the zero-point flux's root ----------------------------------------------


@jax.custom_jvp
def _signed_root(p: jax.Array) -> jax.Array:
    """``sign(p) sqrt|p|``, the zero-point flux's participation factor."""
    return jnp.sign(p) * jnp.sqrt(jnp.abs(p))


@_signed_root.defjvp
def _signed_root_jvp(primals, tangents):
    (p,), (dp,) = primals, tangents
    # The slope 1 / (2 sqrt|p|) is infinite at an exact zero, where JAX's own
    # rule gives NaN for the root and a silently one-sided 1 for |p|: refuse.
    guard = _entry_guard(p)
    return _signed_root(p), dp * (1 / (2 * jnp.sqrt(jnp.abs(p))) + guard)


def _entry_guard(p: jax.Array) -> jax.Array | float:
    """A zero that refuses, on the host, a derivative at an exactly zero entry.

    It is added to a slope, so that neither jit nor the transpose of reverse
    mode can drop it.
    """
    if is_traced(p):
        return _host_check(jax.lax.stop_gradient(p), kind="entries")
    _check_entries(np.asarray(p))
    return 0.0


@jax.custom_jvp
def _guarded(p: jax.Array) -> jax.Array:
    """``p`` itself, whose derivative is refused at an exactly zero entry."""
    return p


@_guarded.defjvp
def _guarded_jvp(primals, tangents):
    (p,), (dp,) = primals, tangents
    return p, dp * (1 + _entry_guard(p))


# --- first order -------------------------------------------------------------


def _first_order(
    w: jax.Array, absp: jax.Array, ej: jax.Array, traced: bool
) -> DressedModes:
    if traced:  # a traced zero row is refused on the host
        w = w + _host_check(jax.lax.stop_gradient(absp), kind="rows")
    a = w[:, None] * absp  # omega_m |p_mj|
    k = (a / (4 * ej)) @ a.T
    alpha = -jnp.diagonal(k) / 2
    chi = -k + jnp.diag(jnp.diagonal(k) + alpha)
    lamb = -jnp.sum(k, axis=1) / 2
    return DressedModes(
        omega=w + lamb,
        lamb_shift=lamb,
        anharmonicity=alpha,
        dispersive_shift=chi,
        overlap=None,
    )


# --- diagonalization ---------------------------------------------------------


@functools.cache
def _operators(dims: tuple[int, ...]) -> tuple[np.ndarray, np.ndarray, list]:
    """Constants of the Fock basis: occupations, embedded ``a + a†``, eigensystems."""
    occupation = np.array(list(np.ndindex(*dims)), dtype=float)  # (dim, n), row-major
    xs, eig = [], []
    for m, d in enumerate(dims):
        a = np.diag(np.sqrt(np.arange(1.0, d)), 1)
        x = a + a.T
        eig.append(np.linalg.eigh(x))
        out = np.eye(1)
        for k, dk in enumerate(dims):
            out = np.kron(out, x if k == m else np.eye(dk))
        xs.append(out)
    return occupation, np.stack(xs), eig


def _cosine(phi: jax.Array, dims: tuple[int, ...]) -> jax.Array:
    """``cos(x) - 1 + x^2 / 2`` of ``x = sum_m phi_m X_m``, analytic in ``phi``.

    ``cos(x) = Re kron_m exp(i phi_m X_m)`` with each ``exp`` from the
    constant eigendecomposition of the truncated ``X_m = a + a†``: no
    `jnp.linalg.eigh` of a traced matrix, whose derivative is NaN when two
    modes have equal or zero ``phi``.
    """
    _, xs, eig = _operators(dims)
    u = jnp.ones((1, 1), dtype=complex)
    for m, (xi, um) in enumerate(eig):
        u = jnp.kron(u, (um * jnp.exp(1j * phi[m] * xi)) @ um.T)
    x = jnp.einsum("m,mij->ij", phi, xs)
    return jnp.real(u) - jnp.eye(u.shape[0]) + x @ x / 2


@jax.custom_jvp
def _second_order_only(h: jax.Array) -> jax.Array:
    """Zero; its derivative is the refusal of a third differentiation."""
    return jnp.zeros((), h.dtype)


@_second_order_only.defjvp
def _second_order_only_jvp(primals, tangents):  # noqa: ARG001
    raise NonDifferentiableError(_THIRD_ORDER)


def _dense(t: Any, like: jax.Array) -> jax.Array:
    """A tangent as an array: a symbolic zero becomes zeros."""
    return jnp.zeros_like(like) if isinstance(t, SymbolicZero) else t


def _tangent_h_v(
    steps: jax.Array, dw: jax.Array, dpot: jax.Array, v: jax.Array
) -> jax.Array:
    """``(dH) v_r`` for each used column, shape ``(dim, n_used)``.

    ``dH = diag(occupation @ dw) + dpot``, up to a multiple of ``v_r``: the bare
    part uses ``steps`` so that the bare energy of the level drops out, which
    first-order perturbation projects away anyway.
    """
    return jnp.einsum("rin,n,ir->ir", steps, dw, v) + dpot @ v


def _inverse_gaps(
    names: tuple[str, ...], gap: jax.Array, scale: jax.Array
) -> jax.Array:
    """``1 / gap`` for the second derivative, zero at a level's own index.

    The host first refuses a gap within ``sqrt(eps) * scale``.

    The check returns the inverse gaps themselves, not a zero to add: a zero
    that nothing consumes is removed by ``jit`` in some compositions of reverse
    and forward mode, which would skip the refusal.
    """

    def host(g, s):
        g, s = np.asarray(g), float(np.asarray(s))
        tol = _GAP_TOLERANCE * s
        a = np.abs(g)
        if np.any(a <= tol):
            r, _ = np.unravel_index(int(np.argmin(a)), a.shape)
            raise NonDifferentiableError(
                _NEAR_DEGENERATE.format(
                    state=names[int(r)], gap=float(np.min(a)), tol=tol
                )
            )
        with np.errstate(divide="ignore"):
            return np.where(np.isinf(g), 0.0, 1.0 / np.where(a > 0, g, 1.0))

    return jax.pure_callback(
        host,
        jax.ShapeDtypeStruct(gap.shape, gap.dtype),
        gap,
        scale,
        vmap_method="sequential",
    )


@functools.partial(jax.custom_jvp, nondiff_argnums=(0,))
def _evec(  # noqa: PLR0917 (a custom_jvp function takes its arrays positionally)
    names: tuple[str, ...],  # noqa: ARG001
    w: jax.Array,  # noqa: ARG001
    pot: jax.Array,  # noqa: ARG001
    v: jax.Array,
    steps: jax.Array,  # noqa: ARG001
    vecs: jax.Array,  # noqa: ARG001
    gap: jax.Array,  # noqa: ARG001
    scale: jax.Array,  # noqa: ARG001
) -> jax.Array:
    r"""The used eigenvectors ``v``, as a function of ``(w, pot)``.

    It exists for the second derivative only.

    It is the identity, so values and first derivatives never see it. Its own
    derivative is first-order perturbation theory on the used columns,

    .. math:: \mathrm{d}v_r = \sum_{s \ne r} v_s
        \frac{v_s^\top\,\mathrm{d}H\,v_r}{E_r - E_s},

    with the gaps of the *used* level ``r`` only, so that degeneracies among
    unused levels divide nothing. It is read inside the first-derivative rule of
    `_dressing`, where its inputs are primals: they are known when the rule is
    linearized, so the rule survives every composition of forward and reverse
    mode.
    """
    return v


def _evec_jvp(names, primals, tangents):
    w, pot, v, steps, vecs, gap, scale = primals
    dw, dpot = _dense(tangents[0], w), _dense(tangents[1], pot)
    inv = _inverse_gaps(names, gap, scale)  # (n_used, dim), 0 at the level itself
    coupling = (vecs.T @ _tangent_h_v(steps, dw, dpot, v)) * inv.T  # (dim, n_used)
    # Its own primals are differentiated at third order, where it raises.
    guard = _second_order_only(w) + _second_order_only(pot)
    return v, vecs @ coupling + guard


_evec.defjvp(_evec_jvp, symbolic_zeros=True)


@functools.partial(jax.custom_jvp, nondiff_argnums=(0,))
def _dressing(  # noqa: PLR0917 (a custom_jvp function takes its arrays positionally)
    names: tuple[str, ...],  # noqa: ARG001
    w: jax.Array,
    pot: jax.Array,
    v: jax.Array,
    steps: jax.Array,
    vecs: jax.Array,  # noqa: ARG001
    gap: jax.Array,  # noqa: ARG001
    scale: jax.Array,  # noqa: ARG001
) -> jax.Array:
    """Each used level minus its bare energy: a Rayleigh quotient on fixed ``v``.

    ``H = diag(occupation @ w) + pot``. Column ``r`` of the fixed eigenvectors
    ``v`` is the level labelled by Fock state ``s_r``, and ``steps[r, i] =
    occupation_i - occupation(s_r)``, so ``v_r^T H v_r / v_r^T v_r`` minus the
    bare energy of ``s_r`` is computed without subtracting large numbers.
    ``vecs`` (all eigenvectors), ``gap`` (``E_r - E_s``, infinite at a used
    level's own index) and ``scale`` (the largest level magnitude) only enter a
    second derivative; ``names`` labels the used levels in its refusal.
    """
    weight = v.T**2  # (n_used, dim)
    bare = jnp.einsum("rin,n,ri->r", steps, w, weight)
    return (bare + jnp.einsum("ir,ij,jr->r", v, pot, v)) / jnp.sum(weight, axis=1)


def _dressing_jvp(names, primals, tangents):
    w, pot, v, steps, vecs, gap, scale = primals
    dw, dpot = _dense(tangents[0], w), _dense(tangents[1], pot)
    # Hellmann-Feynman: the exact first derivative, with no 1 / (E_i - E_j). The
    # bare energy's own derivative is dw . occupation(s_r), added by the caller.
    # The eigenvectors are read through `_evec`: constants at first order, and
    # carrying their first-order change when this rule is itself differentiated.
    ve = _evec(names, w, pot, v, steps, vecs, gap, scale)
    weight = ve.T**2
    bare = jnp.einsum("rin,n,ri->r", steps, dw, weight)
    tangent = (bare + jnp.einsum("ir,ij,jr->r", ve, dpot, ve)) / jnp.sum(weight, axis=1)
    return _dressing(names, w, pot, v, steps, vecs, gap, scale), tangent


_dressing.defjvp(_dressing_jvp, symbolic_zeros=True)


# A linear map that evaluates to NaN and whose transpose raises on a nonzero
# cotangent: the tangent of `overlap`. Reverse mode then raises exactly when a
# gradient flows through `overlap`, and leaves every other output alone.
_overlap_tangent_p = Primitive("gfem_overlap_tangent")
_overlap_tangent_p.def_impl(lambda t: jnp.full_like(t, jnp.nan))
_overlap_tangent_p.def_abstract_eval(lambda t: t)


def _overlap_tangent_transpose(ct, t):
    if type(ct) is ad.Zero:
        return [ad.Zero(t.aval)]
    raise NonDifferentiableError(_OVERLAP)


def _overlap_tangent_jvp(primals, tangents):
    (t,), (dt,) = primals, tangents
    out = _overlap_tangent_p.bind(t)
    if type(dt) is ad.Zero:
        return out, ad.Zero.from_primal_value(out)
    return out, _overlap_tangent_p.bind(dt)


ad.primitive_transposes[_overlap_tangent_p] = _overlap_tangent_transpose
ad.primitive_jvps[_overlap_tangent_p] = _overlap_tangent_jvp
batching.primitive_batchers[_overlap_tangent_p] = lambda args, dims: (
    _overlap_tangent_p.bind(*args),
    dims[0],
)
mlir.register_lowering(
    _overlap_tangent_p,
    mlir.lower_fun(lambda t: t * jnp.nan, multiple_results=False),
)


@jax.custom_jvp
def _no_derivative(value: jax.Array, depends_on: jax.Array) -> jax.Array:  # noqa: ARG001
    """``value``, whose derivative with respect to ``depends_on`` is refused."""
    return value


@_no_derivative.defjvp
def _no_derivative_jvp(primals, tangents):
    value, _ = primals
    _, dt = tangents
    return value, _overlap_tangent_p.bind(jnp.zeros_like(value) + jnp.sum(dt))


def _labels(dims: tuple[int, ...]) -> tuple[list[tuple[int, ...]], dict[str, Any]]:
    """The Fock states used and where each output reads them."""
    n = len(dims)
    states: list[tuple[int, ...]] = [(0,) * n]

    def at(occ: tuple[int, ...]) -> int:
        if occ not in states:
            states.append(occ)
        return states.index(occ)

    one = [at(tuple(int(k == m) for k in range(n))) for m in range(n)]
    two = [at(tuple(2 * int(k == m) for k in range(n))) for m in range(n)]
    pair = {
        (m, q): at(tuple(int(k in (m, q)) for k in range(n)))
        for m in range(n)
        for q in range(m + 1, n)
    }
    return states, {"one": one, "two": two, "pair": pair}


class _LabelCheck(NamedTuple):
    """What the label check needs from one diagonalization, in check order."""

    bare: jax.Array  # bare energy of every Fock state, rad/s
    best: jax.Array  # largest overlap of each used level with a Fock state
    rows: jax.Array  # the Fock state each used level is labelled by
    rival: jax.Array  # the other Fock state that level holds most of
    p: jax.Array  # the zero-point flux roots, for the zero-row check


def _diagonalized(
    w: jax.Array, root: jax.Array, ej: jax.Array, dims: tuple[int, ...], traced: bool
) -> DressedModes:
    # One compiled function per (dims, traced): eager calls compile once.
    modes, check = _levels(w, root, ej, dims=dims, host=traced)
    if not traced:
        _check_labels(*(np.asarray(c) for c in check), dims=dims)
    return modes


@functools.partial(jax.jit, static_argnames=("dims", "host"))
def _levels(
    w: jax.Array, root: jax.Array, ej: jax.Array, *, dims: tuple[int, ...], host: bool
) -> tuple[DressedModes, _LabelCheck]:
    occupation, _, _ = _operators(dims)
    # Zero-point flux of mode m at junction j; the root is split from the square
    # root of omega / 2 E_J so that a zero entry leaves d/domega and d/dL finite.
    phi = root * jnp.sqrt(w[:, None] / (2 * ej[None, :]))
    pot = -sum(ej[j] * _cosine(phi[:, j], dims) for j in range(phi.shape[1]))
    h = jnp.diag(jnp.asarray(occupation) @ w) + pot
    states, where = _labels(dims)
    rows = np.array([np.ravel_multi_index(s, dims) for s in states])
    vals, v = jnp.linalg.eigh(jax.lax.stop_gradient(h))
    weight = v[rows] ** 2  # (n_used, dim): overlap of each eigenvector with each state
    k = jnp.argmax(weight, axis=1)
    best = jnp.take_along_axis(weight, k[:, None], axis=1)[:, 0]
    # The other Fock state that the labelled eigenvector holds most of.
    rival = jnp.argmax(
        v[:, k].T ** 2 - 2.0 * (jnp.arange(v.shape[0]) == rows[:, None]), 1
    )
    bare = jax.lax.stop_gradient(jnp.asarray(occupation) @ w)
    check = _LabelCheck(
        bare, best, jnp.asarray(rows), rival, jax.lax.stop_gradient(root)
    )
    # Under a transformation the labels are checked on the host; the check's
    # zero is added to every level so that jit cannot drop it.
    zero = _host_check(*check, dims=dims) if host else jnp.zeros(())
    steps = occupation[None, :, :] - occupation[rows][:, None, :]
    # Levels minus their bare energies; the bare energies cancel exactly in every
    # output (one_m = w_m + d(1_m) - d(0), and so on).
    # Gaps from each used level to every level, infinite at its own index.
    gap = vals[k][:, None] - vals[None, :]
    gap = gap.at[jnp.arange(k.size), k].set(jnp.inf)
    names = tuple(
        _state_name(tuple(int(c) for c in np.unravel_index(int(r), dims))) for r in rows
    )
    d = (
        _dressing(
            names,
            w,
            pot,
            jax.lax.stop_gradient(v[:, k]),
            jnp.asarray(steps),
            jax.lax.stop_gradient(v),
            jax.lax.stop_gradient(gap),
            jax.lax.stop_gradient(jnp.max(jnp.abs(vals))),
        )
        + zero
    )

    d0 = d[0]
    shift = d[jnp.asarray(where["one"])] - d0
    one = w + shift
    alpha = d[jnp.asarray(where["two"])] - d0 - 2 * shift
    chi = jnp.diag(alpha)
    for (m, q), i in where["pair"].items():
        pair = d[i] - d0 - shift[m] - shift[q]
        chi = chi.at[m, q].set(pair).at[q, m].set(pair)
    overlap = _no_derivative(
        jax.lax.stop_gradient(jnp.min(best)), jnp.concatenate([w, root.ravel(), ej])
    )
    modes = DressedModes(
        omega=one,
        lamb_shift=shift,
        anharmonicity=alpha,
        dispersive_shift=chi,
        overlap=overlap,
    )
    return modes, check


# --- the host check ----------------------------------------------------------


def _host_check(
    *arrays: jax.Array,
    dims: tuple[int, ...] | None = None,
    kind: Literal["rows", "entries"] = "rows",
) -> jax.Array:
    """A zero computed on the host after the checks, raising there if one fails."""
    if dims is None:  # the zero-row check (first order) or the zero-entry guard
        (p,) = arrays
        check = _check_rows if kind == "rows" else _check_entries

        def host(p_):
            check(np.asarray(p_))
            return np.zeros((), np.float64)

        return jax.pure_callback(
            host, jax.ShapeDtypeStruct((), jnp.float64), p, vmap_method="sequential"
        )

    def host_labels(*values):
        _check_labels(*(np.asarray(x) for x in values), dims=dims)
        return np.zeros((), np.float64)

    return jax.pure_callback(
        host_labels,
        jax.ShapeDtypeStruct((), jnp.float64),
        *arrays,
        vmap_method="sequential",
    )


def _state_name(occ: tuple[int, ...]) -> str:
    modes = [m for m, c in enumerate(occ) if c]
    if not modes:
        return "the ground state"
    if len(modes) == 2:
        return f"one photon in each of modes {modes[0]} and {modes[1]}"
    count = "one photon" if occ[modes[0]] == 1 else "two photons"
    return f"{count} in mode {modes[0]}"


def _check_labels(
    bare: np.ndarray,
    best: np.ndarray,
    rows: np.ndarray,
    rival: np.ndarray,
    p: np.ndarray,
    *,
    dims: tuple[int, ...],
) -> None:
    _check_rows(p)
    bad = np.flatnonzero(best <= 0.5)
    if not bad.size:
        return
    i = int(bad[np.argmin(best[bad])])
    state = tuple(int(c) for c in np.unravel_index(int(rows[i]), dims))
    other = tuple(int(c) for c in np.unravel_index(int(rival[i]), dims))
    ghz = 1 / (2 * np.pi * 1e9)
    raise ModeLabelError(
        f"dressed_modes: the level labelled {_state_name(state)} overlaps its Fock "
        f"state by {float(best[i]):.3f} only (at most 1/2): it has hybridized with "
        f"Fock state {other}. Bare frequencies involved: "
        f"{float(bare[rows[i]]) * ghz:.6g} GHz for {state} and "
        f"{float(bare[rival[i]]) * ghz:.6g} GHz for {other}. The "
        "modes are no longer separate objects. Move the modes apart (change the "
        "design), or leave the hybridized mode out of the call. "
        "method='first_order' is not a remedy: it gives a number for a picture "
        "that no longer holds."
    )
