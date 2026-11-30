r"""The slopes of the driven pieces by the angular frequency.

The frequency's backward contracts
:math:`\sum_k \theta_k'(\omega)\,\ell^\mathsf{T} A_k r` (`DrivenOperator.d_weights`
with `DrivenOperator.apply`). Every polynomial piece states its slope
(``Piece.d_theta``): its :math:`\theta` has degree at most 2 in :math:`\omega`,
so a central difference of :math:`\theta` gives the same slope up to
round-off, at any step. A law's pieces are not polynomial: their difference
carries a truncation error that falls as the step squared.
"""

import dataclasses
import math

import gradient_cases as gc
import numpy as np
import pytest
import scipy.constants as const

import gfem
from gfem._engine import terms
from gfem._engine.driven import DrivenRule

#: The relative step of the polynomial pieces' central differences. Their
#: difference is exact (degree at most 2), so only round-off is left: the
#: :math:`\theta` values carry about 1e-16 relative, divided by the step:
#: 1e-10 of :math:`|\theta|/\omega`.
EXACT_STEP = 1e-6
#: Ten times that round-off.
EXACT_RTOL = 1e-9
#: A law piece's relative step: its central difference errs by
#: :math:`C_2 s^2`, :math:`C_2 \approx 3` on these laws (measured
#: :math:`\le` 3.3), so 3e-8 at :math:`s = 10^{-4}`, round-off 1e-12.
LAW_STEP = 1e-4
#: Thirty times the truncation.
LAW_RTOL = 1e-6
OPTIONS = gfem.SolverOptions(linear_solver="direct", threads=1)


@pytest.fixture(scope="module")
def operators(tmp_path_factory):
    """name -> (operator, ω): every kind of polynomial piece, and two laws.

    The lumped line (an R, L, C port and an R, L, C impedance sheet, a
    resistive port) with a conducting lower layer; the layered line with
    first-order absorbing sides; the dispersive line under a Debye and
    Djordjevic-Sarkar law, and under a Lorentz law behind absorbing sides
    (the law's own face pieces).
    """
    d = tmp_path_factory.mktemp("slopes")
    lumped = gc.lumped_line(gc.sheet_mesh(d), gc.LUMPED).with_material(
        "lower", gfem.Material(eps_r=3.0, conductivity=0.5)
    )
    mesh = gc.dispersive_mesh(d)
    models = {
        "lumped": (lumped, 5.5e9),
        "absorbing": (
            gc.layered_line(tmp_path_factory.mktemp("layered"), absorbing_order=1),
            5e9,
        ),
        "relaxation": (gc.dispersive_line(mesh, gc.LAWS["relaxation"]), 5e9),
        "lorentz": (
            gc.dispersive_line(mesh, gc.LAWS["lorentz"], absorbing=1),
            6e9,
        ),
    }
    out = {}
    for name, (model, f) in models.items():
        rule = DrivenRule(model, gfem.Driven(f), OPTIONS)
        out[name] = (rule.operator(model), 2 * math.pi * f)
    return out


def _polynomial(operators):
    for name, (op, omega) in operators.items():
        for piece in op.pieces:
            if piece.frequency_class == "polynomial":
                yield name, piece, omega


def test_every_polynomial_piece_states_its_slope(operators):
    names = set()
    for _, piece, omega in _polynomial(operators):
        names.add(piece.name)
        assert piece.d_theta is not None, piece.name
        h = EXACT_STEP * omega
        difference = (piece.theta(omega + h) - piece.theta(omega - h)) / (2 * h)
        reference = abs(piece.theta(omega)) / omega
        assert abs(piece.d_theta(omega) - difference) <= EXACT_RTOL * reference, (
            piece.name,
            piece.d_theta(omega),
            difference,
        )
    # every polynomial kind: volume, conductivity, absorbing, port and sheet
    assert {
        "curl_curl",
        "mass",
        "conductivity",
        "absorbing",
        "port p1 R",
        "port p1 L",
        "port p1 C",
        "port p2 R",
        "impedance sheet R",
        "impedance sheet L",
        "impedance sheet C",
    } <= names


def test_the_polynomial_slopes_in_closed_form(operators):
    op, omega = operators["lumped"]
    pieces = {p.name: p for p in op.pieces}
    k0 = op.wavenumber(omega)
    # k0 = omega scale / c: each power of k0 brings scale / c
    per_omega = op.built.scale / const.c
    assert pieces["curl_curl"].d_theta(omega) == 0
    assert pieces["port p1 L"].d_theta(omega) == 0
    assert pieces["mass"].d_theta(omega) == pytest.approx(-2 * k0 * per_omega)
    assert pieces["conductivity"].d_theta(omega) == pytest.approx(1j * per_omega)
    assert pieces["port p1 R"].d_theta(omega) == pytest.approx(1j * per_omega)
    assert pieces["port p1 C"].d_theta(omega) == pytest.approx(-2 * k0 * per_omega)


def test_a_polynomial_piece_without_a_slope_differences_its_theta():
    piece = terms.Piece("quadratic", lambda w: 2.0 - 3j * w + 0.5 * w**2, None)
    # a degree-2 theta: its slope from theta alone is exact up to round-off
    assert piece.slope(4.0) == pytest.approx(-3j + 4.0, rel=1e-15)
    tabulated = terms.Piece(
        "waveport p", terms.Tabulated(np.array([1.0, 2.0]), np.ones(2)), None
    )
    with pytest.raises(TypeError, match="tabulated"):
        tabulated.slope(1.0)


def _operator_difference(op, omega, r, step):
    """``(A(ω + h) - A(ω - h)) r / 2h`` by `apply`, the slope's own pieces."""
    h = step * omega
    out = np.zeros_like(r)
    for k, piece in enumerate(op.pieces):
        if isinstance(piece.theta, terms.Tabulated):
            continue
        dtheta = (piece.theta(omega + h) - piece.theta(omega - h)) / (2 * h)
        out += dtheta * op.apply(k, r)
    return out


def _operator_slope(op, omega, r):
    slopes = op.d_weights(omega)
    out = np.zeros_like(r)
    for k, piece in enumerate(op.pieces):
        out += slopes[piece.name] * op.apply(k, r)
    return out


@pytest.mark.parametrize(
    ("name", "step", "rtol"),
    [
        ("lumped", EXACT_STEP, EXACT_RTOL),
        ("absorbing", EXACT_STEP, EXACT_RTOL),
        ("relaxation", LAW_STEP, LAW_RTOL),
        ("lorentz", LAW_STEP, LAW_RTOL),
    ],
)
def test_d_weights_give_the_operators_central_difference(operators, name, step, rtol):
    op, omega = operators[name]
    rng = np.random.default_rng(3)
    n = op.space.ndof
    r = rng.normal(size=n) + 1j * rng.normal(size=n)
    slope = _operator_slope(op, omega, r)
    difference = _operator_difference(op, omega, r, step)
    error = np.linalg.norm(slope - difference) / np.linalg.norm(difference)
    assert error <= rtol, error


def test_d_weights_keep_the_lumped_resistance_and_leave_a_wave_port_out(operators):
    op, omega = operators["lumped"]
    # the gradient weights drop a lumped port's R piece (no design moves its
    # value); the frequency moves its theta
    assert "port p1 R" not in op.weights(omega)
    assert "port p1 R" in op.d_weights(omega)
    robin = terms.Piece(
        "waveport w", terms.Tabulated(np.array([omega]), np.ones(1)), None, kind="port"
    )
    held = dataclasses.replace(op, pieces=(*op.pieces, robin))
    assert "waveport w" not in held.d_weights(omega)
    assert set(held.d_weights(omega)) == {p.name for p in op.pieces}
