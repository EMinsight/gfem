"""The join checks of a Floquet section, on hand-built ends (no solve)."""

import types

import numpy as np
import pytest

from gfem import mode_cascade as mc

K0 = np.array([2 * np.pi / 1e-6])  # rad/m, one frequency at 1 um
EPS = np.finfo(float).eps


def _end(kappa):
    """One end of a one-order section: only what the checks read."""
    order = types.SimpleNamespace(
        wave_vector=np.array([kappa]),
        gamma=np.array([1j * K0[0]]),
        index=np.array([1.0]),
        surface="top",
        order=(0, 0),
        _plane=None,
    )
    return types.SimpleNamespace(
        diffraction_orders={"s@1": order},
        s=types.SimpleNamespace(ports=["s@1"], z_ref=np.array([[1.0]])),
        modelled_orders=(),
    )


def _check(ka, kb):
    sec = mc._Section("s", 0, 1, 1, floquet=True)  # noqa: SLF001
    blocks = [_end(ka), _end(kb)]
    mc._check_order_values(blocks, sec, K0)  # noqa: SLF001


def test_round_off_in_a_zero_wave_vector_is_not_a_mismatch():
    # (0, 0) at normal incidence: kappa is 0 in one end and the round-off of
    # k0 sin(theta) in the other. The tolerance is 1e-6 k0 (the floor), about
    # 1e9 above the 4 eps k0 a rounded kappa can differ by.
    round_off = 4 * EPS * K0[0]
    _check((0.0, 0.0, 0.0), (round_off, 0.0, 0.0))


def test_a_different_bloch_wave_vector_is_refused():
    with pytest.raises(ValueError, match="different Bloch wave vectors"):
        _check((0.0, 0.0, 0.0), (1e-3 * K0[0], 0.0, 0.0))
