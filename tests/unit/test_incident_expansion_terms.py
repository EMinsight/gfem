r"""The modal correction's terms of an incident expansion, nonzero.

On a real grating port the correction vanishes (its two modal vectors are
equal with opposite coefficients), so a wrong contraction in the terms would
pass there. Here the correction :math:`U C(\omega) U^\mathsf{T}` has unequal
vectors and a frequency-dependent complex symmetric :math:`C`, and the terms
`IncidentExpansion.affine_terms` builds must sum, at every frequency, to
:math:`U C(\omega)\,(U^\mathsf{T} W\,t(\omega))` placed in the sources'
columns: no solve, no mesh.
"""

import types

import numpy as np

from gfem._engine.incident_expansion import IncidentExpansion
from gfem._engine.wave_ports import PortSurfaceCoupling

NDOF, MODES, TERMS, SOURCES, WIDTH = 12, 4, 3, 2, 5
#: The sources' block columns: not the first ones, in an order that is not
#: the sources'.
INTO = [3, 1]


def _weights(omega):
    """Three polynomials of the frequency, ``(TERMS,)``."""
    return np.array([1.0, omega, omega**2 - 0.5])


def _correction(omega):
    """A complex symmetric ``(MODES, MODES)`` matrix that varies with ω."""
    a = np.arange(MODES * MODES, dtype=float).reshape(MODES, MODES)
    return (1 + 0.3j * omega) * (a + a.T) / 7 + 1j * omega * np.eye(MODES)


def test_the_correction_terms_sum_to_the_modal_correction_of_the_expansion():
    rng = np.random.default_rng(3)
    vectors = rng.standard_normal((NDOF, MODES))  # unequal modal vectors
    coupling = object.__new__(PortSurfaceCoupling)
    coupling.vectors = vectors
    coupling.correction_coefficients = _correction
    columns = types.SimpleNamespace(
        operator=types.SimpleNamespace(pieces=[]),
        free=np.ones(NDOF, bool),
        system=types.SimpleNamespace(surfaces=[coupling]),
    )
    expansion = object.__new__(IncidentExpansion)
    # term-major columns: column k * SOURCES + j is term k of source j
    w = rng.standard_normal((NDOF, TERMS * SOURCES)) + 1j * rng.standard_normal(
        (NDOF, TERMS * SOURCES)
    )
    expansion.vectors = w
    expansion.weights = _weights
    expansion.terms, expansion.n_sources, expansion.columns = TERMS, SOURCES, columns

    (term,) = expansion.affine_terms(INTO, WIDTH)

    for omega in (0.3, 1.1, 1.9):
        w_at = np.tensordot(
            w.reshape(NDOF, TERMS, SOURCES), _weights(omega), axes=(1, 0)
        )
        want = vectors @ (_correction(omega) @ (vectors.T @ w_at))
        got = term.vectors @ term.coefficients(omega)
        assert np.linalg.norm(want) > 0
        assert not got[:, [0, 2, 4]].any()  # only the sources' columns carry it
        # four products of at most NDOF = 12 terms: gamma_12 per product, so
        # 50 eps of the moduli's product bounds their sum, in the norm
        size = np.linalg.norm(
            np.abs(vectors)
            @ (np.abs(_correction(omega)) @ (np.abs(vectors.T) @ np.abs(w_at)))
        )
        assert np.linalg.norm(got[:, INTO] - want) <= 50 * np.finfo(float).eps * size
