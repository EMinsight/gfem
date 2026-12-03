r"""The adaptive load of an incident field beside a wave port.

On the slab grating (`free_space_cases.grating_slab`: a wave port at one end,
a z-invariant fiber beam as an `gfem.IncidentField`, first-order elements),
the terms the adaptive sweep builds sum, at every grid frequency, to the load
the uniform sweep solves: the background's pieces and the port's Robin pieces
on the expansion's terms, and the modal correction on their projection. The
check runs where the terms are built, before any sample is solved, and the
solve that follows is the sweep's own.

Where the expansion is the tabulated grid (exact) the sum differs from the
uniform load by the round-off of two orders of summation; where it is a
Chebyshev series it differs by the truncation of the series.
"""

import math

import free_space_cases as fsc
import numpy as np
import pytest

import gfem
from gfem._engine import incident_expansion

pytestmark = pytest.mark.verification

UM = fsc.UM
TOLERANCE = 1e-8
#: The load's truncation, a tenth of the solver tolerance: the series' tail
#: bounds the error of the expanded field relative to its smallest norm over
#: the nodes, and the load's error is that times the operator's action on the
#: error, measured 1.5 times the field's (the load nearly cancels inside the
#: physical region), so ten times the tail bounds the relative load error.
TAIL = 0.1 * TOLERANCE
#: Round-off of the same operator applied to the same vector in a different
#: grouping (the sum of the pieces on the terms against the pieces on their
#: sum): a few hundred ulps of the largest entry covers 2e4 terms of a sum.
ROUND_OFF = 1e-12
OPTIONS = gfem.SolverOptions(
    order=1, linear_solver="direct", tolerance=TOLERANCE, adaptive_tolerance=1e-5
)


@pytest.fixture(scope="module")
def grating(tmp_path_factory):
    mesh = fsc.grating_slab(
        tmp_path_factory.mktemp("grating") / "g.msh", h_si=0.12, h_ox=0.4
    )
    fiber = gfem.IncidentField(
        "fiber",
        fsc.Fiber(
            waist=1.5 * UM,
            focus=(1.6 * UM, 0.22 * UM),
            angle=math.radians(10),
            thickness=mesh.section_thickness,
        ),
    )
    return fsc.grating_model(mesh), fiber


class _Checked(Exception):  # noqa: N818 - a stop signal, not an error
    """Raised once the terms are checked: the sweep's own solves are not."""


@pytest.fixture
def checked(monkeypatch):
    r"""Per grid frequency of each expansion a solve builds, its errors.

    ``(tabulated, load error, correction error)``: the sum of the terms
    against the uniform load, and the modal correction's terms alone against
    the correction on the exact :math:`\chi\Pi w` (each relative to the
    uniform load's largest entry: on this port the correction is structurally
    zero, its two modal vectors being equal with opposite coefficients, so the
    check bounds the terms' round-off and their shape, not a nonzero value;
    a nonzero correction is checked in ``test_incident_expansion_terms.py``).
    """
    errors = []
    build = incident_expansion.IncidentExpansion.affine_terms

    def affine_terms(self, columns, width):
        terms = build(self, columns, width)
        source = self.columns
        pieces = len(source.operator.pieces)
        for omega in map(float, self.weights.omegas):
            load = np.asarray(source(omega))
            summed = sum(t.vectors @ np.asarray(t.coefficients(omega)) for t in terms)
            term = source.system.corrections(omega)
            w = source.coefficients(omega)
            right = term.left if term.right is None else term.right
            correction = term.left @ (term.coefficients @ (right.T @ w))
            both = sum(
                t.vectors @ np.asarray(t.coefficients(omega)) for t in terms[pieces:]
            )
            errors.append(
                (
                    self.tabulated,
                    np.abs(np.asarray(summed)[:, columns] - load).max()
                    / np.abs(load).max(),
                    np.abs(np.asarray(both)[:, columns] - correction).max()
                    / np.abs(load).max(),
                )
            )
        raise _Checked

    monkeypatch.setattr(
        incident_expansion.IncidentExpansion, "affine_terms", affine_terms
    )
    return errors


def _build(model, fiber, grid):
    problem = gfem.Driven(grid, excite=(), sources=fiber, sweep="adaptive")
    with pytest.raises(_Checked):
        gfem.solve(model, problem, options=OPTIONS)


def test_a_tabulated_load_is_the_uniform_load_beside_a_wave_port(grating, checked):
    model, fiber = grating
    f0 = fsc.GRATING_F0
    # five frequencies: the series would need nine nodes, so the grid is tabulated
    _build(model, fiber, tuple(np.linspace(0.99 * f0, 1.01 * f0, 5)))
    assert checked
    assert all(tabulated for tabulated, _, _ in checked)
    assert max(error for _, error, _ in checked) <= ROUND_OFF
    assert max(error for _, _, error in checked) <= ROUND_OFF


def test_a_series_load_is_the_uniform_load_to_its_tail_beside_a_wave_port(
    grating, checked
):
    model, fiber = grating
    f0 = fsc.GRATING_F0
    _build(model, fiber, tuple(np.linspace(0.99 * f0, 1.01 * f0, 9)))
    assert checked
    assert not any(tabulated for tabulated, _, _ in checked)
    assert max(error for _, error, _ in checked) <= 10 * TAIL
    assert max(error for _, _, error in checked) <= 10 * TAIL
