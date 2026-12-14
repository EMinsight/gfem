"""The port mode estimate's recovery on a section with natural edges.

The half silicon strip's section has natural (magnetic wall) edges at y = 0
and y = 1 mm and PEC edges at z = 0 and 0.8 mm. A recovered flux must
vanish there as the mode's own does: the normal magnetic field, and the
normal component of the electric displacement and of the rotated magnetic
field.
"""

import ngsolve as ngs
import numpy as np
import pytest
import refinement_cases as rc

from gfem._engine.estimate import RecoveryCache
from gfem._engine.port_mode_estimate import port_mode_error
from gfem._engine.wave_ports import port_mode_sweeps


def _sweep(model, order=2, frequency=rc.SILICON_STRIP_FREQUENCY):
    return port_mode_sweeps(model, order=order, frequency=(frequency,), tolerance=1e-9)[
        0
    ].sweeps[0]


@pytest.fixture(scope="module")
def half(tmp_path_factory):
    model = rc.silicon_strip_model(tmp_path_factory.mktemp("half"), 2, half=True)
    return _sweep(model)


def test_the_recovery_holds_zero_trace_on_a_sections_natural_edges(half):
    recovery = RecoveryCache().port_recovery(half.space)
    mesh = half.space.mesh
    # the half strip's two natural side walls (y = 0 and 1 mm), each cut
    # in 2 * ceil(0.4 * 2) = 2 cells along z at 2 cells per mm
    assert len(recovery.natural_edges) == 4
    # a flux that vanishes on no wall: the recovered one must
    h1 = recovery.project_h1(ngs.CoefficientFunction(1 + 0j))
    div = recovery.project_hdiv(ngs.CoefficientFunction((1 + 0j, 1 + 0j)))
    for fes, gf in ((h1.space, h1), (div.space, div)):
        dofs = recovery.natural_dofs(fes)
        assert len(dofs) > 0
        # held DOFs are never solved for: exactly zero
        assert np.all(gf.vec.FV().NumPy()[dofs] == 0)
    # the trace of an H1 function on an edge is set by that edge's and its
    # end vertices' DOFs, all held: it vanishes along the whole edge
    for edge in recovery.natural_edges:
        a, b = (mesh[v].point for v in mesh.edges[edge].vertices)
        for t in (0.25, 0.5, 0.75):
            x, y = (1 - t) * a[0] + t * b[0], (1 - t) * a[1] + t * b[1]
            # round-off of evaluating a zero trace: the interpolation
            # weights are O(1) and the DOFs are exactly zero
            assert abs(h1(mesh(x, y))) < 1e-14
    # and it does not vanish inside: the constraint, not the field, did it
    assert np.abs(h1.vec.FV().NumPy()).max() > 0.1


def test_the_estimate_is_a_positive_length_inverse_per_triangle(half):
    cache = RecoveryCache()
    error = port_mode_error(
        cache,
        half.space,
        half.basis,
        half.coords,
        gamma=np.asarray(half.gamma),
        frequency=(rc.SILICON_STRIP_FREQUENCY,),
    )
    assert error.eta.shape == (1,)
    assert error.eta[0] > 0
    assert error.weights.shape == (1, half.space.mesh.ne)
    assert np.all(error.weights >= 0)


def test_the_root_bound_is_first_order_for_a_small_error_and_finite_near_cutoff():
    from gfem._engine.port_mode_estimate import _gamma_bound

    gamma = 3.0
    # the exact smaller root of eta^2 - 2 gamma eta + delta = 0 (the
    # cancellation-prone form, fine at this size: 1e-16 relative)
    delta = 2.0
    assert _gamma_bound(delta, gamma) == pytest.approx(
        gamma - np.sqrt(gamma**2 - delta), rel=1e-12
    )
    # to leading order delta / (2 gamma): the relative gap is O(delta / gamma^2)
    small = 1e-8
    assert _gamma_bound(small, gamma) == pytest.approx(small / (2 * gamma), rel=1e-8)
    # at and past |delta| = |gamma|^2 the bound stays finite and grows
    assert _gamma_bound(gamma**2, gamma) == pytest.approx(gamma)
    past = _gamma_bound(4 * gamma**2, gamma)
    assert np.isfinite(past)
    assert past > _gamma_bound(gamma**2, gamma)


def test_a_huge_exponent_gives_a_finite_term_and_a_zero_entry_a_zero_term():
    from gfem._engine.estimate import _expm1

    assert np.isfinite(_expm1(1e5))
    assert 0.0 * _expm1(1e5) == 0.0
