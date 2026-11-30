"""Finite-difference checks of gradients through gfem solves.

One place for every gradient test's differences, so they share one error
budget. A solve's objective carries round-off noise ``delta`` of about
1e-15 relative: threaded assembly sums in a different order on every run,
and an iterative solve stops at its tolerance. A difference with step ``h``
then has two errors:

- truncation: ``h**2 J'''/6`` for the second-order central difference,
  ``h**4 J'''''/30`` for the fourth-order one used here;
- round-off: about ``delta/h`` (``1.5 delta/h`` for fourth order).

The iterative solve's error is far larger than 1e-15 at production
tolerance, but it is the same smooth function of the design at every sample
and cancels in the differences, as long as each evaluation solves as if
alone: a ``bddc_gmres`` solve would otherwise start from the previous
evaluation's solution (the design initial guess), stop at another
iterate, and leave noise of the tolerance's order. A ``direct`` solve above
the factor-reuse floor would likewise solve by GMRES on the previous
evaluation's factors and stop at a fraction of the tolerance, noise of
about 1e-9 relative on a model of some 10^5 unknowns, which a node step of
a nanometre turns into 1e-6 in the difference. Every evaluation here drops
the design guesses and the pooled factorizations first, so each direct
solve factorizes its own matrix.

Both are measured against the directional derivative ``grad . d``, which
for a random ``d`` can sit far below ``|grad|`` (a direction nearly
orthogonal to the gradient). With second-order differences, a step small
enough to keep the truncation below a 1e-6 relative gate puts the
round-off at the gate too, so such a check fails at random under load.
Fourth-order differences let the step grow by 10-30x: both errors then sit
1-2 orders of magnitude below the gate.

Choosing ``step``: the largest step whose fourth-order truncation stays
below ~1e-8 relative. The scale is set by how strongly the objective
responds to the input, not by the input's magnitude: e.g. 1e-2 for a
relative permittivity of a few, 5e-2 for a conductivity of ~1 S/m in a
low-loss line. ``directions`` are unit vectors, so ``step`` is the norm of
the perturbation.

Usage::

    from finite_differences import assert_gradient_matches, unit_directions

    directions = unit_directions(rng, p.shape, 3)
    assert_gradient_matches(objective, p, directions, step=1e-2)
"""

from collections.abc import Callable, Iterable, Sequence

import jax
import jax.numpy as jnp
import numpy as np

from gfem._engine import cache

__all__ = [
    "RTOL",
    "assert_gradient_matches",
    "assert_jacobian_matches_by_group",
    "assert_keeps_cells",
    "assert_taylor_second_order",
    "derivative",
    "unit_directions",
]

RTOL = 1e-6
"""The gate: relative error of ``grad . d`` against the difference."""

Objective = Callable[[jax.Array], jax.Array]


def unit_directions(rng: np.random.Generator, shape, n: int) -> list[np.ndarray]:
    """``n`` random real directions of unit norm."""
    out = []
    for _ in range(n):
        d = rng.standard_normal(shape)
        out.append(d / np.linalg.norm(d))
    return out


def _alone(objective: Objective, p) -> jax.Array:
    """``objective(p)`` solved as if alone: without design guesses or reused factors."""
    for disc in cache._DISCRETIZATIONS.values():
        disc.drop_guesses()
    # a consumed entry's base would return to the plan pool at the next
    # differentiated forward; free it, then every pooled plan, so no solve
    # starts from an earlier evaluation's factors
    cache.ENTRIES.free_consumed()
    cache.ENTRIES.free_plans_off(set())
    return objective(p)


def _samples(objective: Objective, p, d, h: float) -> list[float]:
    return [float(jnp.real(_alone(objective, p + k * h * d))) for k in (-2, -1, 1, 2)]


def _fourth_order(f: list[float], h: float) -> float:
    return (8 * (f[2] - f[1]) - (f[3] - f[0])) / (12 * h)


def derivative(objective: Objective, p, d, h: float) -> float:
    """Fourth-order central difference of ``objective`` at ``p`` along ``d``."""
    return _fourth_order(_samples(objective, p, d, h), h)


def _along(grad, d) -> float:
    # JAX's gradient over a complex leaf is dJ/dx - i dJ/dy, so the
    # derivative along d = a + i b is grad_x . a + grad_y . b = Re(grad . d).
    return float(jnp.real(jnp.sum(jnp.asarray(grad) * d)))


def assert_keeps_cells(
    field_or_mesh, points_of, p, d, h: float, *, mesh_of=None
) -> None:
    """The points at ``p +- 2 h d`` lie in the elements of the points at ``p``.

    A difference in the position of probe points is smooth only while every
    point stays in its element: across a face of the field's mesh the
    reading's derivative jumps (a gradient reading itself jumps). The four
    samples of `derivative` reach ``p +- 2 h d``; elements are convex, so
    the segment between the two ends stays in the element when both ends
    and the middle are in it.

    Args:
        field_or_mesh: A `gfem.Field` (its mesh and support) or a `gfem.Mesh`
            (all its regions).
        points_of: Function of ``p`` giving the ``(n, dim)`` points in m.
        p: The design point.
        d: Direction of the difference.
        h: Step of the difference.
        mesh_of: Function of ``p`` giving the mesh the points are located in,
            when that mesh moves with ``p`` too (a static mesh morphed with the
            window); the field's own mesh when omitted.

    Raises:
        AssertionError: Some point leaves its element.
    """
    from gfem import _probe

    mesh = getattr(field_or_mesh, "mesh", field_or_mesh)
    if hasattr(field_or_mesh, "space"):
        layout = _probe.layout(field_or_mesh)
    else:
        layout = _probe.engine().Layout(
            support=tuple(mesh._region_names().values()),
            excluded=(),
            space="h1",
            order=1,
        )

    def cells(q):
        points = np.asarray(points_of(q), float)
        where = mesh if mesh_of is None else mesh_of(q)
        return np.asarray(_probe.engine().locate(where, layout, points).tetrahedra)

    centre = cells(p)
    for k in (-2, 2):
        moved = cells(p + k * h * d)
        crossed = np.flatnonzero(moved != centre)
        if crossed.size:
            msg = (
                f"step crosses a field-mesh face: {crossed.size} of {centre.size} "
                f"points leave their element at p {k:+d} h d (first: point "
                f"{int(crossed[0])}, element {int(centre[crossed[0]])} to "
                f"{int(moved[crossed[0]])}; h = {h:g})"
            )
            raise AssertionError(msg)


def assert_gradient_matches(
    objective: Objective,
    p,
    directions: Iterable,
    *,
    step: float,
    rel: float = RTOL,
    reference: Objective | None = None,
    grad=None,
) -> None:
    """``grad . d`` equals the fourth-order difference along every ``d``.

    Args:
        objective: Real scalar function of ``p``.
        p: Input array (real or complex).
        directions: Unit directions (real; multiply by ``1j`` to check the
            imaginary part of a complex input).
        step: Difference step (see the module docstring).
        rel: Relative tolerance on each directional derivative.
        reference: Function differenced instead of ``objective`` (e.g. the
            same objective on a direct solve when the solver under test
            leaves a residual that would show in the differences).
        grad: Gradient to check; ``jax.grad(objective)(p)`` when omitted.
    """
    if grad is None:
        grad = _alone(jax.grad(objective), p)
    reference = reference or objective
    for i, d in enumerate(directions):
        got = _along(grad, d)
        f = _samples(reference, p, d, step)
        fd = _fourth_order(f, step)
        if abs(got - fd) > rel * abs(fd):
            fd2 = (f[2] - f[1]) / (2 * step)
            msg = (
                f"direction {i}: gradient {got:.12e} vs finite difference "
                f"{fd:.12e} (relative error {abs(got - fd) / abs(fd):.2e} > {rel:.0e}; "
                f"step {step:g}, second-order difference {fd2:.12e})"
            )
            raise AssertionError(msg)


def assert_jacobian_matches_by_group(
    objective: Objective,
    p,
    directions: Iterable,
    step: float,
    groups: dict[str, Sequence[int]],
    *,
    inert: Sequence[int] = (),
) -> None:
    """``jacobian . d`` equals the fourth-order difference of every output.

    For a vector ``objective`` whose outputs fall in ``groups`` (a label to the
    output indices that share a floor): an output whose derivative is under
    :math:`10^{-3}` of the largest of its group is read against that floor,
    so round-off on a zero derivative (the imaginary part of a quantity that
    is real to round-off) is not a failure. ``inert`` outputs do not read the
    input at all and must have exactly no derivative.
    """
    jacobian = np.asarray(_alone(jax.jacrev(objective), p))
    n = jacobian.shape[0]
    for d in directions:
        samples = np.array(
            [np.asarray(_alone(objective, p + k * step * d)) for k in (-2, -1, 1, 2)]
        )
        difference = (8 * (samples[2] - samples[1]) - (samples[3] - samples[0])) / (
            12 * step
        )
        derivative = jacobian.reshape(n, -1) @ np.reshape(d, -1)
        assert np.abs(derivative).max() > 0
        assert all(derivative[i] == 0 for i in inert)
        for label, indices in groups.items():
            floor = 1e-3 * np.abs(derivative[list(indices)]).max()
            for i in indices:
                scale = max(abs(difference[i]), floor)
                error = abs(derivative[i] - difference[i]) / scale
                assert error < RTOL, (
                    f"{label}[{i}]: gradient {derivative[i]:.12e} vs difference "
                    f"{difference[i]:.12e} (relative error {error:.2e})"
                )


def assert_taylor_second_order(
    objective: Objective,
    p,
    d,
    steps: Sequence[float],
    *,
    grad=None,
    tolerance: float = 0.1,
) -> None:
    """``|J(p + h d) - J(p) - h grad . d|`` falls as ``h**2`` over ``steps``.

    Steps must be large enough that the remainder sits well above the
    objective's round-off (``h**2 J''`` >> 1e-15 ``|J|``).
    """
    j0 = jnp.real(_alone(objective, p))
    if grad is None:
        grad = _alone(jax.grad(objective), p)
    slope = _along(grad, d)
    remainders = [
        abs(float(jnp.real(_alone(objective, p + h * d)) - j0) - h * slope)
        for h in steps
    ]
    slopes = np.diff(np.log(remainders)) / np.diff(np.log(steps))
    if not np.allclose(slopes, 2.0, rtol=0, atol=tolerance):
        msg = f"Taylor remainder slopes {slopes} (expected 2), remainders {remainders}"
        raise AssertionError(msg)
