r"""Gates and helpers for a ranked measurement checked against one process.

A launched test solves on ranks, gathers each field into one whole column
(`gfem._engine.fields.one_process_column`, broadcast), scatters it back as the
ranked piece (`scatter_back`), measures that piece collectively, and measures
the same coefficients on one process (`one_process`) inside the same launch.
The solver's iterative error cancels, since both sides read one set of
coefficients, and so does the holder mismatch of a DOF several ranks hold.
What is left is the reordering of a sum, which has a derived bound.

**The gate.** A measurement is a sum of $N$ element (or face) terms, each a
sum of $K$ products, and the ranks add their $R$ partial sums. Higham's bound
for nested sums holds for any summation order, with or without fused
multiply-add, on every BLAS: two evaluations of the same exact sum differ by
at most

$$
2\,\gamma_{N+R+K}\,A,\qquad \gamma_n = \frac{n u}{1 - n u},\quad u = 2^{-53},
$$

where $A \ge \sum |\text{terms}|$ bounds the absolute values of the terms
(each evaluation is within $\gamma_{N+R+K} A$ of the exact sum). Here:

- $N$ is the number of elements or faces summed;
- $R$ is the number of ranks, one more addition each in the reduce;
- $K$ is the number of terms inside one element: $q p^2$ for a quadratic
  form and $q p$ for a mean, with $q$ quadrature points and $p$ local DOFs;
- $A$ depends on the family. A non-negative quadratic has
  $A = p\,|m|$, the factor $p$ covering cancellation inside the hierarchical
  basis. Each test states its own $A$. This $A = p|m|$ is a heuristic bound
  for the cancellation inside an element's hierarchical basis, not the
  rigorous Higham $A$: it was chosen with the spec and checked against the
  errors observed on ranks.

An element-wise output has no sum over $N$ and no rank sum (every element has
one holder, so the reduce adds exact zeros), and is gated at
$2\,\gamma_K A_e$ per element.

Only numpy is imported at module level: the engine imports sit inside the
functions, and there is no mpi4py here.
"""

import numpy as np

#: The unit round-off of float64, $\epsilon / 2$ for round to nearest.
U = 2.0**-53


def gamma(n: int) -> float:
    r"""$\gamma_n = n u / (1 - n u)$, the relative error of $n$ rounded operations."""
    if n * U >= 1.0:
        raise ValueError(f"gamma({n}) needs n u < 1, with u = 2**-53")
    return n * U / (1.0 - n * U)


def round_off_gate(n: int, ranks: int, terms: int, bound: float) -> float:
    r"""$2\gamma_{N+R+K} A$ for $N$ summed items, $R$ ranks, $K$ terms each."""
    return 2.0 * gamma(n + ranks + terms) * bound


def element_gate(terms: int, bounds: np.ndarray) -> np.ndarray:
    r"""$2\gamma_K A_e$ per element, for the element bounds ``bounds``."""
    return 2.0 * gamma(terms) * np.asarray(bounds)


def scattered_piece(whole: np.ndarray, numbers: np.ndarray, width: int) -> np.ndarray:
    """``whole[numbers]`` zero-padded to ``width``: a rank's piece of a column."""
    piece = np.zeros(width, whole.dtype)
    piece[: len(numbers)] = whole[numbers]
    return piece


def scatter_back(field, whole: np.ndarray):
    """The ranked ``field`` carrying its piece of the one-process column ``whole``.

    Collective. The piece is `scattered_piece` at the field's one-process DOF
    numbers and the width of its layout, so it is pure data movement.
    """
    import dataclasses

    import jax.numpy as jnp

    from gfem._engine import fields as engine_fields

    comm = field._communicator
    excluded = field._excluded
    numbers = engine_fields.one_process_dofs(
        field.mesh,
        field.support,
        excluded,
        field.order,
        comm,
        space=field.space,
    )
    width, _ = engine_fields.dof_shape(
        field.mesh, field.support, excluded, field.space, field.order, comm=comm
    )
    piece = scattered_piece(np.asarray(whole), numbers, width)
    return dataclasses.replace(field, coefficients=jnp.asarray(piece))


def one_process(field, whole: np.ndarray):
    """The same field on one process: the whole column, no communicator."""
    import dataclasses

    import jax.numpy as jnp

    return dataclasses.replace(field, coefficients=jnp.asarray(whole), _comm=None)


def on_rank_0(comm, call):
    """``call()`` on rank 0, broadcast: every rank gets rank 0's value."""
    return comm.bcast(call() if comm.rank == 0 else None, root=0)
