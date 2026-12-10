"""A split symmetry plane through the real `gfem.solve` across ranks.

The V5 T splitter (its side port imaged by a "both" plane) solved on ranks
against the same solve in pytest's one process. Each rank merges the sectors'
port modes on rank 0's answer (`gfem._split.plan_ports`), so the sector plan
is the same on every rank: S then agrees bit for bit across ranks
(`on_ranks`), and with one process to `S_GATE`.
"""

import numpy as np
import pytest
from ranks import on_ranks
from symmetry_cases import F, plate_mesh, split_plate_model

import gfem
from gfem import _petsc

#: Relative to the largest entry of the one-process S: the rank gate of the
#: other launched solves (a direct solve per sector differs only by the
#: distributed sums' order, round-off times conditioning, far below it).
S_GATE = 1e-9
BOTH_X = gfem.SymmetryPlane("x", "both")

#: A direct solve above one rank needs the MPI PETSc stack.
pytestmark = pytest.mark.skipif(not _petsc.has_mpi(), reason="needs the MPI stack")


def _tee(directory):
    from pathlib import Path

    half = plate_mesh(Path(directory) / "half.msh", half_x=True, side=True)
    model = split_plate_model(half, (BOTH_X,), side=True)
    result = gfem.solve(
        model,
        gfem.Driven(F),
        options=gfem.SolverOptions(order=1, linear_solver="direct"),
    )
    return result.s.ports, np.asarray(result.s.values)


@pytest.mark.parametrize("ranks", [2, 3])
def test_the_split_t_splitter_on_ranks_is_the_one_process_s(tmp_path, ranks):
    ports_one, s_one = _tee(tmp_path)
    (ports, s), *_ = on_ranks(_tee, tmp_path, ranks=ranks, limit=300)
    assert ports == ports_one == ("p1", "p2", "out", "out~x")
    assert np.abs(s_one).max() > 0.1  # a transmitting splitter
    error = np.abs(s - s_one).max() / np.abs(s_one).max()
    print(f"split V5 ranks={ranks} S error={error:.3g}")  # noqa: T201
    assert error < S_GATE, f"S off by {error:.3g} relative"
