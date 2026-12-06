r"""Measurements of a field across ranks, against the same coefficients on one process.

Each launch solves on ranks, gathers every field into one column
(`gfem._engine.fields.one_process_column`, broadcast), scatters that column back
as each rank's piece, and measures both ways inside the launch: the piece
collectively, and the whole column on one process (rank 0, broadcast). Both
sides read one set of coefficients, so the solver's iterative error and the
round-off differences between the copies of a DOF several ranks hold cancel.
What remains is the reordering of a sum, and the gates (`rank_gates`) are
derived from that, not measured: a gate that came from a run would pass
whatever the code did.

A launch returns ``{"structural": ..., **{name: row(ctx)}}``. `FAMILIES` (and
`MODE_FAMILIES` for the eigen launch) hold the module-level row functions of
the measurements, each taking the launch's context and returning replicated
values only: a value that is a rank's own is reduced first, for example by
`gfem._mpi.agree_all`. The structural rows need no measurement: the scattered
piece gathers back to the same column bit for bit (pure data movement), rank 0
holds no element at 2 ranks, and the body, the stress shell, the sheet and the
lossy region each span at least two ranks at 4.

The eigen launch needs MPI SLEPc, so its tests skip without it.
"""

import time
import types
from pathlib import Path

import mpi_cases
import numpy as np
import pytest
from ranks import on_ranks

import gfem
from gfem import _mpi, _petsc

LIMIT = 300

#: Measurement name -> row function ``row(ctx)`` of the driven and scalar fields.
FAMILIES = {}
#: Measurement name -> row function ``row(ctx)`` of the cavity mode.
MODE_FAMILIES = {}


def _comm():
    from mpi4py import MPI

    return MPI.COMM_WORLD


def _bundle(field, comm):
    """A field's ranked piece, the whole column and the same field on one process."""
    from rank_gates import one_process, scatter_back

    from gfem._engine.fields import one_process_column

    whole = comm.bcast(one_process_column(field), root=0)
    return types.SimpleNamespace(
        field=field,
        whole=whole,
        piece=scatter_back(field, whole),
        one=one_process(field, whole),
    )


def _own_directory(directory, comm):
    """A folder of this rank's: every rank writes its own copy of a mesh file."""
    own = Path(directory) / f"rank-{comm.rank}"
    own.mkdir(parents=True, exist_ok=True)
    return own


def _context(directory):
    """The launch's context: driven and scalar fields, their models and pieces."""
    comm = _comm()
    own = _own_directory(directory, comm)
    model, problem, options = mpi_cases.lossy_cavity(own)
    result = gfem.solve(model, problem, options=options)
    driven = _bundle(result.e_field(mpi_cases.CAVITY_FREQUENCY), comm)
    driven.model = model
    smodel = mpi_cases.stack(own)
    # bddc_gmres at its default tolerance: real BDDC with CG stalls near 5e-10 here
    soptions = gfem.SolverOptions(order=2, linear_solver="bddc_gmres", threads=1)
    sresult = gfem.solve(smodel, mpi_cases.ELECTROSTATIC, options=soptions)
    scalar = _bundle(sresult.potential["top"], comm)
    scalar.model = smodel
    return types.SimpleNamespace(comm=comm, driven=driven, scalar=scalar)


def _mode_context(directory):
    """The eigen launch's context: the closed cavity's first mode."""
    comm = _comm()
    model, problem, options = mpi_cases.closed_cavity(_own_directory(directory, comm))
    result = gfem.solve(model, problem, options=options)
    mode = _bundle(result.e_field(0), comm)
    mode.model = model
    return types.SimpleNamespace(comm=comm, mode=mode)


def _gathers_back(comm, bundle):
    """Whether the scattered piece gathers back to the column it came from.

    Pure data movement, so the bits are compared. ``dense`` says that the
    column has no entry no DOF number points at.
    """
    from gfem._engine import fields as engine_fields

    field = bundle.piece
    numbers = engine_fields.one_process_dofs(
        field.mesh,
        field.support,
        field._excluded,
        field.order,
        field._communicator,
        space=field.space,
    )
    width, ndof = engine_fields.dof_shape(
        field.mesh,
        field.support,
        field._excluded,
        field.space,
        field.order,
        comm=field._communicator,
    )
    positions = _mpi.gather_rows(comm, numbers)
    again = engine_fields.one_process_column(field)
    flags = None
    if comm.rank == 0:
        covered = np.zeros(len(bundle.whole), bool)
        covered[positions] = True
        same = (
            again.dtype == bundle.whole.dtype
            and again.shape == bundle.whole.shape
            and again.tobytes() == bundle.whole.tobytes()
        )
        flags = (bool(covered.all()), bool(same))
    dense, same = comm.bcast(flags, root=0)
    piece = np.asarray(field.coefficients)
    shaped = piece.shape == (width,)
    # structural zeros: the padding is never written
    padded = not piece[ndof:].any()
    return {
        "dense": dense,
        "bits": same,
        "padding is zero": _mpi.agree_all(comm, flag=padded),
        "one width": _mpi.agree_all(comm, flag=shaped),
    }


def _held(comm, bundle):
    """Per set of the cavity, how many of its elements each rank holds."""
    from gfem._engine import optical_force as of
    from gfem._engine.cache import discretization
    from gfem._engine.mesh import inverse_order

    model = bundle.model
    mesh = model.mesh
    built = discretization(mesh, (), comm).built
    tets = inverse_order(built.cell_order, len(mesh.tetrahedra)) >= 0
    faces = inverse_order(built.facet_order, len(mesh.surface_elements)) >= 0
    around = of.shell(bundle.field, ("block",), model).shell
    sets = {
        "body": (tets, mesh.elements("block")),
        "shell": (tets, np.flatnonzero(around)),
        "sheet": (faces, mesh.elements("whole")),
        "lossy region": (tets, mesh.elements("block")),
    }
    return {
        name: comm.allgather(int(held[members].sum()))
        for name, (held, members) in sets.items()
    }


def _structural(ctx):
    comm = ctx.comm
    return {
        "driven": _gathers_back(comm, ctx.driven),
        "scalar": _gathers_back(comm, ctx.scalar),
        "held": _held(comm, ctx.driven),
    }


def launch(directory):
    """The driven and scalar launch: structural rows, then every family's row."""
    ctx = _context(directory)
    return {
        "structural": _structural(ctx),
        **{name: row(ctx) for name, row in FAMILIES.items()},
    }


def mode_launch(directory):
    """The eigen launch: the mode's piece gathers back, then every mode row."""
    ctx = _mode_context(directory)
    return {
        "structural": {"mode": _gathers_back(ctx.comm, ctx.mode)},
        **{name: row(ctx) for name, row in MODE_FAMILIES.items()},
    }


def _launched(function, directory, ranks):
    start = time.perf_counter()
    rows = on_ranks(function, directory, ranks=ranks, limit=LIMIT)
    seconds = time.perf_counter() - start
    print(f"launch {function.__name__} at {ranks} ranks: {seconds:.1f} s")  # noqa: T201
    return rows[0]  # every rank's value is the same, bit for bit


@pytest.fixture(scope="module")
def at_2(tmp_path_factory):
    return _launched(launch, tmp_path_factory.mktemp("two"), 2)


@pytest.fixture(scope="module")
def at_4(tmp_path_factory):
    return _launched(launch, tmp_path_factory.mktemp("four"), 4)


@pytest.fixture(scope="module")
def modes_at_3(tmp_path_factory):
    return _launched(mode_launch, tmp_path_factory.mktemp("three"), 3)


needs_mpi_petsc = pytest.mark.skipif(
    not _petsc.has_mpi(), reason="an eigen solve across ranks needs the MPI stack"
)


@pytest.mark.parametrize("ranks", [2, 4])
def test_a_scattered_piece_gathers_back_bit_for_bit(request, ranks):
    rows = request.getfixturevalue(f"at_{ranks}")["structural"]
    for name in ("driven", "scalar"):
        assert rows[name] == {
            "dense": True,
            "bits": True,
            "padding is zero": True,
            "one width": True,
        }, name


def test_rank_0_holds_no_element_at_2_ranks(at_2):
    for name, counts in at_2["structural"]["held"].items():
        assert counts[0] == 0, f"rank 0 holds {counts[0]} of the {name}: {counts}"
        assert sum(counts) > 0


def test_body_shell_sheet_and_lossy_region_each_span_two_ranks_at_4(at_4):
    # a partitioner change that loses this fails here: refine the grid then
    for name, counts in at_4["structural"]["held"].items():
        assert sum(c > 0 for c in counts) >= 2, f"the {name} sits on one rank: {counts}"


@needs_mpi_petsc
def test_a_cavity_mode_piece_gathers_back_bit_for_bit(modes_at_3):
    assert modes_at_3["structural"]["mode"] == {
        "dense": True,
        "bits": True,
        "padding is zero": True,
        "one width": True,
    }
