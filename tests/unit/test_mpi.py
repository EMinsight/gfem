"""Launcher resolution and refusals, with no MPI: stub communicators, fake mpi4py."""

import dataclasses
import importlib
import math
import os
import pickle
import re
import subprocess
import sys
import textwrap
import types
from pathlib import Path

import gradient_cases as cases
import jax
import mpi_cases
import numpy as np
import periodic_cases
import pytest
import ranks
import refinement_cases as rc

import gfem
from gfem import _mpi
from gfem._linalg import coarse

# The fake ranks here reach refusals past the MPI-build check, on every platform.
pytestmark = pytest.mark.usefixtures("ngsolve_with_mpi")

TASK_VARIABLES = ("OMPI_COMM_WORLD_SIZE", "SLURM_STEP_NUM_TASKS", "PMI_SIZE")
TESTS = Path(__file__).resolve().parents[1]


class Stub:
    """As much of a communicator as resolution reads."""

    rank = 0

    def __init__(self, size: int) -> None:
        self.size = size


def fake_mpi(vendor: str = "Open MPI", world: int = 4) -> types.SimpleNamespace:
    return types.SimpleNamespace(
        COMM_WORLD=Stub(world),
        COMM_SELF=Stub(1),
        get_vendor=lambda: (vendor, (0, 0, 0)),
        Is_initialized=lambda: True,
        Is_finalized=lambda: False,
    )


@pytest.fixture(autouse=True)
def no_launcher(monkeypatch):
    for name in TASK_VARIABLES:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.delitem(sys.modules, "mpi4py", raising=False)
    monkeypatch.delitem(sys.modules, "mpi4py.MPI", raising=False)
    # the hook a distributed solve chains must not outlive the test
    monkeypatch.setattr(sys, "excepthook", sys.excepthook)


def use_mpi(monkeypatch, mpi) -> None:
    module = types.ModuleType("mpi4py")
    module.MPI = mpi
    monkeypatch.setitem(sys.modules, "mpi4py", module)
    monkeypatch.setitem(sys.modules, "mpi4py.MPI", mpi)


# --- launched tasks ---------------------------------------------------------------


@pytest.mark.parametrize(
    ("environment", "tasks"),
    [
        pytest.param({}, 1, id="no launcher"),
        pytest.param({"SLURM_NTASKS": "16"}, 1, id="batch script, no launcher"),
        pytest.param({"SLURM_PROCID": "3"}, 1, id="only a task id"),
        pytest.param({"SLURM_STEP_NUM_TASKS": "1"}, 1, id="srun -n 1"),
        pytest.param({"SLURM_STEP_NUM_TASKS": "4"}, 4, id="srun -n 4"),
        pytest.param(
            {"OMPI_COMM_WORLD_SIZE": "1", "SLURM_NTASKS": "16"},
            1,
            id="mpirun -n 1 in a batch job",
        ),
        pytest.param(
            {"OMPI_COMM_WORLD_SIZE": "4", "SLURM_NTASKS": "16"},
            4,
            id="mpirun -n 4 in a batch job",
        ),
        pytest.param(
            {"OMPI_COMM_WORLD_SIZE": "4", "SLURM_STEP_NUM_TASKS": "1"},
            4,
            id="mpirun inside an srun step",
        ),
        pytest.param({"PMI_SIZE": "3"}, 3, id="Hydra"),
        pytest.param({"OMPI_COMM_WORLD_SIZE": ""}, 1, id="empty"),
    ],
)
def test_launched_tasks_reads_the_launcher_variables(environment, tasks):
    assert _mpi.launched_tasks(environment) == tasks


def test_launched_tasks_reads_the_world_size_of_a_loaded_mpi4py(monkeypatch):
    use_mpi(monkeypatch, fake_mpi(world=8))
    assert _mpi.launched_tasks({}) == 8


# --- the one-process path ---------------------------------------------------------


def test_every_call_is_trivial_on_the_one_process_path():
    rows = np.arange(6.0).reshape(3, 2)
    _mpi.check_call(None, "a call", {"the rows": rows})
    _mpi.entry_check(None, "a call", None, None, None)
    assert _mpi.gather_rows(None, rows) is rows
    arrays = {"rows": rows}
    assert _mpi.bcast_arrays(None, arrays) is arrays
    assert "mpi4py" not in sys.modules


# --- resolution -------------------------------------------------------------------


def test_one_task_resolves_to_the_one_process_path_without_mpi4py():
    assert _mpi.resolve_comm(None) is None
    assert "mpi4py" not in sys.modules


def test_a_communicator_of_size_one_needs_no_mpi4py():
    assert _mpi.resolve_comm(Stub(1)) is None
    assert "mpi4py" not in sys.modules


def test_a_non_communicator_is_a_type_error():
    with pytest.raises(TypeError, match="communicator"):
        _mpi.resolve_comm("world")


@pytest.mark.parametrize("variable", TASK_VARIABLES)
def test_a_given_world_of_one_under_more_tasks_raises(variable, monkeypatch):
    mpi = fake_mpi(world=1)
    use_mpi(monkeypatch, mpi)
    monkeypatch.setenv(variable, "4")
    with pytest.raises(gfem.SolverUnavailableError, match=r"--mpi=pmix.*COMM_SELF"):
        _mpi.resolve_comm(mpi.COMM_WORLD)


def test_comm_self_under_more_tasks_stays_a_copy(monkeypatch):
    mpi = fake_mpi(world=1)
    use_mpi(monkeypatch, mpi)
    monkeypatch.setenv("OMPI_COMM_WORLD_SIZE", "4")
    assert _mpi.resolve_comm(mpi.COMM_SELF) is None
    assert _mpi.resolve_comm(Stub(1)) is None


def test_a_given_world_of_one_alone_is_the_one_process_path(monkeypatch):
    mpi = fake_mpi(world=1)
    use_mpi(monkeypatch, mpi)
    assert _mpi.resolve_comm(mpi.COMM_WORLD) is None


def test_launched_resolves_to_the_world(monkeypatch):
    mpi = fake_mpi()
    use_mpi(monkeypatch, mpi)
    monkeypatch.setenv("OMPI_COMM_WORLD_SIZE", "4")
    assert _mpi.resolve_comm(None) is mpi.COMM_WORLD


def test_a_launched_world_of_one_names_pmix_and_comm_self(monkeypatch):
    use_mpi(monkeypatch, fake_mpi(world=1))
    monkeypatch.setenv("SLURM_STEP_NUM_TASKS", "4")
    with pytest.raises(gfem.SolverUnavailableError, match=r"--mpi=pmix.*COMM_SELF"):
        _mpi.resolve_comm(None)


WHEEL = "NETGEN_PYTHON;NG_PYTHON;PARALLEL;NG_MPI_WRAPPER"
DIRECT = "NETGEN_PYTHON;NG_PYTHON;PARALLEL"


def netgen_built(
    monkeypatch, definitions: str | None, use_mpi: bool | None = None
) -> None:
    """Make ``netgen.config`` report ngcore's compile definitions and USE_MPI.

    ``None`` leaves the field out, as a build that does not report it.
    """
    config = types.ModuleType("netgen.config")
    if definitions is not None:
        config.ngcore_compile_definitions = definitions
    if use_mpi is not None:
        config.USE_MPI = use_mpi
    monkeypatch.setitem(sys.modules, "netgen.config", config)


@pytest.mark.parametrize("vendor", ["MPICH", "Intel MPI"])
def test_the_wheels_mpi_wrapper_refuses_any_mpi_but_open_mpi(vendor, monkeypatch):
    netgen_built(monkeypatch, WHEEL)
    use_mpi(monkeypatch, fake_mpi(vendor))
    with pytest.raises(gfem.SolverUnavailableError, match=rf"{vendor}.*wrapper"):
        _mpi.resolve_comm(Stub(2))


@pytest.mark.parametrize("vendor", ["MPICH", "Intel MPI", "Open MPI"])
def test_an_ngsolve_built_against_its_mpi_runs_on_any_vendor(vendor, monkeypatch):
    netgen_built(monkeypatch, DIRECT)
    use_mpi(monkeypatch, fake_mpi(vendor))
    comm = Stub(2)
    assert _mpi.resolve_comm(comm) is comm


def test_open_mpi_passes_through_the_wheels_wrapper(monkeypatch):
    netgen_built(monkeypatch, WHEEL)
    use_mpi(monkeypatch, fake_mpi("Open MPI"))
    comm = Stub(2)
    assert _mpi.resolve_comm(comm) is comm


@pytest.mark.parametrize("definitions", [None, ""], ids=["no field", "empty"])
def test_an_unknown_ngsolve_build_counts_as_the_wrapper(definitions, monkeypatch):
    netgen_built(monkeypatch, definitions)
    use_mpi(monkeypatch, fake_mpi("MPICH"))
    with pytest.raises(gfem.SolverUnavailableError, match="MPICH"):
        _mpi.resolve_comm(Stub(2))


@pytest.mark.parametrize("vendor", ["MPICH", "Intel MPI", "Open MPI"])
@pytest.mark.parametrize("definitions", [WHEEL, DIRECT], ids=["wrapper", "direct"])
def test_an_ngsolve_built_without_mpi_is_refused_above_one_rank(
    vendor, definitions, monkeypatch
):
    netgen_built(monkeypatch, definitions, use_mpi=False)
    use_mpi(monkeypatch, fake_mpi(vendor))
    with pytest.raises(
        gfem.SolverUnavailableError, match=r"built without MPI.*COMM_SELF"
    ):
        _mpi.resolve_comm(Stub(2))


def test_an_ngsolve_built_without_mpi_is_refused_on_the_launched_world(monkeypatch):
    netgen_built(monkeypatch, WHEEL, use_mpi=False)
    use_mpi(monkeypatch, fake_mpi("Open MPI"))
    monkeypatch.setenv("SLURM_STEP_NUM_TASKS", "2")
    with pytest.raises(gfem.SolverUnavailableError, match="built without MPI"):
        _mpi.resolve_comm(None)


@pytest.mark.parametrize("vendor", ["MPICH", "Open MPI"])
def test_an_ngsolve_built_with_mpi_passes_as_before(vendor, monkeypatch):
    netgen_built(monkeypatch, DIRECT, use_mpi=True)
    use_mpi(monkeypatch, fake_mpi(vendor))
    comm = Stub(2)
    assert _mpi.resolve_comm(comm) is comm


def test_an_ngsolve_without_mpi_is_not_refused_on_one_rank(monkeypatch):
    netgen_built(monkeypatch, WHEEL, use_mpi=False)
    use_mpi(monkeypatch, fake_mpi("Open MPI"))
    assert _mpi.resolve_comm(Stub(1)) is None


@pytest.mark.skipif(
    not sys.platform.startswith("linux"),
    reason="only the Linux PyPI wheel of NGSolve is built with MPI",
)
def test_the_installed_pypi_wheel_reports_its_mpi_wrapper():
    # The test environments install NGSolve from PyPI, whose Linux ngcore is
    # built with the run-time MPI wrapper; the check must see it there.
    assert _mpi.ngsolve_wraps_mpi()


def test_no_vendor_refusal_at_size_one(monkeypatch):
    use_mpi(monkeypatch, fake_mpi("MPICH"))
    assert _mpi.resolve_comm(Stub(1)) is None


def _child(code: str, *paths, **environment) -> subprocess.CompletedProcess:
    python_path = os.pathsep.join(str(p) for p in paths)
    # Windows needs these to start Python and its DLLs; neither says launched.
    system = {k: os.environ[k] for k in ("PATH", "SYSTEMROOT") if k in os.environ}
    env = {**system, "JAX_PLATFORMS": "cpu", "PYTHONPATH": python_path, **environment}
    return subprocess.run(
        [sys.executable, "-c", textwrap.dedent(code)],
        capture_output=True,
        text=True,
        check=False,
        env=env,
    )


RESOLVE = """
    import sys
    {block}
    from gfem import _mpi
    from gfem.errors import SolverUnavailableError
    try:
        _mpi.resolve_comm(None)
    except SolverUnavailableError as err:
        print(err)
    else:
        print("resolved")
"""


def test_launched_without_mpi4py_is_unavailable():
    block = "sys.modules['mpi4py'] = None"
    proc = _child(RESOLVE.format(block=block), OMPI_COMM_WORLD_SIZE="2")
    assert proc.returncode == 0, proc.stderr
    assert "gfem[mpi]" in proc.stdout
    assert "Open MPI" in proc.stdout


def test_launched_with_a_library_less_mpi4py_is_unavailable(tmp_path):
    package = tmp_path / "mpi4py"
    package.mkdir()
    (package / "__init__.py").write_text("")
    (package / "MPI.py").write_text("raise RuntimeError('cannot load MPI library')\n")
    proc = _child(RESOLVE.format(block=""), tmp_path, OMPI_COMM_WORLD_SIZE="2")
    assert proc.returncode == 0, proc.stderr
    assert "cannot load MPI library" in proc.stdout
    assert "Open MPI" in proc.stdout


@pytest.mark.parametrize("environment", [{}, {"OMPI_COMM_WORLD_SIZE": "1"}])
def test_a_one_process_solve_never_imports_mpi4py(environment, tmp_path):
    code = f"""
    import sys
    import gfem, mpi_cases
    gfem.solve(
        mpi_cases.stack({str(tmp_path)!r}),
        gfem.Electrostatic(terminals=mpi_cases.TERMINALS),
        options=gfem.SolverOptions(order=1),
    )
    print([m for m in sys.modules if m.startswith("mpi4py")])
    """
    proc = _child(code, TESTS, TESTS.parent / "tools", **environment)
    assert proc.returncode == 0, proc.stderr
    assert proc.stdout.strip() == "[]"


#: B2's and r0.5's coarse DOFs (wirebasket, 28 ranks x 4 threads per node).
B2, R05 = 30_399_588, 7_050_000


@pytest.mark.parametrize(
    ("dofs", "size", "columns", "seen", "expected"),
    [
        # B2 on 8 nodes: both would take 56 ranks, so PT-Scotch even when seen
        (B2, 224, 2, False, ("pt-scotch", 4)),
        (B2, 224, 30, True, ("pt-scotch", 4)),
        # B2 on 16 and 32 nodes: one set-up of 2 ports stays on 56 PT-Scotch ranks
        (B2, 448, 2, False, ("pt-scotch", 8)),
        (B2, 448, 5, False, ("pt-scotch", 8)),
        (B2, 448, 6, False, ("metis", 4)),  # 112 ranks from 6 columns
        (B2, 448, 2, True, ("metis", 4)),  # or from the second set-up
        (B2, 896, 2, False, ("pt-scotch", 16)),
        (B2, 896, 30, False, ("metis", 4)),  # a broad sweep: 224 ranks
        (B2, 896, 2, True, ("metis", 4)),
        # r0.5
        (R05, 224, 2, True, ("pt-scotch", 4)),
        (R05, 896, 2, False, ("pt-scotch", 16)),
        (R05, 896, 2, True, ("metis", 4)),
        # r10M at 28x4: 119 k per rank, nothing to reduce
        (3_300_000, 28, 30, True, ("pt-scotch", 1)),
        (22_356_889, 896, 2, False, ("pt-scotch", 16)),  # 56 ranks, not 64
        # tiny meshes of the launched tier: one rank, whatever the set-up
        (1_000, 8, 30, True, ("pt-scotch", 8)),
        (50_000, 16, 30, True, ("pt-scotch", 16)),
        (1_000, 1, 1, False, ("pt-scotch", 1)),
        # METIS's floor of 30 k DOFs per coarse rank
        (59_999, 16, 30, True, ("pt-scotch", 16)),
        (60_000, 16, 30, True, ("metis", 8)),
        (90_000, 64, 30, True, ("metis", 22)),
    ],
)
def test_the_coarse_rule_picks_metis_on_seven_ranks_per_node_only_when_it_repays(
    dofs, size, columns, seen, expected
):
    # 28 ranks to a node, the last one possibly part full
    nodes = tuple(r // 28 for r in range(size))
    ordering, factor = coarse.rule(dofs, size, columns, seen=seen, nodes=nodes)
    assert (ordering, factor) == expected
    kept = math.ceil(size / factor)
    if ordering == coarse.PT_SCOTCH:
        assert kept <= coarse.MAX_RANKS == 56
        assert kept <= max(1, dofs // coarse.DOFS_PER_RANK)
    else:
        assert kept <= math.ceil(size / 4)


def _blocks(nodes: int, per_node: int) -> tuple[int, ...]:
    """The node of each rank, ``per_node`` consecutive ranks to a node."""
    return tuple(r // per_node for r in range(nodes * per_node))


def is_even_layout(factor: int, nodes: tuple[int, ...]) -> bool:
    """Every node holding a kept rank holds as many: counted here, not by `coarse`."""
    kept = [nodes[r] for r in range(0, len(nodes), factor)]
    return len({kept.count(n) for n in set(kept)}) == 1


def _cyclic(nodes: int, per_node: int) -> tuple[int, ...]:
    """The node of each rank, dealt round the nodes one rank at a time."""
    return tuple(r % nodes for r in range(nodes * per_node))


@pytest.mark.parametrize("kind", ["capped", "parmetis"])
@pytest.mark.parametrize(
    ("dofs", "nodes", "factor"),
    [
        # B2 at 28x4 on 8, 16 and 32 nodes: every fourth rank, 7 per node
        (B2, _blocks(8, 28), 4),
        (B2, _blocks(16, 28), 4),
        (B2, _blocks(32, 28), 4),
        # r0.5 on 32 nodes: 224 ranks of 31.5 k DOFs each
        (R05, _blocks(32, 28), 4),
        # 14 ranks per node on 8 nodes: the target is 56 directly, every second rank
        (B2, _blocks(8, 14), 2),
        # on 16 and 32 nodes: 7 per node, 112 and 224 coarse ranks
        (B2, _blocks(16, 14), 2),
        (B2, _blocks(32, 14), 2),
        # 8 ranks per node: the even count nearest 7 per node is 8, every rank
        (B2, _blocks(8, 8), 1),
        (B2, _blocks(16, 8), 1),
        (B2, _blocks(32, 8), 1),
        # 112 ranks per node: every 16th rank, 7 per node
        (B2, _blocks(8, 112), 16),
        (B2, _blocks(32, 112), 16),
        # one node: 28 ranks all coarse (PT-Scotch's c_P of 56 caps the fallback)
        (B2, _blocks(1, 28), 1),
        (B2, _blocks(1, 112), 2),  # the c_P fallback: 56 coarse ranks
        # one node of few ranks: up to 7 coarse ranks, as the 30 k floor allows
        (250_000, _blocks(1, 4), 1),
        (250_000, _blocks(1, 8), 1),
        (90_000, _blocks(1, 8), 3),
        # ranks dealt round 8 nodes: every fourth rank is 28 on each of 2 nodes
        (B2, _cyclic(8, 28), 4),
        # at 14 per node, 14 on each of 2 nodes: fewer than PT-Scotch's 56, so
        # every second rank, 14 on each of 4 nodes
        (B2, _cyclic(8, 14), 2),
        # the launched tier's tiny meshes: one coarse rank
        (1_000, _blocks(1, 8), 8),
        (50_000, _blocks(2, 8), 16),
        (1_000, (0,), 1),
        # the 30 k floor: 600 k DOFs take 20 ranks at most; every sixth rank is 5,
        # 5 and 4 per node, so every seventh, 4 per node
        (600_000, _blocks(4, 28), 7),
        # 90 k DOFs on one node of 64 ranks: 3 ranks, every 22nd
        (90_000, _blocks(1, 64), 22),
        (59_999, _blocks(1, 16), 16),
        (60_000, _blocks(1, 16), 8),
    ],
)
def test_the_coarse_rule_takes_the_even_layout_nearest_seven_coarse_ranks_per_node(
    kind, dofs, nodes, factor
):
    size = len(nodes)
    ordering = coarse.PARMETIS if kind == "parmetis" else coarse.PT_SCOTCH
    # the same for one column or many, a pattern new or seen: no METIS switch
    for columns, seen in ((1, False), (30, True)):
        chosen = coarse.rule(dofs, size, columns, seen=seen, kind=kind, nodes=nodes)
        assert chosen == (ordering, factor)
    assert is_even_layout(factor, nodes)


@pytest.mark.parametrize("kind", ["capped", "parmetis"])
@pytest.mark.parametrize("nodes_count", [8, 16, 32])
@pytest.mark.parametrize("per_node", [14, 28, 112])
def test_the_coarse_ranks_follow_the_nodes_not_the_ranks_per_node(
    kind, nodes_count, per_node
):
    nodes = _blocks(nodes_count, per_node)
    _, factor = coarse.rule(B2, len(nodes), 1, seen=False, kind=kind, nodes=nodes)
    assert math.ceil(len(nodes) / factor) == coarse.COARSE_RANKS_PER_NODE * nodes_count


#: name: (dofs, factor per node count) at 28 ranks per node, as the rule gave them
#: before the target followed the nodes: capped and ParMETIS agree; the stock
#: stack's METIS (taken from 16 nodes, 30 columns) keeps its own count.
_AT_28 = {
    "B2": (B2, {1: 1, 8: 4, 16: 4, 32: 4, 64: 4}),
    "R05": (R05, {1: 1, 8: 4, 16: 4, 32: 4, 64: 14}),
    "600k": (600_000, {1: 4, 8: 14, 16: 28, 32: 45, 64: 90}),
    "60k": (60_000, {1: 14, 8: 112, 16: 224, 32: 448, 64: 896}),
}


@pytest.mark.parametrize("kind", ["capped", "parmetis"])
@pytest.mark.parametrize("name", list(_AT_28))
@pytest.mark.parametrize("nodes_count", [1, 8, 16, 32, 64])
def test_28_ranks_per_node_keep_every_fourth_rank(kind, name, nodes_count):
    dofs, factors = _AT_28[name]
    nodes = _blocks(nodes_count, 28)
    _, factor = coarse.rule(dofs, len(nodes), 30, seen=True, kind=kind, nodes=nodes)
    assert factor == factors[nodes_count]


@pytest.mark.parametrize(
    ("dofs", "nodes_count", "expected"),
    [
        (B2, 16, ("metis", 4)),
        (B2, 64, ("metis", 4)),
        (R05, 64, ("metis", 8)),
        (600_000, 8, ("metis", 12)),
        (600_000, 16, ("metis", 23)),
        (600_000, 32, ("metis", 45)),
        (B2, 8, ("pt-scotch", 4)),
        (60_000, 8, ("metis", 112)),
    ],
)
def test_28_ranks_per_node_keep_the_stock_stacks_metis_count(
    dofs, nodes_count, expected
):
    nodes = _blocks(nodes_count, 28)
    chosen = coarse.rule(dofs, len(nodes), 30, seen=True, kind="stock", nodes=nodes)
    assert chosen == expected


def test_the_even_coarse_layout_counts_only_the_nodes_holding_a_coarse_rank():
    # every 28th rank of 4x28 is one rank on each node; every 56th, one on every
    # second node: both even
    nodes = _blocks(4, 28)
    assert coarse.is_even(28, nodes)
    assert coarse.is_even(56, nodes)
    assert coarse.is_even(4, nodes)
    assert not coarse.is_even(3, nodes)  # 10 then 9 per node
    assert not coarse.is_even(4, _blocks(2, 14))  # 4 then 3 per node


@pytest.mark.parametrize(
    ("dofs", "layout", "columns", "seen", "expected"),
    [
        # layout: (nodes, ranks per node)
        (B2, (8, 28), 30, True, ("pt-scotch", 4)),
        (B2, (16, 28), 6, False, ("metis", 4)),
        (B2, (32, 28), 2, False, ("pt-scotch", 16)),
        (B2, (32, 28), 2, True, ("metis", 4)),
        (B2, (16, 14), 6, False, ("metis", 2)),
        (B2, (32, 14), 2, True, ("metis", 2)),
        (B2, (32, 14), 2, False, ("pt-scotch", 8)),
        (B2, (8, 112), 6, False, ("pt-scotch", 16)),
    ],
)
def test_a_stock_stack_keeps_the_rule_that_reads_counts_and_nodes_only(
    dofs, layout, columns, seen, expected
):
    nodes = _blocks(*layout)
    chosen = coarse.rule(
        dofs, len(nodes), columns, seen=seen, kind="stock", nodes=nodes
    )
    assert chosen == expected


@pytest.mark.parametrize(
    ("dofs", "nodes", "ranks"),
    [
        (B2, _blocks(8, 28), 56),
        (B2, _blocks(32, 28), 224),
        (B2, _blocks(8, 14), 56),  # the most even ranks up to PT-Scotch's 56
        (B2, _blocks(16, 14), 112),
        (B2, _blocks(32, 14), 224),
        (B2, _blocks(8, 8), 64),
        (1_000, _blocks(1, 8), 1),
    ],
)
def test_a_stock_stack_is_told_the_coarse_ranks_a_capped_one_would_take(
    dofs, nodes, ranks
):
    assert coarse.capped_ranks(dofs, nodes) == ranks


class _NodeOf:
    """A node communicator: its first rank's rank in the whole is the leader."""

    def __init__(self, leader: int) -> None:
        self.leader = leader
        self.freed = False

    def bcast(self, value, root=0):  # noqa: ARG002
        return self.leader

    def Free(self):  # noqa: N802 - mpi4py's name
        self.freed = True


class _Placed(Stub):
    """Rank ``rank`` of ranks whose node leaders are ``leaders``."""

    def __init__(self, rank: int, leaders: list[int]) -> None:
        super().__init__(len(leaders))
        self.rank = rank
        self.leaders = leaders
        self.node = _NodeOf(leaders[rank])
        self.key = 7

    def Split_type(self, _kind):  # noqa: N802 - mpi4py's name
        return self.node

    def allgather(self, value):
        assert value == self.leaders[self.rank]
        return list(self.leaders)


def _placed_mpi(monkeypatch):
    shared = types.SimpleNamespace(COMM_TYPE_SHARED=0)
    monkeypatch.setattr(_mpi, "_load_mpi", lambda: shared)
    monkeypatch.setattr(_mpi, "comm_key", lambda comm: comm.key)
    monkeypatch.setattr(_mpi, "_NODE_IDS", {})


def test_each_rank_reads_every_ranks_node_numbered_from_zero(monkeypatch):
    _placed_mpi(monkeypatch)
    comm = _Placed(3, [0, 0, 2, 2, 4, 4])
    assert _mpi.node_ids(comm) == (0, 0, 1, 1, 2, 2)
    assert comm.node.freed
    assert _mpi.node_ids(None) == (0,)


def test_the_node_of_each_rank_is_read_once_per_communicator(monkeypatch):
    _placed_mpi(monkeypatch)
    comm = _Placed(0, [0, 1])
    assert _mpi.node_ids(comm) == (0, 1)
    comm.leaders = [0, 0]  # a second read would see this
    assert _mpi.node_ids(comm) == (0, 1)


@pytest.mark.parametrize(
    ("ordering", "workspace"),
    [("pt-scotch", 120), ("metis", 60), ("parmetis", 60)],
)
def test_pt_scotch_starts_its_coarse_workspace_at_120_the_others_at_60(
    ordering, workspace
):
    assert coarse.workspace(ordering) == workspace


@pytest.mark.parametrize("symmetric", [False, True])
def test_parmetis_orders_in_parallel_with_no_config_file(symmetric, monkeypatch):
    monkeypatch.delenv(coarse.CONFIG_VARIABLE, raising=False)
    pairs = coarse.options(symmetric, workspace=60, factor=4, ordering=coarse.PARMETIS)
    options = dict(pairs)
    assert len(options) == len(pairs)
    assert options["telescope_mat_mumps_icntl_28"] == 2
    assert options["telescope_mat_mumps_icntl_29"] == 2
    assert options["telescope_mat_mumps_icntl_14"] == 60
    assert not any("icntl_7" in name for name in options)
    with coarse.mumps_config(coarse.PARMETIS):
        assert coarse.CONFIG_VARIABLE not in os.environ


@pytest.mark.parametrize("symmetric", [False, True])
def test_metis_orders_sequentially_without_pt_scotch_behind_the_telescope(symmetric):
    pairs = coarse.options(symmetric, workspace=60, factor=4, ordering=coarse.METIS)
    options = dict(pairs)
    assert len(options) == len(pairs)
    assert options["pc_type"] == "telescope"
    assert options["telescope_mat_mumps_icntl_28"] == 1
    assert options["telescope_mat_mumps_icntl_7"] == 5
    assert options["telescope_mat_mumps_icntl_14"] == 60
    assert not any("icntl_29" in name for name in options)
    scotch = dict(coarse.options(symmetric, workspace=60, factor=4))
    assert scotch["telescope_mat_mumps_icntl_28"] == 2
    assert scotch["telescope_mat_mumps_icntl_29"] == 1


class Agreeing(Stub):
    """A communicator whose reductions come out as listed; it counts them."""

    def __init__(self, key: int, *results: bool) -> None:
        super().__init__(4)
        self.key = key
        self.results = list(results)
        self.reductions = 0

    def allreduce(self, value, op=None):  # noqa: ARG002
        self.reductions += 1
        return self.results.pop(0) if self.results else value


@pytest.fixture
def stack_of(monkeypatch):
    """Set what this rank's stack holds: ParMETIS, the ordering cap."""
    from gfem import _petsc

    monkeypatch.setattr(coarse, "_kinds", {})
    monkeypatch.setattr(_mpi, "comm_key", lambda comm: comm.key)
    monkeypatch.setattr(_mpi, "_load_mpi", lambda: types.SimpleNamespace(LAND=None))

    def set_(*, parmetis: bool, cap: bool) -> None:
        monkeypatch.setattr(_petsc, "has_parmetis", lambda: parmetis)
        monkeypatch.setattr(_petsc, "has_paraord_cap", lambda: cap)

    return set_


@pytest.mark.parametrize(
    ("parmetis", "cap", "kind"),
    [
        (True, True, "parmetis"),
        (True, False, "parmetis"),
        (False, True, "capped"),
        (False, False, "stock"),
    ],
)
def test_the_stack_kind_is_parmetis_then_capped_then_stock(
    stack_of, parmetis, cap, kind
):
    stack_of(parmetis=parmetis, cap=cap)
    assert coarse.stack_kind(Agreeing(1)) == kind


@pytest.mark.parametrize(
    ("here", "results", "kind"),
    [
        ((True, True), [False, True], "capped"),
        ((True, False), [False, False], "stock"),
        ((False, True), [False, False], "stock"),
    ],
    ids=["parmetis here only", "parmetis here only, no cap", "cap here only"],
)
def test_ranks_that_disagree_fall_through_to_the_next_kind_said_once(
    stack_of, caplog, here, results, kind
):
    parmetis, cap = here
    stack_of(parmetis=parmetis, cap=cap)
    comm = Agreeing(1, *results)
    with caplog.at_level("INFO", logger="gfem.solver"):
        assert coarse.stack_kind(comm) == kind
        assert coarse.stack_kind(comm) == kind
    (record,) = caplog.records
    assert record.levelname == "WARNING"
    assert "another rank" in record.message
    assert f"{kind} stack" in record.message


def test_agreeing_ranks_log_nothing(stack_of, caplog):
    stack_of(parmetis=False, cap=False)
    with caplog.at_level("INFO", logger="gfem.solver"):
        assert coarse.stack_kind(Agreeing(1)) == "stock"
    assert caplog.records == []


def test_the_stack_kind_is_agreed_once_per_communicator(stack_of):
    stack_of(parmetis=False, cap=True)
    first, second = Agreeing(1), Agreeing(2)
    assert coarse.stack_kind(first) == "capped"
    assert first.reductions == 2
    assert coarse.stack_kind(first) == "capped"
    assert first.reductions == 2  # cached on its key
    assert coarse.stack_kind(second) == "capped"
    assert second.reductions == 2


def test_a_stock_stack_says_once_that_a_rebuild_allows_more_coarse_ranks(
    monkeypatch, caplog
):
    monkeypatch.setattr(coarse, "_said_stock", [])
    with caplog.at_level("INFO", logger="gfem.solver"):
        coarse.say_stock(56, 56)  # the cap would change nothing
        assert caplog.records == []
        coarse.say_stock(32, 56)
        coarse.say_stock(16, 224)
    (record,) = caplog.records
    assert record.levelname == "INFO"
    assert "tools/petsc_wheelhouse.sh --mpi" in record.message
    assert "32" in record.message
    assert "56" in record.message


def test_the_packaged_mumps_config_sets_metis_niter_to_one():
    assert coarse.MUMPS_CONFIG.read_text() == "METIS_OPTIONS(7)=1\n"


# --- refusals ---------------------------------------------------------------------


def test_the_error_is_a_not_implemented_error_with_its_key():
    err = gfem.DistributedUnsupportedError("adaptive_sweep", "no path; use COMM_SELF")
    assert isinstance(err, NotImplementedError)
    assert err.feature == "adaptive_sweep"
    assert str(err) == "no path; use COMM_SELF"
    copy = pickle.loads(pickle.dumps(err))  # noqa: S301
    assert (copy.feature, str(copy)) == (err.feature, str(err))


@pytest.mark.parametrize("key", mpi_cases.KEYS)
def test_a_solve_above_one_rank_raises_its_key_and_a_remedy(key, tmp_path, monkeypatch):
    model, problem, options = mpi_cases.refused(key, tmp_path)
    use_mpi(monkeypatch, fake_mpi())
    with pytest.raises(gfem.DistributedUnsupportedError, match="COMM_SELF") as caught:
        gfem.solve(model, problem, options=options, comm=Stub(4))
    assert caught.value.feature == mpi_cases.feature(key)


def test_a_launched_job_raises_without_being_given_a_communicator(
    tmp_path, monkeypatch
):
    model, problem, options = mpi_cases.refused("arpack", tmp_path)
    use_mpi(monkeypatch, fake_mpi())
    monkeypatch.setenv("OMPI_COMM_WORLD_SIZE", "4")
    with pytest.raises(gfem.DistributedUnsupportedError) as caught:
        gfem.solve(model, problem, options=options)
    assert caught.value.feature == "arpack"


def test_a_job_passes_its_communicator_on(tmp_path, monkeypatch):
    model, problem, options = mpi_cases.refused("arpack", tmp_path)
    use_mpi(monkeypatch, fake_mpi())
    with pytest.raises(gfem.DistributedUnsupportedError):
        gfem.Job(model, problem, options).run(comm=Stub(4))


def test_a_refusal_under_jax_keeps_its_class(tmp_path, monkeypatch):
    line = cases.layered_line(tmp_path)
    use_mpi(monkeypatch, fake_mpi())
    n = len(line.mesh.elements("sub")) + len(line.mesh.elements("cover"))
    adaptive = gfem.Driven([1e9, 5e9], sweep="adaptive")

    def objective(eps):
        model = cases.with_fields(line, {"eps_r": eps})
        return gfem.solve(model, adaptive, comm=Stub(4)).s.values.real.sum()

    with pytest.raises(gfem.DistributedUnsupportedError):
        jax.grad(objective)(np.ones(n))


def test_a_port_solve_is_all_that_passes_so_far(tmp_path):
    line = cases.layered_line(tmp_path)
    wave = line.replace(ports=[gfem.WavePort("w", "port1")])
    frequency = gfem.Driven(5e9)
    for solver in ("auto", "bddc_gmres", "direct", "petsc"):
        options = gfem.SolverOptions(linear_solver=solver)
        assert _mpi.refuse(line, frequency, options) is None
        assert _mpi.refuse(wave, frequency, options) is None
    for options in (gfem.SolverOptions(), *SHARED_REFUSALS.values()):
        # a port mode ignores the device and the linear solver: rank 0 runs it
        assert _mpi.refuse(wave, gfem.PortMode("w", 5e9), options) is None
    kept = gfem.Driven(5e9, keep_fields=[5e9])
    assert _mpi.refuse(line, kept, gfem.SolverOptions()) is None


def test_an_eigenmode_solve_passes_with_auto_and_slepc(tmp_path):
    line = cases.layered_line(tmp_path)
    problem = gfem.Eigenmode(target=5e9)
    for solver in ("auto", "slepc"):
        for linear in ("auto", "direct", "bddc_gmres"):
            options = gfem.SolverOptions(eigen_solver=solver, linear_solver=linear)
            assert _mpi.refuse(line, problem, options) is None


MODE_FIELD_OUTPUTS = ("q_port", "participation", "bulk", "principal", "sheet")


@pytest.mark.parametrize("name", [*MODE_FIELD_OUTPUTS, "e_field"])
def test_a_mode_field_cotangent_above_one_rank_raises_its_key(name, tmp_path):
    from gfem._eigen.rule import EigenmodeRule

    line = cases.layered_line(tmp_path)
    rule = EigenmodeRule(line, gfem.Eigenmode(target=5e9), gfem.SolverOptions())
    # the check reads the communicator's size, the output and the wanted kinds:
    # replicated values, so every rank raises it, and nothing communicates
    rule.comm = Stub(4)
    eps = frozenset({("material", "sub", "eps_r")})
    with pytest.raises(gfem.DistributedUnsupportedError, match="COMM_SELF") as caught:
        rule.nondifferentiable_output(name, eps)
    assert caught.value.feature == "mode_field_gradient"
    assert "stop_gradient" in str(caught.value)


def test_the_eigenfrequencies_still_differentiate_above_one_rank(tmp_path):
    from gfem._eigen.rule import EigenmodeRule

    line = cases.layered_line(tmp_path)
    rule = EigenmodeRule(line, gfem.Eigenmode(target=5e9), gfem.SolverOptions())
    rule.comm = Stub(4)
    eps = frozenset({("material", "sub", "eps_r")})
    assert rule.nondifferentiable_output("omega", eps) is None
    assert rule.nondifferentiable_output("cluster", eps) is None
    # the backward error has no derivative anywhere: one process's reason
    reason = rule.nondifferentiable_output("error", eps)
    assert reason is not None
    assert "backward error" in reason


def test_a_bloch_eigenmode_on_a_periodic_cell_keeps_its_refusal(tmp_path):
    cell = periodic_cases.c1(periodic_cases.c1_mesh(tmp_path))
    problem = gfem.Eigenmode(target=5e9, wave_vector=periodic_cases.C1_K)
    with pytest.raises(gfem.DistributedUnsupportedError, match="COMM_SELF") as caught:
        _mpi.refuse(cell, problem, gfem.SolverOptions())
    assert caught.value.feature == "bloch"


def test_one_periodic_pair_passes_for_a_driven_solve_plain_or_bloch(tmp_path):
    cell = mpi_cases._cell(tmp_path)  # one pair
    options = gfem.SolverOptions(linear_solver="direct")
    assert _mpi.refuse(cell, gfem.Driven(5e9), options) is None
    bloch = gfem.Driven(5e9, wave_vector=periodic_cases.C1_K)
    assert _mpi.refuse(cell, bloch, options) is None
    angle = gfem.Driven(
        [5e9, 6e9], wave_vector=periodic_cases.C1_K, wave_vector_frequency=5e9
    )
    assert _mpi.refuse(cell, angle, options) is None


def test_pmg_on_one_periodic_pair_passes_for_a_driven_solve(tmp_path):
    cell = mpi_cases._cell(tmp_path)  # one pair
    options = gfem.SolverOptions(linear_solver="pmg_gmres")
    assert _mpi.refuse(cell, gfem.Driven(5e9), options) is None
    bloch = gfem.Driven(5e9, wave_vector=periodic_cases.C1_K)
    assert _mpi.refuse(cell, bloch, options) is None


def test_pmg_on_floquet_ports_keeps_the_floquet_refusal(tmp_path):
    # no solver runs a Floquet port across ranks, pmg_gmres included
    model, problem, _ = mpi_cases.refused("floquet_port", tmp_path)
    options = gfem.SolverOptions(linear_solver="pmg_gmres")
    with pytest.raises(gfem.DistributedUnsupportedError) as caught:
        _mpi.refuse(model, problem, options)
    assert caught.value.feature == "floquet_port"


def test_one_periodic_pair_passes_for_a_plain_eigenmode_solve(tmp_path):
    cell = mpi_cases._cell(tmp_path)  # one pair
    options = gfem.SolverOptions(linear_solver="direct")
    eigen = gfem.Eigenmode(target=5e9, n_modes=1)
    assert _mpi.refuse(cell, eigen, options) is None


def test_a_bloch_eigenmode_keeps_its_refusal(tmp_path):
    cell = mpi_cases._cell(tmp_path)  # one pair
    problem = gfem.Eigenmode(target=5e9, n_modes=1, wave_vector=periodic_cases.C1_K)
    with pytest.raises(gfem.DistributedUnsupportedError, match="eigenmode") as caught:
        _mpi.refuse(cell, problem, gfem.SolverOptions())
    assert caught.value.feature == "bloch"


def test_two_periodic_pairs_refuse_a_driven_and_an_eigenmode_solve(tmp_path):
    cell = periodic_cases.c2(periodic_cases.c2_mesh(tmp_path))  # two pairs
    options = gfem.SolverOptions(linear_solver="direct")
    bloch = gfem.Driven(5e9, wave_vector=periodic_cases.C2_K)
    for problem in (gfem.Driven(5e9), bloch, gfem.Eigenmode(target=5e9, n_modes=1)):
        with pytest.raises(gfem.DistributedUnsupportedError) as caught:
            _mpi.refuse(cell, problem, options)
        assert caught.value.feature == "periodic"


#: Options every problem refuses above one rank, by the key each raises.
SHARED_REFUSALS = {
    "device": gfem.SolverOptions(linear_solver="direct", device="cuda"),
    "bddc_order_1": gfem.SolverOptions(order=1, linear_solver="bddc_gmres"),
    "bddc_order_1_auto": gfem.SolverOptions(order=1),
    "petsc_preconditioner": gfem.SolverOptions(
        linear_solver="petsc", petsc_options={"pc_type": "ilu"}
    ),
}


def _problem(key, directory):
    """``(model, problem)`` of a refused case, or of an electrostatic solve."""
    if key == "electrostatic":
        return mpi_cases.stack(directory), mpi_cases.ELECTROSTATIC
    return mpi_cases.refused(key, directory)[:2]


@pytest.mark.parametrize("problem_key", ["electrostatic", "arpack"])
@pytest.mark.parametrize("key", SHARED_REFUSALS)
def test_the_shared_refusals_hold_for_every_problem(
    key, problem_key, tmp_path, monkeypatch
):
    model, problem = _problem(problem_key, tmp_path)
    use_mpi(monkeypatch, fake_mpi())
    with pytest.raises(gfem.DistributedUnsupportedError) as caught:
        gfem.solve(model, problem, options=SHARED_REFUSALS[key], comm=Stub(4))
    assert caught.value.feature == mpi_cases.feature(key)


@pytest.mark.parametrize(
    "key", ["thermal", "thermal_transient", "dc_conduction", "drift_diffusion"]
)
def test_a_refused_physics_raises_its_own_key_before_the_shared_ones(key, tmp_path):
    model, problem, _ = mpi_cases.refused(key, tmp_path)
    for options in SHARED_REFUSALS.values():
        with pytest.raises(gfem.DistributedUnsupportedError) as caught:
            _mpi.refuse(model, problem, options)
        assert caught.value.feature == mpi_cases.feature(key)


@pytest.mark.parametrize("solver", ["auto", "direct", "bddc_gmres", "petsc"])
def test_an_electrostatic_solve_has_a_distributed_path(solver, tmp_path):
    options = gfem.SolverOptions(order=2, linear_solver=solver)
    _mpi.refuse(mpi_cases.stack(tmp_path), mpi_cases.ELECTROSTATIC, options)
    assert "electrostatic" not in _mpi._REFUSALS


def test_an_electrostatic_solve_on_a_periodic_model_is_refused(tmp_path):
    model, _, options = mpi_cases.refused("periodic", tmp_path)
    problem = gfem.Electrostatic(terminals={"a": "z_max"}, ground="z_min")
    with pytest.raises(gfem.DistributedUnsupportedError) as caught:
        _mpi.refuse(model, problem, options)
    assert caught.value.feature == "periodic"


def test_every_refusal_key_is_snake_case():
    assert all(re.fullmatch(r"[a-z0-9_]+", key) for key in _mpi._REFUSALS)


PC_REFUSED = [
    {"pc_type": "ilu"},
    {"pc_type": "icc"},
    {"pc_type": "lu", "pc_factor_mat_solver_type": "superlu"},
    {"pc_type": "cholesky", "pc_factor_mat_solver_type": "petsc"},
]
PC_RUNS = [
    {},
    {"pc_type": "bjacobi", "sub_pc_type": "ilu"},
    {"pc_type": "asm", "sub_pc_type": "icc"},
    {"pc_type": "lu"},
    {"pc_type": "cholesky", "pc_factor_mat_solver_type": "mumps"},
    {"pc_type": "gamg"},
]


@pytest.mark.parametrize("petsc_options", PC_REFUSED)
def test_a_petsc_preconditioner_with_no_distributed_form_is_refused(
    petsc_options, tmp_path
):
    line = cases.layered_line(tmp_path)
    options = gfem.SolverOptions(linear_solver="petsc", petsc_options=petsc_options)
    with pytest.raises(gfem.DistributedUnsupportedError, match="bjacobi") as caught:
        _mpi.refuse(line, gfem.Driven(5e9), options)
    assert caught.value.feature == "petsc_preconditioner"


@pytest.mark.parametrize("petsc_options", PC_RUNS)
def test_a_petsc_preconditioner_with_a_distributed_form_passes(petsc_options, tmp_path):
    line = cases.layered_line(tmp_path)
    options = gfem.SolverOptions(linear_solver="petsc", petsc_options=petsc_options)
    assert _mpi.refuse(line, gfem.Driven(5e9), options) is None


def test_load_result_above_one_rank_refuses_a_bundle_with_fields(tmp_path, monkeypatch):
    options = gfem.SolverOptions(order=1, linear_solver="direct")
    kept = gfem.Driven(5e9, keep_fields=True)
    line = cases.layered_line(tmp_path)
    gfem.Job(line, kept, options).run(tmp_path / "fields")
    gfem.Job(line, gfem.Driven(5e9), options).run(tmp_path / "plain")
    use_mpi(monkeypatch, fake_mpi())
    with pytest.raises(gfem.DistributedUnsupportedError) as caught:
        gfem.load_result(tmp_path / "fields", comm=Stub(4))
    assert caught.value.feature == "load_result_fields"
    assert "COMM_SELF" in str(caught.value)
    assert gfem.load_result(tmp_path / "plain", comm=Stub(4)).e_fields == ()
    assert gfem.load_result(tmp_path / "fields", comm=Stub(1)).e_fields


#: One MN5 node's hyperthreads: CPU c and c + 112 share a core.
def _mn5_core(cpu: int) -> int:
    return cpu % 112


def _cpus(text: str) -> frozenset[int]:
    out = set()
    for part in text.split(","):
        first, _, last = part.partition("-")
        out.update(range(int(first), int(last or first) + 1))
    return frozenset(out)


#: Masks read under each launcher (MN5 job 48435924), and each rank's threads.
RECORDED_MASKS = [
    ("srun -c7", ["0-6", "56-62"], 7),
    ("srun -c7 --cpu-bind=cores", ["0-6,112-118", "56-62,168-174"], 7),
    ("srun --cpu-bind=none, 16 ranks", ["0-223"] * 16, 7),
    ("mpirun -n 16", ["0-55,112-167", "56-111,168-223"] * 8, 7),
    ("mpirun -n 16 --bind-to none", ["0-223"] * 16, 7),
    ("mpirun -n 8 --map-by ppr:4:socket:PE=14", ["0-13,112-125", "14-27,126-139"], 14),
    ("mpirun -n 2", ["0,112", "1,113"], 1),
    ("one core, 4 ranks on it", ["0,112"] * 4, 1),
]


@pytest.mark.parametrize(
    ("masks", "threads"),
    [row[1:] for row in RECORDED_MASKS],
    ids=[row[0] for row in RECORDED_MASKS],
)
def test_a_ranks_threads_are_its_physical_cores_over_the_ranks_sharing_them(
    masks, threads
):
    node = [_cpus(mask) for mask in masks]
    assert {_mpi.node_share(mask, node, _mn5_core) for mask in node} == {threads}


def test_the_threads_rule_reads_the_kernels_siblings_or_each_cpu_alone():
    assert _mpi.node_share(frozenset({123456}), [frozenset({123456})]) == 1


def test_an_unknown_problem_stays_a_type_error(tmp_path, monkeypatch):
    line = cases.layered_line(tmp_path)
    use_mpi(monkeypatch, fake_mpi())
    with pytest.raises(TypeError, match="problem type"):
        gfem.solve(line, object(), comm=Stub(4))


def test_a_communicator_of_size_one_runs_what_ranks_refuse(tmp_path):
    model, problem = mpi_cases.series(mpi_cases.series_mesh(tmp_path))
    options = gfem.SolverOptions(order=1, linear_solver="direct")
    with pytest.raises(gfem.DistributedUnsupportedError):
        _mpi.refuse(model, problem, options)
    top = mpi_cases.SERIES_TOP
    expected = gfem.solve(model, problem, options=options).temperature.at(top)
    result = gfem.solve(model, problem, options=options, comm=Stub(1))
    np.testing.assert_allclose(result.temperature.at(top), expected, rtol=1e-12)
    job = gfem.Job(model, problem, options).run(comm=Stub(1))
    np.testing.assert_allclose(job.temperature.at(top), expected, rtol=1e-12)


# --- agreement, trivial at one process --------------------------------------------


def test_agreement_is_trivial_at_one_process():
    assert _mpi.agree_any(None, flag=True) is True
    assert _mpi.agree_any(None, flag=False) is False
    assert _mpi.agree_all(None, flag=True) is True
    assert _mpi.agree_all(None, flag=False) is False
    values = np.array([1.0 + 2.0j, 3.0])
    assert _mpi.reduce_bcast(None, values) is values
    assert _mpi.node_bytes(None, 7) == 7
    assert _mpi.node_budget(None, 9) == 9
    assert _mpi.rank(None) == 0


def test_a_section_at_one_process_lets_any_error_through():
    with pytest.raises(ValueError, match="local"), _mpi.section(None):
        raise ValueError("local")


def test_an_error_is_agreed_by_its_class_or_its_mark():
    assert _mpi.is_agreed(gfem.SolverUnavailableError("all ranks"))
    assert not _mpi.is_agreed(ValueError("one rank"))
    assert _mpi.is_agreed(_mpi.agreed(ValueError("all ranks")))
    assert not _mpi.is_agreed(gfem.SolverUnavailableError("all ranks"), ())
    assert _mpi.is_agreed(ValueError("all ranks"), (ValueError,))


def test_raised_together_marks_only_the_classes_named():
    with pytest.raises(ValueError) as caught, _mpi.raised_together(ValueError):
        raise ValueError("replicated")
    assert _mpi.is_agreed(caught.value, ())
    with pytest.raises(KeyError) as other, _mpi.raised_together(ValueError):
        raise KeyError("local")
    assert not _mpi.is_agreed(other.value, ())


def test_a_check_that_passes_everywhere_returns_its_value():
    assert _mpi.available(None, lambda: 3, "elsewhere") == 3


def test_a_rank_whose_check_fails_raises_its_own_error_agreed():
    def check():
        raise gfem.SolverUnavailableError("here")

    with pytest.raises(gfem.SolverUnavailableError, match="here") as caught:
        _mpi.available(None, check, "elsewhere")
    assert _mpi.is_agreed(caught.value, ())


def test_a_rank_whose_check_passes_raises_with_the_others_failure(monkeypatch):
    # another rank's check failed: the vote is false where this one passed
    monkeypatch.setattr(_mpi, "agree_all", lambda *_, **__: False)
    with pytest.raises(gfem.SolverUnavailableError, match="elsewhere") as caught:
        _mpi.available(object(), lambda: 3, "elsewhere")
    assert _mpi.is_agreed(caught.value, ())


def test_a_warning_at_one_process_warns_at_the_callers_line():
    with pytest.warns(UserWarning, match="once") as caught:
        _mpi.warn(None, "once", UserWarning)
    assert caught[0].filename == __file__


# --- a kept field's communicator -------------------------------------------------


def _piece(tmp_path) -> gfem.Field:
    return gfem.Field(
        coefficients=np.zeros(3, complex),
        mesh=cases.layered_line(tmp_path).mesh,
        quantity="E",
        unit="V/m",
        space="hcurl",
        order=2,
        support=("sub", "cover"),
        omega=1.0,
        _comm=_mpi.StaticComm(5, Stub(4)),
    )


def test_a_field_from_ranks_refuses_export_on_a_stub(tmp_path):
    piece = _piece(tmp_path)
    for method in (piece.to_meshio, piece.to_pyvista):
        with pytest.raises(gfem.DistributedUnsupportedError) as caught:
            method()
        assert caught.value.feature == "field_export"
        assert "Field.to_vtu" in str(caught.value)


def test_a_result_from_ranks_refuses_error_estimate_on_a_stub(tmp_path):
    model = rc.coax_model(tmp_path, 2)
    options = gfem.SolverOptions(order=2, linear_solver="direct")
    result = gfem.solve(model, rc.COAX_PROBLEM, options=options)
    across = dataclasses.replace(
        result,
        potential={
            name: dataclasses.replace(field, _comm=_mpi.StaticComm(5, Stub(4)))
            for name, field in result.potential.items()
        },
    )
    for estimator in (
        gfem.FieldEstimator(),
        gfem.QuantityEstimator(capacitance=("inner", "inner")),
    ):
        with pytest.raises(gfem.DistributedUnsupportedError) as caught:
            gfem.error_estimate(across, estimator, model=model)
        assert caught.value.feature == "error_estimate"
        assert "COMM_SELF" in str(caught.value)
    gfem.error_estimate(result, gfem.FieldEstimator(), model=model)


def test_a_communicator_is_a_static_value_of_a_field(tmp_path):
    piece = _piece(tmp_path)
    leaves, structure = jax.tree_util.tree_flatten(piece)
    again = jax.tree_util.tree_unflatten(structure, leaves)
    assert again._communicator is piece._communicator
    other = _mpi.StaticComm(5, Stub(4))
    assert other == piece._comm
    assert hash(other) == hash(piece._comm)
    assert other != _mpi.StaticComm(6, Stub(4))


def test_a_communicator_is_not_written_with_a_field(tmp_path):
    from gfem.job import _field_args

    assert "_comm" not in _field_args(_piece(tmp_path), None)


def test_a_launch_above_the_cap_skips(monkeypatch):
    monkeypatch.setenv(ranks.MAX_RANKS, "4")
    with pytest.raises(pytest.skip.Exception, match="8 ranks"):
        ranks.on_ranks_argv(["never-run"], ranks=8)


def test_a_general_operator_is_no_distributed_refusal():
    # a general operator under ranks reaches its backend
    assert "general_operator" not in _mpi._REFUSALS
    assert "general_operator" not in mpi_cases.GUARD_KEYS


def test_each_symmetry_registers_its_own_coarse_type(monkeypatch):
    # a plain and a Bloch BDDC solve on one communicator never share a creator
    registered = {}
    monkeypatch.setattr(coarse, "_made", {})
    monkeypatch.setattr(coarse, "_registered", set())
    monkeypatch.setattr(_mpi, "comm_key", lambda _: 7)
    monkeypatch.setattr(
        coarse.ngs.comp, "RegisterPreconditioner", registered.setdefault
    )
    comm = Stub(4)
    lu, cholesky = coarse.coarse_type(comm, False), coarse.coarse_type(comm, True)
    assert (lu, cholesky) == ("gfem_mumps_7_lu", "gfem_mumps_7_cholesky")
    assert coarse.coarse_type(comm, False) == lu
    assert set(registered) == {lu, cholesky}
    made = [registered[name](None, None) for name in (lu, cholesky)]
    assert [m.symmetric for m in made] == [False, True]
    assert coarse._made[7] == made  # `finish` takes the last one NGSolve asked for


# --- field pieces -----------------------------------------------------------------


def test_each_rule_names_its_field_pieces():
    from gfem._eigen.rule import EigenmodeRule
    from gfem._engine.driven import DrivenRule
    from gfem._engine.electrostatic import ElectrostaticRule

    assert DrivenRule.pieces == {"e_field"}
    assert ElectrostaticRule.pieces == {"potential"}
    assert EigenmodeRule.pieces == {"e_field"}


def test_ranks_compare_a_pieces_cotangent_by_shape_and_any_other_by_value():
    solve_vjp = importlib.import_module("gfem._adjoint.solve_vjp")
    cotangents = {"potential": np.ones((5, 2)), "capacitance": np.eye(2)}
    replicated = solve_vjp._replicated_cotangents(cotangents, {"potential"})
    np.testing.assert_array_equal(replicated["the cotangent of potential"], [5, 2])
    np.testing.assert_array_equal(replicated["the cotangent of capacitance"], np.eye(2))


# --- rank-local diagnostics --------------------------------------------------------


class _Waiting:
    """A communicator whose entry barrier completes on the fourth test."""

    rank = 2

    def __init__(self) -> None:
        self.tests = 0

    def Ibarrier(self):  # noqa: N802
        return self

    def Test(self) -> bool:  # noqa: N802
        self.tests += 1
        return self.tests > 3


WAITED = (
    "gfem: rank 2: waiting over 0 s for the other ranks at solve: every rank must "
    "make the same gfem calls."
)


def test_meet_logs_a_long_wait_once_on_gfem_mpi(monkeypatch, caplog):
    monkeypatch.setattr(_mpi, "ENTRY_PATIENCE", 0.0)
    with caplog.at_level("WARNING", logger="gfem.mpi"):
        _mpi.meet(_Waiting(), "solve")
    [record] = [r for r in caplog.records if r.name == "gfem.mpi"]
    assert record.levelname == "WARNING"
    assert record.getMessage() == WAITED
    assert (record.rank, record.call, record.patience) == (2, "solve", 0.0)


def test_meet_with_no_logging_configured_prints_the_bare_wait_message():
    code = """
        from gfem import _mpi

        class Waiting:
            rank = 2
            tests = 0

            def Ibarrier(self):
                return self

            def Test(self):
                self.tests += 1
                return self.tests > 3

        _mpi.ENTRY_PATIENCE = 0.0
        _mpi.meet(Waiting(), "solve")
    """
    child = _child(code, Path(gfem.__file__).parents[1])
    assert child.returncode == 0, child.stderr
    assert child.stderr == WAITED + "\n"


def test_checked_logs_a_rank_local_failure_on_gfem_mesh(monkeypatch, caplog):
    mesh_module = importlib.import_module("gfem._engine.mesh")

    def planted(*_args):
        raise RuntimeError("planted")

    received = mesh_module._Received(
        ngmesh=None,
        domains=(),
        node_order=np.zeros(0, dtype=np.int64),
        tets=np.zeros((0, 4), dtype=np.int64),
        tris=np.zeros((0, 3), dtype=np.int64),
    )
    monkeypatch.setattr(mesh_module, "_receive", lambda *_args: received)
    monkeypatch.setattr(mesh_module, "_match", planted)
    monkeypatch.setattr(_mpi, "reduce_bcast", lambda _comm, values: values)
    mesh = types.SimpleNamespace(
        nodes=[], tetrahedra=None, triangles=None, triangle_tags=np.array([1, 2])
    )
    comm = types.SimpleNamespace(rank=0, size=1)
    with (
        caplog.at_level("WARNING", logger="gfem.mesh"),
        pytest.raises(_mpi.AgreedError, match="logged its traceback"),
    ):
        mesh_module._checked(mesh, comm, (), 0)
    [record] = [r for r in caplog.records if r.name == "gfem.mesh"]
    assert record.levelname == "WARNING"
    assert record.getMessage() == "gfem: rank 0: the periodic mesh check raised:"
    assert record.rank == 0
    assert record.exc_info is not None
    assert str(record.exc_info[1]) == "planted"
