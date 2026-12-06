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


def _context(directory):
    """The launch's context: driven and scalar fields, their models and pieces."""
    comm = _comm()
    model, problem, options = mpi_cases.lossy_cavity(directory)
    result = gfem.solve(model, problem, options=options)
    driven = _bundle(result.e_field(mpi_cases.CAVITY_FREQUENCY), comm)
    driven.model = model
    smodel = mpi_cases.stack(directory)
    # bddc_gmres at its default tolerance: real BDDC with CG stalls near 5e-10 here
    soptions = gfem.SolverOptions(order=2, linear_solver="bddc_gmres", threads=1)
    sresult = gfem.solve(smodel, mpi_cases.ELECTROSTATIC, options=soptions)
    scalar = _bundle(sresult.potential["top"], comm)
    scalar.model = smodel
    return types.SimpleNamespace(comm=comm, driven=driven, scalar=scalar)


def _mode_context(directory):
    """The eigen launch's context: the closed cavity's first mode."""
    comm = _comm()
    model, problem, options = mpi_cases.closed_cavity(directory)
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


# --- region_mean and element_mean -----------------------------------------------------
#
# A mean is a sum of $N$ element integrals divided by the region's volume, each
# element integral a sum of $K = q p$ products. $A = p \sqrt{\int_R |u|^2 / V}$
# bounds the sum of absolute terms: the factor $p$ covers the cancellation
# inside the hierarchical basis, and Cauchy-Schwarz bounds $\int_R |u| / V$.
# The volume is a second sum (the ranks' local volumes, then one reduce) that
# the one-process mean divides by too, so its relative error adds the term
# $2 \gamma_{N+R+q} A$. An element mean has one holder per element: no sum over
# $N$ and no rank sum, the product's $q p$ terms, and the division by the
# element volume ($q$ more), gated at $2 \gamma_{qp+q} A_e$ per element.

#: The cotangent of a vector mean, fixed and complex: a real cast would lose it.
_VECTOR_CT = np.array([1.0 + 0.5j, -0.7 + 0.0j, 0.3 - 0.2j])
_SCALAR_CT = 0.7
#: The seed of the random direction a cotangent is paired with.
_DIRECTION_SEED = 20240607
#: The potential's largest magnitude: its terminal is held at 1 V and the
#: maximum principle bounds the field by the terminal voltages.
_TERMINAL_VOLTAGE = 1.0


def _q_and_p(bundle):
    """Quadrature points per tetrahedron and local DOFs, from the engine space."""
    import ngsolve as ngs

    from gfem._engine import quadrature
    from gfem._engine.fields import fe_space

    field = bundle.one
    _, fes, _ = fe_space(
        field.mesh, field.support, field._excluded, field.space, field.order
    )
    p = len(fes.GetDofNrs(ngs.ElementId(ngs.VOL, 0)))
    rule = ngs.IntegrationRule(ngs.ET.TET, quadrature.degree(field.order))
    return len(rule.points), p


def _mean_square(bundle, coefficients, names=None):
    """One process: the mean of $|u|^2$ over the regions, or per tetrahedron.

    Test-private: NGSolve integrates the field of ``coefficients`` (SI units)
    on the one-process space. With ``names`` it is $\\int_R |u|^2 / V$; without,
    an array of the mean over every tetrahedron, in gfem order.
    """
    import ngsolve as ngs

    from gfem._engine import quadrature
    from gfem._engine.fields import LENGTH_POWER, fe_space, support_region
    from gfem._engine.mesh import inverse_order

    field = bundle.one
    built, fes, _ = fe_space(
        field.mesh, field.support, field._excluded, field.space, field.order
    )
    factor = built.scale ** LENGTH_POWER[field.space]
    gf = ngs.GridFunction(fes)
    c = np.asarray(coefficients)
    parts = [c.real] + ([c.imag] if np.iscomplexobj(c) else [])
    if names is not None:
        inside = tuple(r for r in names if r in field.support)
        region = support_region(built, field.mesh, inside, field._excluded)
        dx = quadrature.dx(field.order, definedon=region)
    else:
        dx = quadrature.dx(field.order)
    each = names is None
    total = 0.0
    for part in parts:
        gf.vec.FV().NumPy()[:] = part
        total = total + np.asarray(
            ngs.Integrate(ngs.InnerProduct(gf, gf) * dx, built.mesh, element_wise=each)
        )
    volume = np.asarray(ngs.Integrate(ngs.CF(1.0) * dx, built.mesh, element_wise=each))
    mean = factor**2 * total / volume
    if names is not None:
        return float(mean)
    n = len(field.mesh.volume_elements)
    return mean[inverse_order(built.cell_order, n)]


def _gate(n, ranks, q, p, bound):
    r"""A region mean's gate: the sum's $2\gamma_{N+R+qp} A$ and the volume's term."""
    from rank_gates import gamma, round_off_gate

    return round_off_gate(n, ranks, q * p, bound) + 2.0 * gamma(n + ranks + q) * bound


def _region_mean_row(bundle, names, bound, comm):
    """The ranked and one-process means of one field, with the gate's inputs."""
    from rank_gates import on_rank_0

    mesh = bundle.one.mesh
    q, p = _q_and_p(bundle)
    n = sum(len(mesh.elements(r)) for r in names)
    ranked = np.asarray(gfem.region_mean(bundle.piece, list(names)))
    one = on_rank_0(comm, lambda: np.asarray(gfem.region_mean(bundle.one, list(names))))
    return {
        "ranks": ranked,
        "one": one,
        "gate": _gate(n, comm.size, q, p, bound),
    }


def _region_mean_of_e(ctx):
    bundle = ctx.driven
    # the body's mean square: |E|^2 over the block, from a test-private integral
    mean_square = _mean_square(bundle, bundle.whole, ("block",))
    bound = _p(bundle) * np.sqrt(mean_square)
    return _region_mean_row(bundle, ("block",), bound, ctx.comm)


def _p(bundle):
    return _q_and_p(bundle)[1]


def _region_mean_of_the_potential(ctx):
    bundle = ctx.scalar
    bound = _p(bundle) * _TERMINAL_VOLTAGE
    return _region_mean_row(bundle, ("oxide", "nitride"), bound, ctx.comm)


def _element_mean(ctx):
    from rank_gates import element_gate, on_rank_0

    bundle, comm = ctx.scalar, ctx.comm
    names = ["nitride", "oxide"]  # not mesh order: the requested order comes back
    q, p = _q_and_p(bundle)
    ranked = np.asarray(gfem.element_mean(bundle.piece, names))
    one = on_rank_0(comm, lambda: np.asarray(gfem.element_mean(bundle.one, names)))
    bounds = np.full(len(ranked), p * _TERMINAL_VOLTAGE)
    return {"ranks": ranked, "one": one, "gate": element_gate(q * p + q, bounds)}


def _pair(comm, bundle, measure, ct, direction):
    """The cotangent of ``measure`` paired with a direction, on ranks and on one.

    The rank's load part (padded) meets the direction's piece; the products are
    reduced. ``padding`` is whether this rank's cotangent is exactly zero past
    its DOFs, agreed over ranks.
    """
    import dataclasses

    import jax
    import jax.numpy as jnp
    from rank_gates import on_rank_0, scatter_back

    from gfem._engine.fields import dof_shape

    piece = bundle.piece
    _, pull = jax.vjp(
        lambda c: measure(dataclasses.replace(piece, coefficients=c)),
        piece.coefficients,
    )
    (grad,) = pull(jnp.asarray(ct))
    grad = np.asarray(grad)
    delta = np.asarray(scatter_back(bundle.field, direction).coefficients)
    paired = _mpi.reduce_bcast(comm, np.array([np.dot(grad, delta)]))[0]
    ndof = dof_shape(
        piece.mesh,
        piece.support,
        piece._excluded,
        piece.space,
        piece.order,
        comm=piece._communicator,
    )[1]

    def one_process():
        _, pull_one = jax.vjp(
            lambda c: measure(dataclasses.replace(bundle.one, coefficients=c)),
            bundle.one.coefficients,
        )
        (g,) = pull_one(jnp.asarray(ct))
        return np.dot(np.asarray(g), direction)

    return {
        "ranks": paired,
        "one": on_rank_0(comm, one_process),
        "padding is zero": _mpi.agree_all(comm, flag=not grad[ndof:].any()),
    }


def _mean_cotangents(ctx):
    comm = ctx.comm
    rng = np.random.default_rng(_DIRECTION_SEED)
    out = {}
    # E: a complex direction, so that the cotangent's imaginary part pairs too
    e = ctx.driven
    direction = rng.standard_normal(len(e.whole)) + 1j * rng.standard_normal(
        len(e.whole)
    )
    q, p = _q_and_p(e)
    n = len(e.one.mesh.elements("block"))
    row = _pair(comm, e, lambda f: gfem.region_mean(f, "block"), _VECTOR_CT, direction)
    # A is p ||ct||_1 sqrt(mean |delta|^2): each component of the mean is bounded so
    row["gate"] = _gate(
        n,
        comm.size,
        q,
        p,
        p * np.abs(_VECTOR_CT).sum() * np.sqrt(_mean_square(e, direction, ("block",))),
    )
    out["region_mean_e"] = row
    # the potential, real: a scalar mean and element means
    s = ctx.scalar
    direction = rng.standard_normal(len(s.whole))
    q, p = _q_and_p(s)
    names = ["oxide", "nitride"]
    n = sum(len(s.one.mesh.elements(r)) for r in names)
    row = _pair(
        comm, s, lambda f: gfem.region_mean(f, names), np.float64(_SCALAR_CT), direction
    )
    row["gate"] = _gate(
        n, comm.size, q, p, p * _SCALAR_CT * np.sqrt(_mean_square(s, direction, names))
    )
    out["region_mean_potential"] = row
    order = ["nitride", "oxide"]
    elements = np.concatenate([s.one.mesh.elements(r) for r in order])
    ct = rng.standard_normal(len(elements))
    row = _pair(comm, s, lambda f: gfem.element_mean(f, order), ct, direction)
    # A = p sum_e |ct_e| sqrt(mean_e |delta|^2) over N elements, each of q p + q terms
    mean_squares = _mean_square(s, direction)[elements]
    row["gate"] = _gate_elements(
        len(elements), comm.size, q, p, p * float(np.abs(ct) @ np.sqrt(mean_squares))
    )
    out["element_mean"] = row
    return out


def _gate_elements(n, ranks, q, p, bound):
    r"""The pairing of element means: $2\gamma_{N+R+qp+q} A$."""
    from rank_gates import round_off_gate

    return round_off_gate(n, ranks, q * p + q, bound)


FAMILIES["region_mean_of_e"] = _region_mean_of_e
FAMILIES["region_mean_of_the_potential"] = _region_mean_of_the_potential
FAMILIES["element_mean"] = _element_mean
FAMILIES["mean_cotangents"] = _mean_cotangents


def _show(label, ranks, row):
    error = np.abs(np.asarray(row["ranks"]) - np.asarray(row["one"]))
    print(  # noqa: T201
        f"{label} at {ranks} ranks: max error {np.max(error):.3e}, "
        f"gate {np.max(row['gate']):.3e}"
    )


def _within(row):
    error = np.abs(np.asarray(row["ranks"]) - np.asarray(row["one"]))
    return bool(np.all(error <= row["gate"]))


@pytest.mark.parametrize("ranks", [2, 4])
def test_region_mean_of_e_matches_one_process(request, ranks):
    row = request.getfixturevalue(f"at_{ranks}")["region_mean_of_e"]
    _show("region_mean of E", ranks, row)
    assert _within(row)
    # a real cast would drop the imaginary part, which is far above the gate
    assert np.max(np.abs(np.imag(row["one"]))) >= 100 * row["gate"]


@pytest.mark.parametrize("ranks", [2, 4])
def test_region_mean_of_the_potential_matches_one_process(request, ranks):
    row = request.getfixturevalue(f"at_{ranks}")["region_mean_of_the_potential"]
    _show("region_mean of the potential", ranks, row)
    assert _within(row)
    assert abs(row["one"]) >= 100 * row["gate"]


@pytest.mark.parametrize("ranks", [2, 4])
def test_element_mean_matches_one_process_per_element(request, ranks):
    row = request.getfixturevalue(f"at_{ranks}")["element_mean"]
    _show("element_mean", ranks, row)
    assert row["ranks"].shape == row["one"].shape
    assert _within(row)
    assert np.max(np.abs(row["one"])) >= 100 * np.max(row["gate"])


@pytest.mark.parametrize("ranks", [2, 4])
def test_mean_coefficient_cotangents_pair_as_one_process(request, ranks):
    rows = request.getfixturevalue(f"at_{ranks}")["mean_cotangents"]
    for name, row in rows.items():
        _show(f"cotangent pairing of {name}", ranks, row)
        assert row["padding is zero"], name
        assert _within(row), name
