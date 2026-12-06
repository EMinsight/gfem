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


# --- optical_force ------------------------------------------------------------------
#
# The force and torque are Maxwell stress node sums over the body's stress shell.
# Both sides read one set of coefficients, so the gate is the round-off bound of
# `rank_gates`: with $T$ the stress and $\lambda_v$ the barycentric coordinates,
# an element contributes $\int_e T \nabla\lambda_v$ at each body vertex $v$ of
# it, and $|T| \le w_E + w_B$ (the electric and magnetic energy densities, the
# stress being a difference of two positive forms of them). So
# $\sum|\text{terms}| \le g\,(W_E + W_B)_\text{shell}$ with
# $g = \max_e \sum_{v \in \text{body}} |\nabla\lambda_v|$, and the factor $p$ of
# the local DOFs covers cancellation inside the hierarchical basis:
# $A = p\,g\,(W_E+W_B)_\text{shell}$. The torque adds the arm $|x_v - c|$, and a
# cotangent weighs each body node by $W_n = \bar F + \bar\tau \times (x_v - c)$,
# so $A$ takes the largest $|W_n|$. The terms of one element: $q p^2$ products of
# the quadrature rule and the local DOFs, times 4 (a complex field is two real
# ones on each side of the form) and 9 (the entries of the transport tensor).

_CUT_FORCE = np.array([0.3, -0.5, 0.8])
#: The torque's cotangent (1/N m): a unit of order 1/(the body's size).
_CUT_TORQUE = np.array([0.7, 0.2, -0.4]) * 1e4


def _one_process_force(stress, where, whole, omega):
    """Test-private: the shell's ``(W_E, W_B)`` of ``whole`` on one process, J."""
    import ngsolve as ngs
    import scipy.constants as const

    from gfem._engine import quadrature
    from gfem._engine.sensitivity import _parts
    from gfem._engine.terms import _bits

    built = stress.op.built
    space = stress.op.space
    order = stress.op.order
    bits = _bits(where.shell, built.cell_order, "tetrahedron")
    energy = np.zeros(2)
    for _, fields in _parts(space, np.asarray(whole)):
        f = fields[0]
        for k, (cf, rule) in enumerate(
            ((f, quadrature.dx), (ngs.curl(f), quadrature.dx_derivatives))
        ):
            integral = ngs.Integrate(
                ngs.InnerProduct(cf, cf) * rule(order, definedonelements=bits),
                built.mesh,
            )
            energy[k] += float(np.real(integral))
    # the mesh is in file units of `scale` metres, the curl per file unit
    w_e = const.epsilon_0 / 4 * built.scale**3 * energy[0]
    w_b = built.scale / (4 * const.mu_0 * omega**2) * energy[1]
    return w_e, w_b


def _force_gate_inputs(bundle, weights_f, weights_t):
    """Rank 0: everything the force gates read, from the one-process field."""
    import ngsolve as ngs

    from gfem import _pml
    from gfem._engine import optical_force as of

    one, model = bundle.one, bundle.model
    where = of.shell(one, ("block",), model)
    stress = of.build(one, model, where, stretch=_pml.field_stretch(model, one))
    omega = float(np.asarray(one.omega).real)
    x = np.asarray(model.mesh.nodes)
    tets = np.asarray(model.mesh.tetrahedra)[where.shell]
    # g: the largest sum, over an element's body vertices, of |grad lambda|
    g = 0.0
    for cell in tets:
        corners = x[cell]
        inverse = np.linalg.inv(corners[1:] - corners[0])
        grads = np.vstack([-inverse.sum(axis=1), inverse.T])
        g = max(g, np.abs(grads[np.isin(cell, where.nodes)]).sum(axis=1).sum())
    arm = x[where.nodes] - where.centroid
    weight = np.linalg.norm(weights_f + np.cross(weights_t, arm), axis=1).max()
    space = stress.op.space
    p = len(space.GetDofNrs(ngs.ElementId(ngs.VOL, 0)))
    q = len(ngs.IntegrationRule(ngs.ET.TET, 2 * stress.op.order).points)
    # N: shell elements, plus the body nodes the node pass sums over
    n = int(where.shell.sum()) + len(where.nodes)
    k = 4 * 9 * q * p * p
    w_c = sum(_one_process_force(stress, where, bundle.whole, omega))
    return {
        "g": float(g),
        "p": p,
        "n": n,
        "k": k,
        "weight": float(weight),
        "arm": float(np.linalg.norm(arm, axis=1).max()),
        "omega": omega,
        "w_c": float(w_c),
        "shell": (where, stress),
    }


def _shell_energy_of(inputs, whole):
    where, stress = inputs["shell"]
    return float(sum(_one_process_force(stress, where, whole, inputs["omega"])))


def _forces(field, model):
    """The force and torque of the block, as arrays."""
    out = gfem.optical_force(field, "block", model=model)
    return np.asarray(out.force), np.asarray(out.torque)


def _cotangents(field, model, cot_f, cot_t, omega=None):
    """The coefficient and ``omega`` cotangents of ``cot_f . F + cot_t . tau``."""
    import dataclasses

    import jax
    import jax.numpy as jnp

    def measure(coefficients, omega):
        moved = dataclasses.replace(field, coefficients=coefficients, omega=omega)
        out = gfem.optical_force(moved, "block", model=model)
        return out.force, out.torque

    omega = jnp.asarray(field.omega)
    _, pullback = jax.vjp(measure, field.coefficients, omega)
    grad_c, grad_w = pullback((jnp.asarray(cot_f), jnp.asarray(cot_t)))
    return np.asarray(grad_c), float(np.real(np.asarray(grad_w)))


def _one_side(comm, call, *args):
    """``call(*args)`` on rank 0, broadcast to every rank."""
    from rank_gates import on_rank_0

    return on_rank_0(comm, lambda: call(*args))


def _force_row_of(comm, bundle):
    """Force, torque, and the two cotangents of a field, ranked against one process."""
    from rank_gates import round_off_gate, scattered_piece

    from gfem._engine import fields as engine_fields

    model = bundle.model
    # the shell objects hold NGSolve handles: they stay on rank 0
    held = (
        _force_gate_inputs(bundle, _CUT_FORCE, _CUT_TORQUE) if comm.rank == 0 else None
    )
    inputs = comm.bcast(
        None if held is None else {k: v for k, v in held.items() if k != "shell"},
        root=0,
    )
    forces_one = _one_side(comm, _forces, bundle.one, model)
    forces = _forces(bundle.piece, model)
    area = inputs["p"] * inputs["g"] * inputs["w_c"]

    def gate(bound):
        return round_off_gate(inputs["n"], comm.size, inputs["k"], bound)

    out = {
        "force": {
            "error": float(np.abs(forces[0] - forces_one[0]).max()),
            "gate": gate(area),
            "size": float(np.linalg.norm(forces_one[0])),
        },
        "torque": {
            "error": float(np.abs(forces[1] - forces_one[1]).max()),
            "gate": gate(area * inputs["arm"]),
            "size": float(np.linalg.norm(forces_one[1])),
        },
    }
    # the coefficient cotangent, paired with a fixed random column
    rng = np.random.default_rng(20260101)
    delta = rng.standard_normal(len(bundle.whole)) + 1j * rng.standard_normal(
        len(bundle.whole)
    )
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
    grad_c, grad_w = _cotangents(field, model, _CUT_FORCE, _CUT_TORQUE)
    pairing = np.asarray(
        _mpi.reduce_bcast(
            comm, np.array([np.sum(grad_c * scattered_piece(delta, numbers, width))])
        )
    )[0]
    one_c, one_w = _one_side(
        comm, _cotangents, bundle.one, model, _CUT_FORCE, _CUT_TORQUE
    )
    reference = np.sum(one_c * delta)
    w_delta = _one_side(
        comm, lambda: _shell_energy_of(held, delta) if held is not None else 0.0
    )
    pair_bound = (
        2
        * inputs["p"]
        * inputs["g"]
        * inputs["weight"]
        * np.sqrt(inputs["w_c"] * w_delta)
    )
    out["coefficient cotangent"] = {
        "error": float(abs(pairing - reference)),
        "gate": gate(pair_bound),
        "size": float(abs(reference)),
        "padding is zero": _mpi.agree_all(comm, flag=not grad_c[ndof:].any()),
        "width": _mpi.agree_all(comm, flag=grad_c.shape == (width,)),
    }
    out["omega cotangent"] = {
        "error": abs(grad_w - one_w),
        "gate": gate(2 / inputs["omega"] * area * inputs["weight"]),
        "size": abs(one_w),
    }
    return out


def _optical_force_row(ctx):
    return _force_row_of(ctx.comm, ctx.driven)


def _optical_force_mode_row(ctx):
    from rank_gates import round_off_gate

    comm, bundle = ctx.comm, ctx.mode
    holder = _one_side(comm, _mode_inputs, bundle)
    one = _one_side(comm, _forces, bundle.one, bundle.model)
    ranked = _forces(bundle.piece, bundle.model)
    area = holder["p"] * holder["g"] * holder["w_c"]
    gate = round_off_gate(holder["n"], comm.size, holder["k"], area)
    return {
        "force": {
            "error": float(np.abs(ranked[0] - one[0]).max()),
            "gate": gate,
            "size": float(np.linalg.norm(one[0])),
        },
        "torque": {
            "error": float(np.abs(ranked[1] - one[1]).max()),
            "gate": gate * holder["arm"],
            "size": float(np.linalg.norm(one[1])),
        },
    }


def _mode_inputs(bundle):
    inputs = _force_gate_inputs(bundle, _CUT_FORCE, _CUT_TORQUE)
    return {k: v for k, v in inputs.items() if k != "shell"}


FAMILIES["optical_force"] = _optical_force_row
MODE_FAMILIES["optical_force"] = _optical_force_mode_row


def _print_force(name, row):
    for key in ("force", "torque", "coefficient cotangent", "omega cotangent"):
        if key in row:
            e, g, s = row[key]["error"], row[key]["gate"], row[key]["size"]
            print(  # noqa: T201
                f"optical_force {name} {key}: error {e:.3e}, gate {g:.3e}, size {s:.3e}"
            )


@pytest.mark.parametrize("ranks", [2, 4])
def test_optical_force_matches_one_process(request, ranks):
    row = request.getfixturevalue(f"at_{ranks}")["optical_force"]
    _print_force(f"[{ranks}]", row)
    for key in ("force", "torque"):
        assert row[key]["error"] <= row[key]["gate"], key
    # a gate that is not far under the force itself would hide a wrong sum
    assert row["force"]["gate"] < 1e-6 * row["force"]["size"]


@pytest.mark.parametrize("ranks", [2, 4])
def test_optical_force_coefficient_cotangent_pairs_as_one_process(request, ranks):
    row = request.getfixturevalue(f"at_{ranks}")["optical_force"]
    _print_force(f"[{ranks}]", row)
    cotangent = row["coefficient cotangent"]
    assert cotangent["padding is zero"]
    assert cotangent["width"]
    assert cotangent["error"] <= cotangent["gate"]


@pytest.mark.parametrize("ranks", [2, 4])
def test_optical_force_omega_cotangent_matches_one_process(request, ranks):
    row = request.getfixturevalue(f"at_{ranks}")["optical_force"]
    assert row["omega cotangent"]["error"] <= row["omega cotangent"]["gate"]
    assert not np.isnan(row["omega cotangent"]["size"])


@needs_mpi_petsc
def test_optical_force_of_a_cavity_mode_matches_one_process(modes_at_3):
    row = modes_at_3["optical_force"]
    _print_force("cavity mode", row)
    for key in ("force", "torque"):
        assert row[key]["error"] <= row[key]["gate"], key
