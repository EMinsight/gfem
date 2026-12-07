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
    driven.result = result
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


def _refusal(comm, call):
    """What ``call()`` raised, on every rank: ``(class name, message)`` per rank."""
    try:
        call()
    except Exception as err:  # noqa: BLE001
        outcome = (type(err).__name__, str(err))
    else:
        outcome = None
    return comm.allgather(outcome)


def _refusals(ctx):
    """Documented user errors raise on every rank; none of them ends the job.

    The checks read replicated data, so all ranks raise together. The two calls
    reuse the launch's field: a body that selects no element, and
    coefficients of another model's width (a longer piece than the model's).
    """
    import dataclasses

    import jax.numpy as jnp

    def empty_body():
        return gfem.optical_force(
            ctx.driven.piece, lambda c: np.zeros(len(c), bool), model=ctx.driven.model
        )

    def another_width():
        piece = ctx.driven.piece
        longer = jnp.concatenate([jnp.asarray(piece.coefficients), jnp.zeros(5)])
        other = dataclasses.replace(piece, coefficients=longer)
        return gfem.optical_force(other, "block", model=ctx.driven.model)

    return {
        "empty body": _refusal(ctx.comm, empty_body),
        "another width": _refusal(ctx.comm, another_width),
    }


FAMILIES["refusals"] = _refusals


@pytest.mark.parametrize("name", ["empty body", "another width"])
def test_a_user_error_raises_on_every_rank_without_ending_the_job(at_4, name):
    outcomes = at_4["refusals"][name]
    print(f"refusal, {name}: {outcomes[0]}")  # noqa: T201
    assert len(outcomes) == 4
    assert all(o is not None and o[0] == "ValueError" for o in outcomes), outcomes
    # one message: the ranks raised together, from replicated data
    assert len(set(outcomes)) == 1, outcomes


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


# --- electric_energy ---------------------------------------------------------------


def _sizes(bundle):
    """``(p, q)``: the most DOFs of an element of the field's space, and the points
    of the pinned quadrature rule, both read from the engine.

    ``p`` is the largest over the ranks (a rank holding no element has none).
    """
    import ngsolve as ngs

    from gfem._engine import quadrature
    from gfem._engine.driven import driven_operator

    field = bundle.field
    model = bundle.model
    n = len(model.mesh.tetrahedra)
    op = driven_operator(
        model,
        field.order,
        elements=np.zeros(n, bool),
        faces=np.zeros(len(model.mesh.triangles), bool),
        paired=False,
        comm=field._communicator,
    )
    own = max((len(el.dofs) for el in op.space.Elements(ngs.VOL)), default=0)
    p = max(_comm().allgather(own))
    q = len(ngs.IntegrationRule(ngs.ET.TET, quadrature.degree(field.order)).points)
    return p, q


def _weights(names):
    """Fixed weights of the regions in the scalarized energy: 1, 2, ..."""
    return {name: 1.0 + i for i, name in enumerate(sorted(names))}


def _energies(field, model):
    return {r: float(v) for r, v in gfem.electric_energy(field, model=model).items()}


def _weighted_energy(field, model):
    energy = gfem.electric_energy(field, model=model)
    weights = _weights(energy)
    return sum(weights[r] * energy[r] for r in energy)


def _with(field, coefficients):
    import dataclasses

    import jax.numpy as jnp

    return dataclasses.replace(field, coefficients=jnp.asarray(coefficients))


def _forward(comm, bundle):
    r"""The ranked energies against the same coefficients on one process.

    Each region's energy is a sum of $N$ element integrals, each of $K = q p^2$
    products ($q$ quadrature points, $p$ DOFs of an element, both read from the
    engine), added across $R$ ranks. The energy is a non-negative quadratic
    form, so $A = p\,|m|$ bounds the absolute terms (`rank_gates`).
    """
    from rank_gates import on_rank_0, round_off_gate

    ranks = _energies(bundle.piece, bundle.model)
    one = on_rank_0(comm, lambda: _energies(bundle.one, bundle.model))
    p, q = _sizes(bundle)
    mesh = bundle.model.mesh
    error, gate = {}, {}
    for name, value in one.items():
        n = len(mesh.elements(name))
        error[name] = abs(ranks[name] - value)
        gate[name] = round_off_gate(n, comm.size, q * p * p, p * abs(value))
    return {"ranks": ranks, "one": one, "error": error, "gate": gate, "p": p, "q": q}


def _pairing(comm, bundle):
    r"""The coefficient cotangent paired with a random $\delta$, ranks against one.

    The ranked cotangent is a rank's load part, so the sum over the ranks of its
    product with the rank's piece of $\delta$ is the one-process product
    $\langle g,\delta\rangle$ (padding must be exactly zero). Cauchy-Schwarz on
    each region's Hermitian form bounds $|\langle g,\delta\rangle|$ by
    $2\sum_r |w_r| \sqrt{m_r(c)\,m_r(\delta)}$; the factor $p$ of the
    non-negative quadratic, as in the energy, gives $A$. The product sums $N$
    element terms into each DOF and then the DOFs: $N$ is the number of
    elements plus the number of DOFs.
    """
    import jax
    import jax.numpy as jnp
    from rank_gates import on_rank_0, round_off_gate, scatter_back

    from gfem._engine import fields as engine_fields

    field, model = bundle.piece, bundle.model
    rng = np.random.default_rng(20)
    size = len(bundle.whole)
    delta = rng.standard_normal(size) + 1j * rng.standard_normal(size)

    def cotangent(f):
        return np.asarray(
            jax.grad(lambda c: _weighted_energy(_with(f, c), model))(
                jnp.asarray(f.coefficients)
            )
        )

    g_ranks = cotangent(field)
    g_one = on_rank_0(comm, lambda: cotangent(bundle.one))
    delta_piece = np.asarray(scatter_back(bundle.field, delta).coefficients)
    _, ndof = engine_fields.dof_shape(
        field.mesh,
        field.support,
        field._excluded,
        field.space,
        field.order,
        comm=field._communicator,
    )
    local = np.array([np.sum(g_ranks * delta_piece)])
    ranks = complex(_mpi.reduce_bcast(comm, local)[0])
    one = complex(np.sum(g_one * delta))
    energy_c = on_rank_0(comm, lambda: _energies(bundle.one, model))
    energy_d = on_rank_0(comm, lambda: _energies(_with(bundle.one, delta), model))
    weights = _weights(energy_c)
    pair = sum(2 * weights[r] * np.sqrt(energy_c[r] * energy_d[r]) for r in energy_c)
    p, q = _sizes(bundle)
    n = len(model.mesh.tetrahedra) + size
    return {
        "ranks": ranks,
        "one": one,
        "error": abs(ranks - one),
        "gate": round_off_gate(n, comm.size, q * p * p, p * pair),
        "padding is zero": _mpi.agree_all(comm, flag=not g_ranks[ndof:].any()),
        "bound": float(pair),
    }


def _per_element(comm, bundle):
    r"""The cotangent of a per-element $\varepsilon_r$, ranks against one.

    Each element has one holder, so there is no sum over elements or ranks (the
    reduce adds exact zeros) and each element's cotangent is a non-negative
    quadratic form of $K = q p^2$ products: $A_e = p\,|g_e|$, gated at
    $2\gamma_K A_e$.
    """
    import dataclasses

    import jax
    import jax.numpy as jnp
    from rank_gates import element_gate, on_rank_0

    model = bundle.model
    block = model.materials["block"]
    n = len(model.mesh.elements("block"))
    eps = 4.0 + 0.5 * np.random.default_rng(21).random(n)

    def cotangent(field):
        def objective(values):
            material = dataclasses.replace(block, eps_r=values)
            moved = model.replace(materials={**model.materials, "block": material})
            return _weighted_energy(field, moved)

        return np.asarray(jax.grad(objective)(jnp.asarray(eps)))

    ranks = cotangent(bundle.piece)
    one = on_rank_0(comm, lambda: cotangent(bundle.one))
    p, q = _sizes(bundle)
    gate = element_gate(q * p * p, p * np.abs(one))
    error = np.abs(ranks - one)
    return {
        "worst error over its gate": float(np.max(error / np.maximum(gate, 1e-300))),
        "within": bool(np.all(error <= gate)),
        "smallest cotangent": float(np.min(np.abs(one))),
        "largest cotangent": float(np.max(np.abs(one))),
    }


def _gradient_bound(model):
    r"""$g = \max_e \sum_v |\nabla\lambda_v|$ over the tetrahedra, 1/m (numpy)."""
    nodes = np.asarray(model.mesh.nodes)[np.asarray(model.mesh.tetrahedra)]
    edges = nodes[:, 1:, :] - nodes[:, :1, :]
    # rows of the inverse of [x1-x0, x2-x0, x3-x0]^T are the gradients of lambda_1..3
    grads = np.linalg.inv(edges)
    norms = np.linalg.norm(grads, axis=1)  # |grad lambda_v|, v = 1..3 per tet
    first = np.linalg.norm(grads.sum(axis=2), axis=1)  # |grad lambda_0|
    return float(np.max(norms.sum(axis=1) + first))


def _node_cotangent(comm, bundle):
    r"""The cotangent of the node coordinates, ranks against one.

    A node's cotangent sums shape terms of the elements around it, each a
    quadratic form of $K = q p^2$ products whose size is bounded by the energy
    density times $\sum_v|\nabla\lambda_v|$ (the velocity enters through
    $\nabla\lambda$): $A = p\,g\,\sum_r |w_r| W_r$ with
    $g = \max_e\sum_v|\nabla\lambda_v|$, for every entry.
    """
    import dataclasses

    import jax
    import jax.numpy as jnp
    from rank_gates import on_rank_0, round_off_gate

    model = bundle.model
    nodes0 = jnp.asarray(model.mesh.nodes)
    structure = jax.tree_util.tree_structure(model.mesh)

    def cotangent(field):
        def objective(nodes):
            moved = jax.tree_util.tree_unflatten(structure, [nodes])
            return _weighted_energy(
                dataclasses.replace(field, mesh=moved), model.replace(mesh=moved)
            )

        return np.asarray(jax.grad(objective)(nodes0))

    ranks = cotangent(bundle.piece)
    one = on_rank_0(comm, lambda: cotangent(bundle.one))
    energy = on_rank_0(comm, lambda: _energies(bundle.one, model))
    weights = _weights(energy)
    total = sum(abs(weights[r]) * energy[r] for r in energy)
    p, q = _sizes(bundle)
    g = _gradient_bound(model)
    gate = round_off_gate(
        len(model.mesh.tetrahedra), comm.size, q * p * p, p * g * total
    )
    return {
        "error": float(np.max(np.abs(ranks - one))),
        "gate": gate,
        "largest cotangent": float(np.max(np.abs(one))),
    }


def _electric_energy(ctx):
    comm = ctx.comm
    out = {
        "forward": _forward(comm, ctx.driven),
        "pairing": _pairing(comm, ctx.driven),
        "per element": _per_element(comm, ctx.driven),
    }
    if comm.size == 4:
        out["nodes"] = _node_cotangent(comm, ctx.driven)
    return out


def _electric_energy_of_a_mode(ctx):
    return _forward(ctx.comm, ctx.mode)


FAMILIES["electric_energy"] = _electric_energy
MODE_FAMILIES["electric_energy"] = _electric_energy_of_a_mode


def _show(label, error, gate):
    print(f"{label}: error {error:.3e}, gate {gate:.3e}")  # noqa: T201


@pytest.mark.parametrize("ranks", [2, 4])
def test_electric_energy_matches_one_process(request, ranks):
    rows = request.getfixturevalue(f"at_{ranks}")["electric_energy"]["forward"]
    assert set(rows["one"]) == {"air", "block"}
    for name, value in rows["one"].items():
        _show(
            f"energy of {name} at {ranks} ranks",
            rows["error"][name],
            rows["gate"][name],
        )
        assert value > 0.0
        assert rows["error"][name] <= rows["gate"][name]


@pytest.mark.parametrize("ranks", [2, 4])
def test_electric_energy_coefficient_cotangent_pairs_as_one_process(request, ranks):
    row = request.getfixturevalue(f"at_{ranks}")["electric_energy"]["pairing"]
    _show(f"cotangent pairing at {ranks} ranks", row["error"], row["gate"])
    assert row["padding is zero"]  # a structural zero, no tolerance
    # the pairing is not lost under its gate
    assert abs(row["one"]) > 100 * row["gate"]
    assert row["error"] <= row["gate"]


@pytest.mark.parametrize("ranks", [2, 4])
def test_electric_energy_eps_r_cotangent_matches_per_element(request, ranks):
    row = request.getfixturevalue(f"at_{ranks}")["electric_energy"]["per element"]
    print(f"per-element eps_r cotangent at {ranks} ranks: {row}")  # noqa: T201
    assert row["smallest cotangent"] > 0.0
    assert row["within"]


def test_electric_energy_node_cotangent_matches_one_process(at_4):
    row = at_4["electric_energy"]["nodes"]
    _show("node cotangent at 4 ranks", row["error"], row["gate"])
    assert row["largest cotangent"] > 100 * row["gate"]
    assert row["error"] <= row["gate"]


@needs_mpi_petsc
def test_electric_energy_of_a_cavity_mode_matches_one_process(modes_at_3):
    row = modes_at_3["electric_energy"]
    for name, value in row["one"].items():
        _show(f"mode energy of {name}", row["error"][name], row["gate"][name])
        assert value > 0.0
        assert row["error"][name] <= row["gate"][name]


# --- dissipated_power and electromagnetic_heating ---------------------------------
#
# A loss is a non-negative quadratic form of the field, summed over the elements
# of a region (or the faces of a sheet), so a total $m$ has $A = p\,|m|$ in the
# gate of `rank_gates` ($p$ local DOFs; the factor covers cancellation inside the
# hierarchical basis). A per-element array, and an explicit cotangent per
# element, have no sum over elements and no rank sum: every element has one
# holder, so the reduce adds exact zeros, and the gate is $2\gamma_K A_e$ with
# $A_e = p\,|v_e|$.

#: Scalar operations after an element integral, in a heat density and in an
#: explicit cotangent: a weight, the leaf's own factor, a division by the
#: frequency scale or by the volume, a complex product with the incident wave
#: (two parts), a sign and a conjugation. Each adds one $u$ to the nesting.
_HEAT_AFTER = 8


def _heat_sizes(model, order):
    """``(q, p, q_face, p_face)``: quadrature points and DOFs per tet and per face.

    Read from the engine's driven space and the pinned rule, on one process.
    """
    import ngsolve as ngs

    from gfem._engine import quadrature
    from gfem._engine.driven import driven_operator

    space = driven_operator(model, order, paired=False).space
    p = len(space.GetDofNrs(ngs.ElementId(ngs.VOL, 0)))
    p_face = len(space.GetDofNrs(ngs.ElementId(ngs.BND, 0)))
    degree = quadrature.degree(order)
    q = len(ngs.IntegrationRule(ngs.ET.TET, degree).points)
    q_face = len(ngs.IntegrationRule(ngs.ET.TRIG, degree).points)
    return q, p, q_face, p_face


def _worst(error, gate):
    """The largest error to gate ratio with its pair; a zero gate must meet 0."""
    error, gate = np.asarray(error, float), np.asarray(gate, float)
    free = gate > 0
    missed = int((error[~free] != 0).sum())
    if not free.any():
        return {"ratio": 0.0, "error": 0.0, "gate": 0.0, "missed": missed}
    ratio = error[free] / gate[free]
    at = int(np.argmax(ratio))
    return {
        "ratio": float(ratio[at]),
        "error": float(error[free][at]),
        "gate": float(gate[free][at]),
        "missed": missed,
    }


def _sheets(model):
    from gfem._engine.heat import sheet_surfaces

    return list(sheet_surfaces(model))


def _losses(field, model):
    """The losses by region and sheet, as numbers."""
    return {k: float(v) for k, v in gfem.dissipated_power(field, model=model).items()}


def _heat_totals(ctx, sizes):
    """Per region and sheet: ranks, one process, error and the derived gate."""
    from rank_gates import on_rank_0, round_off_gate

    d = ctx.driven
    q, p, q_face, p_face = sizes
    mesh = d.model.mesh
    ranked = _losses(d.piece, d.model)
    one = on_rank_0(ctx.comm, lambda: _losses(d.one, d.model))
    sheets = _sheets(d.model)
    out = {}
    for name, value in one.items():
        k, width = (q_face * p_face**2, p_face) if name in sheets else (q * p * p, p)
        gate = round_off_gate(
            len(mesh.elements(name)), ctx.comm.size, k, width * abs(value)
        )
        out[name] = {
            "ranks": ranked[name],
            "one": value,
            "error": abs(ranked[name] - value),
            "gate": gate,
        }
    return out


def _sheet_faces(ctx, sizes):
    """The smallest one-process sheet face heat and the sheet total's gate."""
    from rank_gates import on_rank_0, round_off_gate

    from gfem._heat import loss_matrices

    d = ctx.driven
    _, _, q_face, p_face = sizes
    mesh = d.model.mesh

    def per_face():
        loss = np.asarray(loss_matrices([d.one], d.model)["triangles_re"][:, 0, 0])
        return {s: loss[mesh.elements(s)] for s in _sheets(d.model)}

    out = {}
    for name, faces in on_rank_0(ctx.comm, per_face).items():
        total = float(faces.sum())
        gate = round_off_gate(
            len(faces), ctx.comm.size, q_face * p_face**2, p_face * abs(total)
        )
        out[name] = {"smallest": float(faces.min()), "gate": gate}
    return out


def _source(result, model):
    return gfem.electromagnetic_heating(
        result, model=model, frequency=mpi_cases.CAVITY_FREQUENCY, incident_power=1e-3
    )


def _arrays(source):
    """A heat source's whole-mesh numbers as numpy."""
    return {
        "density": np.asarray(source._density),
        "face density": np.asarray(source._face_density),
        "total": float(source._total),
        "sheet total": float(source._sheet_total),
    }


def _heat_arrays(ctx, sizes):
    """The ranked heat source's whole-mesh arrays against one process, per element."""
    import dataclasses

    from rank_gates import element_gate, on_rank_0, round_off_gate

    d = ctx.driven
    q, p, q_face, p_face = sizes
    mesh = d.model.mesh
    ranked = _arrays(
        _source(dataclasses.replace(d.result, e_fields=(d.piece,)), d.model)
    )
    one_result = dataclasses.replace(d.result, e_fields=(d.one,))
    one = on_rank_0(ctx.comm, lambda: _arrays(_source(one_result, d.model)))
    out = {}
    for name, k, width in (
        ("density", q * p * p, p),
        ("face density", q_face * p_face**2, p_face),
    ):
        gate = element_gate(k + _HEAT_AFTER, width * np.abs(one[name]))
        out[name] = _worst(np.abs(ranked[name] - one[name]), gate)
    # a total adds the arrays' elements once more: N further terms
    n = len(mesh.tetrahedra) + len(mesh.triangles)
    for name, k, width in (
        ("total", q * p * p, p),
        ("sheet total", q_face * p_face**2, p_face),
    ):
        gate = round_off_gate(n, ctx.comm.size, k + _HEAT_AFTER, width * abs(one[name]))
        error = abs(ranked[name] - one[name])
        out[name] = {"ratio": error / gate, "error": error, "gate": gate, "missed": 0}
    return out


def _objective(model, field, weights):
    """The scalarized loss: each region's and sheet's loss with a fixed weight."""
    losses = gfem.dissipated_power(field, model=model)
    return sum(w * losses[name] for name, w in weights.items())


def _heat_pairing(ctx, sizes, weights):
    """The coefficient cotangent paired with a fixed random one-process vector."""
    import dataclasses

    import jax
    import jax.numpy as jnp
    from rank_gates import on_rank_0, round_off_gate, scatter_back

    from gfem._engine import fields as engine_fields

    d = ctx.driven
    comm = ctx.comm
    q, p, _, _ = sizes

    def value(field, c):
        return _objective(d.model, dataclasses.replace(field, coefficients=c), weights)

    rng = np.random.default_rng(94)
    delta = rng.standard_normal(len(d.whole)) + 1j * rng.standard_normal(len(d.whole))
    piece = np.asarray(scatter_back(d.field, delta).coefficients)
    load = np.asarray(jax.grad(lambda c: value(d.piece, c))(d.piece.coefficients))
    ndof = engine_fields.dof_shape(
        d.field.mesh,
        d.field.support,
        d.field._excluded,
        d.field.space,
        d.field.order,
        comm=comm,
    )[1]
    pair = _mpi.reduce_bcast(comm, np.array([np.dot(load, piece)]))[0]

    def one_process():
        c = d.one.coefficients
        g = np.asarray(jax.grad(lambda x: value(d.one, x))(c))
        return (
            complex(np.dot(g, delta)),
            float(value(d.one, c)),
            float(value(d.one, jnp.asarray(delta))),
        )

    one, m_field, m_delta = on_rank_0(comm, one_process)
    # the cotangent is 2 H c for the Hermitian form H: |<g, delta>| is at most
    # 2 sum_e |c_e H_e delta_e| <= 2 sqrt(m(c) m(delta)) (Cauchy-Schwarz over
    # the elements), times p for the cancellation inside an element. The sums
    # nest: q p^2 inside an element, every element in the assembly of one entry,
    # then the entries in the pairing, then the ranks.
    mesh = d.model.mesh
    n = len(mesh.tetrahedra) + len(mesh.triangles) + len(d.whole)
    gate = round_off_gate(n, comm.size, q * p * p, 2 * p * np.sqrt(m_field * m_delta))
    return {
        "ranks": complex(pair),
        "one": one,
        "error": abs(pair - one),
        "gate": gate,
        "padding": float(comm.allreduce(float(np.abs(load[ndof:]).sum()))),
    }


def _heat_leaves(ctx, sizes, weights):
    """The explicit cotangents: per element by conductivity, eps_r; the resistance."""
    import jax
    import jax.numpy as jnp
    from rank_gates import element_gate, on_rank_0, round_off_gate

    d = ctx.driven
    q, p, q_face, p_face = sizes
    mesh = d.model.mesh
    n = len(mesh.elements("block"))
    start = (
        jnp.full(n, 20.0),
        jnp.full(n, 4.0 - 0.4j),
        jnp.asarray(5.0),
    )

    def grads(field):
        def loss(sigma, eps, resistance):
            model = d.model.replace(
                materials={
                    **d.model.materials,
                    "block": gfem.MaterialField(eps_r=eps, conductivity=sigma),
                },
                boundaries=[
                    gfem.Impedance(b.surface, resistance=resistance)
                    if isinstance(b, gfem.Impedance)
                    else b
                    for b in d.model.boundaries
                ],
            )
            return _objective(model, field, weights)

        return tuple(np.asarray(g) for g in jax.grad(loss, argnums=(0, 1, 2))(*start))

    ranked = grads(d.piece)
    one = on_rank_0(ctx.comm, lambda: grads(d.one))
    out = {}
    for name, mine, ref in zip(
        ("conductivity", "eps_r"), ranked[:2], one[:2], strict=True
    ):
        gate = element_gate(q * p * p + _HEAT_AFTER, p * np.abs(ref))
        out[name] = {
            **_worst(np.abs(mine - ref), gate),
            "scale": float(np.abs(ref).max()),
        }
    faces = len(mesh.elements(_sheets(d.model)[0]))
    gate = round_off_gate(
        faces, ctx.comm.size, q_face * p_face**2 + _HEAT_AFTER, p_face * abs(one[2])
    )
    error = abs(float(ranked[2]) - float(one[2]))
    out["resistance"] = {
        "ratio": error / gate,
        "error": error,
        "gate": gate,
        "missed": 0,
        "scale": abs(float(one[2])),
    }
    return out


def _heat_copy(ctx):
    """A thermal solve on each rank's own copy, fed by the ranked heat source."""
    import dataclasses

    from mpi4py import MPI

    d = ctx.driven
    source = _source(dataclasses.replace(d.result, e_fields=(d.piece,)), d.model)
    heated = d.model.replace(
        materials={
            r: dataclasses.replace(m, thermal_conductivity=1.4)
            for r, m in d.model.materials.items()
        },
        boundaries=[
            *d.model.boundaries,
            gfem.FixedTemperature("wall", temperature=300.0),
        ],
    )
    result = gfem.solve(
        heated,
        gfem.SteadyThermal(source),
        options=gfem.SolverOptions(order=1, linear_solver="direct", threads=1),
        comm=MPI.COMM_SELF,
    )
    temperature = np.asarray(result.temperature.coefficients)
    return {
        "hottest": float(temperature.max()),
        "coldest": float(temperature.min()),
        "power": float(source._total),
    }


def _heat_row(ctx):
    from rank_gates import on_rank_0

    d = ctx.driven
    sizes = on_rank_0(ctx.comm, lambda: _heat_sizes(d.model, d.field.order))
    totals = _heat_totals(ctx, sizes)
    # distinct positive weights: no region's loss hides behind another's
    weights = {name: 1.0 + 0.25 * i for i, name in enumerate(sorted(totals))}
    return {
        "sizes": sizes,
        "totals": totals,
        "sheet faces": _sheet_faces(ctx, sizes),
        "arrays": _heat_arrays(ctx, sizes),
        "pairing": _heat_pairing(ctx, sizes, weights),
        "leaves": _heat_leaves(ctx, sizes, weights),
        "copy": _heat_copy(ctx) if ctx.comm.size == 4 else None,
    }


FAMILIES["heat"] = _heat_row


def _printed(label, ranks, error, gate):
    print(f"{label} at {ranks} ranks: error {error:.3e}, gate {gate:.3e}")  # noqa: T201


@pytest.mark.parametrize("ranks", [2, 4])
def test_dissipated_power_matches_one_process(request, ranks):
    rows = request.getfixturevalue(f"at_{ranks}")["heat"]
    for name, row in rows["totals"].items():
        _printed(f"dissipated_power[{name}]", ranks, row["error"], row["gate"])
        assert row["error"] <= row["gate"], name
    assert rows["totals"]["block"]["one"] > 0
    for name, row in rows["sheet faces"].items():
        # a face counted twice would move the total by one face's heat
        assert row["smallest"] >= 100 * row["gate"], (name, row)
        assert rows["totals"][name]["one"] > 0


@pytest.mark.parametrize("ranks", [2, 4])
def test_heat_source_arrays_match_one_process_per_element(request, ranks):
    rows = request.getfixturevalue(f"at_{ranks}")["heat"]["arrays"]
    for name, row in rows.items():
        _printed(f"heat source {name}", ranks, row["error"], row["gate"])
        assert row["missed"] == 0, name
        assert row["ratio"] <= 1.0, name


@pytest.mark.parametrize("ranks", [2, 4])
def test_dissipated_power_coefficient_cotangent_pairs_as_one_process(request, ranks):
    row = request.getfixturevalue(f"at_{ranks}")["heat"]["pairing"]
    _printed("coefficient cotangent pairing", ranks, row["error"], row["gate"])
    assert abs(row["one"]) > 0
    assert row["error"] <= row["gate"]
    # the padding past a rank's DOFs is never written
    assert row["padding"] == 0.0


@pytest.mark.parametrize("ranks", [2, 4])
def test_conductivity_eps_r_and_resistance_cotangents_match_per_element(request, ranks):
    rows = request.getfixturevalue(f"at_{ranks}")["heat"]["leaves"]
    for name, row in rows.items():
        _printed(f"cotangent by {name}", ranks, row["error"], row["gate"])
        assert row["scale"] > 0, name
        assert row["missed"] == 0, name
        assert row["ratio"] <= 1.0, name


def test_a_ranked_heat_source_feeds_a_thermal_copy_on_each_rank(at_4):
    row = at_4["heat"]["copy"]
    # the call returned the same bits on every rank (the launch compares them)
    assert row["power"] > 0
    assert row["hottest"] > row["coldest"] >= 300.0 - 1e-9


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


def _show_mean(label, ranks, row):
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
    _show_mean("region_mean of E", ranks, row)
    assert _within(row)
    # a real cast would drop the imaginary part, which is far above the gate
    assert np.max(np.abs(np.imag(row["one"]))) >= 100 * row["gate"]


@pytest.mark.parametrize("ranks", [2, 4])
def test_region_mean_of_the_potential_matches_one_process(request, ranks):
    row = request.getfixturevalue(f"at_{ranks}")["region_mean_of_the_potential"]
    _show_mean("region_mean of the potential", ranks, row)
    assert _within(row)
    assert abs(row["one"]) >= 100 * row["gate"]


@pytest.mark.parametrize("ranks", [2, 4])
def test_element_mean_matches_one_process_per_element(request, ranks):
    row = request.getfixturevalue(f"at_{ranks}")["element_mean"]
    _show_mean("element_mean", ranks, row)
    assert row["ranks"].shape == row["one"].shape
    assert _within(row)
    assert np.max(np.abs(row["one"])) >= 100 * np.max(row["gate"])


@pytest.mark.parametrize("ranks", [2, 4])
def test_mean_coefficient_cotangents_pair_as_one_process(request, ranks):
    rows = request.getfixturevalue(f"at_{ranks}")["mean_cotangents"]
    for name, row in rows.items():
        _show_mean(f"cotangent pairing of {name}", ranks, row)
        assert row["padding is zero"], name
        assert _within(row), name


# --- end to end: heat and force together ----------------------------------------------
#
# $J(\sigma) = P_\text{body}(\sigma) + w F_x(\sigma)$ runs the whole chain on ranks
# (the solve, `dissipated_power` and `optical_force`), once per evaluation, with the
# body's per-element conductivity as the only input. The weight $w$ is fixed
# before any differentiation, at the base point: $w = P_\text{body} / F_x$ makes
# the two terms of $J$ equal in size there, so a wrong gradient of either one shows
# in $J'$ at the same size.
#
# Finite differences. The input is $\sigma = \sigma_0 p$, with $p$ of order 1 and one
# entry per body element; a direction $d$ has unit norm, so the step $h$ is a norm
# of $p$. Along $d$, $f(t) = J(p_0 + t d)$ is smooth, and the fourth-order central
# difference of `finite_differences` has two errors, relative to $f'$:
#
# - truncation $h^4 f^{(5)} / (30 f')$. Assume the successive derivatives shrink
#   by one factor along the direction, $\kappa = f^{(3)}/f' \approx f^{(5)}/f^{(3)}$.
#   The second-order difference, which the test prints beside the fourth-order
#   one, differs from $f'$ by $e_2 = h^2 \kappa / 6$ (relative), so the truncation
#   is $h^4 \kappa^2 / 30 = 1.2\, e_2^2$. The assumption fails at worst for a
#   function dominated by one pole at distance $R$ from the base point, where
#   $f^{(n)} \propto n!/R^{n+1}$: then $f^{(5)}/f^{(3)} = 20/R^2$ against
#   $f^{(3)}/f' = 6/R^2$, $e_2 = h^2/R^2$ and the truncation is $4 h^4/R^4 = 4 e_2^2$.
#   Either way it is at most $4 e_2^2$, and it is at most $10^{-8}$, two decades
#   under the gate, when $e_2 \le 5 \times 10^{-5}$, the level `_END_TO_END_E2` the
#   test asserts on the printed $e_2$ (observed below $10^{-6}$ at
#   $h = 2 \times 10^{-2}$, a truncation below $4 \times 10^{-12}$);
# - round-off $1.5\,\delta |f| / (h |f'|)$, where $\delta$ is the noise of a
#   sample relative to $|f|$. The solver's iterative error is the same smooth
#   function of $p$ at every sample (each solves alone, `_alone`) and cancels, so
#   $\delta$ is the non-smooth part of $J$ in $p$, about $10^{-15}$ (see
#   `finite_differences`); the observed errors imply about $2 \times 10^{-15}$.
#   Here $|f|/|f'|$ is about $10^2$ ($f \approx 0.1$, $f' \approx 10^{-3}$), so the
#   round-off is $1.5 \cdot 2\times 10^{-15} \cdot 10^2 / (2 \times 10^{-2}) \approx
#   1.5 \times 10^{-11}$.
#
# Both sit at least four decades under the gate, the default `RTOL` of $10^{-6}$.
_END_TO_END_SEED = 7
#: The step in $p$ and the relative gate of the difference (see above).
_END_TO_END_STEP = 2e-2
_END_TO_END_RTOL = 1e-6
#: The largest second-order relative error $e_2$ the truncation derivation
#: allows (see above): $4 e_2^2 \le 10^{-8}$.
_END_TO_END_E2 = 5e-5


def _alone(call, *args):
    """``call(*args)`` solved as if alone: no design guess or pooled factorization.

    The same three calls as `finite_differences` makes before each sample, so that
    an evaluation starts from nothing and eager, jit and every difference sample
    stop at the same iterate.
    """
    from gfem._engine import cache

    for disc in cache._DISCRETIZATIONS.values():
        disc.drop_guesses()
    cache.ENTRIES.free_consumed()
    cache.ENTRIES.free_plans_off(set())
    return call(*args)


def _end_to_end_objective(ctx):
    """``(objective, p0, weight)``: $J(p)$ with the weight $w$ set at ``p0``."""
    import gradient_cases as cases
    import jax.numpy as jnp

    model = ctx.driven.model
    frequency = mpi_cases.CAVITY_FREQUENCY
    problem = gfem.Driven(frequency=[frequency], keep_fields=[frequency])
    options = cases.tight("bddc_gmres", threads=1)
    block = model.materials["block"]
    n = len(model.mesh.elements("block"))
    sigma0 = float(np.asarray(block.conductivity))
    rng = np.random.default_rng(_END_TO_END_SEED)
    p0 = jnp.asarray(rng.uniform(0.8, 1.2, n))

    def solved(p):
        field_model = model.replace(
            materials={
                **model.materials,
                "block": gfem.MaterialField(eps_r=block.eps_r, conductivity=sigma0 * p),
            }
        )
        result = gfem.solve(field_model, problem, options=options)
        return result.e_field(frequency), field_model

    def forward(p, weight):
        field, field_model = solved(p)
        power = gfem.dissipated_power(field, model=field_model)["block"]
        force = gfem.optical_force(field, "block", model=field_model).force[0]
        return power, force, power + weight * force

    power0, force0, _ = _alone(forward, p0, 0.0)
    weight = float(power0) / float(force0)

    def parts(p):
        """``(P, F_x, J)`` of one evaluation."""
        return forward(p, weight)

    def objective(p):
        return parts(p)[2]

    return objective, parts, solved, p0, weight, (float(power0), float(force0))


def _end_to_end(ctx):
    import jax
    from finite_differences import assert_gradient_matches, unit_directions
    from rank_gates import gamma, round_off_gate

    if ctx.comm.size != 4:
        return None
    objective, parts, solved, p0, weight, (power0, force0) = _end_to_end_objective(ctx)
    directions = unit_directions(
        np.random.default_rng(_END_TO_END_SEED + 1), p0.shape, 2
    )

    samples = []

    def sampled(p):
        value = objective(p)
        samples.append(float(value))
        return value

    grad = _alone(jax.grad(objective), p0)
    samples.clear()
    message = None
    try:
        assert_gradient_matches(
            sampled,
            p0,
            directions,
            step=_END_TO_END_STEP,
            rel=_END_TO_END_RTOL,
            grad=grad,
        )
    except AssertionError as err:
        message = str(err)
    # the observed errors, from the recorded samples: four per direction, and
    # only the directions up to the failing one were sampled
    h = _END_TO_END_STEP
    errors = []
    for i, d in enumerate(directions[: len(samples) // 4]):
        f = samples[4 * i : 4 * i + 4]
        fourth = (8 * (f[2] - f[1]) - (f[3] - f[0])) / (12 * h)
        second = (f[2] - f[1]) / (2 * h)
        got = float(np.sum(np.asarray(grad) * d))
        errors.append(
            {
                "got": got,
                "fourth": fourth,
                "second": second,
                "error": abs(got - fourth) / abs(fourth),
                "second order error": abs(second - fourth) / abs(fourth),
            }
        )
    if message is not None:
        message += "; observed: " + "; ".join(
            f"direction {i}: gradient {d['got']:.9e}, fourth-order {d['fourth']:.9e}, "
            f"second-order {d['second']:.9e}"
            for i, d in enumerate(errors)
        )
    eager = tuple(float(x) for x in _alone(parts, p0))
    jitted = tuple(float(x) for x in _alone(jax.jit(parts), p0))
    # Eager against jit, per part. The callbacks get bit-identical inputs: each
    # conductivity is one rounded product $\sigma_0 p$, and $w$ is a Python
    # constant, so what differs is only the arithmetic that XLA fuses around them.
    #
    # - $P$ is `jnp.sum` of the $N_b$ per-element outputs of the callback, all $\ge 0$,
    #   in an order XLA may change: two sums of the same exact value differ by at
    #   most $2\gamma_{N_b} \sum|t_i| = 2\gamma_{N_b} P$ ($A = P$ since the
    #   terms are non-negative);
    # - $F_x$ is a callback output with no XLA arithmetic around it, but a sum
    #   of shell terms whose order the threaded assembly does not fix, with
    #   cancellation (the force is far below the sum of its terms): the
    #   reordering gate $2\gamma_{N+R+K} A$ of the force row, $A = p\,g\,W$, here
    #   from the field at the base point (a gate of $u |F_x|$ failed, at $7.8 u$);
    # - $J = P + w F_x$: the two differences carry through, $|\Delta P| + |w|
    #   |\Delta F_x|$, and each evaluation rounds the product and the sum, a fused
    #   multiply-add being one of them, within $\gamma_2 (P + |w F_x|)$, so the
    #   final add contributes $2 \gamma_2 (P + |w F_x|)$.
    n_b = len(ctx.driven.model.mesh.elements("block"))
    field0, model0 = _alone(solved, p0)
    bundle = _bundle(field0, ctx.comm)
    bundle.model = model0
    held = (
        _force_gate_inputs(bundle, _CUT_FORCE, _CUT_TORQUE)
        if ctx.comm.rank == 0
        else None
    )
    inputs = ctx.comm.bcast(
        None if held is None else {k: v for k, v in held.items() if k != "shell"},
        root=0,
    )
    (p_e, f_e, j_e), (p_j, f_j, j_j) = eager, jitted
    delta_p = abs(p_e - p_j)
    delta_f = abs(f_e - f_j)
    delta_j = abs(j_e - j_j)
    gates = {
        "P": 2 * gamma(n_b) * abs(p_e),
        "F": round_off_gate(
            inputs["n"],
            ctx.comm.size,
            inputs["k"],
            inputs["p"] * inputs["g"] * inputs["w_c"],
        ),
        "J": delta_p
        + abs(weight) * delta_f
        + 2 * gamma(2) * (abs(p_e) + abs(weight * f_e)),
    }
    return {
        "message": message,
        "differences": errors,
        "weight": weight,
        "terms": (power0, weight * force0),
        "eager": eager,
        "jit": jitted,
        "n_b": n_b,
        "errors": {"P": delta_p, "F": delta_f, "J": delta_j},
        "gates": gates,
    }


FAMILIES["end_to_end"] = _end_to_end


def test_heat_and_force_gradient_matches_finite_differences(at_4):
    from rank_gates import gamma

    row = at_4["end_to_end"]
    for i, d in enumerate(row["differences"]):
        print(  # noqa: T201
            f"end to end, direction {i}: gradient {d['got']:.9e}, fourth-order "
            f"{d['fourth']:.9e}, relative error {d['error']:.3e}, gate "
            f"{_END_TO_END_RTOL:.0e}, second-order {d['second']:.9e}, "
            f"e2 {d['second order error']:.3e}, e2 gate {_END_TO_END_E2:.0e}"
        )
    assert row["message"] is None, row["message"]
    # the truncation derivation holds: a change of smoothness shows here
    for i, d in enumerate(row["differences"]):
        assert d["second order error"] <= _END_TO_END_E2, i
    # both terms are of one size at the base point: the weight did that. With
    # $w = \mathrm{fl}(P / F_x)$ and $w F_x$ one more product, $w F_x$ is $P$ up to
    # two roundings: $\gamma_2 P$ (the difference of two close floats is exact).
    power, weighted_force = row["terms"]
    print(  # noqa: T201
        f"end to end terms: P {power:.6e}, w F_x {weighted_force:.6e}, "
        f"difference {abs(weighted_force - power):.3e}, gate {gamma(2) * power:.3e}"
    )
    assert abs(weighted_force - power) <= gamma(2) * power


def test_jit_matches_eager_on_the_weighted_sum(at_4):
    row = at_4["end_to_end"]
    for part in ("P", "F", "J"):
        _printed(
            f"end to end jit against eager, {part} (N_b = {row['n_b']})",
            4,
            row["errors"][part],
            row["gates"][part],
        )
    for part in ("P", "F", "J"):
        assert row["errors"][part] <= row["gates"][part], part
