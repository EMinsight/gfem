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
            r: dataclasses.replace(
                m, thermal_conductivity=np.full(len(d.model.mesh.elements(r)), 1.4)
            )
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
