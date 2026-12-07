r"""The electro-optic shift of a ranked potential, against the same one on one process.

One launch at 3 ranks (NGSolve's rank 0 holds no element, so at 2 ranks no
partition face is left) solves the electrostatic problem and the optical mode
once, gathers the potential into one column (`one_process_column`, broadcast)
and scatters it back as each rank's piece. The shift is then computed two ways
inside the launch: collectively on the piece, and on rank 0 on the whole
column, broadcast. Both read one set of coefficients, so the solver's iterative
error and the copies of a DOF several ranks hold cancel; what is left is the
reordering of a sum, whose gates are derived below, not measured.

Rows, each with its observed error printed beside its gate:

- the shift against one process, on an optical model that shares the
  electrostatic mesh and on one that reads a copy of it, so that the points are
  located in the potential's mesh across ranks;
- the coefficient cotangent paired with a scattered fixed random $\delta$,
  reduced, against one process's $\langle g, \delta\rangle$;
- the gradient by the four static permittivities against finite differences on
  the ranked forward;
- the gradients by node coordinates, which raise on every rank.

A second launch at 6 ranks splits the world into two groups of 3, each with its
own static permittivity and its own potential. The mode is solved on the
potential's communicator, so each group gets its own shift. It skips above
`GFEM_TEST_MPI_MAX_RANKS` (4 on CI) and runs on a machine with more cores.
"""

import time
import types
from pathlib import Path

import electro_optic_cases as eo
import numpy as np
import pytest
from ranks import assert_same_bits, on_ranks

import gfem

LIMIT = 300
FREQUENCY = eo.FREQUENCY
#: The seed of the random direction a cotangent is paired with.
_DIRECTION_SEED = 20240611
#: The unit round-off's double, $\epsilon$ of float64.
_EPSILON = 2.0**-52
#: The relative gate of the shift against one process (derived in the test).
VALUE_RTOL = 1e-12
#: The finite-difference step in the four static permittivities and its relative
#: gate (derived above `_finite_differences`).
_FD_STEP = 1e-1
_FD_RTOL = 1e-6
_FD_SEED = 1

ELECTROSTATIC = gfem.Electrostatic(terminals={"t": ["top"]}, ground=["bottom"])


def _comm():
    from mpi4py import MPI

    return MPI.COMM_WORLD


def _mesh(directory, comm):
    """The L-shaped section: rank 0 writes the file, every rank reads it.

    Reading a mesh is a collective call, so the writer is not `eo.l_core`, which
    reads it back on rank 0 alone.
    """
    import thermal_cases as tc

    path = Path(directory) / "lcore.msh"
    if comm.rank == 0:
        rects = [(*r, None if r[4] == "clad" else 0.4) for r in eo.L_CORE]
        tc._write_section(path, *tc._mesh2d(rects, 1.2, eo.PLATES))
    comm.Barrier()
    return gfem.Mesh.from_gmsh_cross_section(path)


def _optical(mesh):
    crystal = gfem.Material(
        eps_r=eo.LN_OPTICAL, axes=eo.X_CUT, electro_optic_tensor=eo.R_LN
    )
    return gfem.Model(
        mesh,
        materials={
            "clad": gfem.Material(eps_r=eo.N_OX**2),
            "core": crystal,
            "foot": crystal,
        },
        ports=[gfem.WavePort("p", "front")],
    )


def _potential(mesh, crystal_eps, options, comm=None):
    crystal = gfem.Material(eps_r=crystal_eps, axes=eo.X_CUT)
    static = gfem.Model(
        mesh,
        materials={"core": crystal, "foot": crystal, "clad": gfem.Material(eps_r=3.9)},
    )
    return gfem.solve(static, ELECTROSTATIC, options=options, comm=comm).potential["t"]


def _shift(model, potential, **kwargs):
    return gfem.electro_optic_shift(
        model, potential, port="p", frequency=FREQUENCY, **kwargs
    )


def _bundle(field, comm):
    """A potential's ranked piece, the whole column and the field on one process."""
    from rank_gates import one_process, scatter_back

    from gfem._engine.fields import one_process_column

    whole = comm.bcast(one_process_column(field), root=0)
    return types.SimpleNamespace(
        field=field,
        whole=whole,
        piece=scatter_back(field, whole),
        one=one_process(field, whole),
    )


def _values(shift):
    return {
        "delta_n_eff": float(shift.delta_n_eff_per_volt),
        "phase": float(shift.phase_per_length_per_volt),
        "n_eff": float(shift.n_eff),
    }


# --- the shift ----------------------------------------------------------------------


def _forward(comm, bundle, model, mode):
    """The shift of the piece on ranks and of the whole column on rank 0."""
    from rank_gates import on_rank_0

    ranks = _values(_shift(model, bundle.piece, mode=mode))
    one = on_rank_0(comm, lambda: _values(_shift(model, bundle.one, mode=mode)))
    return {"ranks": ranks, "one": one}


# --- the coefficient cotangent --------------------------------------------------------


def _delta_of(model, mode, field):
    """The shift's delta n_eff per volt as a function of ``field``'s coefficients."""
    import dataclasses

    def delta(c):
        shifted = dataclasses.replace(field, coefficients=c)
        return _shift(model, shifted, mode=mode).delta_n_eff_per_volt

    return delta


def _local_dofs(field):
    """Local DOFs of one tetrahedron of the potential's space, from the engine."""
    import ngsolve as ngs

    from gfem._engine.fields import fe_space

    _, fes, _ = fe_space(
        field.mesh, field.support, field._excluded, field.space, field.order
    )
    return len(fes.GetDofNrs(ngs.ElementId(ngs.VOL, 0)))


def _pairing_bound(model, mode, bundle, direction):
    r"""$(A, N, q, p)$ for the pairing of the cotangent with ``direction``.

    The shift is linear in the potential, $s(c) = \sum_t h_t \cdot E_t(c)$,
    with $E_t$ the quadrature mean of $-\nabla V$ over crystal tetrahedron
    $t$ ($q$ points, $p$ DOF terms each) and $h$ the cotangent of the mean
    field, replicated on every rank and the same operations on both sides. The
    pairing $\langle g, \delta\rangle = \sum_t h_t \cdot E_t(\delta)$ has
    absolute terms bounded by

    $$
    A = p \sum_t \sum_d |h_{td}| \sum_q w_q\,|\partial_d \delta(x_{tq})|,
    $$

    the factor $p$ covering the cancellation among the basis functions of a
    point's gradient (the bound of the measurement gates). $h$ is read from the
    code's own contraction, by replacing the static-field read with a free
    variable.
    """
    import dataclasses
    from unittest import mock

    import jax
    import jax.numpy as jnp

    from gfem import _probe, electro_optic

    seen = {}
    real = electro_optic._static_field

    def spy(potential, mesh, tets, owner):
        field = real(potential, mesh, tets, owner)
        seen.update(tets=tets, mesh=mesh, field=field)
        return field

    with mock.patch.object(electro_optic, "_static_field", spy):
        _shift(model, bundle.one, mode=mode)

    def of_field(e):
        with mock.patch.object(electro_optic, "_static_field", return_value=e):
            return _shift(model, bundle.one, mode=mode).delta_n_eff_per_volt

    h = np.asarray(jax.grad(of_field)(jnp.asarray(seen["field"])))
    bary, weights = _probe.engine().tetrahedron_rule(max(bundle.one.order - 1, 0))
    mesh, tets = seen["mesh"], seen["tets"]
    corners = np.asarray(mesh.nodes, float)[np.asarray(mesh.tetrahedra)[tets]]
    points = np.einsum("qk,nkd->nqd", bary, corners).reshape(-1, 3)
    delta = dataclasses.replace(bundle.one, coefficients=jnp.asarray(direction))
    grad = np.asarray(_probe.gradient_at(delta, points)).reshape(len(tets), -1, 3)
    mean_abs = np.einsum("q,nqd->nd", weights, np.abs(grad))
    p = _local_dofs(bundle.one)
    return float(p * np.sum(np.abs(h) * mean_abs)), len(tets), len(bary), p


def _pairing(comm, bundle, model, mode):
    r"""The coefficient cotangent paired with a scattered $\delta$, ranks and one."""
    import jax
    from rank_gates import on_rank_0, scatter_back

    from gfem import _mpi
    from gfem._engine.fields import dof_shape

    direction = np.random.default_rng(_DIRECTION_SEED).standard_normal(
        len(bundle.whole)
    )
    piece = bundle.piece
    grad = np.asarray(jax.grad(_delta_of(model, mode, piece))(piece.coefficients))
    delta = np.asarray(scatter_back(bundle.field, direction).coefficients)
    ranks = _mpi.reduce_bcast(comm, np.array([np.dot(grad, delta)]))[0]
    ndof = dof_shape(
        piece.mesh,
        piece.support,
        piece._excluded,
        piece.space,
        piece.order,
        comm=piece._communicator,
    )[1]

    def one_process():
        g = np.asarray(
            jax.grad(_delta_of(model, mode, bundle.one))(bundle.one.coefficients)
        )
        bound, n, q, p = _pairing_bound(model, mode, bundle, direction)
        return {
            "pairing": float(np.dot(g, direction)),
            "bound": bound,
            "n": n,
            "q": q,
            "p": p,
        }

    one = on_rank_0(comm, one_process)
    return {
        "ranks": float(ranks),
        **one,
        "padding is zero": _mpi.agree_all(comm, flag=not grad[ndof:].any()),
        "ranks count": comm.size,
        # the crystal reaches several ranks, or the reduce adds nothing to test
        "ranks with a load": sum(comm.allgather(bool(grad.any()))),
    }


# --- finite differences ---------------------------------------------------------------


def _alone(call, *args):
    """``call(*args)`` solved as if alone: no design guess or pooled factorization.

    The calls `finite_differences` makes before each sample, so that the gradient
    and every sample start from nothing and stop at the same iterate.
    """
    from gfem._engine import cache

    for disc in cache._DISCRETIZATIONS.values():
        disc.drop_guesses()
    cache.ENTRIES.free_consumed()
    cache.ENTRIES.free_plans_off(set())
    return call(*args)


# The gradient by the four static permittivities (the crystal's three principal
# values and the oxide's) against fourth-order central differences of the ranked
# forward, which solves the electrostatic problem on ranks at every sample.
#
# The step is the unit test's, 1e-1 in the unit vector of the direction (the
# permittivities are 44, 44, 27.9 and 3.9). Truncation $h^4 J^{(5)}/30$:
# measured on one process (direct solve, same section) at $h = 0.05, 0.1, 0.2,
# 0.4$ the relative error of the first direction is $3.5\times10^{-10}$,
# $5.6\times10^{-9}$, $8.9\times10^{-8}$, $1.4\times10^{-6}$, the factor $2^4$
# per doubling, so $5.6\times10^{-9}$ at $h = 0.1$. Round-off
# $1.5\,\delta |J| / (h |J' \cdot d|)$ with $|J|/|J' \cdot d| = 5.5$ and 11.7
# for the two directions (measured) and $\delta = 10^{-12}$ the tolerance each
# sample is solved to (`tight`, every sample solved alone): $1.5 \cdot 10^{-12}
# \cdot 11.7 / 0.1 = 1.8\times10^{-10}$. Both sit two decades under the gate
# `_FD_RTOL`, the default of `finite_differences`.
def _finite_differences(mesh, model, mode):
    import gradient_cases as cases
    import jax
    import jax.numpy as jnp
    from finite_differences import assert_gradient_matches, unit_directions

    options = cases.tight("bddc_gmres", threads=1)

    def delta(p):
        crystal = gfem.MaterialField(eps_r=p[:3], axes=eo.X_CUT)
        static = gfem.Model(
            mesh,
            materials={
                "core": crystal,
                "foot": crystal,
                "clad": gfem.MaterialField(eps_r=p[3]),
            },
        )
        potential = gfem.solve(static, ELECTROSTATIC, options=options).potential["t"]
        return _shift(model, potential, mode=mode).delta_n_eff_per_volt

    p0 = jnp.asarray((*eo.LN_STATIC, 3.9))
    directions = unit_directions(np.random.default_rng(_FD_SEED), p0.shape, 2)
    samples = []

    def sampled(p):
        value = delta(p)
        samples.append(float(value))
        return value

    grad = _alone(jax.grad(delta), p0)
    message = None
    try:
        assert_gradient_matches(
            sampled, p0, directions, step=_FD_STEP, rel=_FD_RTOL, grad=grad
        )
    except AssertionError as err:
        message = str(err)
    h = _FD_STEP
    errors = []
    for i, d in enumerate(directions):
        f = samples[4 * i : 4 * i + 4]
        fourth = (8 * (f[2] - f[1]) - (f[3] - f[0])) / (12 * h)
        got = float(np.sum(np.asarray(grad) * d))
        errors.append(
            {"got": got, "fourth": fourth, "error": abs(got - fourth) / abs(fourth)}
        )
    return {
        "message": message,
        "differences": errors,
        "gradient": np.asarray(grad),
        "value": float(delta(p0)),
    }


# --- the node gradients ---------------------------------------------------------------


def _node_gradients(model, mode, bundle):
    """The message of the error each node gradient raises, '' when none does."""
    import dataclasses

    import jax
    import jax.numpy as jnp

    from gfem.mesh import Mesh

    def message(function, x0):
        try:
            jax.grad(function)(x0)
        except gfem.NonDifferentiableError as error:
            return str(error)
        return ""

    topology = model.mesh._topology

    def by_optical_nodes(nodes):
        moved = model.replace(mesh=Mesh(nodes, topology))
        return _shift(moved, bundle.piece, mode=mode).delta_n_eff_per_volt

    def by_potential_nodes(nodes):
        field = dataclasses.replace(
            bundle.piece, mesh=Mesh(nodes, bundle.piece.mesh._topology)
        )
        return _shift(model, field, mode=mode).delta_n_eff_per_volt

    return {
        "points": message(by_optical_nodes, jnp.asarray(model.mesh.nodes)),
        "nodes": message(by_potential_nodes, jnp.asarray(bundle.piece.mesh.nodes)),
    }


# --- the launches ---------------------------------------------------------------------


def launch(directory):
    """The 3-rank launch: every row, on the shared mesh and on a copy of it."""
    comm = _comm()
    mesh = _mesh(directory, comm)
    options = gfem.SolverOptions(order=2, linear_solver="bddc_gmres", threads=1)
    potential = _potential(mesh, eo.LN_STATIC, options)
    bundle = _bundle(potential, comm)
    rows = {}
    # a copy of the mesh has its own topology: its points are located in the
    # potential's mesh across ranks instead of read as the same elements
    for name, optical_mesh in (
        ("same mesh", mesh),
        ("located", gfem.Mesh.from_gmsh_cross_section(Path(directory) / "lcore.msh")),
    ):
        model = _optical(optical_mesh)
        mode = gfem.solve(model, gfem.PortMode("p", FREQUENCY))
        rows[name] = {
            "forward": _forward(comm, bundle, model, mode),
            "pairing": _pairing(comm, bundle, model, mode),
        }
    model = _optical(mesh)
    mode = gfem.solve(model, gfem.PortMode("p", FREQUENCY))
    rows["finite differences"] = _finite_differences(mesh, model, mode)
    rows["node gradients"] = _node_gradients(model, mode, bundle)
    return rows


def split_launch(directory):
    """The 6-rank launch: two groups of 3, each with its own static permittivity."""
    from rank_gates import on_rank_0

    world = _comm()
    mesh = _mesh(directory, world)
    color = world.rank // 3
    group = world.Split(color, world.rank)
    # the crystal's static permittivity scaled against the oxide's: a uniform
    # scale of all of them would leave the potential, and the shift, unchanged
    crystal_eps = tuple((1.0, 2.0)[color] * v for v in eo.LN_STATIC)
    options = gfem.SolverOptions(order=2, linear_solver="bddc_gmres", threads=1)
    potential = _potential(mesh, crystal_eps, options, comm=group)
    bundle = _bundle(potential, group)
    model = _optical(mesh)
    mode = gfem.solve(model, gfem.PortMode("p", FREQUENCY), comm=group)
    # the mode is solved inside the shift, on the potential's communicator
    ranked = _values(_shift(model, bundle.piece))
    one = on_rank_0(group, lambda: _values(_shift(model, bundle.one, mode=mode)))
    return {"group": color, "ranks": ranked, "one": one}


def _launched(function, directory, ranks, *, replicated=True):
    start = time.perf_counter()
    rows = on_ranks(
        function, directory, ranks=ranks, limit=LIMIT, replicated=replicated
    )
    seconds = time.perf_counter() - start
    print(f"launch {function.__name__} at {ranks} ranks: {seconds:.1f} s")  # noqa: T201
    return rows if not replicated else rows[0]  # every rank's value is the same


@pytest.fixture(scope="module")
def at_3(tmp_path_factory):
    return _launched(launch, tmp_path_factory.mktemp("three"), 3)


@pytest.fixture(scope="module")
def at_6(tmp_path_factory):
    return _launched(split_launch, tmp_path_factory.mktemp("six"), 6, replicated=False)


def _show(label, error, gate):
    print(f"{label}: error {error:.3e}, gate {gate:.3e}")  # noqa: T201


VARIANTS = ["same mesh", "located"]


# A point value sums the 10 DOF terms of an order-2 tetrahedron, each product
# rounded once, plus the sum: $2\gamma_{10} = 2 \cdot 10 u / (1 - 10 u) = 2.2
# \times 10^{-15}$ with $u = 2^{-53}$ by Higham's bound for any summation order.
# The two sides map the point into the element in different NGSolve meshes (the
# distributed one and the whole), about $4\epsilon = 8.9 \times 10^{-16}$ of the
# point's absolute terms. The shift adds the tetrahedra's contributions, which
# cancel at most to a factor of 10 of their absolute sum (the crystal's tensor
# has both signs), so the relative error is under $10 (2.2 + 0.9) \times
# 10^{-15} = 3.1 \times 10^{-14}$, and `VALUE_RTOL` of $10^{-12}$ leaves a factor
# of 30. The weights and the mode are the same result's on both sides.
@pytest.mark.parametrize("variant", VARIANTS)
def test_the_shift_matches_one_process_on_the_scattered_potential(at_3, variant):
    row = at_3[variant]["forward"]
    for name in ("delta_n_eff", "phase", "n_eff"):
        ranks, one = row["ranks"][name], row["one"][name]
        error = abs(ranks - one) / abs(one)
        _show(f"{variant}, {name} at 3 ranks", error, VALUE_RTOL)
        assert error <= VALUE_RTOL
    # a shift that vanished would pass any relative gate
    assert abs(row["one"]["delta_n_eff"]) > 0


# The gate of the pairing, as for the measurements: the cotangent is a sum of
# $N$ tetrahedra, each a mean over $q$ points of $p$ DOF terms, the ranks add
# their $R$ partial sums, so the two evaluations of the same exact sum differ by
# at most $2\gamma_{N+R+qp} A$ with $A$ the sum of the absolute terms
# (`_pairing_bound`), plus $4\epsilon A$ for the mapping of the points into the
# distributed and the whole mesh. $N$, $q$ and $p$ are read from the engine.
@pytest.mark.parametrize("variant", VARIANTS)
def test_the_shift_coefficient_cotangent_pairs_as_one_process(at_3, variant):
    from rank_gates import round_off_gate

    row = at_3[variant]["pairing"]
    bound = row["bound"]
    gate = round_off_gate(row["n"], row["ranks count"], row["q"] * row["p"], bound)
    gate += 4 * _EPSILON * bound
    error = abs(row["ranks"] - row["pairing"])
    _show(f"{variant}, cotangent pairing at 3 ranks", error, gate)
    assert error <= gate
    # the pairing is not lost under its gate
    assert abs(row["pairing"]) >= 100 * gate
    assert row["padding is zero"]
    print(f"{variant}: {row['ranks with a load']} of 3 ranks hold a load")  # noqa: T201
    assert row["ranks with a load"] >= 2


def test_the_shift_gradient_by_static_eps_r_matches_finite_differences(at_3):
    row = at_3["finite differences"]
    for i, d in enumerate(row["differences"]):
        print(  # noqa: T201
            f"static eps_r, direction {i}: gradient {d['got']:.9e}, fourth-order "
            f"{d['fourth']:.9e}, relative error {d['error']:.3e}, gate {_FD_RTOL:.0e}"
        )
    assert row["message"] is None, row["message"]


def test_a_node_gradient_raises_on_every_rank(at_3):
    from gfem import _probe

    # on_ranks compared every rank's messages bit for bit
    for name, message in at_3["node gradients"].items():
        assert _probe._RANKS in message, (name, message)


# The two groups hold their own potential, so a group's value differs from the
# other's; inside a group every rank holds the same bits. The gate is the first
# row's (derived there).
def test_two_split_groups_each_get_their_own_shift(at_6):
    groups = {}
    for row in at_6:
        groups.setdefault(row["group"], []).append(row)
    assert sorted(groups) == [0, 1]
    shifts = {}
    for color, rows in groups.items():
        assert len(rows) == 3
        assert_same_bits(rows)
        row = rows[0]
        ranks, one = row["ranks"]["delta_n_eff"], row["one"]["delta_n_eff"]
        error = abs(ranks - one) / abs(one)
        _show(f"group {color}, delta_n_eff at 6 ranks", error, VALUE_RTOL)
        assert error <= VALUE_RTOL
        shifts[color] = one
    # another static permittivity gives another shift
    assert abs(shifts[0] - shifts[1]) > 1e-3 * abs(shifts[0])
