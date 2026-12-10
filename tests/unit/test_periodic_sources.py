r"""Point dipoles and currents on a periodic cell: Gamma, a Bloch vector, fixed angle.

The cell is a homogeneous air box, one period ``a = 1 um`` in x and y, with
(0, 0) TE and TM Floquet ports on ``z_min`` and ``z_max`` and ``lambda = 2.5 a``
(only the (0, 0) order propagates). An array element at lattice vector
:math:`R` carries the moment :math:`p\,e^{-i k\cdot R}`.

Tolerances. Two direct solves of ``n`` of about 2.5e3 unknowns whose arithmetic is
equal in exact arithmetic agree to ``gamma n eps kappa``; ``ROUNDOFF`` allows
``1e3`` for the growth and the conditioning, which is five decades above the
errors measured here (3e-15 to 2e-14) and far below any wrong fold (a 24 % gap
for the transposed fold).
"""

from __future__ import annotations

import re
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.constants import c

import gfem
from gfem import _floquet

UM = 1e-6
A = 1.0  # um, the period in x and y
CELLS = 3  # hexahedra per period
F = c / (2.5 * A * UM)
K0 = 2 * np.pi * F / c
KX = 0.2 * K0  # Bloch wave number along x, rad/m
P0 = 1e-28  # C m
N_DOF = 2.5e3
ROUNDOFF = 1e3 * N_DOF * np.finfo(float).eps
OPTIONS = gfem.SolverOptions(order=2, threads=1, linear_solver="direct")
# The emitted power and the port power are of order 1e-13 W; the objectives of
# the gradient tests are rescaled to order one.
SCALE = 1e13

# Finite differences of the slab permittivity (eps about 2.5). A central
# difference has truncation (h^2/6)|J'''| <= 2e-7 |J| at h = 1e-3 for |J'''| <=
# |J| per unit eps^3, and round-off eps_solve |J| / h of about 1e-10 |J|. Two
# steps (h and h/2) must agree with the adjoint to the gate, five times the
# truncation plus the 1.4e-7 measured on the smallest value (a port power).
FD_STEP = 1e-3
FD_GATE = 1e-5


def _mesh(tmp_path_factory, copies=1, slab=False):
    import structured_meshes as sm

    x = np.linspace(0, copies * A, copies * CELLS + 1)
    y = np.linspace(0, A, CELLS + 1)
    z = np.linspace(0, 2.0, 7)

    def volume(c):
        return "slab" if slab and 0.33 < c[2] < 0.67 else "air"

    cell = sm.periodic_cell((x, y, z), volume, paired="xy")
    path = Path(tmp_path_factory.mktemp("cell")) / "cell.msh"
    return gfem.Mesh.from_gmsh(sm.write_msh22(path, cell), length_unit="um")


def _model(mesh, slab=None):
    materials = {"air": gfem.Material()}
    if slab is not None:
        materials["slab"] = slab
    ports = [
        gfem.FloquetPort(f"{s}_{p}", surface, polarization=p)
        for s, surface in (("R", "z_max"), ("T", "z_min"))
        for p in ("TE", "TM")
    ]
    return gfem.Model(
        mesh,
        materials=materials,
        boundaries=[
            gfem.Periodic(("x_min", "x_max")),
            gfem.Periodic(("y_min", "y_max")),
        ],
        ports=ports,
    )


@pytest.fixture(scope="module")
def cell(tmp_path_factory):
    return _model(_mesh(tmp_path_factory))


@pytest.fixture(scope="module")
def doubled(tmp_path_factory):
    return _model(_mesh(tmp_path_factory, copies=2))


@pytest.fixture(scope="module")
def slab_mesh(tmp_path_factory):
    return _mesh(tmp_path_factory, slab=True)


def _driven(sources, k, **kwargs):
    wave_vector = None if k is None else (k, 0.0, 0.0)
    return gfem.Driven(
        [F], excite=(), sources=sources, wave_vector=wave_vector, **kwargs
    )


def _dipole(name, x, moment=(P0, 0.0, 0.0), y=0.5, z=0.95):
    # x = 0.9 um puts the element against the x_max seam
    return gfem.ElectricDipole(name, position=np.array([x, y, z]) * UM, moment=moment)


def _waves(result, ports, names):
    return np.array(
        [[complex(np.asarray(result.port_wave(p, n))[0]) for n in names] for p in ports]
    )


# --- 1. the fold: a doubled cell is the same array ---------------------------------


@pytest.mark.parametrize("k", [None, KX], ids=["gamma", "bloch"])
def test_a_dipole_by_the_seam_equals_the_same_array_on_a_doubled_cell(cell, doubled, k):
    # The doubled cell (2a x a, an exact translate of the mesh) holds the dipole
    # and its image at +a with the moment p e^{-i kx a}; per cell its coherent
    # port waves and emitted power are those of the single cell. The coherent
    # power is the sum over both dipoles of Im(p^H E) at each dipole, scaled by
    # the unit conversion alpha of the first dipole's own emitted power.
    phase = 1.0 if k is None else np.exp(-1j * KX * A * UM)
    d = _dipole("d", 0.9)
    e = _dipole("e", 0.9 + A, moment=(P0 * phase, 0.0, 0.0))
    ports = [p.name for p in cell.ports]
    single = gfem.solve(cell, _driven([d], k, keep_fields=True), options=OPTIONS)
    pair = gfem.solve(doubled, _driven([d, e], k, keep_fields=True), options=OPTIONS)
    w1 = _waves(single, ports, ["d"])[:, 0]
    w2 = _waves(pair, ports, ["d", "e"]).sum(axis=1)
    # the (0, 0) wave of the doubled cell carries twice the area: per cell the
    # power |w2|^2 / 2 is the single cell's |w1|^2, port by port
    assert np.abs(w1).max() > 0
    np.testing.assert_allclose(
        np.abs(w2) ** 2 / 2,
        np.abs(w1) ** 2,
        rtol=ROUNDOFF,
        atol=ROUNDOFF * np.abs(w1).max() ** 2,
    )

    def field(name, point):
        return np.asarray(pair.e_field(F, name).at(np.asarray([point]) * UM))[0]

    r1, r2 = np.array([0.9, 0.5, 0.95]), np.array([0.9 + A, 0.5, 0.95])
    p1, p2 = np.array([P0, 0, 0]), np.array([P0 * phase, 0, 0])
    own = np.imag(np.vdot(p1, field("d", r1)))
    alpha = float(pair.emitted_power["d"][0]) / own
    total = alpha * np.imag(
        np.vdot(p1, field("d", r1) + field("e", r1))
        + np.vdot(p2, field("d", r2) + field("e", r2))
    )
    np.testing.assert_allclose(
        total / 2, float(single.emitted_power["d"][0]), rtol=ROUNDOFF
    )


def test_the_emitted_power_is_positive_and_the_ports_carry_it(cell):
    # Sanity of sign and order of magnitude only: the Robin rest takes up to
    # 1e-4 of the power at the default order tolerance, so the balance is not
    # a gate here; a gate at 1e-2 still fails for any truncated load (the
    # unfolded load gives a power 2.5 times too large).
    result = gfem.solve(cell, _driven([_dipole("d", 0.9)], KX), options=OPTIONS)
    emitted = float(result.emitted_power["d"][0])
    ports = [p.name for p in cell.ports]
    carried = float((np.abs(_waves(result, ports, ["d"])) ** 2).sum())
    assert emitted > 0
    assert carried == pytest.approx(emitted, rel=1e-2)


# --- 2. a current in the seam plane -------------------------------------------------


@pytest.mark.parametrize("k", [None, KX], ids=["gamma", "bloch"])
def test_a_line_current_in_the_seam_plane_emits_what_it_does_on_the_twin_seam(cell, k):
    def power(x):
        c = gfem.LineCurrent(
            "c",
            start=np.array([x, 0.2, 0.95]) * UM,
            end=np.array([x, 0.8, 0.95]) * UM,
            current=1e-6,
        )
        result = gfem.solve(cell, _driven([c], k), options=OPTIONS)
        return float(result.emitted_power["c"][0])

    assert power(0.0) > 0
    np.testing.assert_allclose(power(0.0), power(A), rtol=ROUNDOFF)


# --- 3. port waves by reciprocity ---------------------------------------------------


def test_reciprocal_port_waves_equal_the_source_columns_at_gamma(cell):
    d = _dipole("d", 0.9)
    ports = [p.name for p in cell.ports]
    columns = gfem.solve(cell, _driven([d], None), options=OPTIONS)
    reciprocal = gfem.solve(
        cell, _driven([d], None, source_fields=False), options=OPTIONS
    )
    a = _waves(columns, ports, ["d"])
    b = _waves(reciprocal, ports, ["d"])
    np.testing.assert_allclose(b, a, rtol=ROUNDOFF, atol=ROUNDOFF * np.abs(a).max())


# --- 4. gradients -------------------------------------------------------------------


def _slab_objective(slab_mesh, k, moment, output):
    d = _dipole("d", 0.5, moment=moment)
    problem = _driven([d], k)

    def objective(eps):
        model = _model(slab_mesh, slab=gfem.MaterialField(eps_r=eps))
        result = gfem.solve(model, problem, options=OPTIONS)
        if output == "power":
            return result.emitted_power["d"][0] * SCALE
        return jnp.abs(result.port_wave("T_TE", "d")[0]) ** 2 * SCALE

    return objective


@pytest.mark.parametrize(
    ("moment", "output"),
    [
        ((P0, 0.0, 0.0), "power"),
        ((P0, 1j * P0, 0.0), "power"),
        ((P0, 0.0, 0.0), "wave"),
    ],
    ids=["power", "circular-power", "port-wave"],
)
def test_the_slab_permittivity_gradient_at_a_bloch_vector_matches_differences(
    slab_mesh, moment, output
):
    # An interior dipole at k != 0: the operator is not complex symmetric, so
    # the self-adjoint shortcut of the emitted power is wrong (84 %) and the
    # adjoint is solved at -k.
    objective = _slab_objective(slab_mesh, KX, moment, output)
    n = len(slab_mesh.elements("slab"))
    rng = np.random.default_rng(1)
    eps = jnp.asarray(rng.uniform(2.0, 3.0, n))
    direction = rng.standard_normal(n)
    direction /= np.linalg.norm(direction)
    got = float(np.asarray(jax.grad(objective)(eps)) @ direction)
    for h in (FD_STEP, FD_STEP / 2):
        fd = (
            float(objective(eps + h * direction))
            - float(objective(eps - h * direction))
        ) / (2 * h)
        assert abs(got - fd) <= FD_GATE * abs(fd), (h, got, fd)


# --- 5. fixed angle -----------------------------------------------------------------


def test_a_fixed_angle_sweep_carries_the_sources_to_every_frequency(cell):
    d = _dipole("d", 0.9)
    frequencies = [F, 0.9 * F]
    swept = gfem.solve(
        cell,
        gfem.Driven(
            frequencies,
            excite=(),
            sources=[d],
            wave_vector=(KX, 0.0, 0.0),
            wave_vector_frequency=F,
        ),
        options=OPTIONS,
    )
    ports = [p.name for p in cell.ports]
    per_frequency = np.array([[KX * f / F, 0.0, 0.0] for f in frequencies])
    for i, f in enumerate(frequencies):
        kf = KX * f / F
        # both grids model the same orders, or the comparison is moot
        k = np.array([kf, 0.0, 0.0])
        parent = _floquet.order_table(
            cell, frequencies, per_frequency, OPTIONS, sources=(d,)
        )
        alone = _floquet.order_table(cell, [f], k, OPTIONS, sources=(d,))
        for surface, row in alone.items():
            assert set(row.truncation.orders) == set(parent[surface].truncation.orders)
        single = gfem.solve(
            cell,
            gfem.Driven([f], excite=(), sources=[d], wave_vector=(kf, 0.0, 0.0)),
            options=OPTIONS,
        )
        np.testing.assert_allclose(
            float(swept.emitted_power["d"][i]),
            float(single.emitted_power["d"][0]),
            rtol=ROUNDOFF,
        )
        w = np.array([complex(np.asarray(swept.port_wave(p, "d"))[i]) for p in ports])
        v = _waves(single, ports, ["d"])[:, 0]
        np.testing.assert_allclose(w, v, rtol=ROUNDOFF, atol=ROUNDOFF * np.abs(v).max())


def test_a_fixed_angle_gradient_with_a_dipole_matches_differences(slab_mesh):
    # The backward slices the solution by the number of source columns; the
    # slab permittivity moves the emitted power at both frequencies.
    d = _dipole("d", 0.5)
    problem = gfem.Driven(
        [F, 0.9 * F],
        excite=(),
        sources=[d],
        wave_vector=(KX, 0.0, 0.0),
        wave_vector_frequency=F,
    )

    def objective(eps):
        model = _model(slab_mesh, slab=gfem.MaterialField(eps_r=eps))
        result = gfem.solve(model, problem, options=OPTIONS)
        return jnp.sum(result.emitted_power["d"]) * SCALE

    n = len(slab_mesh.elements("slab"))
    rng = np.random.default_rng(2)
    eps = jnp.asarray(rng.uniform(2.0, 3.0, n))
    direction = rng.standard_normal(n)
    direction /= np.linalg.norm(direction)
    got = float(np.asarray(jax.grad(objective)(eps)) @ direction)
    for h in (FD_STEP, FD_STEP / 2):
        fd = (
            float(objective(eps + h * direction))
            - float(objective(eps - h * direction))
        ) / (2 * h)
        assert abs(got - fd) <= FD_GATE * abs(fd), (h, got, fd)


# --- 6. the order table counts a source as a scatterer ------------------------------


def test_a_source_position_sets_the_truncation_distance_of_a_floquet_face(cell):
    dipole = _dipole("d", 0.5, z=0.95)
    line = gfem.LineCurrent(
        "c",
        start=np.array([0.2, 0.2, 1.2]) * UM,
        end=np.array([0.2, 0.8, 1.9]) * UM,
        current=1e-6,
    )
    patch = gfem.SurfaceCurrent(
        "s",
        corner=np.array([0.2, 0.5, 0.6]) * UM,
        sides=((0.3e-6, 0.0, 0.0), (0.0, 0.0, 0.5e-6)),
        density=(1.0, 0.0, 0.0),
    )
    # The distance is one subtraction of coordinates scaled from um, each
    # carrying a few roundings (the unit scale, the plane's place, the
    # source's) of eps/2 on operands up to 1.3 um; it is a difference of
    # operands 1e1 times the smallest distance, so the error is absolute, not
    # relative to the result: 64 eps times 1.3e-6 m. The largest measured
    # error is 5.2e-21 m (18 eps on the operand scale).
    atol = 64 * np.finfo(float).eps * 1.3e-6
    for sources, expected in (
        ((), None),
        ((dipole,), {"z_max": 1.05e-6, "z_min": 0.95e-6}),
        ((line,), {"z_max": 0.1e-6, "z_min": 1.2e-6}),
        ((patch,), {"z_max": 0.9e-6, "z_min": 0.6e-6}),
    ):
        table = _floquet.order_table(cell, [F], None, OPTIONS, sources=sources)
        for surface, order in table.items():
            if expected is None:
                assert order.face.distance == np.inf
            else:
                assert order.face.distance == pytest.approx(
                    expected[surface], rel=0, abs=atol
                )


# --- 7. the refusals ---------------------------------------------------------------


def test_a_dipole_on_a_seam_is_refused_with_the_remedy(cell):
    d = _dipole("d", 0.0)
    with pytest.raises(ValueError, match=r"periodic face 'x_min'.*Shift the cell"):
        gfem.solve(cell, _driven([d], None), options=OPTIONS)


def test_a_current_crossing_a_seam_is_refused_with_the_remedy(cell):
    c = gfem.LineCurrent(
        "c",
        start=np.array([0.6, 0.5, 0.95]) * UM,
        end=np.array([1.4, 0.5, 0.95]) * UM,
        current=1e-6,
    )
    with pytest.raises(ValueError, match=r"shift the cell so the whole source lies"):
        gfem.solve(cell, _driven([c], None), options=OPTIONS)


def test_reciprocal_port_waves_at_a_bloch_vector_are_refused(cell):
    with pytest.raises(NotImplementedError, match=r"source_fields=False.*Bloch"):
        gfem.solve(
            cell,
            _driven([_dipole("d", 0.5)], KX, source_fields=False),
            options=OPTIONS,
        )


def test_the_wave_vector_gradient_beside_a_dipole_is_refused(cell):
    d = _dipole("d", 0.5)

    def objective(kx):
        problem = gfem.Driven([F], excite=(), sources=[d], wave_vector=(kx, 0.0, 0.0))
        return gfem.solve(cell, problem, options=OPTIONS).emitted_power["d"][0]

    with pytest.raises(
        gfem.NonDifferentiableError,
        match=r"Bloch wave vector.*ElectricDipole 'd'.*stop_gradient",
    ):
        jax.grad(objective)(KX)


def test_a_current_amplitude_gradient_on_a_periodic_cell_is_refused(cell):
    def objective(current):
        c = gfem.LineCurrent(
            "c",
            start=np.array([0.2, 0.2, 0.95]) * UM,
            end=np.array([0.2, 0.8, 0.95]) * UM,
            current=current,
        )
        return gfem.solve(cell, _driven([c], None), options=OPTIONS).emitted_power["c"][
            0
        ]

    with pytest.raises(
        gfem.NonDifferentiableError,
        match=r"node coordinates.*LineCurrent 'c'.*periodic cell",
    ):
        jax.grad(objective)(1e-6)


def test_node_gradients_beside_a_dipole_on_a_periodic_cell_are_refused(slab_mesh):
    model = _model(slab_mesh, slab=gfem.Material(eps_r=2.5))
    problem = _driven([_dipole("d", 0.5)], None)

    def objective(nodes):
        moved = jax.tree_util.tree_unflatten(
            jax.tree_util.tree_structure(slab_mesh), [nodes]
        )
        result = gfem.solve(model.replace(mesh=moved), problem, options=OPTIONS)
        return result.emitted_power["d"][0]

    with pytest.raises(
        gfem.NonDifferentiableError, match=r"node coordinates.*ElectricDipole 'd'"
    ):
        jax.grad(objective)(jnp.asarray(slab_mesh.imported_nodes))


def test_a_dipole_column_on_a_periodic_cell_under_ranks_is_refused():
    from types import SimpleNamespace

    from gfem._engine.source_columns import ColumnContext, _dipoles

    # the refusal reads only the communicator and the operator's expansion
    operator = SimpleNamespace(expansion=object(), space=None)
    context = ColumnContext(
        model=None,  # type: ignore[arg-type]
        system=SimpleNamespace(operator=operator),  # type: ignore[arg-type]
        order=2,
        stretch=None,
        frequencies=(F,),
        comm=object(),
    )
    with pytest.raises(NotImplementedError, match=r"under MPI ranks.*one process"):
        _dipoles(context, [_dipole("d", 0.5)])


def test_adaptive_sweeps_with_a_bloch_vector_stay_refused(cell):
    problem = gfem.Driven(
        [F, 1.1 * F],
        excite=(),
        sources=[_dipole("d", 0.5)],
        wave_vector=(KX, 0.0, 0.0),
        sweep="adaptive",
    )
    with pytest.raises(
        NotImplementedError, match=re.compile("adaptive", re.IGNORECASE)
    ):
        gfem.solve(cell, problem, options=OPTIONS)
