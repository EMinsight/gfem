r"""A periodic cell under a Bloch wave vector with a wave port, against a fold.

Cell: 10 x 7 x 15 mm of $\varepsilon_r = 4$ periodic along x, PEC elsewhere,
with a 5 mm wide feed stub (6 mm long, $\varepsilon_r = 4$) on its top face
ending in a wave port. Its root at $K = 2\pi/(3a)$, $a = 10$ mm, is isolated
(the next is 6 % away) and couples to the port with $Q \approx 50$.

Reference: the supercell of three translated copies of the cell with three
ports, solved without a wave vector on the complex-symmetric multi-port path.
The Bloch condition is a phase on the periodic DOF identification, so the
supercell's roots are the cell's at $K = 2\pi m/(3a)$ as an identity of the
discrete operators: there is no truncation error to budget. $K = 2\pi/(3a)$
has the complex phase $e^{-2\pi i/3}$, so the cell operator is truly
non-symmetric (a two-cell fold, phase -1, would stay complex symmetric and
hide a transpose or conjugate mix-up).

Tolerances. Each eigenpair is refined to a backward error of at most
``eigen_tolerance`` = 1e-10, and the frequency's condition on this mesh is
bounded by the stiffness-to-mass spread at the target, about 1e2, so two roots
of the same discrete operator agree to 1e-8 relative on any platform or factor
path (measured about 1e-15 on the sparse path). A wrong port term under Bloch
shifts the root by 1e-3 or more.
"""

import warnings

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import structured_meshes as sm
from finite_differences import assert_gradient_matches

import gfem

A, B, H, L = 10.0, 7.0, 15.0, 6.0  # mm
X0, X1 = 2.5, 7.5  # stub's extent along x, mm
TARGET = 11.75e9
KX = 2 * np.pi / (3 * A * 1e-3)
OPTIONS = gfem.SolverOptions(order=1, linear_solver="direct")
TOL = 1e-8  # see the module docstring
EPS = 1e-9


def _mesh(tmp_path, n_cells, resolution, insert=None):
    nx, ny, nz, nzs = resolution
    xs = np.linspace(0, A * n_cells, nx * n_cells + 1)
    zs = np.concatenate([np.linspace(0, H, nz + 1), H + np.linspace(0, L, nzs + 1)[1:]])
    edges = (xs, np.linspace(0, B, ny + 1), zs)

    def local_x(c):
        return c[0] - A * np.floor(c[0] / A)

    def volume(c):
        if c[2] < H:
            return "insert" if insert is not None and insert(c) else "cell"
        return "stub" if X0 < local_x(c) < X1 else None

    def surface(c):
        if abs(c[0]) < EPS and c[2] < H:
            return "x_min"
        if abs(c[0] - A * n_cells) < EPS and c[2] < H:
            return "x_max"
        in_stub = X0 < local_x(c) < X1
        if abs(c[2] - (H + L)) < EPS and in_stub:
            return f"p{int(np.floor(c[0] / A)) + 1}"
        if abs(c[2] - H) < EPS and in_stub:
            return ""  # the cell-stub interface
        wall = (
            abs(c[1]) < EPS
            or abs(c[1] - B) < EPS
            or abs(c[2]) < EPS
            or abs(c[2] - H) < EPS
            or abs(c[2] - H - L) < EPS
            or (c[2] > H and (abs(local_x(c) - X0) < EPS or abs(local_x(c) - X1) < EPS))
        )
        return "pec" if wall else ""

    path = sm.write_msh22(
        tmp_path / f"cell{n_cells}.msh", sm.carve(edges, volume, surface)
    )
    return gfem.Mesh.from_gmsh(path, length_unit="mm")


def _model(mesh, n_cells=1, eps_insert=4.0):
    materials = {"cell": gfem.Material(eps_r=4.0), "stub": gfem.Material(eps_r=4.0)}
    if "insert" in mesh.volumes:
        materials["insert"] = gfem.MaterialField(eps_r=jnp.asarray(eps_insert))
    return gfem.Model(
        mesh,
        materials=materials,
        boundaries=[gfem.Periodic(("x_min", "x_max")), gfem.PEC("pec")],
        ports=[gfem.WavePort(f"p{i + 1}", f"p{i + 1}") for i in range(n_cells)],
    )


def _solve(model, wave_vector, n_modes=1):
    problem = gfem.Eigenmode(target=TARGET, n_modes=n_modes, wave_vector=wave_vector)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = gfem.solve(model, problem, options=OPTIONS)
    return result, caught


@pytest.fixture(scope="module")
def meshes(tmp_path_factory):
    path = tmp_path_factory.mktemp("bloch_port")
    return {
        "cell": _mesh(path, 1, (4, 2, 5, 2)),
        "super": _mesh(path, 3, (4, 2, 5, 2)),
        "insert": _mesh(path, 1, (4, 2, 5, 2), insert=lambda c: c[0] < 5 and c[2] < 6),
    }


@pytest.fixture(scope="module")
def at_k(meshes):
    return _solve(_model(meshes["cell"]), (KX, 0.0, 0.0))


def _nearest(result, omega):
    return int(np.argmin(np.abs(np.asarray(result.omega) - omega)))


def test_the_cell_root_is_a_root_of_the_three_cell_supercell(meshes, at_k):
    result, _ = at_k
    omega = complex(result.omega[0])
    sup, _ = _solve(_model(meshes["super"], 3), None, n_modes=2)
    root = complex(np.asarray(sup.omega)[_nearest(sup, omega)])
    assert abs(root - omega) <= TOL * abs(omega)


def test_the_root_is_the_same_for_the_opposite_wave_vector(meshes, at_k):
    result, _ = at_k
    omega = complex(result.omega[0])
    reverse, _ = _solve(_model(meshes["cell"]), (-KX, 0.0, 0.0))
    assert abs(complex(reverse.omega[0]) - omega) <= TOL * abs(omega)


def test_a_zero_wave_vector_equals_none(meshes):
    zero, _ = _solve(_model(meshes["cell"]), (0.0, 0.0, 0.0))
    none, _ = _solve(_model(meshes["cell"]), None)
    omega = complex(none.omega[0])
    assert abs(complex(zero.omega[0]) - omega) <= TOL * abs(omega)


def test_q_port_balances_the_power_of_a_lossless_cell(at_k):
    # Lossless, one radiating surface: Q_port * eta = Re(w) / (2 Im(w)) holds
    # exactly for the discrete pair (both sides are Re(w) E / P). A relative
    # error d in w is about 2 Q d in Im(w): at most 1e-8 for d <= 1e-10, Q ~ 50.
    result, _ = at_k
    omega = complex(result.omega[0])
    q_port = float(result.q_port["p1"][0])
    share = float(result.requested_power_share["p1"][0])
    balance = q_port * share * 2 * omega.imag / omega.real
    assert abs(balance - 1) <= 1e-8


def test_the_requested_power_share_is_high_with_a_feed(at_k):
    # The Bloch phase couples the root to port families that a zero wave
    # vector keeps out; their tail dies as exp(-2 alpha L) along the 6 mm
    # feed, leaving 1 - eta = 3e-3 here (measured), so 0.99 has a margin of 3.
    result, caught = at_k
    assert float(result.requested_power_share["p1"][0]) >= 0.99
    assert not [
        w for w in caught if issubclass(w.category, gfem.UnrequestedPortModeWarning)
    ]


@pytest.mark.parametrize("wave_vector", [(KX, 0.0, 0.0), None], ids=["bloch", "none"])
def test_the_gradient_of_the_root_and_a_participation_matches_finite_differences(
    meshes, wave_vector
):
    # J = Re w + 100 Im w (scaled) + participation of the insert, by the
    # permittivity of the insert. Fourth-order central differences at h = 1e-2:
    # truncation h^4 J'''''/30 measured below 1e-9 relative (2h grows it 16x),
    # round-off about 1.5 * 1e-15 / h * (1e2 condition) = 1e-11; the gate 1e-6
    # keeps a margin of 1e3 over both. It is the gate that sees the left vector.
    mesh = meshes["insert"]
    scale = 2 * np.pi * 1e10

    # the root's index, found once outside the trace
    base, _ = _solve(_model(mesh), wave_vector, n_modes=2)
    j = _nearest(base, 2 * np.pi * TARGET)

    def objective(eps):
        result, _ = _solve(_model(mesh, eps_insert=eps), wave_vector, n_modes=2)
        return (
            jnp.real(result.omega[j]) / scale
            + 100 * jnp.imag(result.omega[j]) / scale
            + result.bulk_participation["insert"][j]
        )

    assert_gradient_matches(objective, 4.0, [1.0], step=1e-2)


def test_the_gradient_of_q_port_stays_refused_on_a_periodic_model(meshes):
    mesh = meshes["insert"]

    base, _ = _solve(_model(mesh), (KX, 0.0, 0.0), n_modes=2)
    j = _nearest(base, 2 * np.pi * TARGET)

    def q_port(eps):
        result, _ = _solve(_model(mesh, eps_insert=eps), (KX, 0.0, 0.0), n_modes=2)
        return result.q_port["p1"][j]

    with pytest.raises(gfem.NonDifferentiableError):
        jax.grad(q_port)(4.0)
