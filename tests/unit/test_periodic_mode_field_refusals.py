"""What a periodic model's mode fields still refuse, at trace time.

The mode-field outputs of a periodic or Bloch eigenmode solve differentiate
by materials, conductivity, sheet fills and node coordinates; a lumped value
and a wave port's coupling Q have no verified cell there and raise
`gfem.NonDifferentiableError` naming the input, while the eigenfrequencies
keep their gradients.
"""

import bloch_port_cases as bpc
import jax
import jax.numpy as jnp
import numpy as np
import pytest
import structured_meshes as sm

import gfem

MM = 1e-3
#: A generic Bloch wave vector along x and y (not the zone edge), rad/m.
K = (0.4 * np.pi / (10 * MM), 0.3 * np.pi / (3 * MM), 0.0)


@pytest.fixture(scope="module")
def port_cell(tmp_path_factory):
    """A cell periodic in x and y with a lumped-port sheet at x = 5 mm."""
    edges = tuple(
        np.linspace(0.0, s, n + 1)
        for s, n in zip((10.0, 3.0, 1.0), (8, 2, 2), strict=True)
    )
    cell = sm.periodic_cell(edges, sheets=(("port", 5.0),))
    path = sm.write_msh22(tmp_path_factory.mktemp("port") / "cell.msh", cell)
    return gfem.Mesh.from_gmsh(path, length_unit="mm")


def _solve(mesh, capacitance, wave_vector):
    model = gfem.Model(
        mesh,
        materials={"cell": gfem.Material(eps_r=4.0)},
        boundaries=[
            gfem.Periodic(("x_min", "x_max")),
            gfem.Periodic(("y_min", "y_max")),
            gfem.PEC("z_min"),
            gfem.PEC("z_max"),
        ],
        ports=[
            gfem.LumpedPort(
                "p1", "port", "+z", resistance=2000.0, capacitance=capacitance
            )
        ],
    )
    problem = gfem.Eigenmode(target=14e9, n_modes=2, wave_vector=wave_vector)
    options = gfem.SolverOptions(linear_solver="direct")
    return gfem.solve(model, problem, options=options)


@pytest.mark.parametrize("wave_vector", [None, K], ids=["plain", "bloch"])
def test_a_lumped_value_has_no_mode_field_gradient_on_a_periodic_model(
    port_cell, wave_vector
):
    c = jnp.asarray(1e-14)
    with pytest.raises(gfem.NonDifferentiableError) as raised:
        jax.grad(
            lambda c: _solve(port_cell, c, wave_vector).bulk_participation["cell"][0]
        )(c)
    message = str(raised.value)
    assert "periodic model" in message
    assert "model.ports[0].capacitance" in message
    assert "eigenfrequencies" in message
    # the eigenfrequency of the same solve still differentiates
    g = jax.grad(lambda c: jnp.real(_solve(port_cell, c, wave_vector).omega[0]))(c)
    assert np.isfinite(float(g))


@pytest.mark.filterwarnings("ignore::gfem.UnrequestedPortModeWarning")
def test_a_wave_ports_q_is_refused_on_a_periodic_model(tmp_path):
    # the slab periodic in x with wave ports on patches of z_min and z_max off
    # the pair: its mode 0 (9.8 GHz) is trapped, hence the warning
    mesh = bpc.slab_mesh(tmp_path)
    n = len(mesh.elements("inner"))

    def solve(eps):
        inner = gfem.MaterialField(eps_r=eps * jnp.ones(n))
        return gfem.solve(
            bpc.slab_model(mesh, inner=inner),
            gfem.Eigenmode(target=13e9, n_modes=1),
            options=gfem.SolverOptions(linear_solver="direct"),
        )

    eps = jnp.asarray(4.0)
    with pytest.raises(gfem.NonDifferentiableError) as raised:
        jax.grad(lambda e: solve(e).q_port["p1"][0])(eps)
    message = str(raised.value)
    assert "periodic model" in message
    assert "wave port 'p1'" in message
    # the eigenfrequency of the same solve still differentiates
    g = jax.grad(lambda e: jnp.real(solve(e).omega[0]))(eps)
    assert np.isfinite(float(g))
