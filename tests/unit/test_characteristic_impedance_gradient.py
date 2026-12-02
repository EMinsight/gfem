"""`gfem.characteristic_impedance` of a port mode traced by `jax.grad`.

The parallel-plate fixture carries an exact TEM mode, so Z_PV, Z_PI and Z_VI
all equal eta0 / sqrt(eps_r) * d / w, and their derivative by the fill's
permittivity is known in closed form as well as by a central difference.
"""

from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import gfem

DATA = Path(__file__).parent / "data"
W, D = 40e-6, 10e-6  # plate width and gap, m
FREQUENCY = 10e9
EPS = 4.0
# the mode is solved to 1e-12 so that the solver's own noise does not enter
# the central difference
OPTIONS = gfem.SolverOptions(port_mode_tolerance=1e-12)
# voltage path across the gap; current path along the gap's middle, its ends
# a hair inside the side walls (magnetic walls) so that both points are in
# the section
VOLTAGE = ((W / 3, 0.0, 0.0), (W / 3, D, 0.0))
CURRENT = ((1e-6, D / 2, 0.0), (W - 1e-6, D / 2, 0.0))
PATHS = {
    "Z_PV": {"voltage_path": VOLTAGE},
    "Z_PI": {"current_path": CURRENT},
    "Z_VI": {"voltage_path": VOLTAGE, "current_path": CURRENT},
}


def _model(eps, mu=1.0, nodes=None, loss=0.0):
    mesh = gfem.Mesh.from_gmsh(DATA / "parallel_plate.msh", length_unit="um")
    if nodes is not None:
        mesh = mesh.with_nodes(nodes)
    n = len(mesh.elements("fill"))
    return gfem.Model(
        mesh,
        materials={
            "fill": gfem.MaterialField(
                eps_r=eps * (1 - 1j * loss) * jnp.ones(n), mu_r=mu
            )
        },
        boundaries=[gfem.PEC("plates")],
        ports=[gfem.WavePort("p1", "port1"), gfem.WavePort("p2", "port2")],
    )


def _impedance(model, kind, problem=None):
    problem = gfem.PortMode("p1", FREQUENCY) if problem is None else problem
    mode = gfem.solve(model, problem, options=OPTIONS)
    return gfem.characteristic_impedance(mode, **PATHS[kind])[0]


@pytest.mark.parametrize("kind", PATHS)
def test_the_traced_value_equals_the_concrete_one(kind):
    seen = []

    def traced(eps):
        z = _impedance(_model(eps), kind)
        # the primal value, read inside the differentiated function
        seen.append(complex(np.asarray(jax.lax.stop_gradient(z))))
        return jnp.real(z)

    jax.grad(traced)(EPS)
    # the same functionals contracted with a vector that differs from the
    # concrete one by the solver's round-off only: a few ulps of the sums,
    # taken as 1e-9 relative (the mode is solved to 1e-12, and the traced path
    # sums the same terms in another order)
    concrete = complex(_impedance(_model(EPS), kind))
    np.testing.assert_allclose(seen[-1], concrete, rtol=1e-9)


@pytest.mark.parametrize("kind", PATHS)
def test_the_traced_value_equals_the_concrete_one_on_a_lossy_section(kind):
    # a lossy fill (negative imaginary part of eps_r under exp(+i omega t)):
    # Z is complex, and the sign fold and conj(P) are exercised
    seen = []

    def traced(eps):
        z = _impedance(_model(eps, loss=0.05), kind)
        seen.append(complex(np.asarray(jax.lax.stop_gradient(z))))
        return jnp.real(z)

    jax.grad(traced)(EPS)
    concrete = complex(_impedance(_model(EPS, loss=0.05), kind))
    assert abs(concrete.imag) > 1e-3 * abs(concrete)  # the section is lossy
    # same tolerance as the lossless test (round-off of the summed terms)
    np.testing.assert_allclose(seen[-1], concrete, rtol=1e-9)


@pytest.mark.parametrize("kind", ["Z_PV", "Z_PI"])
def test_the_traced_value_equals_the_concrete_one_beside_a_pml(tmp_path, kind):
    # a section cut by a layer: the power counts the physical part only. The
    # layer is not traced; the slab's core index is
    import bend_cases as bc

    mesh = bc.slab_mesh(tmp_path / "slab.msh", "Ey", 0.4)
    problem = gfem.PortMode("p1", (bc.SLAB_F,))
    paths = {
        "Z_PV": {"voltage_path": ((0.0, 0.0, 0.0), (0.0, 0.1e-6, 0.0))},
        "Z_PI": {"current_path": ((-0.5e-6, 0.05e-6, 0.0), (0.5e-6, 0.05e-6, 0.0))},
    }[kind]
    seen = []

    def impedance(nco, grad):
        model = bc.slab_model(mesh)
        # a MaterialField is what jax.grad reaches: the core's index
        n = len(model.mesh.elements("core"))
        core = gfem.MaterialField(eps_r=nco**2 * jnp.ones(n))
        model = model.replace(materials={**model.materials, "core": core})
        mode = gfem.solve(model, problem, options=OPTIONS)
        z = gfem.characteristic_impedance(mode, **paths)[0]
        if grad:
            seen.append(complex(np.asarray(jax.lax.stop_gradient(z))))
        return jnp.real(z)

    jax.grad(lambda x: impedance(x, True))(bc.SLAB["nco"])
    concrete = complex(impedance(bc.SLAB["nco"], False))
    assert np.isfinite(concrete)  # a path off the section would give nan twice
    np.testing.assert_allclose(seen[-1], concrete, rtol=1e-9)


def test_the_gradient_by_the_core_index_of_a_slab_matches_a_central_difference(
    tmp_path,
):
    # a slab whose mode shape depends on the core index (the parallel plate's
    # TEM mode does not), so the derivative of the field's coordinates enters
    import bend_cases as bc

    mesh = bc.slab_mesh(tmp_path / "slab.msh", "Ey", 0.4)
    problem = gfem.PortMode("p1", (bc.SLAB_F,))
    path = {"voltage_path": ((0.0, 0.0, 0.0), (0.0, 0.1e-6, 0.0))}

    def z_real(nco):
        model = bc.slab_model(mesh)
        n = len(model.mesh.elements("core"))
        core = gfem.MaterialField(eps_r=nco**2 * jnp.ones(n))
        model = model.replace(materials={**model.materials, "core": core})
        mode = gfem.solve(model, problem, options=OPTIONS)
        return jnp.real(gfem.characteristic_impedance(mode, **path)[0])

    nco = bc.SLAB["nco"]
    grad = float(jax.grad(z_real)(nco))
    # The slab's mode is close to cutoff, so Z varies on a fraction of the
    # index: measured over h = 1e-2 .. 1e-5 nco, the central difference's
    # relative truncation is 90 (h/nco)^2 (9e-5 at 1e-3, 9e-7 at 1e-4). The
    # solver noise (1e-12 relative) over h / nco = 1e-4 gives 1e-8. At
    # h = 1e-4 nco the sum is 1e-6; the 1e-5 tolerance leaves a decade.
    h = 1e-4 * nco
    fd = (float(z_real(nco + h)) - float(z_real(nco - h))) / (2 * h)
    np.testing.assert_allclose(grad, fd, rtol=1e-5)


@pytest.mark.parametrize("kind", PATHS)
def test_the_gradient_by_the_permittivity_matches_a_central_difference(kind):
    def z_real(eps):
        return jnp.real(_impedance(_model(eps), kind))

    grad = float(jax.grad(z_real)(EPS))
    # Z ~ eps^(-1/2): the central difference's truncation, relative to Z',
    # is (h/eps)^2 * 5/8 (from Z'''/Z' = 15/(4 eps^2) over 6), 6e-7 at
    # h = 1e-3 eps. The solver noise (1e-12 relative) divided by h gives
    # 1e-12 * 2 eps / h = 2e-9 relative. The 1e-5 tolerance leaves a factor 16
    # over the sum.
    h = 1e-3 * EPS
    fd = (float(z_real(EPS + h)) - float(z_real(EPS - h))) / (2 * h)
    np.testing.assert_allclose(grad, fd, rtol=1e-5)
    # and the closed form of the TEM mode, Z' = -Z / (2 eps): the discrete
    # TEM mode is exact, so the same 1e-5
    np.testing.assert_allclose(grad, -float(z_real(EPS)) / (2 * EPS), rtol=1e-5)


def test_the_gradient_by_a_traced_permeability_is_refused():
    def z(mu):
        return jnp.real(_impedance(_model(EPS, mu=mu), "Z_PV"))

    with pytest.raises(gfem.NonDifferentiableError, match=r"PortModeResult\.Z_PV"):
        jax.grad(z)(1.0)


def test_traced_node_coordinates_are_refused():
    nodes = jnp.asarray(_model(EPS).mesh.nodes)

    def z(x):
        return jnp.real(_impedance(_model(EPS, nodes=x), "Z_PV"))

    with pytest.raises(gfem.NonDifferentiableError, match=r"PortModeResult\.Z_PV"):
        jax.grad(z)(nodes)


def test_a_mode_traced_inside_jit_asks_for_the_call_outside_it():
    @jax.jit
    def z(eps):
        return jnp.real(_impedance(_model(eps), "Z_PV"))

    with pytest.raises(TypeError, match=r"jax\.jit"):
        z(EPS)


def test_a_field_read_under_batched_nodes_names_the_port_mode():
    nodes = jnp.asarray(_model(EPS).mesh.nodes)

    def scale(x):
        mode = gfem.solve(
            _model(EPS, nodes=x), gfem.PortMode("p1", FREQUENCY), options=OPTIONS
        )
        return jnp.asarray(mode.e_field._space.section.scale)

    with pytest.raises(TypeError, match=r"port mode's field is placed.*jax\.vmap"):
        jax.vmap(scale)(nodes[None])
