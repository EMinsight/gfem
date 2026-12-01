"""A fixed-angle sweep's gradient is the sum of its frequencies' gradients.

Each frequency of a fixed-angle sweep is solved by a single-frequency rule of
its own at the sweep's wave vector, and the sweep's backward hands the sum of
what the children produce to the solve's caller. A child's explicit cotangents
(a permittivity law's parameters at a wave port's face, the face's node
coordinates) and the cotangents on the port outputs (``z_ref``, ``port_gamma``)
travel outside the field pairs, so a parent that kept only the pairs and the S
cotangent reported O(1) wrong gradients for them. The check needs no
differences: the sweep and its single-frequency solves run the same solves, and
the gradients differ by the order of a sum only.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from bloch_port_cases import (
    DRUDE,
    P1_PATH,
    SPREAD,
    face_nodes,
    moved,
    problem,
    s_objective,
    scaled_law,
    single,
    slab_mesh,
    slab_model,
)

import gfem

OPTIONS = gfem.SolverOptions(order=2, linear_solver="direct", tolerance=1e-12)
#: Round-off of a sum of two gradients computed from the same solves: a few
#: ulp (1e-15 measured); 1e-11 leaves room for the thread-dependent assembly
#: order of the two runs.
RTOL = 1e-11


@pytest.fixture(scope="module")
def mesh(tmp_path_factory):
    return slab_mesh(tmp_path_factory.mktemp("slab"))


def _case(mesh, kind):
    """(builder of the objective of a problem, the input at which to differentiate)."""
    if kind == "nodes":
        base = slab_model(mesh)
        nodes = face_nodes(mesh, "p1", "p2")
        p0 = jnp.zeros(2 * len(nodes))

        def build(prob):
            def objective(t):
                result = gfem.solve(moved(base, nodes, t), prob, options=OPTIONS)
                return s_objective(result.s.values)

            return objective

        return build, p0
    p0 = jnp.zeros(len(jax.tree.leaves(DRUDE)))

    def functional(result):
        if kind == "law":
            return s_objective(result.s.values)
        if kind == "z_ref":
            # the port with a voltage path has a reference impedance
            z = jnp.asarray(result.s.z_ref)[:, 0]
            return jnp.sum(jnp.real(z) + 0.4 * jnp.imag(z)) / 50.0
        gamma = jnp.stack([m.gamma for m in result.port_modes.values()])
        k0 = 2 * jnp.pi * jnp.asarray(result.s.frequency) / 299792458.0
        return jnp.sum((jnp.imag(gamma) + 0.3 * jnp.real(gamma)) / k0)

    def build(prob):
        def objective(t):
            model = slab_model(
                mesh,
                path=P1_PATH if kind == "z_ref" else None,
                face=gfem.Material(eps_r=scaled_law(DRUDE, t)),
            )
            return functional(gfem.solve(model, prob, options=OPTIONS))

        return objective

    return build, p0


@pytest.mark.parametrize("kind", ["law", "nodes", "z_ref", "port_gamma"])
def test_the_fixed_angle_gradient_is_the_sum_of_its_frequencies_gradients(mesh, kind):
    build, p0 = _case(mesh, kind)
    sweep = np.asarray(jax.grad(build(problem("angle")))(p0))
    parts = [np.asarray(jax.grad(build(single(n)))(p0)) for n in range(len(SPREAD))]
    assert np.linalg.norm(sweep) > 0
    # a sum of the same solves' terms: the error is round-off in the sum, and
    # a dropped term is O(1)
    assert np.linalg.norm(sweep - sum(parts)) <= RTOL * np.linalg.norm(sweep)
