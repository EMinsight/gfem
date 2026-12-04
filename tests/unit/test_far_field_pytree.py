"""A `gfem.FarField` through JAX transformations: the impedance stays a host value."""

import jax
import jax.numpy as jnp
import numpy as np

import gfem

ETA = np.array([100.0, 250.0])


def _far_field(scale, n_freq=3):
    return gfem.FarField(
        frequency=(1e14,) * n_freq,
        theta=np.zeros(2),
        phi=np.zeros(2),
        e_theta=scale * jnp.ones((n_freq, 2), complex),
        e_phi=jnp.zeros((n_freq, 2), complex),
        radiated_power=jnp.ones(n_freq),
        accepted_power=None,
        incident_power=None,
        incident_amplitude=jnp.full(n_freq, 2.0),
        impedance=ETA,
        _incident_impedance=100.0,
    )


def test_the_impedance_is_not_batched_by_vmap():
    scales = jnp.array([1.0, 2.0, 3.0])
    batched = jax.vmap(_far_field)(scales)
    assert batched.impedance.shape == ETA.shape
    # (batch, frequency, direction): the impedance runs along the directions
    intensity = batched.intensity
    assert intensity.shape == (3, 3, 2)
    # |F|^2 / (2 eta): abs, square and divide, a few ulp (2.2e-16 each): gate 1e-15
    expected = scales[:, None, None] ** 2 / (2 * ETA)
    np.testing.assert_allclose(
        intensity, np.broadcast_to(expected, (3, 3, 2)), rtol=1e-15
    )


def test_the_impedance_survives_jit_and_grad():
    out = jax.jit(_far_field)(1.0)
    np.testing.assert_array_equal(out.impedance, ETA)
    grad = jax.grad(lambda s: _far_field(s).directivity.sum().real)(1.0)
    assert np.isfinite(grad)
