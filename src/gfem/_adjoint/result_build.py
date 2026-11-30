"""The result-build factor: an input restored outside a host solve.

A solve can read an input as a fixed value (the host de-embeds a port at its
offset, say) while its result is still a function of it through a factor
that the result builder multiplies in. The factor is exactly one in value
and carries the input's derivative.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
from jax import Array


def result_build_factor(g: Array, q: Array | float) -> Array:
    r"""The factor :math:`F = \exp\big(\mathrm{sg}(g)\,(q - \mathrm{sg}(q))\big)`.

    :math:`\mathrm{sg}` is `jax.lax.stop_gradient`. Its value is exactly 1,
    since :math:`q - \mathrm{sg}(q) = 0` in floating point, so a result
    multiplied by it is unchanged bit for bit. Its derivative with respect
    to :math:`q` is :math:`g`, and the cotangent of :math:`g` through it is
    a symbolic zero: whoever holds :math:`g` differentiates it elsewhere
    (the host solve), and nothing is counted twice.

    Args:
        g: The exponent's slope per unit of :math:`q`, such as a port's
            propagation constant :math:`\gamma` (1/m), any shape.
        q: The input, such as the port's offset (m), a scalar.

    Returns:
        :math:`F`, of the shape of ``g``.
    """
    sg = jax.lax.stop_gradient
    return jnp.exp(sg(g) * (q - sg(q)))
