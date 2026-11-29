"""The plasma-dispersion law at absolute densities."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from gfem._engine.plasma_dispersion import carrier_law

# (N_e, N_h) in 1/cm^3: a depletion-modulator doping, the same and mixed.
DENSITIES = [(5e17, 1e3), (1e18, 3e17), (2e19, 7e18)]

# One evaluation exp(b ln N) against N**b written out differs by the round-off of
# exp and log, a few ulp times |b ln N| <= 1.2 * 46 ~ 55 -> 55 * 1.1e-16 = 6e-15
# relative; 1e-12 leaves two orders of margin.
RTOL = 1e-12


def _written_out(name, n, p):
    if name == "nedeljkovic":
        dn = -(5.4e-22 * n**1.011 + 1.53e-18 * p**0.838)
        da = 8.88e-21 * n**1.167 + 5.84e-20 * p**1.109
    else:
        dn = -(8.8e-22 * n + 8.5e-18 * p**0.8)
        da = 8.5e-18 * n + 6.0e-18 * p
    return dn, 100.0 * da


@pytest.mark.parametrize("law", ["nedeljkovic", "soref"])
@pytest.mark.parametrize(("n", "p"), DENSITIES)
def test_law_matches_the_power_laws(law, n, p):
    dn, da = carrier_law(jnp.log(n), jnp.log(p), law)
    want_n, want_a = _written_out(law, n, p)
    assert float(dn) == pytest.approx(want_n, rel=RTOL)
    assert float(da) == pytest.approx(want_a, rel=RTOL)


@pytest.mark.parametrize("law", ["nedeljkovic", "soref"])
def test_log_form_is_finite_where_the_density_underflows(law):
    # 1e-30 of a 1e18 cm^-3 doping: N**b with b < 1 has an unbounded slope in N
    # there, but exp(b ln N) has the finite slope b N**b in ln N.
    log_tiny = jnp.log(1e-30 * 1e18)

    def loss(log_n, log_p):
        dn, da = carrier_law(log_n, log_p, law)
        return dn + da

    value = loss(jnp.log(1e18), log_tiny)
    grad = jax.grad(loss, argnums=(0, 1))(jnp.log(1e18), log_tiny)
    assert np.isfinite(float(value))
    assert all(np.isfinite(float(g)) for g in grad)
    # the hole slope is b N_h**b: negligible, not a blow-up
    assert abs(float(grad[1])) < 1e-12 * abs(float(grad[0]))
