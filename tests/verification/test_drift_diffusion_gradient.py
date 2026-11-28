"""Gradients through the converged drift-diffusion state, against differences.

`jax.grad` of a readout of a `gfem.DriftDiffusionResult` (a terminal charge or
current) and of a `gfem.plasma_dispersion_shift` of its carriers runs through
`gfem.solve` like every other rule: the doping, the bias, the material rows and
the mobility law reach the converged states through the implicit-function
theorem (one adjoint solve per bias point on the kept Jacobian factors).

The strip is the one-dimensional junction of `test_drift_diffusion.py` (one
element across, 1e17 / 1e17 cm^-3, 10 nm cells over the depletion region of
-2 V). Its charge and current are checked against central differences; the
rib is the plasma-dispersion recipe's section with a Gaussian donor implant.

Differences are central, fourth order (`tests/finite_differences.py`): the step
$h$ is relative to the input ($10^{-4}$ for densities, lifetimes, mobility and
permittivity; $10^{-4}$ V for the bias), where the truncation $h^4 f^{(5)}/30$
is below $10^{-15}$ of $f$ and the round-off, $1.5\\,\\varepsilon_f / h$ with the
readout's relative noise $\\varepsilon_f$ (about $10^{-13}$ for a charge, set by the
Newton tolerance; about $10^{-10}$ for a forward current, which cancels the
majority flux), is $10^{-9}$ and $10^{-6}$ of the derivative.
"""

import dataclasses
import warnings

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import scipy.constants as sc
import semiconductor_cases as cases
from finite_differences import assert_gradient_matches, derivative

import gfem
from gfem._engine import cache
from gfem._engine import drift_diffusion as dd

DENSITY = 1e23  # 1e17 cm^-3 in m^-3
VT = sc.k * 300.0 / sc.e
#: The strip's bias: forward, then reverse (the sweep reaches each by continuation).
BIAS = [0.5, -2.0]
FORWARD, REVERSE = 0, 1
ANODE = 0

# The depletion region of -2 V is 0.18 um per side at 1e17 / 1e17: 10 nm cells
# over +-0.3 um (the Debye length is 12.9 nm), 1 nm high so that the Debye check
# sees the cells' width, growing by 1.3 to 100 nm in the neutral regions.
HEIGHT = 0.001


@pytest.fixture(scope="module")
def strip(tmp_path_factory):
    outer = cases.graded(
        [-0.3, 0.3], fine=0.01, coarse=0.1, ratio=1.3, lo=-2.0, hi=2.0
    )
    inner = np.linspace(-0.3, 0.3, 61)
    nodes = np.union1d(outer[(outer < -0.3) | (outer > 0.3)], inner)
    path = tmp_path_factory.mktemp("grad") / "strip.msh"
    cases.write_strip(path, nodes, [("p", -2, 0), ("n", 0, 2)], width=HEIGHT)
    return gfem.Mesh.from_gmsh_cross_section(str(path), "um")


def _model(strip, *, tau_n=None, mu_max_n=None, eps_r=None):
    """Silicon in both regions; the given rows are traced `MaterialField` values.

    A `Material` is a constant, so a row `jax.grad` reaches goes through a
    `MaterialField` on the region (the other rows come from the material).
    """
    silicon = gfem.materials.silicon_static(lifetimes=(1e-6, 1e-6))
    rows = {
        name: getattr(silicon, name)
        for name in (
            "eps_r",
            "intrinsic_carrier_density",
            "electron_lifetime",
            "hole_lifetime",
            "trap_level",
            "electron_auger_coefficient",
            "hole_auger_coefficient",
            "mobility",
        )
    }
    if tau_n is not None:
        rows["electron_lifetime"] = tau_n
    if eps_r is not None:
        rows["eps_r"] = eps_r
    if mu_max_n is not None:
        rows["mobility"] = dataclasses.replace(
            silicon.mobility, mu_max=(mu_max_n, silicon.mobility.mu_max[1])
        )
    model = gfem.Model(
        strip,
        materials={"p": silicon, "n": silicon},
        boundaries=[gfem.Ohmic("anode"), gfem.Ohmic("cathode")],
    )
    if len(rows) and (tau_n is not None or mu_max_n is not None or eps_r is not None):
        for region in ("p", "n"):
            model = model.with_material(region, gfem.MaterialField(**rows))
    return model


def _result(strip, *, na=DENSITY, nd=DENSITY, bias=None, **material):
    doping = [
        gfem.Doping.uniform("p", dopant="acceptor", density=na),
        gfem.Doping.uniform("n", dopant="donor", density=nd),
    ]
    problem = gfem.DriftDiffusion(doping, bias={"anode": BIAS if bias is None else bias})
    return gfem.solve(_model(strip, **material), problem)


@pytest.fixture(scope="module", autouse=True)
def warm(strip):
    """Compile the host solve and the backward once, before the timed tests."""
    jax.grad(lambda x: _result(strip, na=x * DENSITY).charge[REVERSE, ANODE])(1.0)


def _charge(strip, name, point=REVERSE):
    """The anode charge at ``point`` as a function of the one input ``name``."""

    def objective(x):
        kwargs = {
            "na": {"na": x * DENSITY},
            "nd": {"nd": x * DENSITY},
            "bias": {"bias": [BIAS[0], x]},
            "tau_n": {"tau_n": x * 1e-6},
            "mu_max_n": {"mu_max_n": x * 0.1},
            "eps_r": {"eps_r": x * 11.7},
        }[name]
        return _result(strip, **kwargs).charge[point, ANODE]

    return objective


def _current(strip, name, point=FORWARD):
    def objective(x):
        kwargs = {
            "na": {"na": x * DENSITY},
            "bias": {"bias": [x, BIAS[1]]},
            "tau_n": {"tau_n": x * 1e-6},
            "mu_max_n": {"mu_max_n": x * 0.1},
        }[name]
        return _result(strip, **kwargs).current[point, ANODE]

    return objective


# The charge at -2 V responds to the doping, the bias and the permittivity, and
# is a smooth function of each (a depletion charge, a square root of the built-in
# potential minus the bias): the shared gate (1e-6) holds for the fourth-order
# difference with an error of its truncation (below 1e-15) and its round-off
# (below 1e-9, see the module docstring).
@pytest.mark.parametrize(
    ("name", "x0", "step"),
    [
        ("na", 1.0, 1e-4),
        ("nd", 1.0, 1e-4),
        ("bias", BIAS[1], 1e-4),
        ("eps_r", 1.0, 1e-4),
    ],
)
def test_the_anode_charge_gradient_matches_differences(strip, name, x0, step):
    assert_gradient_matches(
        _charge(strip, name), jnp.asarray(x0), [np.array(1.0)], step=step
    )
