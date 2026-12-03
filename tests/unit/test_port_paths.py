r"""Path voltage, path current, path rows and the characteristic impedance pinned.

The parallel-plate fixture (lossless and with a lossy fill) carries an exact TEM
mode. The numbers below were recorded from the code as it stood before the path
functionals moved to their own module, and any later change to the functionals or
to the impedance combine has to reproduce them.

Tolerances. The mode is solved at ``port_mode_tolerance=1e-12``. Two runs of
the recorded numbers on one host, at 1 and at 4 threads (``OMP_NUM_THREADS``,
``NGS_NUM_THREADS``, ``OPENBLAS_NUM_THREADS``), agreed bit for bit, so the
thread count adds no noise to take a safety factor on. What can differ from one
platform to another is the solver's own noise (1e-12 relative) and the order of
the sums in the BLAS and LAPACK kernels.

- Quantities that read the mode (V, I, Z, the contraction of a row with the
  mode's vector): ``rtol = 1e-9``. The recorded Z_PV departs from the
  closed form of the TEM mode, :math:`\eta_0 d / (w \sqrt{\varepsilon_r})`,
  by 1.3e-11, a factor 13 over the solve tolerance; 1e-9 leaves a factor 80
  over that departure.
- Quantities that read the mesh and the quadrature only (the norms of a row):
  no solve enters, only sums of a few hundred terms of one sign, whose
  round-off is a few 1e-16 relative: ``rtol = 1e-12``.
- Gradients by the permittivity, from the adjoint of the mode: the recorded
  derivative departs from the closed form :math:`-Z / (2 \varepsilon_r)`
  by at most 6.1e-11 relative, 60 times the solve tolerance, as the adjoint's
  conditioning amplifies the noise; ``rtol = 1e-8`` leaves a factor 160 over that.
"""

import functools
import math
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import scipy.constants

import gfem
from gfem._sweep.port_paths import (
    path_current,
    path_rows,
    path_rule,
    path_voltage,
    planar,
)

DATA = Path(__file__).parent / "data"
W, D = 40e-6, 10e-6  # plate width and gap, m
FREQUENCY = 10e9
EPS = 4.0
LOSS = 0.05
OPTIONS = gfem.SolverOptions(port_mode_tolerance=1e-12)
VOLTAGE = ((W / 3, 0.0, 0.0), (W / 3, D, 0.0))
# the current path along the gap's middle, its ends a hair inside the side walls
CURRENT = ((1e-6, D / 2, 0.0), (W - 1e-6, D / 2, 0.0))
CURRENT_REVERSED = CURRENT[::-1]
PATHS = {
    "Z_PV": {"voltage_path": VOLTAGE},
    "Z_PI": {"current_path": CURRENT},
    "Z_VI": {"voltage_path": VOLTAGE, "current_path": CURRENT},
    "Z_VI_reversed": {"voltage_path": VOLTAGE, "current_path": CURRENT_REVERSED},
}
FILLS = {"lossless": 0.0, "lossy": LOSS}

RTOL_MODE = 1e-9
RTOL_MESH = 1e-12
# two computations on one mode that differ only in the order of their sums (a
# path run backwards visits the same 4 x 32 Gauss points per segment in reverse):
# the sums' round-off is at most n u with n = 128 points and u = 1.1e-16, about
# 1.4e-14; 1e-12 leaves a factor 70
RTOL_ORDER = 1e-12
RTOL_GRADIENT = 1e-8

# Recorded on the code before the move. The parts of the lossless numbers that
# are round-off of an exact zero (an imaginary part of 1e-52, a real part of
# gamma of 4e-51) are not recorded; the tests compare complex numbers through
# the magnitude of the recorded one, so they stay inside the tolerance.
PINS = {
    "lossless": {
        "gamma": 419.16900439565154j,
        "V": 9.704770906713684,
        "I": -0.19577999504248444,
        "I_reversed": 0.19577999504248444,
        "vrow.contract": 9.704770906713687,
        "vrow.norm": 1.0392437245356557e-06,
        "vrow.l1": 2.7413027021949702e-06,
        "ln.norm": 2.6099877351613213e-06,
        "ln.l1": 9.580356558937747e-06,
        "lt.contract": 36.87812944505272,
        "lt.norm": 1.4470739865028809e-06,
        "lt.l1": 8.734923015813181e-06,
        "concrete.Z_PV": 47.09128917589819,
        "traced.Z_PV": 47.09128917589821,
        "grad_re.Z_PV": -5.886411146835835,
        "concrete.Z_PI": 52.178713768041696,
        "traced.Z_PI": 52.17871376804169,
        "grad_re.Z_PI": -6.522339220770882,
        "concrete.Z_VI": 49.569778079766216,
        "traced.Z_VI": 49.56977807976623,
        "grad_re.Z_VI": -6.196222259779767,
        "concrete.Z_VI_reversed": 49.569778079766216,
        "traced.Z_VI_reversed": 49.56977807976624,
        "grad_re.Z_VI_reversed": -6.196222259779766,
    },
    "lossy": {
        "gamma": complex(10.47595392817815, 419.29989251150965),
        "V": complex(9.698715829211862, 0.24231654241043063),
        "I": complex(-0.1958411094795269, 1.225796095227729e-13),
        "I_reversed": complex(0.19584110947952674, -1.225799580186707e-13),
        "vrow.contract": complex(9.698715829211858, 0.24231654241043063),
        "vrow.norm": 1.0392437245356557e-06,
        "vrow.l1": 2.7413027021949702e-06,
        "ln.norm": 2.6099877351613213e-06,
        "ln.l1": 9.580356558937747e-06,
        "lt.contract": complex(36.8551201516207, 0.9208028611714839),
        "lt.norm": 1.4470739865028809e-06,
        "lt.l1": 8.734923015813181e-06,
        "concrete.Z_PV": complex(47.047221404515454, 1.175446339683886),
        "traced.Z_PV": complex(47.04722140451544, 1.1754463396838855),
        "grad_re.Z_PV": -5.880902675305206,
        "grad_im.Z_PV": -0.14693079244092438,
        "concrete.Z_PI": complex(52.12988521232785, 1.3024336173674822),
        "traced.Z_PI": complex(52.129885212327956, 1.3024336173674846),
        "grad_re.Z_PI": -6.5162356511459745,
        "grad_im.Z_PI": -0.16280420214656782,
        "concrete.Z_VI": complex(49.523390951916596, 1.2373119365004046),
        "traced.Z_VI": complex(49.52339095191663, 1.2373119365004053),
        "grad_re.Z_VI": -6.190423868665534,
        "grad_im.Z_VI": -0.15466399203972392,
        "concrete.Z_VI_reversed": complex(49.52339095191664, 1.237311936500406),
        "traced.Z_VI_reversed": complex(49.52339095191663, 1.237311936500405),
        "grad_re.Z_VI_reversed": -6.190423868665532,
        "grad_im.Z_VI_reversed": -0.15466399203972464,
    },
}


def _model(eps, loss):
    mesh = gfem.Mesh.from_gmsh(DATA / "parallel_plate.msh", length_unit="um")
    n = len(mesh.elements("fill"))
    return gfem.Model(
        mesh,
        materials={
            "fill": gfem.MaterialField(eps_r=eps * (1 - 1j * loss) * jnp.ones(n))
        },
        boundaries=[gfem.PEC("plates")],
        ports=[gfem.WavePort("p1", "port1"), gfem.WavePort("p2", "port2")],
    )


def _solve(eps, loss):
    return gfem.solve(
        _model(eps, loss), gfem.PortMode("p1", FREQUENCY), options=OPTIONS
    )


@functools.cache
def _mode(fill):
    return _solve(EPS, FILLS[fill])


def _field(fill):
    mode = _mode(fill)
    field = mode.e_field
    return mode, planar(field._space), field._basis, field._coords


def _close(actual, expected, rtol):
    # complex numbers compare through the magnitude of the expected one, so a
    # round-off imaginary part of a real number does not need a zero literal
    np.testing.assert_allclose(complex(actual), complex(expected), rtol=rtol, atol=0)


@pytest.mark.parametrize("fill", FILLS)
def test_the_path_voltage_and_current_are_pinned(fill):
    mode, space, basis, coords = _field(fill)
    pins = PINS[fill]
    gamma = np.asarray(mode.gamma, complex)
    frequency = np.asarray(mode.frequency, float)
    _close(gamma[0], pins["gamma"], RTOL_MODE)
    _close(path_voltage(space, basis, coords, VOLTAGE, "p1")[0], pins["V"], RTOL_MODE)
    computed = {}
    for path, key in ((CURRENT, "I"), (CURRENT_REVERSED, "I_reversed")):
        amps = path_current(
            space,
            basis,
            coords,
            gamma=gamma,
            frequency=frequency,
            path=path,
            name="p1",
        )
        _close(amps[0], pins[key], RTOL_MODE)
        computed[key] = amps[0]
    # the two orientations differ by the sign, to the order of the summation
    _close(computed["I_reversed"], -computed["I"], RTOL_ORDER)


@pytest.mark.parametrize("fill", FILLS)
def test_the_path_rows_are_pinned_and_contract_to_the_functionals(fill):
    mode, space, basis, coords = _field(fill)
    pins = PINS[fill]
    vector = coords @ basis.T
    rule = path_rule(space.section, np.asarray(VOLTAGE, float), "p1")
    (row,) = path_rows(
        space, rule, lambda c, loc: (space.evaluate(c, loc),), (rule[1],)
    )
    _close(vector[0] @ row, pins["vrow.contract"], RTOL_MODE)
    _close(np.linalg.norm(row), pins["vrow.norm"], RTOL_MESH)
    _close(np.abs(row).sum(), pins["vrow.l1"], RTOL_MESH)
    # the row's contraction is the path voltage, to the order of the sums
    volts = path_voltage(space, basis, coords, VOLTAGE, "p1")[0]
    _close(vector[0] @ row, volts, RTOL_MODE)

    rule = path_rule(space.section, np.asarray(CURRENT, float), "p1", "current_path")
    ln, lt = path_rows(
        space, rule, space.magnetic_parts, (rule[1][:, :2], rule[1][:, :2])
    )
    _close(np.linalg.norm(ln), pins["ln.norm"], RTOL_MESH)
    _close(np.abs(ln).sum(), pins["ln.l1"], RTOL_MESH)
    _close(vector[0] @ lt, pins["lt.contract"], RTOL_MODE)
    _close(np.linalg.norm(lt), pins["lt.norm"], RTOL_MESH)
    _close(np.abs(lt).sum(), pins["lt.l1"], RTOL_MESH)
    # the TEM mode has no normal gradient term along the path: the contraction
    # with l_n is round-off (about 1e-13 recorded against 36.9, so 3e-15 of
    # l_t's), and 1e-9 of l_t's leaves more than five decades
    assert abs(vector[0] @ ln) < 1e-9 * abs(vector[0] @ lt)
    # the current from the rows is the one of the functional, to the sums' order
    gamma = complex(np.asarray(mode.gamma)[0])
    scale = space.section.scale
    omega = 2 * math.pi * FREQUENCY
    amps = (
        1j
        / (omega * scipy.constants.mu_0 * scale)
        * (vector[0] @ ln + gamma * scale * (vector[0] @ lt))
    )
    _close(amps, pins["I"], RTOL_MODE)


@pytest.mark.parametrize("kind", PATHS)
@pytest.mark.parametrize("fill", FILLS)
def test_the_concrete_impedance_is_pinned(fill, kind):
    z = gfem.characteristic_impedance(_mode(fill), **PATHS[kind])
    _close(z[0], PINS[fill][f"concrete.{kind}"], RTOL_MODE)


@pytest.mark.parametrize("fill", FILLS)
def test_the_sign_fold_of_the_voltage_over_the_current_fires_on_one_orientation(fill):
    mode, space, basis, coords = _field(fill)
    volts = path_voltage(space, basis, coords, VOLTAGE, "p1")
    kwargs = {
        "gamma": np.asarray(mode.gamma, complex),
        "frequency": np.asarray(mode.frequency, float),
        "name": "p1",
    }
    forward = volts / path_current(space, basis, coords, path=CURRENT, **kwargs)
    reversed_ = volts / path_current(
        space, basis, coords, path=CURRENT_REVERSED, **kwargs
    )
    # the raw ratio is negative along the recorded orientation, which the fold
    # turns positive; the reverse needs none. Both give the same impedance.
    assert forward[0].real < 0 < reversed_[0].real
    z = gfem.characteristic_impedance(mode, **PATHS["Z_VI"])[0]
    z_reversed = gfem.characteristic_impedance(mode, **PATHS["Z_VI_reversed"])[0]
    assert complex(z).real > 0
    _close(z, -forward[0], RTOL_ORDER)
    # the two orientations give the same ratio up to the sums' order
    _close(z_reversed, z, RTOL_ORDER)


@functools.cache
def _traced(fill, kind):
    """``(Z, dRe Z / d eps, dIm Z / d eps)`` of the traced impedance, ``eps`` traced."""
    loss = FILLS[fill]
    seen = []

    def z_of(eps):
        z = gfem.characteristic_impedance(_solve(eps, loss), **PATHS[kind])[0]
        seen.append(complex(np.asarray(jax.lax.stop_gradient(z))))
        return z

    grad_re = float(jax.grad(lambda e: jnp.real(z_of(e)))(EPS))
    grad_im = float(jax.grad(lambda e: jnp.imag(z_of(e)))(EPS))
    return seen[-1], grad_re, grad_im


@pytest.mark.parametrize("kind", PATHS)
@pytest.mark.parametrize("fill", FILLS)
def test_the_traced_impedance_and_its_gradient_are_pinned(fill, kind):
    value, grad_re, grad_im = _traced(fill, kind)
    pins = PINS[fill]
    _close(value, pins[f"traced.{kind}"], RTOL_MODE)
    _close(grad_re, pins[f"grad_re.{kind}"], RTOL_GRADIENT)
    if fill == "lossy":
        _close(grad_im, pins[f"grad_im.{kind}"], RTOL_GRADIENT)
    else:
        # a lossless fill's impedance stays real: the derivative of its
        # imaginary part is round-off (1e-52 recorded), bounded by 1e-9 of the
        # real one's
        assert abs(grad_im) < 1e-9 * abs(grad_re)
    # the traced value is the concrete one, to the sums' order (as the
    # characteristic-impedance gradient tests)
    concrete = gfem.characteristic_impedance(_mode(fill), **PATHS[kind])[0]
    _close(value, concrete, RTOL_MODE)


# Fixed complex V, I and P over several decades, with negative real parts of V
# and of I (the sign fold fires on some of V / I, not on others). The real part
# of every V / I stays well away from zero, so that no ulp of difference between
# the two array modules can move a value across the fold's test.
_VOLTS = np.array(
    [1 + 2j, -3 + 0.5j, 2.5 - 1j, -0.7 - 0.2j, 1e-6 * (4 - 3j), 1e6 * (-2 + 5j)]
)
_AMPS = np.array(
    [-3 + 0.5j, 1.5 + 0.25j, -0.4 - 1.2j, 0.9 - 0.1j, 1e-3 * (-1 + 2j), 1e3 * (3 - 1j)]
)
_POWER = np.array(
    [0.3 + 0.01j, 1.2 - 0.4j, 5.0 + 0.0j, 1e-9 * (2 + 1j), 7e5 * (1 - 0.2j), 0.04j + 2]
)


@pytest.mark.parametrize("kind", ["Z_PV", "Z_PI", "Z_VI"])
def test_the_numpy_and_the_jax_combine_agree(kind):
    from gfem._sweep.port_paths import impedance

    volts = None if kind == "Z_PI" else _VOLTS
    amps = None if kind == "Z_PV" else _AMPS
    power = None if kind == "Z_VI" else _POWER

    def as_jax(x):
        return None if x is None else jnp.asarray(x, dtype=jnp.complex128)

    expected = impedance(np, volts, amps, power)
    actual = np.asarray(impedance(jnp, as_jax(volts), as_jax(amps), as_jax(power)))
    assert actual.dtype == np.complex128
    if kind == "Z_VI":
        # the fold fires on some entries and not on others
        raw = _VOLTS / _AMPS
        assert (raw.real < 0).any()
        assert (raw.real > 0).any()
        assert (actual.real > 0).all()
    # Each side is within a few ulps of the exact value, u = 2**-53 = 1.1e-16:
    # |z| is a hypot, at most 2 u whether numpy's or XLA's computes it; its
    # square doubles that and adds 1 u, 5 u; a complex division is at most 5 u
    # in the normwise sense. Z_PV and Z_PI chain abs, square and one division
    # (Z_PI's real denominator is promoted to complex): 10 u = 1.1e-15 per
    # side. Z_VI is the one division, 5 u. Two sides: 2.2e-15 at most, taken
    # for all three. rtol = 1e-14 leaves a factor 4.5. Entries are compared by
    # magnitude, so a small real or imaginary part is no issue.
    np.testing.assert_allclose(actual, expected, rtol=1e-14, atol=0)
