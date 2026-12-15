r"""Gradients of a line port's mode by its segments' permittivity and conductivity.

In Hz the line's weight is :math:`1/\varepsilon(\omega)` with
:math:`\varepsilon(\omega) = \varepsilon_r - i\sigma/(\omega\varepsilon_0)`,
so a conductive segment sits in a frequency-dependent group of the pencil.
Its weight's cotangent has to reach both :math:`\varepsilon_r` and
:math:`\sigma`; Ez, whose conductivity is a mass piece, is the control.

Each case compares the reverse-mode derivative with a fourth-order central
difference (`finite_differences.derivative`) whose error budget is derived
below, not with a bit-exact reference: the forward and the backward run
different operation sequences.
"""

import tempfile
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import scipy.constants as sc
from finite_differences import derivative
from slab2d import write_slab

import gfem

#: Two frequencies near 1.55 um: the normalization's forms read the weight at
#: each row's own frequency.
F = sc.c / 1.55e-6
FREQUENCIES = [F, 1.05 * F]
EPS = 3.4**2
#: A strongly conductive core: :math:`\sigma/(\omega\varepsilon_0) \approx 0.28`
#: against :math:`\varepsilon_r \approx 11.6`, so :math:`(\varepsilon_r /
#: \varepsilon(\omega))^2` is 5 % away from 1.
SIGMA = 3e3
#: Points on the line "port1" (metres): the core's centre and inside, the
#: cladding.
POINTS = np.array([[0.0, 0.0], [0.0, 0.1e-6], [0.0, 0.6e-6]])
OPTIONS = gfem.SolverOptions(order=2, port_mode_tolerance=1e-12)

# --- the error budget -------------------------------------------------------------
#
# A fourth-order central difference of J with step h has two errors:
#
# - truncation, h^4 |J^(5)| / 30. The mode index moves between the cladding's and
#   the core's, so J varies with eps_r on the scale of their contrast,
#   L_eps = 3.4^2 - 1.44^2 ~ 9.5, and J^(5) ~ 4! J' / L^4: with h = 0.05 the
#   relative truncation is (h / L)^4 24 / 30 ~ 6e-10 (measured: the difference
#   at 2h moves by 15x the truncation, at most 2.5e-8 of J', so 2e-9). The
#   conductivity enters as sigma / (omega eps0) next to eps_r, with
#   omega eps0 ~ 1.1e4 S/m, so L_sigma ~ 1e5 S/m and h = 100 S/m leaves
#   (h / L)^4 ~ 1e-12.
# - round-off: each sample carries noise delta |J|, which the difference turns
#   into 1.5 delta |J| / h. A direct factorization leaves delta ~ 1e-16 here
#   (measured); a different BLAS/LAPACK (MKL, OpenBLAS, Accelerate, Windows)
#   or jax/numpy version reorders the sums, and the eigensolve's own residual
#   tolerance, 1e-12, bounds what it may leave non-smoothly.
#
# So the gate is TRUNCATION |J'| + 1.5 DELTA |J| / h with 50x margin on the
# truncation. The worst case is Im(gamma) by sigma (|J| ~ 1.2e4 /mm,
# |J'| ~ 7e-4 per S/m): 3e-7 of J'. The flaw this guards against left the
# sigma derivative at zero and the eps_r one 2e-5 off.
TRUNCATION = 1e-7
DELTA = 1e-12
STEPS = {"eps_r": 0.05, "conductivity": 100.0}


@pytest.fixture(scope="module")
def mesh():
    path = write_slab(
        Path(tempfile.mkdtemp()) / "slab.msh",
        thick=0.5,
        clear=0.75,
        h_core=0.125,
        h_clad=0.25,
    )
    return gfem.Mesh.from_gmsh(path, length_unit="um")


def _mode(mesh, polarization, eps_r, conductivity):
    core = gfem.MaterialField(eps_r=eps_r, conductivity=conductivity)
    model = gfem.Model(
        mesh,
        materials={"core": core, "clad": gfem.Material(eps_r=1.44**2)},
        ports=[gfem.WavePort("p1", "port1", pec_edges=("outer",))],
    )
    problem = gfem.PortMode("p1", FREQUENCIES, polarization=polarization)
    return gfem.solve(model, problem, options=OPTIONS)


def _figure(result, polarization, kind):
    """A real figure of the mode: Re or Im gamma (1/mm), or a field intensity."""
    if kind == "re gamma":
        return jnp.sum(jnp.real(result.gamma)) * 1e-3
    if kind == "im gamma":
        return jnp.sum(jnp.imag(result.gamma)) * 1e-3
    field = result.h_field if polarization == "Hz" else result.e_field
    # phase-invariant: the gauge of the mode's phase has no derivative
    return jnp.sum(jnp.abs(field.at(POINTS)) ** 2)


@pytest.mark.parametrize("polarization", ["Hz", "Ez"])
@pytest.mark.parametrize("kind", ["re gamma", "im gamma", "field"])
@pytest.mark.parametrize("leaf", ["eps_r", "conductivity"])
def test_a_conductive_segment_s_gradient_matches_differences(
    mesh, polarization, kind, leaf
):
    at = {"eps_r": EPS, "conductivity": SIGMA}

    def objective(x):
        values = at | {leaf: x}
        result = _mode(mesh, polarization, values["eps_r"], values["conductivity"])
        return _figure(result, polarization, kind)

    x = jnp.asarray(at[leaf])
    value = float(objective(x))
    grad = float(jax.grad(objective)(x))
    h = STEPS[leaf]
    fd = derivative(objective, x, 1.0, h)
    gate = TRUNCATION * abs(grad) + 1.5 * DELTA * abs(value) / h
    assert grad != 0.0
    assert abs(grad - fd) < gate, (grad, fd, gate)


def test_a_driven_hz_line_port_s_conductivity_gradient_at_zero():
    r"""The port's mode carries a field's conductivity into a driven Hz solve.

    A field takes no nonzero conductivity in Hz, so the difference is one-sided
    (fourth order) on a `Material` core's uniform conductivity. Its truncation,
    :math:`h^4|J^{(5)}|/5`, is :math:`\sim10^{-12}` of :math:`J'` at
    :math:`h = 30` S/m (scale :math:`10^5` S/m, as above); its round-off is
    :math:`(25+48+36+16+3)/12 \cdot \delta|J|/h \approx 10.7\,\delta|J|/h`.
    """
    path = write_slab(
        Path(tempfile.mkdtemp()) / "slab.msh",
        thick=0.5,
        clear=0.75,
        h_core=0.125,
        h_clad=0.25,
        length=0.4,
        n_x=4,
    )
    mesh = gfem.Mesh.from_gmsh(path, length_unit="um")
    options = gfem.SolverOptions(
        order=2, linear_solver="direct", port_mode_tolerance=1e-12
    )
    problem = gfem.Driven(F, polarization="Hz")

    def model(core):
        ports = [
            gfem.WavePort(name, line, pec_edges=("outer",))
            for name, line in (("p1", "port1"), ("p2", "port2"))
        ]
        return gfem.Model(
            mesh,
            materials={"core": core, "clad": gfem.Material(eps_r=1.44**2)},
            ports=ports,
            boundaries=(gfem.PEC("outer"),),
        )

    def functional(s):
        weights = jnp.array([[1.0, 0.5], [2.0, -1.0]])
        return jnp.sum(weights * jnp.abs(s) ** 2) + jnp.real((0.3 - 0.7j) * s[1, 0])

    def objective(sigma):
        core = gfem.MaterialField(eps_r=jnp.asarray(EPS), conductivity=sigma)
        return functional(gfem.solve(model(core), problem, options=options).s.values[0])

    def uniform(sigma):
        core = gfem.Material(eps_r=EPS, conductivity=sigma)
        result = gfem.solve(model(core), problem, options=options)
        return float(functional(result.s.values[0]))

    grad = float(jax.grad(objective)(jnp.asarray(0.0)))
    h = 30.0
    f = [uniform(k * h) for k in range(5)]
    fd = (-25 * f[0] + 48 * f[1] - 36 * f[2] + 16 * f[3] - 3 * f[4]) / (12 * h)
    gate = TRUNCATION * abs(fd) + 10.7 * DELTA * max(map(abs, f)) / h
    assert abs(grad - fd) < gate, (grad, fd, gate)
