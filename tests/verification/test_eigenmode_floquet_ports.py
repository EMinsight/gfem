r"""Floquet ports in an eigenmode problem, against a slab's exact poles.

Cell: F1's mesh (a $\varepsilon_r = 12$ slab of thickness $h = 0.3\,\mu$m
between two air half-spaces, Floquet faces on both ends) at normal incidence.
The leaky Fabry-Perot resonances of the slab are the zeros of its transfer
determinant with the half-spaces' $k_z$ continued to complex frequency (the
outgoing branch), found here by Newton from a closed form that shares no code
with the solver.

Tolerances. The error of a root against the exact one is the finite element
error of the cell (deterministic: it does not change with the BLAS or the
factorization path); the round-off of the refinement, $\sim 10^{-10}$ in the
backward error, sits far below it. Each gate is about ten times the error
measured on the reference platform, the 2.5e-6 of the first root and the
1.3e-5 of its degenerate twin on this mesh at order 3 (the twin is the root of
the other polarization, split by the discretization of the two polarizations).
"""

import dataclasses
import math
import warnings

import jax
import numpy as np
import periodic_cases as pc
import pytest
import scipy.constants as const

import gfem
from gfem._engine import driven
from gfem._engine.eigen import floquet_eigen_ports
from gfem._engine.floquet_ports import floquet_couplings
from gfem._floquet import order_table

jax.config.update("jax_enable_x64", True)

C0 = const.c
H = pc.F1_H * 1e-6
CELLS = (2, 3, 8, 3)
EPS = 12.0
N = math.sqrt(EPS)
#: the slab's second Fabry-Perot order at normal incidence, Hz
TARGET = 2 * C0 / (2 * N * H)
OPTIONS = gfem.SolverOptions(order=3, linear_solver="direct", eigen_tolerance=1e-12)
#: exact pole, first root: relative error gate (measured 2.5e-6)
POLE_TOL = 3e-5
#: its degenerate twin (measured 1.3e-5)
TWIN_TOL = 1e-4


def _slab_den(f, eps):
    """The slab's determinant between two air half-spaces at normal incidence.

    Transfer matrix of the layer on the admittances of the bottom half-space
    (outgoing: ``Im kz >= 0`` at complex ``f``, so the branch is continued).
    """
    k0 = 2 * np.pi * f / C0
    kz_out = np.sqrt(complex(k0**2))
    kz = np.sqrt(complex(k0**2 * eps))
    y_out, y = kz_out, kz  # TE admittances at normal incidence (TM equal)
    e, h = 1.0 + 0j, y_out
    c, s = np.cos(kz * H), np.sin(kz * H)
    e, h = c * e + 1j * s * h / y, 1j * y * s * e + c * h
    return h + y_out * e


def _pole(guess, eps):
    f = complex(guess)
    for _ in range(100):
        d = 1e-7 * abs(f)
        step = _slab_den(f, eps) / (
            (_slab_den(f + d, eps) - _slab_den(f - d, eps)) / (2 * d)
        )
        f -= step
        if abs(step) < 1e-15 * abs(f):
            break
    return f


def _mesh(tmp_path_factory):
    return pc.f1_mesh(tmp_path_factory.mktemp("slab"), cells=CELLS)


def _slab(eps):
    """The slab: a number, or a design field traced by JAX."""
    if isinstance(eps, float):
        return gfem.Material(eps_r=eps)
    field = gfem.MaterialField.uniform("slab", gfem.Material(eps_r=EPS))
    return dataclasses.replace(field, eps_r=eps)


def _model(mesh, eps=EPS):
    return gfem.Model(
        mesh,
        materials={
            "sub": gfem.Material(),
            "slab": _slab(eps),
            "air": gfem.Material(),
        },
        boundaries=[
            gfem.Periodic(("x_min", "x_max")),
            gfem.Periodic(("y_min", "y_max")),
        ],
        ports=pc.f1_ports(),
    )


@pytest.fixture(scope="module")
def mesh(tmp_path_factory):
    return _mesh(tmp_path_factory)


@pytest.fixture(scope="module")
def solved(mesh):
    problem = gfem.Eigenmode(target=TARGET, n_modes=3)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return gfem.solve(_model(mesh), problem, options=OPTIONS)


def test_the_roots_are_the_slabs_exact_leaky_poles(solved):
    exact = _pole(TARGET * (1 + 0.1j), EPS)
    f = np.asarray(solved.omega) / (2 * np.pi)
    # the two roots nearest the exact pole: the polarization twins
    order = np.argsort(np.abs(f - exact))
    errors = [abs(f[j] - exact) / abs(exact) for j in order[:2]]
    assert errors[0] <= POLE_TOL, errors
    assert errors[1] <= TWIN_TOL, errors


def test_the_term_at_the_target_is_the_driven_coupling_shift(mesh):
    model = _model(mesh)
    op = driven.driven_operator(model, OPTIONS.order)
    sigma = 2 * np.pi * TARGET * op.built.scale / C0
    ports = floquet_eigen_ports(
        model, op, target=TARGET, wave_vector=None, options=OPTIONS
    )
    table = order_table(model, [TARGET], None, OPTIONS)
    couplings = floquet_couplings(model, op, table, [TARGET])
    worst = 0.0
    for port, coupling in zip(ports, couplings, strict=True):
        mine = np.diag(port.term.at(sigma).c)
        theirs = coupling.shift_at(2 * np.pi * TARGET)
        keep = np.repeat(table[coupling.surface].modelled, 2)
        worst = max(
            worst,
            np.max(np.abs(mine[keep] - theirs[keep])) / np.max(np.abs(theirs[keep])),
        )
    # the same closed form on the same inputs, evaluated by two code paths: a
    # few operations apart, so a few round-offs of the largest entry
    assert worst <= 1e-12, worst


def test_the_declared_orders_carry_the_power_the_mode_loses(solved):
    q = np.asarray(solved.q)
    omega = np.asarray(solved.omega)
    inv = sum(1.0 / np.asarray(v) for v in solved.q_port.values())
    for j in (0, 1):
        if abs(omega[j].imag / omega[j].real) < 1e-2:
            continue
        balance = q[j] * inv[j]
        bound = (omega[j].imag / omega[j].real) ** 2
        # the coupling Q is a power ratio and q divides |omega|, so the sum of
        # 1/q_port differs from 1/Q by the relative O((Im w / Re w)^2)
        assert abs(balance - 1) <= bound, (j, balance, bound)


def test_every_port_has_a_q_and_every_face_a_share(solved):
    assert list(solved.q_port) == ["R_TE", "R_TM", "T_TE", "T_TM"]
    assert list(solved.requested_power_share) == ["z_max", "z_min"]
    share = np.asarray(solved.requested_power_share["z_max"])[:2]
    # both polarizations of the only open order are declared: all of the
    # face's absorbed power is requested, to the closed orders' O((Im w/Re w)^2)
    assert np.all(np.abs(share - 1) <= 2e-2)


def test_the_frequency_gradient_matches_central_differences(mesh):
    problem = gfem.Eigenmode(target=TARGET, n_modes=1)
    options = gfem.SolverOptions(order=3, linear_solver="direct", eigen_tolerance=1e-12)

    def model_of(eps):
        return _model(mesh, eps)

    def omega(eps, part):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            w = gfem.solve(model_of(eps), problem, options=options).omega[0]
        return w.real if part == "re" else w.imag

    grad = complex(jax.grad(lambda e: omega(e, "re"))(EPS)) + 1j * float(
        jax.grad(lambda e: omega(e, "im"))(EPS)
    )
    h = 1e-4
    fd = (
        complex(omega(EPS + h, "re"))
        + 1j * float(omega(EPS + h, "im"))
        - complex(omega(EPS - h, "re"))
        - 1j * float(omega(EPS - h, "im"))
    ) / (2 * h)
    err = abs(grad - fd) / abs(fd)
    # central difference at h: truncation h^2 f'''/6 relative ~1e-9 for a root
    # smooth on the scale of eps (f''' ~ f'/eps^2), round-off eps_mach |w| / h
    # ~ 1e-16 * 1.8e15 / 1e-4 / |dw/deps| ~ 1e-11; the gate is the ticket's,
    # about 25x above both (4e-11 measured)
    assert err <= 1e-6, (grad, fd, err)
