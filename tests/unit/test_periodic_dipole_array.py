r"""A dipole array on a Bloch cell against the closed-form lattice sum.

The cell is homogeneous air, a rectangle ``ax x ay`` with Floquet ports for every
propagating order and both polarizations on ``z_min`` and ``z_max``, an oblique
Bloch vector, and one electric dipole. The sum of the dipole's images phased
:math:`e^{-i k_B\cdot R}` is a sum of current sheets, one per order
:math:`\kappa = k_B + m b_1 + n b_2`. Each sheet radiates a plane wave of that
order into each half-space, and the power per cell is

.. math::

    P^{\pm}_{\rm TE} = \frac{\omega^3 \mu |p\cdot\hat s|^2}{8 A \beta},
    \qquad
    P^{\pm}_{\rm TM} = \frac{\omega^3 \mu
    |\beta\, p\cdot\hat\kappa - |\kappa|\, p\cdot\hat n|^2}{8 A \beta k^2},

with :math:`\hat s = \hat e_3\times\hat\kappa`, :math:`\hat n` the outward
normal of the half-space, :math:`\beta = \sqrt{k^2-|\kappa|^2}` and :math:`A`
the cell area. An order's port wave has :math:`|b|^2` equal to it, and the
emitted power is the sum over propagating orders, both sides, both polarizations.

Tolerance. The closed form is exact; the finite element solve is not, and the
gate is a discretization tolerance (not round-off): see ``GATE``.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from scipy import constants as const

import gfem

UM = 1e-6
H = 2.0  # um, the height of the cell
MOMENT = np.array([1.0 + 0.3j, -0.4j, 0.7]) * 1e-28  # C m, complex and 3D

# Flagship: ax/lambda = 1.25 and ay/lambda = 1, five propagating orders at an
# oblique Bloch vector; the nearest order to grazing has beta / k = 0.19.
LAMBDA = 0.8  # um
F = const.c / (LAMBDA * UM)
OMEGA = 2 * np.pi * F
K = OMEGA / const.c
KB = (0.17 * K, -0.31 * K, 0.0)  # rad/m
POSITION = np.array([0.35, 0.27, 1.0]) * UM

# Discretization tolerance. The error is that of the dipole load and of the
# plane waves on a hexahedral mesh with ``cells`` cells per um, polynomial
# order 3. Measured on this cell (largest |P_fem - P_exact| over the emitted
# power and every order's power, over the total power):
#   cells  order  emitted  port   balance
#     3      3     5.1e-2  1.2e-2  5.0e-2
#     5      3     1.9e-3  1.1e-3  1.9e-3
#     8      3     7.5e-4  7.7e-4  7.8e-4
# (order 2 stalls at 2e-2 from 5 cells on: the dipole load, not the waves, sets
# the error there.) The gate is five times the 5-cell solve's error (the
# 8-cell row is not solved here) rounded up, 1e-2; a wrong factor of the sum
# (a missing side, a swapped polarization, a half-cell power) moves the result
# by tens of percent. The refinement must also cut the error by 5: it is 27 here.
GATE = 1e-2
REFINEMENT = 5.0


def _lattice_sum(ax, ay, kb, moment, *, k, omega):
    """Closed-form per-cell order powers, W: ``{(surface, order, pol): P}``."""
    area = ax * ay * UM**2
    b = (2 * np.pi / (ax * UM), 2 * np.pi / (ay * UM))
    out = {}
    reach = int(k / min(b)) + 2
    for m in range(-reach, reach + 1):
        for n in range(-reach, reach + 1):
            kappa = np.array([kb[0] + m * b[0], kb[1] + n * b[1]])
            q = np.hypot(*kappa)
            if q >= k:
                continue
            beta = np.sqrt(k**2 - q**2)
            khat = kappa / q if q > 0 else np.array([1.0, 0.0])
            p_k = khat @ moment[:2]
            p_te = -khat[1] * moment[0] + khat[0] * moment[1]  # e3 x khat
            pref = omega**3 * const.mu_0 / (8 * area * beta)
            for surface, normal in (("z_max", 1.0), ("z_min", -1.0)):
                out[surface, (m, n), "TE"] = pref * abs(p_te) ** 2
                out[surface, (m, n), "TM"] = (
                    pref * abs(beta * p_k - q * normal * moment[2]) ** 2 / k**2
                )
    return out


def _solve(tmp_path_factory, cells, *, ax, ay, f, kb, position, moment, order=3):
    import structured_meshes as sm

    x = np.linspace(0, ax, cells + 1)
    y = np.linspace(0, ay, round(cells * ay / ax) + 1)
    z = np.linspace(0, H, round(cells * H / ax) + 1)
    cell = sm.periodic_cell((x, y, z), paired="xy")
    path = Path(tmp_path_factory.mktemp("cell")) / "cell.msh"
    mesh = gfem.Mesh.from_gmsh(sm.write_msh22(path, cell), length_unit="um")
    base = gfem.Model(
        mesh,
        materials={"cell": gfem.Material()},
        boundaries=[
            gfem.Periodic(("x_min", "x_max")),
            gfem.Periodic(("y_min", "y_max")),
        ],
    )
    ports = [
        gfem.FloquetPort(f"{s}{mn}{pol}", s, order=mn, polarization=pol)
        for s in ("z_max", "z_min")
        for mn in base.propagating_orders(s, f, wave_vector=kb)
        for pol in ("TE", "TM")
    ]
    model = base.replace(ports=ports)
    dipole = gfem.ElectricDipole("d", position=position, moment=moment)
    problem = gfem.Driven([f], excite=(), sources=[dipole], wave_vector=kb)
    options = gfem.SolverOptions(order=order, threads=1, linear_solver="direct")
    return model, gfem.solve(model, problem, options=options)


def _errors(model, result, exact):
    """Relative errors over the exact total: emitted, worst order power, balance."""
    emitted = float(result.emitted_power["d"][0])
    waves = {
        (p.surface, p.order, p.polarization): abs(
            complex(np.asarray(result.port_wave(p.name, "d"))[0])
        )
        ** 2
        for p in model.ports
    }
    assert set(waves) == set(exact)  # every propagating order, both polarizations
    total = sum(exact.values())
    return (
        abs(emitted - total) / total,
        max(abs(waves[k] - exact[k]) for k in exact) / total,
        abs(sum(waves.values()) - total) / total,
    )


def _flagship(tmp_path_factory, cells):
    kwargs = {
        "ax": 1.0,
        "ay": 0.8,
        "f": F,
        "kb": KB,
        "position": POSITION,
        "moment": MOMENT,
    }
    model, result = _solve(tmp_path_factory, cells, **kwargs)
    exact = _lattice_sum(1.0, 0.8, KB, MOMENT, k=K, omega=OMEGA)
    return model, result, exact


@pytest.fixture(scope="module")
def flagship(tmp_path_factory):
    """``{cells: (model, result, errors)}`` of the oblique cell on two meshes."""
    out = {}
    for cells in (3, 5):
        model, result, exact = _flagship(tmp_path_factory, cells)
        out[cells] = (model, result, _errors(model, result, exact))
    return out


def test_the_flagship_cell_is_away_from_every_rayleigh_anomaly():
    # an order near grazing reads 1/beta, and the comparison would test the cell
    b = (2 * np.pi / (1.0 * UM), 2 * np.pi / (0.8 * UM))
    beta = [
        np.sqrt(abs(K**2 - np.hypot(KB[0] + m * b[0], KB[1] + n * b[1]) ** 2)) / K
        for m in range(-4, 5)
        for n in range(-4, 5)
    ]
    assert min(beta) > 0.15
    orders = {mn for (_, mn, _) in _lattice_sum(1.0, 0.8, KB, MOMENT, k=K, omega=OMEGA)}
    assert len(orders) >= 4


def test_the_emitted_power_and_each_order_power_match_the_lattice_sum(flagship):
    emitted, port, balance = flagship[5][2]
    assert emitted < GATE
    assert port < GATE
    assert balance < GATE


def test_the_lattice_sum_error_falls_under_refinement(flagship):
    coarse, fine = flagship[3][2], flagship[5][2]
    for c, f in zip(coarse, fine, strict=True):
        assert f < c / REFINEMENT


def test_a_subwavelength_cell_emits_the_cooperative_rate(tmp_path_factory):
    # one propagating order: F = 3 lambda^2 / (4 pi A) for an in-plane dipole at
    # normal incidence, a square period a = 0.4 lambda. The error at 3, 4 and 6
    # cells per period is 1.6e-4, 9.9e-4 and 2.0e-4, so the flagship gate holds with
    # a factor ten.
    lam = 1.0
    a = 0.4 * lam
    f = const.c / (lam * UM)
    moment = np.array([1e-28, 0.0, 0.0])
    _, result = _solve(
        tmp_path_factory,
        4,
        ax=a,
        ay=a,
        f=f,
        kb=None,
        position=np.array([0.5 * a, 0.5 * a, 1.0]) * UM,
        moment=moment,
    )
    dipole = gfem.ElectricDipole("d", position=np.zeros(3), moment=moment)
    bulk = float(gfem.bulk_power(dipole, 2 * np.pi * f))
    factor = float(result.emitted_power["d"][0]) / bulk
    assert factor == pytest.approx(3 * lam**2 / (4 * np.pi * a**2), rel=GATE)


def test_purcell_factor_refuses_a_periodic_model_with_the_remedy(flagship):
    model, result, _ = flagship[3]
    with pytest.raises(ValueError, match=r"Periodic.*emitted_power / gfem\.bulk_power"):
        gfem.purcell_factor(result, "d", model=model)
