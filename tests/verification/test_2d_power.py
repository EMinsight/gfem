r"""`gfem.power_flow` and `gfem.dissipated_power` on 2D driven fields.

A straight slab of three core regions (left quarter, middle half, right
quarter) between two line ports, 2 um long in 8 columns of cells. The
discrete identities hold to the direct solver's residual: the power through
a cut does not depend on the cut, and the power a region absorbs is minus
the power that leaves it. The S-parameters are read by projecting the field
on each port's mode, which is not the discrete flux, so the balances with
them hold to the mesh's discretization error only.
"""

import sys
from pathlib import Path

import jax
import numpy as np
import pytest
from scipy.constants import c

import gfem

sys.path.insert(0, str(Path(__file__).parents[1]))
from slab2d import write_slab  # noqa: E402

LENGTH = 2.0e-6
F = c / 1.55e-6
TAN = 0.02
# the S-based balances: the mode projection is not the discrete flux; each
# comparison measured at most 8e-4 (Ez) on this mesh, lossless and lossy, so
# 2.5x margin; a sum of two projections (1 - |S11|^2 - |S21|^2) gets twice that
S_TOL = 2e-3
# discrete identities hold to the direct solver's residual, measured 2e-15 on
# quantities of order 1 (relative residual ~1e-13 at most): 1e-9 is a
# platform margin (MKL or not) for the conditioning of the 1/omega division
DISCRETE = 1e-9


@pytest.fixture(scope="module")
def mesh(tmp_path_factory):
    path = write_slab(
        tmp_path_factory.mktemp("power") / "slab.msh",
        thick=0.22,
        clear=0.6,
        h_core=0.055,
        h_clad=0.165,
        length=2.0,
        n_x=8,
        split_core=True,
    )
    return gfem.Mesh.from_gmsh(path, length_unit="um")


def make_model(mesh, tan_left=0.0, tan_mid=TAN, tan_right=0.0):
    def core(tan):
        return gfem.Material(eps_r=3.476**2, tan_delta=tan)

    return gfem.Model(
        mesh,
        materials={
            "core_left": core(tan_left),
            "core_mid": core(tan_mid),
            "core_right": core(tan_right),
            "clad": gfem.Material(eps_r=1.444**2),
        },
        boundaries=[gfem.PEC("outer")],
        ports=[
            gfem.WavePort("p1", "port1", pec_edges=("outer",)),
            gfem.WavePort("p2", "port2", pec_edges=("outer",)),
        ],
    )


def solve(model, pol):
    problem = gfem.Driven([F], excite="p1", polarization=pol, keep_fields=True)
    result = gfem.solve(model, problem, options=gfem.SolverOptions(order=2))
    s11 = complex(np.asarray(result.s["p1", "p1"])[0])
    s21 = complex(np.asarray(result.s["p2", "p1"])[0])
    field = result.e_field(F) if pol == "Ez" else result.h_field(F)
    return field, abs(s11) ** 2, abs(s21) ** 2


def left_of(x):
    return lambda cent: cent[:, 0] < x * LENGTH


@pytest.fixture(scope="module", params=["Ez", "Hz"])
def lossless(request, mesh):
    model = make_model(mesh, tan_mid=0.0)
    return (model, *solve(model, request.param))


@pytest.fixture(scope="module", params=["Ez", "Hz"])
def lossy(request, mesh):
    model = make_model(mesh)
    return (model, *solve(model, request.param))


def test_lossless_power_is_the_same_through_every_cut_and_matches_s(lossless):
    model, field, r, t = lossless
    cuts = [
        float(gfem.power_flow(field, left_of(x), model=model))
        for x in (0.25, 0.5, 0.75)
    ]
    assert np.ptp(cuts) <= DISCRETE
    assert cuts[1] == pytest.approx(1 - r, abs=S_TOL)
    assert cuts[1] == pytest.approx(t, abs=S_TOL)
    # positive out of the side, minus into its complement
    right = float(gfem.power_flow(field, lambda cent: cent[:, 0] > LENGTH / 2, model=model))
    assert right == pytest.approx(-cuts[1], abs=DISCRETE)


def test_lossless_regions_dissipate_exactly_zero(lossless):
    model, field, _, _ = lossless
    p = gfem.dissipated_power(field, model=model)
    assert set(p) == {"core_left", "core_mid", "core_right", "clad"}
    assert all(float(v) == 0.0 for v in p.values())


def test_lossy_balances(lossy):
    model, field, r, t = lossy
    p = gfem.dissipated_power(field, model=model)
    assert all(v.dtype == np.float64 and v.shape == () for v in p.values())
    mid = float(p["core_mid"])
    assert mid > 0.1
    assert float(p["core_left"]) == 0.0
    # a region away from the ports: absorbed is minus the power leaving it
    out = float(gfem.power_flow(field, ["core_mid"], model=model))
    assert mid == pytest.approx(-out, rel=DISCRETE)
    # the cuts either side of the lossy middle enclose exactly its triangles
    # (the clad between them is lossless): the difference is what it absorbs
    before = float(gfem.power_flow(field, left_of(0.25), model=model))
    after = float(gfem.power_flow(field, left_of(0.75), model=model))
    assert before - after == pytest.approx(mid, abs=DISCRETE)
    # with the S-parameters, to the mode projection's error
    assert before == pytest.approx(1 - r, abs=S_TOL)
    assert after == pytest.approx(t, abs=S_TOL)
    assert 1 - r - t == pytest.approx(sum(float(v) for v in p.values()), abs=2 * S_TOL)
    # the clad is lossless
    assert float(p["clad"]) == 0.0
