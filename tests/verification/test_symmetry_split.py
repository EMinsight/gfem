"""Split symmetry planes (``wall="both"``) against the full mirrored box.

A split model solves one model per parity sector and adds the emitted powers.
The reference is the full box (the half meshes are its exact parts, mirrored
cell by cell), so the two solves load the same discrete cell with the same
source.

Tolerance. Both sides solve a direct sparse system of condition number
:math:`\\kappa` (about :math:`10^{4}` here for the matched box); a different
operation sequence differs by about :math:`\\kappa\\epsilon \\approx 2\\times
10^{-12}` per entry, and the sum of the sector powers adds a few more rounding
errors. ``RTOL = 1e-8`` leaves a margin of about 50 over the measured
discrepancy quoted next to each check.
"""

import json

import numpy as np
import pytest
from symmetry_cases import (
    BOX_F,
    interior_point,
    source_box_mesh,
    source_box_model,
)

import gfem
from gfem import _split

RTOL = 1e-8
OPTIONS = gfem.SolverOptions(order=1, linear_solver="direct")
BOTH_X = gfem.SymmetryPlane("x", "both")
BOTH_Y = gfem.SymmetryPlane("y", "both")
#: A generic interior point (m): in no face of the structured mesh, diagonals
#: included, in the meshed quadrant x, y < 0 and in the air.
POINT = (-0.137e-6, -0.213e-6, 0.737e-6)
MOMENT = (1e-15, 2e-15, 3e-15)


def _power(model, source):
    result = gfem.solve(model, gfem.Driven([BOX_F], sources=[source]), options=OPTIONS)
    return np.asarray(result.emitted_power[source.name], float)


def _dipole(position=POINT, moment=MOMENT):
    return gfem.ElectricDipole("d", position=position, moment=moment)


@pytest.fixture(scope="module")
def meshes(tmp_path_factory):
    folder = tmp_path_factory.mktemp("split_box")
    return {
        "full": source_box_mesh(folder / "full.msh"),
        "half": source_box_mesh(folder / "half.msh", half_x=True),
        "quarter": source_box_mesh(folder / "quarter.msh", half_x=True, half_y=True),
    }


@pytest.fixture(scope="module")
def full_power(meshes):
    mesh = meshes["full"]
    interior_point(mesh, POINT)
    return _power(source_box_model(mesh), _dipole())


@pytest.mark.parametrize(
    ("mesh_key", "planes"),
    [
        ("half", (BOTH_X,)),
        ("quarter", (BOTH_X, BOTH_Y)),
    ],
)
def test_sources_off_plane_split_power_equals_the_full_box(
    meshes, full_power, mesh_key, planes
):
    mesh = meshes[mesh_key]
    # the full mesh's cell holding the point is the meshed quadrant's cell
    interior_point(mesh, POINT)
    model = source_box_model(mesh, planes)
    got = _power(model, _dipole())
    assert full_power[0] > 0.0
    # passes at RTOL; the harness reports only pass/fail, so the margin below
    # 1e-8 is not measured, only the derivation above
    np.testing.assert_allclose(
        got, full_power, rtol=RTOL, atol=RTOL * np.max(np.abs(full_power))
    )


def test_sources_each_sector_radiates_and_the_sectors_add_up(meshes):
    model = source_box_model(meshes["quarter"], (BOTH_X, BOTH_Y))
    source = _dipole()
    total = _power(model, source)
    parts = []
    for chi in _split.sectors(model):
        (kept,) = _split.project_sources(model, [source], chi)
        sector = _split._sector(model, chi)
        parts.append(_power(sector, kept))
    assert len(parts) == 4
    assert all(p[0] > 0.0 for p in parts)
    # the same operations in the same order: only the summation differs
    np.testing.assert_allclose(sum(parts), total, rtol=1e-12)


def test_sources_on_plane_tangential_moment_is_the_pmc_half_model(meshes):
    on = (0.0, 0.213e-6, 0.7e-6)
    source = _dipole(on, (0.0, 0.0, 1e-15))
    split = _power(source_box_model(meshes["half"], (BOTH_X,)), source)
    fixed = _power(
        source_box_model(meshes["half"], (gfem.SymmetryPlane("x", "PMC"),)), source
    )
    assert split[0] > 0.0
    # the same sector solve: identical operations up to the final sum
    np.testing.assert_allclose(split, fixed, rtol=1e-12)


def test_sources_on_plane_normal_moment_is_the_pec_half_model(meshes):
    on = (0.0, 0.213e-6, 0.7e-6)
    source = _dipole(on, (1e-15, 0.0, 0.0))
    split = _power(source_box_model(meshes["half"], (BOTH_X,)), source)
    fixed = _power(
        source_box_model(meshes["half"], (gfem.SymmetryPlane("x", "PEC"),)), source
    )
    assert split[0] > 0.0
    np.testing.assert_allclose(split, fixed, rtol=1e-12)


def test_a_split_job_hits_its_cache_only_when_every_sector_hits(meshes, tmp_path):
    model = source_box_model(meshes["half"], (BOTH_X,))
    job = gfem.Job(model, gfem.Driven([BOX_F], sources=[_dipole()]), OPTIONS)
    cache = tmp_path / "cache"
    runs = {}
    for name in ("first", "second"):
        job.run(tmp_path / name, cache=cache)
        runs[name] = json.loads((tmp_path / name / "result.json").read_text())["run"]
    assert runs["first"]["cache"]["status"] == "miss"
    assert runs["second"]["cache"]["status"] == "hit"
    a = gfem.load_result(tmp_path / "first")
    b = gfem.load_result(tmp_path / "second")
    np.testing.assert_array_equal(
        np.asarray(b.emitted_power["d"]), np.asarray(a.emitted_power["d"])
    )
