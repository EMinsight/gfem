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
    PLATE_POINT,
    F,
    interior_point,
    plate_mesh,
    source_box_mesh,
    source_box_model,
    split_plate_model,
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


# --- wave ports under a split: the Robin term at the lead's gamma_0 -----------
#
# The plate's TEM mode is even in x, so a split at x = 0 puts both ports in the
# PMC sector and leaves the PEC sector with the two port surfaces and no port.
# In the full plate those surfaces keep the Robin term of the TEM mode's
# gamma_0 for every field, the odd one included (it is the modal correction W,
# built from the requested TEM mode, that is absent for the odd field), so the
# PEC sector must carry that term at the TEM gamma_0: the PMC sector's lead,
# whose sweep the PEC sector recomputes. Tolerance: the two sides solve the
# same discrete problem (direct solves, condition number about 1e3 to 1e4 on
# these 6-cell plates), so rtol = 1e-8 as above; measured about 1e-14.

PLATE_MOMENT = (1e-15, 2e-15, 3e-15)
#: The lead of both port surfaces, the TEM mode (rank 1) of the PMC sector.
TEM_LEADS = tuple(
    (surface, gfem.WavePort(name, surface), (1,))
    for name, surface in (("p1", "port1"), ("p2", "port2"))
)


@pytest.fixture(scope="module")
def plates(tmp_path_factory):
    folder = tmp_path_factory.mktemp("split_plate")
    half = plate_mesh(folder / "half.msh", half_x=True)
    full = plate_mesh(folder / "full.msh")
    dipole = gfem.ElectricDipole("d", position=PLATE_POINT, moment=PLATE_MOMENT)
    reference = gfem.solve(
        split_plate_model(full, (), dipole=PLATE_POINT),
        gfem.Driven(F, sources=[dipole], excite=()),
        options=OPTIONS,
    )
    split = split_plate_model(half, (BOTH_X,))
    portless = split_plate_model(half, (BOTH_X,), ports=False)
    sources = {
        chi: _split.project_sources(split, [dipole], chi) for chi in ((1,), (-1,))
    }
    return {
        "reference": reference,
        "split": split,
        "portless": portless,
        "sources": sources,
    }


def _sector_solve(model, sources, frequency=F):
    problem = gfem.Driven(frequency, sources=sources, excite=())
    return gfem.solve(model, problem, options=OPTIONS)


def test_robin_the_pec_sector_borrows_the_tem_gamma_0_and_the_sectors_add_up(plates):
    pmc = _split._sector(plates["split"], (1,))
    pec = _split._sector(plates["portless"], (-1,), robin_leads=TEM_LEADS)
    # the Robin-only surfaces are covered, not bare exterior
    assert "port1" not in pec.default_pmc
    assert "port2" not in pec.default_pmc
    even = _sector_solve(pmc, plates["sources"][(1,)])
    odd = _sector_solve(pec, plates["sources"][(-1,)])
    reference = plates["reference"]
    # the PEC sector has no port: its waves are the odd field's projection on
    # the even TEM mode, zero by parity, so the PMC sector's waves are the sum
    assert odd.port_waves is None
    waves = np.asarray(even.port_waves)
    expected = np.asarray(reference.port_waves)
    wave_error = np.max(np.abs(waves - expected)) / np.max(np.abs(expected))
    np.testing.assert_allclose(
        waves,
        expected,
        rtol=RTOL,
        atol=RTOL * np.max(np.abs(expected)),
        err_msg=f"port waves, measured max relative discrepancy {wave_error:.2e}",
    )
    power = np.asarray(even.emitted_power["d"]) + np.asarray(odd.emitted_power["d"])
    full_power = np.asarray(reference.emitted_power["d"], float)
    power_error = np.max(np.abs(power / full_power - 1))
    np.testing.assert_allclose(
        power,
        full_power,
        rtol=RTOL,
        err_msg=f"emitted power, measured max relative discrepancy {power_error:.2e}",
    )
    # both sectors radiate: the odd part is not a rounding-size term
    assert np.all(np.asarray(odd.emitted_power["d"]) > 1e-3 * full_power)


def test_robin_negative_controls_the_borrowed_gamma_0_matters(plates):
    # Without the Robin term the two port surfaces are natural (PMC) walls, which
    # reflect the odd field completely; with the PEC sector's own lowest mode as
    # lead the term has a different gamma_0 (that of the lowest odd mode, which
    # propagates at 2 THz only, so one frequency) and the unrequested odd modes
    # reflect differently from the full plate. Each differs from the full plate
    # by about a third to a half of the power, far above 1e-4; the borrowed one
    # agrees to the round-off above.
    even = _sector_solve(_split._sector(plates["split"], (1,)), plates["sources"][(1,)])
    full_power = np.asarray(plates["reference"].emitted_power["d"], float)
    bare = _sector_solve(
        _split._sector(plates["portless"], (-1,)), plates["sources"][(-1,)]
    )
    bare_error = np.abs(
        (np.asarray(even.emitted_power["d"]) + np.asarray(bare.emitted_power["d"]))
        / full_power
        - 1
    )
    assert np.all(bare_error > 1e-4), f"no Robin term: relative error {bare_error}"
    own_leads = tuple((s, p, (-1,)) for s, p, _ in TEM_LEADS)
    own = _sector_solve(
        _split._sector(plates["portless"], (-1,), robin_leads=own_leads),
        plates["sources"][(-1,)],
        F[1:],
    )
    own_error = np.abs(
        (np.asarray(even.emitted_power["d"])[1:] + np.asarray(own.emitted_power["d"]))
        / full_power[1:]
        - 1
    )
    assert np.all(own_error > 1e-4), f"the sector's own gamma_0: error {own_error}"
