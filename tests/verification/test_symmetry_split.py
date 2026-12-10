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
    LINE_H,
    LINE_W,
    PLATE_POINT,
    F,
    interior_point,
    line_eigen_mesh,
    line_eigen_model,
    plate_materials,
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
        runs[name] = json.loads(
            (tmp_path / name / "result.json").read_text(encoding="utf-8")
        )["run"]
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
    plan = _split.plan_ports(plates["split"], gfem.Driven(F), options=OPTIONS)
    # both ports are the TEM mode of the even sector; the odd one holds none and
    # borrows each surface's lead
    assert {k: v[0] for k, v in plan.home.items()} == {"p1": (1,), "p2": (1,)}
    assert plan.ports[(-1,)] == ()
    assert [(s, p.name, p.mode, c) for s, p, c in plan.leads[(-1,)]] == [
        (s, p.name, p.mode, c) for s, p, c in TEM_LEADS
    ]
    assert plan.leads[(1,)] == ()
    pmc = _split._sector(
        plates["split"], (1,), robin_leads=plan.leads[(1,)], ports=plan.ports[(1,)]
    )
    pec = _split._sector(
        plates["split"], (-1,), robin_leads=plan.leads[(-1,)], ports=plan.ports[(-1,)]
    )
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


# --- V3: wave ports cut by the split planes, against the full mirrored plate ------
#
# The plate's ports are the TEM mode, even in x and odd in y, so a cut x plane
# puts every port in sector (+1) and the y plane's PEC sector (the TEM
# E_y is normal to it); the other sectors hold no port and carry the Robin term
# of the lead alone. The reference is the full mirrored plate with every port
# excited, the same discrete problem on the same cells.
#
# Tolerance. Both sides solve a direct sparse system of condition number about
# 1e3 to 1e4 on these 6-cell plates, so a different operation sequence differs
# by kappa * eps of about 2e-12 per entry, and a split entry sums at most the
# 8 terms of the recombination. RTOL = 1e-8 is three orders above that; the
# measured discrepancy is quoted by every assertion. The absolute floor is
# RTOL times the array's largest entry, for the entries that are zero by parity.

PLATE_D = 10e-6  # m: the gap, the y plane's position is D / 2
PLATE_Y = gfem.SymmetryPlane("y", "both", position=PLATE_D / 2)
PLATE_PEC_Y = gfem.SymmetryPlane("y", "PEC", position=PLATE_D / 2)


@pytest.fixture(scope="module")
def cut_plates(tmp_path_factory):
    folder = tmp_path_factory.mktemp("cut_plate")
    full = plate_mesh(folder / "full.msh")
    dipole = gfem.ElectricDipole("d", position=PLATE_POINT, moment=PLATE_MOMENT)
    reference = gfem.solve(
        split_plate_model(full, (), dipole=PLATE_POINT),
        gfem.Driven(F, sources=[dipole]),
        options=OPTIONS,
    )
    return {
        "dipole": dipole,
        "reference": reference,
        "half": plate_mesh(folder / "half.msh", half_x=True),
        "quarter": plate_mesh(folder / "quarter.msh", half_x=True, half_y=True),
    }


def _discrepancy(got, want):
    """The largest entry difference over the largest reference entry."""
    got, want = np.asarray(got), np.asarray(want)
    return float(np.max(np.abs(got - want)) / np.max(np.abs(want)))


def _assert_full_plate(result, reference, label):
    """S, z_ref, the port waves and the emitted power equal the full plate's."""
    assert result.s.ports == reference.s.ports == ("p1", "p2")
    assert result.s.excited == reference.s.excited
    for name, got, want in (
        ("S", result.s.values, reference.s.values),
        ("z_ref", result.s.z_ref, reference.s.z_ref),
        ("port waves", result.port_waves, reference.port_waves),
        ("emitted power", result.emitted_power["d"], reference.emitted_power["d"]),
    ):
        np.testing.assert_allclose(
            np.asarray(got),
            np.asarray(want),
            rtol=RTOL,
            atol=RTOL * np.max(np.abs(np.asarray(want))),
            err_msg=f"{label} {name}: max relative discrepancy "
            f"{_discrepancy(got, want):.2e}",
        )
    for name in ("p1", "p2"):
        mode, ref = result.port_modes[name], reference.port_modes[name]
        assert mode.mode == ref.mode == 1
        np.testing.assert_allclose(
            np.asarray(mode.gamma),
            np.asarray(ref.gamma),
            rtol=RTOL,
            err_msg=f"{label} gamma of {name}: "
            f"{_discrepancy(mode.gamma, ref.gamma):.2e}",
        )
    assert dict(result.offsets) == dict(reference.offsets)
    # a transmitting plate: S is not trivially zero
    assert np.max(np.abs(np.asarray(reference.s.values))) > 0.1


@pytest.mark.parametrize(
    ("mesh", "planes", "walls"),
    [
        ("half", (BOTH_X,), {"x": "PMC"}),
        ("quarter", (BOTH_X, PLATE_Y), {"x": "PMC", "y": "PEC"}),
    ],
    ids=["x", "x-and-y"],
)
def test_v3_cut_wave_ports_s_waves_and_power_equal_the_full_plate(
    cut_plates, mesh, planes, walls
):
    model = split_plate_model(cut_plates[mesh], planes, dipole=PLATE_POINT)
    result = gfem.solve(
        model,
        gfem.Driven(F, sources=[cut_plates["dipole"]]),
        options=OPTIONS,
    )
    _assert_full_plate(result, cut_plates["reference"], "split")
    assert {n: dict(m.walls) for n, m in result.port_modes.items()} == {
        "p1": walls,
        "p2": walls,
    }
    assert all(dict(m.walls) == {} for m in cut_plates["reference"].port_modes.values())


def test_v3_mixed_plate_split_x_and_fixed_y_reads_the_full_plate_with_the_image(
    cut_plates, tmp_path
):
    # a fixed PEC plane stands for the device with the source and its image
    # through a PEC wall: at D - y, the normal moment kept and the tangential
    # ones reversed (the field is odd, as the wall's tangential E is zero). S
    # does not read the sources and the waves of the two columns add. The
    # emitted power is not compared: each column of the reference is its own
    # solve, so the cross term between the dipole and its image is not in it
    # (the power of the plain split is checked by the other V3 cases).
    x, y, z = PLATE_POINT
    image = gfem.ElectricDipole(
        "d_image",
        position=(x, PLATE_D - y, z),
        moment=(-PLATE_MOMENT[0], PLATE_MOMENT[1], -PLATE_MOMENT[2]),
    )
    full = plate_mesh(tmp_path / "full.msh")
    reference = gfem.solve(
        split_plate_model(full, (), dipole=image.position),
        gfem.Driven(F, sources=[cut_plates["dipole"], image]),
        options=OPTIONS,
    )
    model = split_plate_model(
        cut_plates["quarter"], (BOTH_X, PLATE_PEC_Y), dipole=PLATE_POINT
    )
    result = gfem.solve(
        model, gfem.Driven(F, sources=[cut_plates["dipole"]]), options=OPTIONS
    )
    waves = np.asarray(reference.port_waves).sum(axis=2, keepdims=True)
    for name, got, want in (
        ("S", result.s.values, reference.s.values),
        ("port waves", result.port_waves, waves),
    ):
        np.testing.assert_allclose(
            np.asarray(got),
            np.asarray(want),
            rtol=RTOL,
            atol=RTOL * np.max(np.abs(np.asarray(want))),
            err_msg=f"mixed {name}: max relative discrepancy "
            f"{_discrepancy(got, want):.2e}",
        )
    assert {n: dict(m.walls) for n, m in result.port_modes.items()} == {
        "p1": {"x": "PMC"},
        "p2": {"x": "PMC"},
    }


def test_v3_plate_excite_subsets_serve_one_column_per_excited_port(cut_plates):
    model = split_plate_model(cut_plates["half"], (BOTH_X,), dipole=PLATE_POINT)
    reference = cut_plates["reference"]
    result = gfem.solve(
        model,
        gfem.Driven(F, sources=[cut_plates["dipole"]], excite=("p2",)),
        options=OPTIONS,
    )
    assert result.s.excited == ("p2",)
    want = np.asarray(reference.s.values)[:, :, [1]]
    np.testing.assert_allclose(
        np.asarray(result.s.values),
        want,
        rtol=RTOL,
        atol=RTOL * np.max(np.abs(want)),
        err_msg=f"excite=('p2',): {_discrepancy(result.s.values, want):.2e}",
    )


def test_v3_plate_skipped_mode_warning_is_given_once_on_the_full_ranks(cut_plates):
    ports = [gfem.WavePort("p1", "port1", mode=2), gfem.WavePort("p2", "port2")]
    model = gfem.Model(
        cut_plates["half"],
        materials=plate_materials(),
        boundaries=[gfem.PEC("plates")],
        ports=ports,
        symmetry_planes=(BOTH_X,),
    )
    with pytest.warns(gfem.SkippedPortModeWarning, match="skips mode 1") as caught:
        result = gfem.solve(model, gfem.Driven(F[1], excite=("p2",)), options=OPTIONS)
    # mode 2 of the full port is the lowest odd mode: the PEC sector's first
    assert result.port_modes["p1"].mode == 2
    assert dict(result.port_modes["p1"].walls) == {"x": "PEC"}
    assert dict(result.port_modes["p2"].walls) == {"x": "PMC"}
    skipped = [w for w in caught if issubclass(w.category, gfem.SkippedPortModeWarning)]
    # one warning, on the user's line: the sectors give none
    assert len(skipped) == 1
    assert skipped[0].filename == __file__


# --- V8: adaptive sweeps, one per sector --------------------------------------
#
# Tolerance. Each sector's reduced model reproduces its full solve to the
# adaptive tolerance in the field (a relative l2 error), and S and the waves
# are linear in the sector fields, so the recombined S differs from the uniform
# split sweep by at most the tolerance times a modest factor: the check is
# 10 * adaptive_tolerance, as for an unsplit adaptive sweep.

ADAPTIVE = gfem.SolverOptions(order=1, linear_solver="direct")
GRID = tuple(float(f) for f in np.linspace(1.5e12, 2.0e12, 9))


def test_v8_adaptive_split_matches_uniform_and_reports_the_union_of_samples(
    cut_plates,
):
    model = split_plate_model(cut_plates["half"], (BOTH_X,), dipole=PLATE_POINT)
    sources = [cut_plates["dipole"]]
    uniform = gfem.solve(model, gfem.Driven(GRID, sources=sources), options=ADAPTIVE)
    adaptive = gfem.solve(
        model, gfem.Driven(GRID, sources=sources, sweep="adaptive"), options=ADAPTIVE
    )
    bound = 10 * ADAPTIVE.adaptive_tolerance
    for name, got, want in (
        ("S", adaptive.s.values, uniform.s.values),
        ("port waves", adaptive.port_waves, uniform.port_waves),
        ("emitted power", adaptive.emitted_power["d"], uniform.emitted_power["d"]),
    ):
        error = _discrepancy(got, want)
        assert error <= bound, f"{name}: {error:.2e} above 10 * tolerance = {bound:.1e}"
    info = adaptive.sweep
    assert info.kind == "adaptive"
    samples = info.sampled_frequencies
    # the union: sorted, without repeats, on the grid, with the band edges
    assert list(samples) == sorted(set(samples))
    assert set(samples) <= set(GRID)
    assert {GRID[0], GRID[-1]} <= set(samples)
    assert info.solved == tuple(f in samples for f in GRID)
    assert len(info.sample_errors) == len(samples)
    assert info.converged is True
    assert uniform.sweep.kind == "uniform"
    assert uniform.sweep.sampled_frequencies == GRID


def test_v8_adaptive_plate_given_samples_are_replayed_by_every_sector(cut_plates):
    model = split_plate_model(cut_plates["half"], (BOTH_X,), dipole=PLATE_POINT)
    sources = [cut_plates["dipole"]]
    samples = (GRID[0], GRID[4], GRID[-1])
    first = gfem.solve(
        model,
        gfem.Driven(GRID, sources=sources, sweep="adaptive", samples=samples),
        options=ADAPTIVE,
    )
    # every sector solved exactly the given samples, so their union is the set
    assert first.sweep.sampled_frequencies == samples
    assert first.sweep.solved == tuple(f in samples for f in GRID)
    again = gfem.solve(
        model,
        gfem.Driven(
            GRID,
            sources=sources,
            sweep="adaptive",
            samples=first.sweep.sampled_frequencies,
        ),
        options=ADAPTIVE,
    )
    # the same operations on the same samples: only round-off of the reduced
    # solves (condition number below 1e4, so about 1e-12) can differ
    assert _discrepancy(again.s.values, first.s.values) <= RTOL


# --- V4: lumped ports cut by split planes -----------------------------------------

LINE_Y = gfem.SymmetryPlane("y", "both", position=LINE_W / 2 * 1e-3)
LINE_Z = gfem.SymmetryPlane("z", "both", position=LINE_H / 2 * 1e-3)
#: A generic point of the driven line (m): in no face of the structured mesh,
#: diagonals included, in the meshed lower quarter (y < W / 2, z < H / 2).
LINE_POINT = (3.37e-3, 0.43e-3, 0.21e-3)
LINE_FREQUENCIES = [7e9, 8e9]


@pytest.fixture(scope="module")
def lines(tmp_path_factory):
    """The driven eigen line, full, and its half and quarter cut at the middle."""
    folder = tmp_path_factory.mktemp("lumped_line")
    out = {
        name: line_eigen_mesh(folder / f"{name}.msh", ends=True, **kwargs)
        for name, kwargs in (
            ("full", {}),
            ("half", {"half": True}),
            ("quarter", {"quarter": True}),
        )
    }
    for mesh in out.values():
        interior_point(mesh, LINE_POINT)
    return out


def _line_solve(model):
    # the dipole along z drives the TEM mode of the line; ports p1 and p2 are
    # excited in turn, so S, z_ref, the port waves of the dipole and its
    # emitted power all read the resistive ends
    dipole = gfem.ElectricDipole("d", position=LINE_POINT, moment=(0.0, 0.0, 1e-12))
    return gfem.solve(
        model,
        gfem.Driven(LINE_FREQUENCIES, sources=[dipole]),
        options=OPTIONS,
    )


@pytest.mark.parametrize(
    ("mesh", "planes", "n_sectors"),
    [("half", (LINE_Y,), 2), ("quarter", (LINE_Y, LINE_Z), 4)],
    ids=["y-both", "y-and-z-both"],
)
def test_v4_cut_lumped_ports_s_waves_and_power_equal_the_full_line(
    lines, mesh, planes, n_sectors
):
    # Both ends are lumped ports along +z: the plane y = W / 2 contains the
    # direction (a PMC sector keeps the voltage, the PEC sector holds the
    # port as a passive sheet) and the plane z = H / 2 is crossed by it (the
    # PEC sector keeps the voltage). Round-off: a direct solve of condition
    # number kappa ~ 1e3 differs between the split and the full mesh by about
    # kappa * eps ~ 2e-13, and the sector sums add a few more; RTOL = 1e-8
    # leaves a margin of 1e4 over that. Measured: S, port waves and emitted
    # power agree to 4e-14 (quarter) and 3e-14 (half); z_ref is equal.
    reference = _line_solve(line_eigen_model(lines["full"], impedance=100.0))
    result = _line_solve(line_eigen_model(lines[mesh], planes, impedance=100.0))
    assert len(_split.sectors(line_eigen_model(lines[mesh], planes))) == n_sectors
    assert result.s.ports == reference.s.ports == ("p1", "p2")
    assert result.s.excited == reference.s.excited == ("p1", "p2")
    for name, got, want in (
        ("S", result.s.values, reference.s.values),
        ("z_ref", result.s.z_ref, reference.s.z_ref),
        ("port waves", result.port_waves, reference.port_waves),
        ("emitted power", result.emitted_power["d"], reference.emitted_power["d"]),
    ):
        np.testing.assert_allclose(
            np.asarray(got),
            np.asarray(want),
            rtol=RTOL,
            atol=RTOL * np.max(np.abs(np.asarray(want))),
            err_msg=f"{mesh} {name}: max relative discrepancy "
            f"{_discrepancy(got, want):.2e}",
        )
    # the line transmits and the dipole drives the ports: nothing compared is zero
    assert np.max(np.abs(np.asarray(reference.s.values))) > 0.01
    assert np.max(np.abs(np.asarray(reference.port_waves))) > 0.0


def test_purcell_factor_of_an_off_plane_dipole_on_split_planes_is_the_full_boxs(
    meshes,
):
    # the split result's emitted power is the single dipole's, so the Purcell
    # factor divides it by the same bulk power as the full box's. Both are
    # the quotient of the two powers of the test above (agreeing to RTOL) by
    # one and the same float, so they agree to RTOL.
    full_model = source_box_model(meshes["full"])
    full = gfem.solve(
        full_model, gfem.Driven([BOX_F], sources=[_dipole()]), options=OPTIONS
    )
    model = source_box_model(meshes["quarter"], (BOTH_X, BOTH_Y))
    result = gfem.solve(
        model, gfem.Driven([BOX_F], sources=[_dipole()]), options=OPTIONS
    )
    want = np.asarray(gfem.purcell_factor(full, "d", model=full_model))
    got = np.asarray(gfem.purcell_factor(result, "d", model=model))
    assert want[0] > 0.0
    np.testing.assert_allclose(got, want, rtol=RTOL, atol=RTOL * np.max(np.abs(want)))
