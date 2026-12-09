"""Image ports of split symmetry planes against the full mirrored device.

A wave port a split plane does not cut is imaged by it: the meshed port and its
reflections are ports of the full device, named ``<port>~<axes>``. The split
solve rebuilds S from the sector solves, and the reference is the full device
meshed by mirroring the half cell by cell, so both sides solve the same
discrete problem by different operation sequences.

Tolerance. Direct solves of condition number kappa below about 1e4 on these
small meshes differ by kappa * eps of about 1e-12 per entry between two
operation sequences, and a recombined entry adds at most 8 terms of weight at
most 1: ``RTOL = 1e-8`` leaves a margin of four orders. The measured
discrepancy is quoted by every assertion. Identities between numbers one
solve produced (a recombined entry against the sector's own entry, the
symmetry invariance) add the same floats in another order: 1e-12. Reciprocity
compares two different solves (a row and a column of S), so it gets the
conditioning bound 1e-10, not the exact one.
"""

import numpy as np
import pytest
from slab2d import write_slab
from symmetry_cases import (
    D,
    F,
    L,
    W,
    plate_materials,
    plate_mesh,
    split_plate_model,
)

import gfem
from gfem import _split

RTOL = 1e-8
EXACT = 1e-12
RECIPROCITY = 1e-10
OPTIONS = gfem.SolverOptions(order=1, linear_solver="direct")
BOTH_X = gfem.SymmetryPlane("x", "both")
BOTH_Z = gfem.SymmetryPlane("z", "both", position=L / 2)


def _worst(got, want):
    """The largest entry difference over the largest reference entry."""
    got, want = np.asarray(got), np.asarray(want)
    return float(np.max(np.abs(got - want)) / np.max(np.abs(want)))


def _same(got, want, label, rtol=RTOL):
    np.testing.assert_allclose(
        np.asarray(got),
        np.asarray(want),
        rtol=rtol,
        atol=rtol * np.max(np.abs(np.asarray(want))),
        err_msg=f"{label}: max relative discrepancy {_worst(got, want):.2e}",
    )


# --- V5: a T splitter, the side port imaged by x ------------------------------


@pytest.fixture(scope="module")
def tee(tmp_path_factory):
    folder = tmp_path_factory.mktemp("tee")
    full = plate_mesh(folder / "full.msh", side=True)
    half = plate_mesh(folder / "half.msh", half_x=True, side=True)
    reference = gfem.solve(
        split_plate_model(full, (), side=True), gfem.Driven(F), options=OPTIONS
    )
    model = split_plate_model(half, (BOTH_X,), side=True)
    result = gfem.solve(model, gfem.Driven(F), options=OPTIONS)
    return {"reference": reference, "model": model, "result": result}


def test_v5_port_order_is_each_meshed_port_then_its_images(tee):
    result = tee["result"]
    assert result.s.ports == ("p1", "p2", "out", "out~x")
    assert result.s.excited == ("p1", "p2", "out", "out~x")
    assert set(result.port_modes) == {"p1", "p2", "out", "out~x"}
    assert [n for n, _ in result.offsets] == ["p1", "p2", "out", "out~x"]


def test_v5_t_splitter_s_is_the_full_plate_after_renaming(tee):
    result, reference = tee["result"], tee["reference"]
    net = result.s.renamed({"out~x": "out_m"})
    assert net.ports == reference.s.ports == ("p1", "p2", "out", "out_m")
    _same(net.values, reference.s.values, "S")
    _same(net.z_ref, reference.s.z_ref, "z_ref")
    # a transmitting splitter: S is not trivially zero
    assert np.max(np.abs(np.asarray(reference.s.values))) > 0.1
    mode, image = result.port_modes["out"], result.port_modes["out~x"]
    np.testing.assert_allclose(np.asarray(image.gamma), np.asarray(mode.gamma))
    assert image.port == "out~x"
    assert image.e_field is None
    assert dict(mode.walls) == dict(image.walls) == {}


def test_v5_the_three_sector_identities(tee):
    model = tee["model"]
    plan = _split.plan_ports(model, gfem.Driven(F), options=OPTIONS)
    s = {}
    for chi in ((1,), (-1,)):
        sector = _split._sector(
            model, chi, robin_leads=plan.leads[chi], ports=plan.ports[chi]
        )
        excite = tuple(p.name for p in plan.ports[chi])
        s[chi] = gfem.solve(sector, gfem.Driven(F, excite=excite), options=OPTIONS).s
    pmc, pec = s[(1,)], s[(-1,)]
    assert pec.ports == ("out",)

    def entry(net, row, col):
        return np.asarray(net.values)[:, net.ports.index(row), net.excited.index(col)]

    full = tee["result"].s

    def got(row, col):
        return np.asarray(full.values)[
            :, full.ports.index(row), full.excited.index(col)
        ]

    # the same floats, summed in another order: EXACT
    _same(got("out", "p1"), entry(pmc, "out", "p1"), "S[out,p1] = S_PMC", EXACT)
    _same(got("out~x", "p1"), entry(pmc, "out", "p1"), "S[out~x,p1]", EXACT)
    _same(got("p1", "out"), 0.5 * entry(pmc, "p1", "out"), "S[p1,out]", EXACT)
    _same(got("p1", "out~x"), 0.5 * entry(pmc, "p1", "out"), "S[p1,out~x]", EXACT)
    even, odd = entry(pmc, "out", "out"), entry(pec, "out", "out")
    _same(got("out", "out"), 0.5 * (even + odd), "S[out,out]", EXACT)
    _same(got("out~x", "out"), 0.5 * (even - odd), "S[out~x,out]", EXACT)
    # the parts differ: the image coupling is not zero
    assert np.max(np.abs(even - odd)) > 0.1 * np.max(np.abs(even))


def test_v5_reciprocity_and_symmetry_invariance(tee):
    s = np.asarray(tee["result"].s.values)
    scale = np.max(np.abs(s))
    np.testing.assert_allclose(
        s,
        s.transpose(0, 2, 1),
        rtol=RECIPROCITY,
        atol=RECIPROCITY * scale,
        err_msg=f"reciprocity: {_worst(s, s.transpose(0, 2, 1)):.2e}",
    )
    # the reflection through x swaps out and out~x and fixes p1, p2
    swap = [0, 1, 3, 2]
    mirrored = s[:, swap][:, :, swap]
    np.testing.assert_allclose(
        mirrored,
        s,
        rtol=EXACT,
        atol=EXACT * scale,
        err_msg=f"symmetry invariance: {_worst(mirrored, s):.2e}",
    )


def test_v5_excite_takes_an_image_name(tee):
    model, reference = tee["model"], tee["reference"]
    result = gfem.solve(model, gfem.Driven(F, excite=("out~x",)), options=OPTIONS)
    assert result.s.excited == ("out~x",)
    assert result.s.ports == ("p1", "p2", "out", "out~x")
    want = np.asarray(reference.s.values)[:, :, [3]]
    _same(result.s.values, want, "excite=('out~x',)")


def test_v5_excite_validates_against_meshed_ports_and_images(tee):
    with pytest.raises(ValueError, match=r"excite names port 'out_m'.*'out~x'"):
        gfem.solve(tee["model"], gfem.Driven(F, excite=("out_m",)), options=OPTIONS)


def test_v5_a_user_port_named_like_an_image_is_refused_at_build(tmp_path):
    half = plate_mesh(tmp_path / "half.msh", half_x=True, side=True)
    ports = [
        gfem.WavePort("out", "side"),
        gfem.WavePort("out~x", "port1"),
    ]
    with pytest.raises(ValueError, match=r"image port 'out~x'.*port 'out~x'"):
        gfem.Model(
            half,
            materials=plate_materials(),
            boundaries=[gfem.PEC("plates")],
            ports=ports,
            symmetry_planes=(BOTH_X,),
        )


# --- V7: images through z, and through z with a cut port ---------------------

POLARITY_POINT = (-0.137 * W, 0.41 * D)
OFFSET = 1e-6


def _plate(mesh, planes, ports):
    return gfem.Model(
        mesh,
        materials=plate_materials(),
        boundaries=[gfem.PEC("plates")],
        ports=ports,
        symmetry_planes=planes,
    )


def _ports(z, offset=OFFSET):
    # the TEM field is along y: a polarity fixes the sign of the mode, and the
    # image's is the reflected one (z only moves the point)
    name = "p1" if z == 0.0 else "p2"
    surface = "port1" if z == 0.0 else "port2"
    return gfem.WavePort(
        name,
        surface,
        polarity=((POLARITY_POINT[0], POLARITY_POINT[1], z), "+y"),
        offset=offset,
    )


@pytest.fixture(scope="module")
def z_plates(tmp_path_factory):
    folder = tmp_path_factory.mktemp("z_plate")
    full = plate_mesh(folder / "full.msh", mirror_z=True)
    reference = gfem.solve(
        _plate(full, (), [_ports(0.0), _ports(L)]), gfem.Driven(F), options=OPTIONS
    )
    return {
        "reference": reference,
        "folder": folder,
        "full_x": full,
    }


@pytest.fixture(scope="module")
def z_images(z_plates):
    folder = z_plates["folder"]
    out = {}
    for key, half_x, planes in (
        ("z", False, (BOTH_Z,)),
        ("xz", True, (BOTH_X, BOTH_Z)),
    ):
        mesh = plate_mesh(folder / f"{key}.msh", half_x=half_x, half_z=True)
        model = _plate(mesh, planes, [_ports(0.0)])
        out[key] = gfem.solve(model, gfem.Driven(F), options=OPTIONS)
    return out


@pytest.mark.parametrize("key", ["z", "xz"])
def test_v7_the_z_image_is_the_far_port_of_the_z_mirrored_plate(
    z_plates, z_images, key
):
    result, reference = z_images[key], z_plates["reference"]
    assert result.s.ports == ("p1", "p1~z")
    net = result.s.renamed({"p1~z": "p2"})
    _same(net.values, reference.s.values, f"{key}: S")
    _same(net.z_ref, reference.s.z_ref, f"{key}: z_ref")
    # S21 is the transmission through the plate, not a trivial zero
    assert np.max(np.abs(np.asarray(reference.s.values)[:, 1, 0])) > 0.1


def test_v7_offsets_and_port_modes_exist_for_the_image(z_images):
    result = z_images["z"]
    assert dict(result.offsets) == {"p1": OFFSET, "p1~z": OFFSET}
    mode = result.port_modes["p1"]
    image = result.port_modes["p1~z"]
    assert image.port == "p1~z"
    assert image.mode == mode.mode == 1
    np.testing.assert_allclose(np.asarray(image.gamma), np.asarray(mode.gamma))
    # the polarity arrow is reflected: the point goes to z = L, +y stays +y
    point, direction = image.polarity
    np.testing.assert_allclose(point, (*POLARITY_POINT, L), rtol=1e-12)
    np.testing.assert_allclose(direction, (0.0, 1.0, 0.0), atol=1e-12)
    assert dict(z_images["xz"].port_modes["p1"].walls) == {"x": "PMC"}
    assert dict(z_images["xz"].port_modes["p1~z"].walls) == {"x": "PMC"}


def test_v7_with_offsets_moves_the_image_alone(z_images):
    result = z_images["z"]
    moved = result.with_offsets({"p1~z": 3 * OFFSET})
    assert dict(moved.offsets) == {"p1": OFFSET, "p1~z": 3 * OFFSET}
    gamma = np.asarray(result.port_modes["p1~z"].gamma)
    shift = np.exp(gamma * 2 * OFFSET)
    old = np.asarray(result.s.values)
    new = np.asarray(moved.s.values)
    # S_ij scales by exp(gamma_i dd_i) exp(gamma_j dd_j): the image's row and
    # column, the meshed port's untouched (the same floats times one factor)
    want = old.copy()
    want[:, 1, :] *= shift[:, None]
    want[:, :, 1] *= shift[:, None]
    np.testing.assert_allclose(
        new,
        want,
        rtol=EXACT,
        atol=EXACT * np.max(np.abs(old)),
        err_msg=f"with_offsets: {_worst(new, want):.2e}",
    )
    np.testing.assert_array_equal(new[:, 0, 0], old[:, 0, 0])


# --- V10: a 2D slab, the line port imaged by x ---------------------------------

THICK, CLEAR, LENGTH = 0.4, 0.6, 0.8  # um
CENTRE = LENGTH / 2 * 1e-6  # m: the plane x = LENGTH / 2


def _slab_model(mesh, planes, ports):
    return gfem.Model(
        mesh,
        materials={
            "core": gfem.Material(eps_r=12.0),
            "clad": gfem.Material(eps_r=2.1),
        },
        ports=ports,
        symmetry_planes=planes,
    )


def _line_port(name, surface, x, polarization, *, flip=False, mode=1):
    # the fundamental mode of the symmetric slab has the field's sign at the
    # axis: positive Ez, and Hz positive too at p1. The image of Hz is the
    # negative of its reflection, so the mirrored port's arrow reads -z.
    sign = "-z" if flip and polarization == "Hz" else "+z"
    return gfem.WavePort(name, surface, mode=mode, polarity=((x, 0.0), sign))


@pytest.mark.parametrize("polarization", ["Ez", "Hz"])
@pytest.mark.parametrize("quarter", [False, True], ids=["x", "x-and-y"])
def test_v10_the_slab_image_port_is_the_far_port_of_the_mirrored_slab(
    tmp_path, polarization, quarter
):
    from scipy.constants import c

    frequency = c / 1.55e-6
    kwargs = {
        "thick": THICK,
        "clear": CLEAR,
        "h_core": 0.1,
        "h_clad": 0.3,
        "length": LENGTH,
        "n_x": 4,
        "mirror": True,
        "mirror_x": True,
    }
    options = gfem.SolverOptions(order=2, linear_solver="direct")
    problem = gfem.Driven([frequency], polarization=polarization)
    full = gfem.Mesh.from_gmsh(
        write_slab(tmp_path / "full.msh", **kwargs), length_unit="um"
    )
    half = gfem.Mesh.from_gmsh(
        write_slab(tmp_path / "half.msh", half_x=True, half=quarter, **kwargs),
        length_unit="um",
    )
    planes = (gfem.SymmetryPlane("x", "both", position=CENTRE),)
    if quarter:
        planes = (*planes, gfem.SymmetryPlane("y", "both"))
        planes = tuple(sorted(planes, key=lambda p: p.axis))
    x_far = LENGTH * 1e-6
    reference = gfem.solve(
        _slab_model(
            full,
            (),
            [
                _line_port("p1", "port1", 0.0, polarization),
                _line_port("p2", "port2", x_far, polarization, flip=True),
            ],
        ),
        problem,
        options=options,
    )
    result = gfem.solve(
        _slab_model(half, planes, [_line_port("p1", "port1", 0.0, polarization)]),
        problem,
        options=options,
    )
    assert result.s.ports == ("p1", "p1~x")
    _same(
        result.s.renamed({"p1~x": "p2"}).values,
        reference.s.values,
        f"{polarization} {'quarter' if quarter else 'half'} slab: S",
    )
    # transmission through a slab guide is not trivially zero
    assert np.max(np.abs(np.asarray(reference.s.values)[:, 1, 0])) > 0.1
    # the image's arrow: the point is mirrored through the plane, and the
    # direction reads Ez unchanged, Hz negated
    point, direction = result.port_modes["p1~x"].polarity
    np.testing.assert_allclose(point, (x_far, 0.0), rtol=1e-9, atol=1e-15)
    want_z = -1.0 if polarization == "Hz" else 1.0
    np.testing.assert_allclose(direction, (0.0, 0.0, want_z), atol=1e-12)
    if quarter:
        # the slab's odd mode is even in x-and-y's other sector: the lead's
        # Robin term is borrowed by the sector without the port
        assert dict(result.port_modes["p1"].walls) == {"y": "PMC"}
