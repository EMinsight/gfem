"""Radiation of cut models equals the full device's: far field and Purcell factor.

A source on the planes of a free-space box radiates the same far field whether
the box is meshed whole or cut by declared planes: the reciprocity integral
runs over the meshed layer with the test field summed over the images of the
planes. The cut meshes are the exact meshed part of the full one, so the two
solves are the same discrete problem.

Tolerances. A cut and a full solve differ by round-off amplified by the
conditioning, kappa * eps = 1e6 * 2.2e-16 = 2e-10 at most for these
few-thousand-DOF meshes; the image sum reorders the same quadrature sums
(1e-15). A source off the planes is imaged by the cut model and by four
dipoles of the full one (mirror-symmetric cells, so the same discrete loads).
1e-8 relative (and 1e-8 of the largest value as the absolute floor,
for components that vanish by symmetry) is 50 times the conditioning bound
and far below the factor-2 error a missing image or a halved power makes.
"""

import numpy as np
import pml_cases as pc
import pytest
from symmetry_cases import (
    BOX_F,
    radiation_box_mesh,
    radiation_box_model,
)

import gfem

RTOL = 1e-8
OPTIONS = gfem.SolverOptions(order=1, linear_solver="direct")
Z = 0.7e-6
#: Directions in every quadrant on both sides of x = 0, y = 0 (rad).
THETA = np.array([0.4, 1.2, 2.0, 2.7, 1.0, 2.3])
PHI = np.array([0.3, 2.0, 3.6, 5.2, 4.4, 1.1])
#: The same, over a ground plane: the upper half space only.
THETA_UP = np.array([0.3, 0.9, 1.4, 0.6, 1.1])
PHI_UP = np.array([0.3, 2.0, 3.6, 5.2, 4.4])

PMC_PMC = (gfem.SymmetryPlane("x", "PMC"), gfem.SymmetryPlane("y", "PMC"))
PMC_PEC = (gfem.SymmetryPlane("x", "PMC"), gfem.SymmetryPlane("y", "PEC"))

#: A z dipole on the axis of both planes: tangential to PMC walls, loaded by
#: a quarter of itself.
DZ = gfem.ElectricDipole("dz", position=(0.0, 0.0, Z), moment=(0.0, 0.0, 1e-15))
#: Off the x = 0 plane (the meshed side is x <= 0), on y = 0 only.
OFF = gfem.ElectricDipole("off", position=(-0.2e-6, 0.0, Z), moment=(0.0, 0.0, 1e-15))
#: A dipole off both planes, in the meshed quadrant, and its three images: a
#: PMC x plane keeps the tangential (y, z) moment of the image and flips the
#: normal one, a PEC y plane the opposite.
P0 = np.array([0.4e-15, 0.7e-15, 1.1e-15])
R0 = np.array([-0.27e-6, -0.13e-6, 0.71e-6])


def _images(p0, r0, walls=("PMC", "PEC")):
    """The dipoles of the full device that a dipole at ``r0`` stands for."""
    out = []
    for flip in ((1, 1), (-1, 1), (1, -1), (-1, -1)):
        sign = 1.0
        signs = np.ones(3)
        for axis, (f, wall) in enumerate(zip(flip, walls, strict=True)):
            if f < 0:
                sign *= 1.0 if wall == "PMC" else -1.0
                signs[axis] = -1.0
        name = f"img{len(out)}"
        pos = r0 * np.array([flip[0], flip[1], 1.0])
        out.append(
            gfem.ElectricDipole(
                name, position=tuple(pos), moment=tuple(sign * signs * p0)
            )
        )
    return out


GENERIC = gfem.ElectricDipole("gen", position=tuple(R0), moment=tuple(P0))
IMAGES = _images(P0, R0)


def _solve(model, sources):
    return gfem.solve(
        model,
        gfem.Driven([BOX_F], sources=sources, keep_fields=True),
        options=OPTIONS,
    )


@pytest.fixture(scope="module")
def boxes(tmp_path_factory):
    """Free-space and grounded box: the full one (with the images) and cut ones."""
    folder = tmp_path_factory.mktemp("radiation")
    out = {}
    for ground in (False, True):
        tag = "ground" if ground else "free"
        full_mesh = radiation_box_mesh(folder / f"full{tag}.msh", ground=ground)
        cut_mesh = radiation_box_mesh(
            folder / f"cut{tag}.msh", half_x=True, half_y=True, ground=ground
        )
        full = radiation_box_model(full_mesh)
        out[tag, "full"] = (full, _solve(full, [DZ, *IMAGES]))
        cut = radiation_box_model(cut_mesh, PMC_PMC)
        sources = [DZ] if ground else [DZ, OFF]
        out[tag, "pmc"] = (cut, _solve(cut, sources))
        cut = radiation_box_model(cut_mesh, PMC_PEC)
        out[tag, "mixed"] = (cut, _solve(cut, [GENERIC]))
    return out


def _fields(result, model, name, theta, phi):
    return gfem.far_field(result, name, theta=theta, phi=phi, model=model)


def _amplitude(far):
    return np.stack([np.asarray(far.e_theta), np.asarray(far.e_phi)])


def _compare(got, want):
    assert np.abs(want).max() > 0.0
    np.testing.assert_allclose(got, want, rtol=RTOL, atol=RTOL * np.abs(want).max())


@pytest.mark.parametrize("tag", ["free", "ground"])
def test_far_field_of_a_cut_box_is_the_full_boxs_on_both_sides_of_the_planes(
    boxes, tag
):
    theta, phi = (THETA_UP, PHI_UP) if tag == "ground" else (THETA, PHI)
    full_model, full = boxes[tag, "full"]
    model, result = boxes[tag, "pmc"]
    want = _fields(full, full_model, "dz", theta, phi)
    got = _fields(result, model, "dz", theta, phi)
    _compare(_amplitude(got), _amplitude(want))
    np.testing.assert_allclose(
        np.asarray(got.radiated_power), np.asarray(want.radiated_power), rtol=RTOL
    )
    np.testing.assert_allclose(
        np.asarray(got.directivity), np.asarray(want.directivity), rtol=RTOL
    )


@pytest.mark.parametrize("tag", ["free", "ground"])
def test_far_field_of_a_dipole_off_the_planes_sums_its_signed_images(boxes, tag):
    # PMC x and PEC y planes: the cut box's far field is the full box's, where
    # the dipole and its three signed images radiate together. The full box
    # solves each image alone: its far field is linear in the columns.
    theta, phi = (THETA_UP, PHI_UP) if tag == "ground" else (THETA, PHI)
    full_model, full = boxes[tag, "full"]
    model, result = boxes[tag, "mixed"]
    want = sum(
        _amplitude(_fields(full, full_model, image.name, theta, phi))
        for image in IMAGES
    )
    got = _amplitude(_fields(result, model, "gen", theta, phi))
    _compare(got, want)


def test_the_radiated_power_of_a_cut_box_is_the_emitted_power_of_the_full_one(boxes):
    # the images radiate the same power: the factor 2^n makes the lossless
    # box's radiated power its emitted power, which the cut result also
    # reports for the full device. The two differ by the discrete flux
    # through the layer of the field (a 2-cell layer, h = lambda / 5): the
    # full box's own ratio is the reference, and the cut one equals it.
    full_model, full = boxes["free", "full"]
    model, result = boxes["free", "pmc"]
    ratio = {}
    for key, (m, r) in (("full", (full_model, full)), ("cut", (model, result))):
        far = _fields(r, m, "dz", THETA, PHI)
        ratio[key] = float(np.asarray(far.radiated_power)[0]) / float(
            np.asarray(r.emitted_power["dz"])[0]
        )
    assert ratio["full"] == pytest.approx(1.0, abs=0.05)
    assert ratio["cut"] == pytest.approx(ratio["full"], rel=RTOL)


def test_declared_planes_over_a_layered_background_are_refused(tmp_path):
    import free_space_cases as fc

    air = gfem.Material()

    def layer(c):
        return "lower" if c[2] < 0.5 else "air"

    def volume(c):
        inside = ((c > 0) & (c < 1)).all()
        return layer(c) if inside else f"pml_{layer(c)}"

    mesh = gfem.Mesh.from_gmsh(
        pc.box(
            tmp_path / "s.msh",
            ("+x", "-y", "+y", "-z", "+z"),
            thickness=fc.STACK_PML,
            cells=fc.STACK_CELLS,
            volume=volume,
        )
    )
    model = gfem.Model(
        mesh,
        materials={
            "lower": fc.GLASS,
            "air": air,
            "pml_lower": fc.GLASS,
            "pml_air": air,
        },
        pml=gfem.PML(["pml_lower", "pml_air"]),
        background=gfem.Background([fc.GLASS, air], interfaces=[fc.STACK_INTERFACE]),
        symmetry_planes=(gfem.SymmetryPlane("x", "PMC"),),
    )
    dipole = gfem.ElectricDipole(
        "d", position=(0.0, 0.5e-6, 0.75e-6), moment=(0.0, 0.0, 1e-15)
    )
    result = gfem.solve(
        model,
        gfem.Driven([BOX_F], sources=dipole, keep_fields=True),
        options=OPTIONS,
    )
    with pytest.raises(NotImplementedError, match="layered background"):
        _fields(result, model, "d", THETA, PHI)


# --- V10: the Purcell factor ----------------------------------------------------


def test_purcell_factor_of_a_dipole_on_every_plane_is_the_full_boxs(boxes):
    full_model, full = boxes["free", "full"]
    model, result = boxes["free", "pmc"]
    want = gfem.purcell_factor(full, "dz", model=full_model)
    got = gfem.purcell_factor(result, "dz", model=model)
    assert float(want[0]) > 0.0
    np.testing.assert_allclose(np.asarray(got), np.asarray(want), rtol=RTOL)


def test_purcell_factor_of_a_dipole_off_a_plane_names_the_plane(boxes):
    model, result = boxes["free", "pmc"]
    with pytest.raises(ValueError, match=r"off.*PMC symmetry plane x = 0"):
        gfem.purcell_factor(result, "off", model=model)
    # a dipole off both planes names both
    model, result = boxes["free", "mixed"]
    with pytest.raises(ValueError, match=r"symmetry plane x = 0.*symmetry plane y = 0"):
        gfem.purcell_factor(result, "gen", model=model)


# --- a dipole on the planes, against the symmetric split of the full box ------------

# The Nedelec components of a dipole's load normal to a face (or to the faces
# meeting at an edge) jump across it, so a point on a plane sits on element
# boundaries and a full mesh that places it in one element gets the load of
# that element: the part symmetric under the planes plus an antisymmetric part
# that also radiates, an O(h) discretization artifact. The cut model loads the
# symmetric part only. The reference below is therefore the full box with the
# dipole split into 2^k copies of weight 2^-k at the mirror images of one point
# a distance delta inside the element the cut model uses: the antisymmetric
# parts cancel and each copy sits inside one element.
#
# Tolerance. The load of the point at delta from the plane differs from that
# on the plane by delta/h times a polynomial slope (basis values are
# polynomial in an element). A scan of offsets up to 3 delta gave emitted-power
# errors of 5e-7 to 1.5e-6 at delta = 1e-6 h; the offset used here measures
# 1.4e-7 to 4.6e-7 (emitted power) and 3.6e-7 (far field), and the bound is
# 5e-6. Delta cannot go much lower: at 1e-9 h the point is within the
# locator's tolerance of the face and lands in an arbitrary element again.
# kappa * eps = 2e-10 is negligible against it.
SPLIT_DELTA = 1e-6
SPLIT_RTOL = 5e-6
CASES = {
    # name: (moment, planes cut along the axes (x, y), the cut meshes' halves)
    "axis": ((0.0, 1e-15, 0.0), (("x", "PMC"), ("y", "PEC"))),
    "normal": ((1e-15, 0.0, 0.0), (("x", "PEC"),)),
}


def _split(model, name, moment, planes):
    """The 2^k weighted copies of the dipole on the planes, off them by delta."""
    from gfem._engine.probe import Layout, locate

    mesh = model.mesh
    point = np.array([0.0, 0.0, Z])
    layout = Layout(support=tuple(mesh.volumes), excluded=(), space="hcurl", order=1)
    tet = int(locate(mesh, layout, point[None]).tetrahedra[0])
    corners = np.asarray(mesh.nodes)[np.asarray(mesh.tetrahedra)[tet]]
    inward = corners.mean(axis=0) - point
    edge = float(np.abs(inward).max()) * 2  # a cell edge's scale, m
    inside = point + SPLIT_DELTA * edge * inward / np.linalg.norm(inward)
    axes = [{"x": 0, "y": 1}[p.axis] for p in planes]
    walls = [p.wall for p in planes]
    copies = []
    for flips in np.ndindex(*(2,) * len(planes)):
        position = inside.copy()
        sign, factor = 1.0, np.ones(3)
        for flip, axis, wall in zip(flips, axes, walls, strict=True):
            if flip:
                position[axis] *= -1
                factor[axis] = -1.0
                sign *= 1.0 if wall == "PMC" else -1.0
        copies.append(
            gfem.ElectricDipole(
                f"{name}{len(copies)}",
                position=tuple(position),
                moment=tuple(sign * factor * np.asarray(moment)),
            )
        )
    return copies, 0.5 ** len(planes)


@pytest.fixture(scope="module")
def splits(tmp_path_factory):
    folder = tmp_path_factory.mktemp("split")
    full_model = radiation_box_model(radiation_box_mesh(folder / "full.msh"))
    out = {}
    for key, (moment, spec) in CASES.items():
        planes = tuple(gfem.SymmetryPlane(a, w) for a, w in spec)
        mesh = radiation_box_mesh(
            folder / f"{key}.msh",
            half_x=any(p.axis == "x" for p in planes),
            half_y=any(p.axis == "y" for p in planes),
        )
        cut = radiation_box_model(mesh, planes)
        dipole = gfem.ElectricDipole("d", position=(0.0, 0.0, Z), moment=moment)
        copies, weight = _split(cut, "c", moment, planes)
        out[key] = (
            cut,
            _solve(cut, [dipole]),
            copies,
            weight,
            _solve(full_model, copies),
            full_model,
            dipole,
        )
    return out


def _reference_power(full, copies, weight):
    """The emitted power of the weighted copies together, W.

    The power is a sum over pairs of copies of the field of one at the
    position of the other; the factor to watts is read off the diagonal.
    """
    cross = np.array(
        [
            [
                np.imag(
                    np.vdot(
                        np.array(a.moment),
                        np.asarray(
                            full.e_field(BOX_F, b.name).at(np.array([a.position]))
                        ).reshape(-1, 3)[0],
                    )
                )
                for b in copies
            ]
            for a in copies
        ]
    )
    scale = [
        float(full.emitted_power[c.name][0]) / cross[i, i] for i, c in enumerate(copies)
    ]
    # one constant converts the pairing to watts: omega / 2 up to the sign
    # convention, equal on every diagonal entry to round-off
    np.testing.assert_allclose(scale, scale[0], rtol=1e-12)
    return scale[0] * weight**2 * cross.sum()


@pytest.mark.parametrize("key", list(CASES))
def test_emitted_power_of_a_dipole_on_the_planes_is_the_symmetric_split(splits, key):
    _, result, copies, weight, full, _, _ = splits[key]
    want = _reference_power(full, copies, weight)
    got = float(np.asarray(result.emitted_power["d"])[0])
    assert want > 0.0
    np.testing.assert_allclose(got, want, rtol=SPLIT_RTOL)


def test_purcell_factor_of_a_dipole_on_the_planes_is_the_symmetric_splits(splits):
    from gfem._purcell import bulk_power

    cut, result, copies, weight, full, _, dipole = splits["axis"]
    want = _reference_power(full, copies, weight) / float(
        bulk_power(dipole, 2 * np.pi * BOX_F)
    )
    got = float(np.asarray(gfem.purcell_factor(result, "d", model=cut))[0])
    np.testing.assert_allclose(got, want, rtol=SPLIT_RTOL)


@pytest.mark.parametrize("key", list(CASES))
def test_far_field_of_a_dipole_on_the_planes_is_the_symmetric_splits(splits, key):
    cut, result, copies, weight, full, full_model, _ = splits[key]
    want = weight * sum(
        _amplitude(_fields(full, full_model, c.name, THETA, PHI)) for c in copies
    )
    got = _amplitude(_fields(result, cut, "d", THETA, PHI))
    assert np.abs(want).max() > 0.0
    np.testing.assert_allclose(
        got, want, rtol=SPLIT_RTOL, atol=SPLIT_RTOL * np.abs(want).max()
    )


# --- a plane away from the origin ------------------------------------------------

#: The plane's position, um: a multiple of the cell size, so the box stays on its
#: grid.
OFFSET = 0.4


def test_far_field_of_a_cut_box_with_a_plane_off_the_origin_is_the_full_boxs(
    tmp_path,
):
    # the far field is referred to the origin, so the image of the test field
    # across x = OFFSET carries the phase of the 2 * OFFSET shift; a cut box
    # whose plane is at 0 cannot tell
    x0 = OFFSET * 1e-6
    plane = (gfem.SymmetryPlane("x", "PMC", position=x0),)
    on = gfem.ElectricDipole("on", position=(x0, 0.0, Z), moment=(0.0, 0.0, 1e-15))
    # off the plane (meshed side x <= x0) with every moment component, and its
    # image: a PMC plane keeps the tangential (y, z) moment and flips x
    p = np.array([0.4e-15, 0.7e-15, 1.1e-15])
    r = np.array([x0 - 0.27e-6, -0.13e-6, 0.71e-6])
    gen = gfem.ElectricDipole("gen", position=tuple(r), moment=tuple(p))
    image = gfem.ElectricDipole(
        "image",
        position=(2 * x0 - r[0], r[1], r[2]),
        moment=(-p[0], p[1], p[2]),
    )
    full_model = radiation_box_model(
        radiation_box_mesh(tmp_path / "full.msh", shift_x=OFFSET)
    )
    cut_model = radiation_box_model(
        radiation_box_mesh(tmp_path / "cut.msh", half_x=True, shift_x=OFFSET), plane
    )
    full = _solve(full_model, [on, gen, image])
    cut = _solve(cut_model, [on, gen])
    for name, partners in (("on", ("on",)), ("gen", ("gen", "image"))):
        want = sum(
            _amplitude(_fields(full, full_model, other, THETA, PHI))
            for other in partners
        )
        got = _amplitude(_fields(cut, cut_model, name, THETA, PHI))
        # the bound of the planes at the origin (module docstring); measured
        # 1.3e-15 of the largest amplitude
        _compare(got, want)
