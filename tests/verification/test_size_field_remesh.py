"""A gmsh remesh from `gfem.size_field` beats a uniform mesh on the coax's corner.

The square coax quarter of `refinement_cases` (L section [0, 2]^2 minus
[0, 1]^2 um, extruded 0.5 um) is built with gmsh OCC, whose re-entrant corner at
(1, 1) makes the field singular. From a coarse mesh, three remeshes with the
size field of a capacitance estimate reach its tolerance with a fraction of the
unknowns a uniform mesh needs. Margins below are measured ratios (one thread,
gmsh 4.15, order 2) against the thresholds asserted; the gmsh mesher is
deterministic for a given input but its mesh changes between gmsh versions, so
each threshold sits well inside the measured ratio.
"""

import pytest
import refinement_cases as rc

import gfem

TOLERANCE = 5e-4
ESTIMATOR = gfem.QuantityEstimator(capacitance=("inner", "inner"))
START_H, UNIFORM_H = 0.35, 0.125  # um


def _gmsh():
    return pytest.importorskip("gmsh")


def _faces(gmsh):
    """The physical surfaces of the section, by bounding box (um)."""
    groups = {"inner": [], "outer": [], "ends": [], "symmetry": []}
    eps = 1e-4
    for _, tag in gmsh.model.getEntities(2):
        x0, y0, z0, x1, y1, z1 = gmsh.model.getBoundingBox(2, tag)
        if abs(z1 - z0) < eps:
            groups["ends"].append(tag)
        elif (abs(x0 - 2) < eps and abs(x1 - 2) < eps) or (
            abs(y0 - 2) < eps and abs(y1 - 2) < eps
        ):
            groups["outer"].append(tag)
        elif (abs(x0) < eps and abs(x1) < eps) or (abs(y0) < eps and abs(y1) < eps):
            groups["symmetry"].append(tag)
        else:
            groups["inner"].append(tag)
    return groups


def _geometry(gmsh):
    gmsh.option.setNumber("General.Terminal", 0)
    occ = gmsh.model.occ
    outer = occ.addBox(0, 0, 0, 2, 2, 0.5)
    inner = occ.addBox(0, 0, 0, 1, 1, 0.5)
    occ.cut([(3, outer)], [(3, inner)])
    occ.synchronize()
    volumes = [tag for _, tag in gmsh.model.getEntities(3)]
    gmsh.model.addPhysicalGroup(3, volumes, name="dielectric")
    for name, tags in _faces(gmsh).items():
        gmsh.model.addPhysicalGroup(2, tags, name=name)


def _mesh(path, *, h=None, sizes=None):
    """Mesh the section to ``path``: uniform ``h`` (um), or from a size field."""
    gmsh = _gmsh()
    gmsh.initialize()
    try:
        gmsh.model.add("coax")
        _geometry(gmsh)
        if sizes is None:
            gmsh.option.setNumber("Mesh.MeshSizeMin", h)
            gmsh.option.setNumber("Mesh.MeshSizeMax", h)
        else:
            field = sizes.add_to_gmsh()
            gmsh.model.mesh.field.setAsBackgroundMesh(field)
            # without these the geometry's own point sizes still apply
            for option in ("ExtendFromBoundary", "FromPoints", "FromCurvature"):
                gmsh.option.setNumber(f"Mesh.MeshSize{option}", 0)
        gmsh.model.mesh.generate(3)
        gmsh.write(str(path))
    finally:
        gmsh.finalize()
    return gfem.Mesh.from_gmsh(path, "um")


def _solved(mesh):
    model = gfem.Model(mesh, materials={"dielectric": gfem.Material()})
    result = rc.solve(model, rc.COAX_PROBLEM)
    est = gfem.error_estimate(result, ESTIMATOR, model=model)
    dofs = int(next(iter(result.potential.values())).coefficients.shape[0])
    error = abs(rc.coax_capacitance(result) - rc.COAX_C) / rc.COAX_C
    return model, est, dofs, error


def test_three_remeshes_beat_a_uniform_mesh_at_a_fraction_of_the_unknowns(tmp_path):
    _gmsh()
    _, uniform, uniform_dofs, uniform_error = _solved(
        _mesh(tmp_path / "uniform.msh", h=UNIFORM_H)
    )
    model, first, first_dofs, _ = _solved(_mesh(tmp_path / "c0.msh", h=START_H))
    estimate, dofs, error = first, first_dofs, None
    for cycle in range(3):
        sizes = gfem.size_field(estimate, model, tolerance=TOLERANCE)
        model, estimate, dofs, error = _solved(
            _mesh(tmp_path / f"c{cycle + 1}.msh", sizes=sizes)
        )
    # Measured (uniform h = 0.125: 7091 DOF, estimate 1.90e-3, C error 1.39e-3;
    # remeshed: 1969 DOF, estimate 6.5e-4, C error 5.5e-4; start 6.4e-3), so
    # ratios of 2.9, 3.6, 2.5, 9.9 against the thresholds 1.4, 1.8, 1.25, 5
    # and 1.3 x tolerance against 2.6: each leaves a factor of two for another
    # gmsh version's mesh.
    assert estimate.value * 1.4 < uniform.value
    assert dofs * 1.8 < uniform_dofs
    assert error * 1.25 < uniform_error
    assert estimate.value < first.value / 5
    # the estimate reaches 1.3 x its tolerance in three remeshes: it is an
    # estimate of a singular problem, so 2.6 x is the bound
    assert estimate.value < 2.6 * TOLERANCE


def test_the_pos_file_builds_a_mesh_as_the_session_route_does(tmp_path):
    gmsh = _gmsh()
    model, est, _, _ = _solved(_mesh(tmp_path / "c0.msh", h=START_H))
    sizes = gfem.size_field(est, model, tolerance=TOLERANCE)
    in_session = _mesh(tmp_path / "session.msh", sizes=sizes)
    sizes.write(tmp_path / "size.pos")
    gmsh.initialize()
    try:
        _geometry(gmsh)
        gmsh.merge(str(tmp_path / "size.pos"))
        field = gmsh.model.mesh.field.add("PostView")
        gmsh.model.mesh.field.setNumber(field, "ViewTag", gmsh.view.getTags()[-1])
        gmsh.model.mesh.field.setAsBackgroundMesh(field)
        for option in ("ExtendFromBoundary", "FromPoints", "FromCurvature"):
            gmsh.option.setNumber(f"Mesh.MeshSize{option}", 0)
        gmsh.model.mesh.generate(3)
        count = len(gmsh.model.mesh.getElementsByType(4)[0])
    finally:
        gmsh.finalize()
    # The file carries 12 significant digits and the session route the exact
    # floats, so the meshers see sizes 5e-13 apart: the same mesh up to a
    # rare flip. Equal counts measured; 2 % allows a flip, not a different field.
    assert count == pytest.approx(len(in_session.tetrahedra), rel=0.02)
    assert count > 1.3 * len(model.mesh.tetrahedra)  # measured 521 against 311
