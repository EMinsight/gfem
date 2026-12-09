"""`gfem.optical_force` on a declared symmetry plane: the full sphere's force.

The lossy sphere of `free_space_cases` in one plane wave, solved on the whole
mirrored mesh and on its half with the plane y = 0 declared (a PEC plane for
TE, a PMC plane for TM). The reduced model reports the full sphere: the force
components along the plane doubled, the one across it exactly zero, and the
torque component along the plane's normal doubled, the tangential ones exactly
zero.
"""

import free_space_cases as fsc
import numpy as np
import pytest

import gfem

OPTIONS = gfem.SolverOptions(order=3, linear_solver="direct")

#: Same discrete problem on both sides (the half mesh is the full mesh's half,
#: assembled by the same direct factorization), so the two forces differ by the
#: round-off of the two solves and of the sums over elements: about
#: cond(A) * eps, where the direct solve on this mesh measures 1e-12 on the
#: fields. A relative 1e-8 leaves four orders above that. The torque is
#: compared against the force times the sphere radius, as a component of it
#: can be a rounding residue of a symmetric sum.
RTOL = 1e-8
ORIGIN = np.array([0.3e-6, 0.2e-6, -0.1e-6])  # off every plane, m


@pytest.fixture(scope="module")
def cases(tmp_path_factory):
    folder = tmp_path_factory.mktemp("symmetry_force")
    full_mesh, _ = fsc.sphere(folder / "full.msh", mirrored=True)
    half_mesh, _ = fsc.sphere(folder / "half.msh", half=True)
    full_model = fsc.model(full_mesh, fsc.LOSSY)
    out = {}
    for source, wall in (("te", "PEC"), ("tm", "PMC")):
        sources = tuple(s for s in fsc.SOURCES if s.name == source)
        problem = gfem.Driven(fsc.F0, sources=sources, keep_fields=True)
        half_model = fsc.model(half_mesh, fsc.LOSSY, declared=wall)
        both = {}
        for key, model in (("full", full_model), ("half", half_model)):
            result = gfem.solve(model, problem, options=OPTIONS)
            both[key] = (result.e_field(fsc.F0, source), model)
        out[source] = both
    return out


def _force(case, **kwargs):
    field, model = case
    return gfem.optical_force(field, "sphere", model=model, **kwargs)


@pytest.mark.parametrize("source", ["te", "tm"])
def test_a_declared_half_reports_the_full_force(cases, source):
    full = _force(cases[source]["full"])
    half = _force(cases[source]["half"])
    f, h = np.asarray(full.force), np.asarray(half.force)
    np.testing.assert_allclose(h[[0, 2]], f[[0, 2]], rtol=RTOL)
    assert h[1] == 0.0


@pytest.mark.parametrize("source", ["te", "tm"])
def test_a_declared_half_reports_the_full_torque(cases, source):
    full = _force(cases[source]["full"])
    half = _force(cases[source]["half"])
    f = np.asarray(full.force)
    t, u = np.asarray(full.torque), np.asarray(half.torque)
    # the normal component is the full sphere's; the full model's centroid is
    # on the plane to round-off, which moves a torque by (c - c') x F
    scale = np.linalg.norm(f) * fsc.RADIUS * fsc.UM
    np.testing.assert_allclose(u[1], t[1], rtol=0, atol=RTOL * scale)
    assert u[0] == 0.0
    assert u[2] == 0.0


@pytest.mark.parametrize("source", ["te", "tm"])
def test_an_off_plane_origin_gives_the_full_torque(cases, source):
    full = _force(cases[source]["full"], origin=ORIGIN)
    half = _force(cases[source]["half"], origin=ORIGIN)
    scale = np.linalg.norm(np.asarray(full.force)) * np.linalg.norm(ORIGIN)
    np.testing.assert_allclose(
        np.asarray(half.torque),
        np.asarray(full.torque),
        rtol=RTOL,
        atol=RTOL * scale,
    )


def test_the_default_origin_is_the_centroid_on_the_plane(cases):
    half = _force(cases["te"]["half"])
    assert float(np.asarray(half.origin)[1]) == 0.0
