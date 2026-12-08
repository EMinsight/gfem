"""A half or quarter eigenmode model holds the full device's modes, 1 J each."""

import dataclasses

import numpy as np
import pytest
from eigen_cases import F1
from symmetry_cases import (
    line_eigen_mesh,
    line_eigen_model,
    line_eigen_planes,
)

import gfem

CASES = {"full": (False, False), "half": (True, False), "quarter": (False, True)}


@pytest.fixture(scope="module")
def solved(tmp_path_factory):
    """``{case: (model, result)}`` of the three meshes, two modes each."""
    out = {}
    for name, (half, quarter) in CASES.items():
        path = tmp_path_factory.mktemp(name) / "line.msh"
        mesh = line_eigen_mesh(path, half=half, quarter=quarter)
        model = line_eigen_model(mesh, line_eigen_planes(half=half, quarter=quarter))
        out[name] = (model, gfem.solve(model, gfem.Eigenmode(target=8e9, n_modes=2)))
    return out


def test_planes_are_found_on_the_mm_mesh(solved):
    # position is in metres on a mesh in mm: the plane faces are found (a
    # wrong unit would find none and the model would be refused)
    half, quarter = solved["half"][0], solved["quarter"][0]
    assert "symmetry_y" in half.mesh.surfaces
    assert {"symmetry_y", "symmetry_z"} <= set(quarter.mesh.surfaces)
    assert "symmetry_y" not in solved["full"][0].mesh.surfaces
    # the matching tolerance is REL_TOL times the shortest edge near the plane, 0.5 mm
    # here: 5e-10 m, far below the 1e-3 m offset a unit slip would leave


def test_omega_is_the_full_devices(solved):
    full = np.asarray(solved["full"][1].omega)
    for name, (_, result) in solved.items():
        omega = np.asarray(result.omega)
        # each against the analytic half-wave frequencies (the discrete
        # cosine, 20 cells: the tolerance of the plain line's test)
        np.testing.assert_allclose(
            result.frequency, [F1, 2 * F1], rtol=1e-5, err_msg=name
        )
        # the same discrete problem up to the unknowns of the cut: the
        # frequencies differ by the eigensolve residuals, 10 times the larger
        # reported relative error, but never by less than the round-off of a
        # few-hundred-unknown problem, kappa * eps ~ 1e3 * 2.2e-16 ~ 2e-13,
        # floored at 1e-12 (the reported errors are 4e-17 here, below eps,
        # and the measured frequencies differ by 6.5e-16)
        bound = max(
            1e-12,
            10 * max(float(np.max(np.asarray(r.error))) for _, r in solved.values()),
        )
        np.testing.assert_allclose(omega, full, rtol=bound, err_msg=name)


def test_mode_holds_one_joule_in_the_full_device(solved):
    from gfem.conventions import MODE_ENERGY

    for name, (model, result) in solved.items():
        n = len(model.symmetry_planes)
        # the integral over the meshed part alone, whatever the energy output
        # does with the planes: the field and the model read without them
        bare = model.replace(symmetry_planes=())
        for j in range(2):
            field = dataclasses.replace(result.e_field(j), _symmetry_planes=())
            meshed = sum(
                float(v) for v in gfem.electric_energy(field, model=bare).values()
            )
            # the mode's share is 2 W_e (the time average is half the 1 J
            # total, no ports or sheets here), and the images hold 2^n times
            # the meshed part's. Round-off of the sums over a few thousand
            # terms is about 1e-15; 1e-8 is the ticket's bound
            np.testing.assert_allclose(
                2 * 2**n * meshed, MODE_ENERGY, rtol=1e-8, err_msg=name
            )
        # the bulk participation is a ratio of meshed integrals: unchanged
        np.testing.assert_allclose(
            result.bulk_participation["dielectric"], [1.0, 1.0], rtol=1e-12
        )


def test_bulk_participation_is_equal(solved):
    full = np.asarray(solved["full"][1].bulk_participation["dielectric"])
    for _, result in solved.values():
        np.testing.assert_allclose(
            result.bulk_participation["dielectric"], full, rtol=1e-12
        )


def test_mode_fields_are_equal_after_aligning_the_phase(solved):
    # points in the meshed part and on the far side of both planes
    points = (
        np.array(
            [
                [2.1, 0.4, 0.2],
                [4.7, 0.3, 0.3],
                [7.3, 1.6, 0.7],  # across the y plane
                [3.3, 1.2, 0.8],  # across both
                [8.9, 0.7, 0.9],  # across z
            ]
        )
        * 1e-3
    )
    for j in range(2):
        read = {
            name: np.asarray(result.e_field(j).at(points))
            for name, (_, result) in solved.items()
        }
        full = read["full"]
        scale = np.abs(full).max()
        for name, value in read.items():
            # a mode is defined up to a phase: align at the first point's
            # largest component
            k = np.unravel_index(np.argmax(np.abs(full[0])), full[0].shape)
            phase = full[0][k] / value[0][k]
            assert abs(abs(phase) - 1) < 1e-6, name
            # the same discrete problem and eigenvector up to the eigensolve
            # residual (reported error, at most 1e-6 of the field) on a field
            # of this scale
            np.testing.assert_allclose(
                value * phase, full, atol=1e-8 * scale, rtol=0, err_msg=name
            )


def test_interface_participation_counts_the_images(solved):
    # the plates are one surface family: "bottom" of a cut line stands for
    # itself and its images (the top plate across the z plane), so the full
    # line's two plates equal the cut line's bottom
    def p(name, surfaces):
        result = solved[name][1]
        return np.asarray(
            gfem.interface_participation(
                result, surfaces, thickness=1e-9, eps_r=10.0
            ).participation
        )

    full = p("full", ("bottom", "top"))
    # same discrete energies in a different sum order: a few ulp of the
    # accumulated mesh integrals; 1e-8 is far above and below any 2^n slip
    np.testing.assert_allclose(p("half", "bottom") + p("half", "top"), full, rtol=1e-8)
    np.testing.assert_allclose(p("quarter", "bottom"), full, rtol=1e-8)
