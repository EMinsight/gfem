"""A half or quarter eigenmode model holds the full device's modes, 1 J each."""

import dataclasses

import numpy as np
import pytest
from eigen_cases import F1, line_roots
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
            # the meshed part's. The mode is scaled to 1 J by the same
            # quadratic form, so only summation order differs: at worst
            # N * eps / 2 for N terms, N at most 1e3 here (the full line has
            # 20 x 2 x 2 x 6 = 480 tetrahedra), so 1e3 * 1.1e-16 = 1.1e-13;
            # 1e-12 is 10 times that (measured: 1.1e-16), and a missed image
            # factor 2 is 1e12 times larger
            np.testing.assert_allclose(
                2 * 2**n * meshed, MODE_ENERGY, rtol=1e-12, err_msg=name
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


def test_interface_participation_refuses_a_surface_in_a_plane(solved):
    # a layer on the plane would be held once by the full device but 2^k times
    # by the images of the meshed part
    result = solved["half"][1]
    with pytest.raises(ValueError, match=r"symmetry_y.*PMC symmetry plane y"):
        gfem.interface_participation(result, "symmetry_y", thickness=1e-9, eps_r=10.0)
    # the plate on the plane of the quarter line is refused too (the z plane)
    with pytest.raises(ValueError, match="symmetry_z"):
        gfem.interface_participation(
            solved["quarter"][1], ("bottom", "symmetry_z"), thickness=1e-9, eps_r=10.0
        )


# --- lumped ports: R is the full port's -----------------------------------------


@pytest.fixture(scope="module")
def lumped(tmp_path_factory):
    """``{case: (model, result)}`` of the three terminated lines, 1000 ohm ends."""
    out = {}
    for name, (half, quarter) in CASES.items():
        path = tmp_path_factory.mktemp(f"lumped_{name}") / "line.msh"
        mesh = line_eigen_mesh(path, half=half, quarter=quarter, ends=True)
        planes = line_eigen_planes(half=half, quarter=quarter)
        model = line_eigen_model(mesh, planes, impedance=1000.0)
        out[name] = (model, gfem.solve(model, gfem.Eigenmode(target=8e9, n_modes=2)))
    return out


def test_lumped_sheet_is_the_full_ports(lumped):
    from gfem._engine import terms

    # the full end face is W x H = 2 x 1 mm, excited along z: width 2, length 1
    for name, (model, _) in lumped.items():
        (data,) = (d for d in terms.lumped_ports(model, 1e-3) if d.port.name == "p1")
        (element,) = data.elements
        # sizes are exact products of the mesh's coordinates: 1e-12 is far
        # above their round-off
        np.testing.assert_allclose(element.length, 1.0, rtol=1e-12, err_msg=name)
        np.testing.assert_allclose(element.width, 2.0, rtol=1e-12, err_msg=name)
        n_planes = len(model.symmetry_planes)
        # every plane cuts the one element: one full element
        assert data.count == 1, name
        assert element.spread * element.stretch == 2**n_planes, name
        np.testing.assert_allclose(
            data.per_square(element)[0], 1000.0 * 2.0 / 1.0, rtol=1e-12, err_msg=name
        )


def test_lumped_modes_are_the_full_devices(lumped):
    expected = line_roots(1000.0, [1, 2])
    full = lumped["full"][1]
    # the omega bound of the open line: the eigensolve residuals, but never
    # below kappa * eps ~ 2e-13 of a few-hundred-unknown problem, floored 1e-12
    bound = max(
        1e-12, 10 * max(float(np.max(np.asarray(r.error))) for _, r in lumped.values())
    )
    # Q = |w| / (2 Im w|): a relative error eps on w moves Im w by eps |w|, a
    # relative 2 Q eps, so Q's error is at most eps * (1 + 2 Q)
    q_full = np.asarray(full.q)
    bound_q = bound * (1 + 2 * float(q_full.max()))
    for name, (_, result) in lumped.items():
        np.testing.assert_allclose(result.omega, expected, rtol=1e-5, err_msg=name)
        np.testing.assert_allclose(result.omega, full.omega, rtol=bound, err_msg=name)
        # the discrete line's Q against the transmission line's: 1e-4 as the
        # plain line's test
        np.testing.assert_allclose(
            result.q, np.abs(expected) / (2 * expected.imag), rtol=1e-4, err_msg=name
        )
        np.testing.assert_allclose(result.q, q_full, rtol=bound_q, err_msg=name)
        # the coupling Q is a ratio of quadratic forms of the eigenvector: its
        # relative error is that of the vector (the residual, 1 / gap of the
        # modes, which are a full w apart) times the 2 Q of the imaginary part
        assert set(result.q_port) == {"p1", "p2"}
        for port in ("p1", "p2"):
            np.testing.assert_allclose(
                result.q_port[port],
                full.q_port[port],
                rtol=bound_q,
                err_msg=f"{name} {port}",
            )


def test_lumped_driven_s_and_port_voltage_are_the_full_devices(lumped):
    # the lines' S and the voltage across the p1 end (the line integral of E_z
    # on the end face's centre line, read through the unfolded field) match
    problem = gfem.Driven(frequency=[7e9, 8e9], excite="p1", keep_fields=True)
    options = gfem.SolverOptions(linear_solver="direct")
    # 20 Gauss-free midpoints along z cover the full gap, past the plane of
    # the quarter line (the unfolded field answers there)
    z = (np.arange(40) + 0.5) / 40 * 1e-3
    points = np.stack([np.full(40, 1e-5), np.full(40, 0.8e-3), z], axis=1)
    s, volts = {}, {}
    for name, (model, _) in lumped.items():
        result = gfem.solve(model, problem, options=options)
        s[name] = np.asarray(result.s.values)
        volts[name] = [
            np.mean(np.asarray(result.e_field(f).at(points))[:, 2]) * 1e-3
            for f in problem.frequency
        ]
    for name in ("half", "quarter"):
        # the same discrete problem on a cut mesh: a direct solve differs by
        # kappa * eps ~ 1e3 * 2.2e-16 ~ 2e-13, far under 1e-8
        np.testing.assert_allclose(s[name], s["full"], rtol=1e-8, atol=1e-12)
        np.testing.assert_allclose(volts[name], volts["full"], rtol=1e-8)


# --- gradients of the ratios across planes -------------------------------------


@pytest.mark.slow
def test_ratio_gradients_are_the_full_devices(tmp_path_factory):
    """A cut line's eps_r gradients of omega, q and the energy ratios are the full's.

    Capacitive ends make the energy ratios depend on the images: the port
    capacitors hold the full port's energy once, the meshed volume 2^n times.
    The derivative is in a scalar scaling the region's permittivity, whose
    gradient sums the per-element ones, so the three meshes compare.
    """
    import jax
    import jax.numpy as jnp

    options = gfem.SolverOptions(eigen_tolerance=1e-13)
    values, grads = {}, {}
    for name, (half, quarter) in CASES.items():
        path = tmp_path_factory.mktemp(f"grad_{name}") / "line.msh"
        mesh = line_eigen_mesh(path, half=half, quarter=quarter, ends=True)
        planes = line_eigen_planes(half=half, quarter=quarter)
        n = len(mesh.elements("dielectric"))

        def read(scale, mesh=mesh, planes=planes, n=n):
            model = gfem.Model(
                mesh,
                materials={
                    "dielectric": gfem.MaterialField(eps_r=scale * jnp.full(n, 4.0))
                },
                boundaries=[
                    gfem.PEC(s) for s in ("bottom", "top") if s in mesh.surfaces
                ],
                ports=[
                    gfem.LumpedPort(
                        "p1", "port1", "+z", resistance=1000.0, capacitance=2e-13
                    ),
                    gfem.LumpedPort("p2", "port2", "+z", resistance=1000.0),
                ],
                symmetry_planes=planes,
            )
            r = gfem.solve(
                model, gfem.Eigenmode(target=8e9, n_modes=2), options=options
            )
            return jnp.stack(
                [
                    jnp.real(r.omega[0]),
                    r.q[1],
                    r.bulk_participation["dielectric"][0],
                    r.q_port["p1"][0],
                    r.q_port["p2"][1],
                ]
            )

        out, vjp = jax.vjp(read, jnp.asarray(1.0))
        values[name] = np.asarray(out)
        # the gradient of each read: one backward per row
        grads[name] = np.array([float(vjp(jnp.eye(5)[i])[0]) for i in range(5)])
    # the capacitors hold part of the energy, or the images would not matter
    assert values["full"][2] < 0.9
    # omega and q have the cut problem's own gradient (it is the full one on the
    # symmetric subspace); the energy ratios need the images (without them the
    # gradients differ by 15 % to 500 %). A ratio of quadratic forms of the
    # eigenvector is as accurate as the vector: q_port's relative error is at
    # most eps (1 + 2 Q) with eps ~ 2e-13 (kappa * eps of a few-hundred-unknown
    # problem, above the reported eigen errors) and Q ~ 30, 1.2e-11; the adjoint's
    # solve adds as much. 1e-10 covers both with margin (measured 1.6e-12)
    for name in ("half", "quarter"):
        np.testing.assert_allclose(values[name], values["full"], rtol=1e-12)
        np.testing.assert_allclose(grads[name], grads["full"], rtol=1e-10, err_msg=name)
