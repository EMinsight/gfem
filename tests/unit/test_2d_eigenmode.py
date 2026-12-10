"""`gfem.Eigenmode` on a 2D mesh: the polarization, the fields, the 1 J/m scale.

The fixture is a 20 mm x 10 mm PEC rectangle meshed with structured triangles
(no gmsh run), solved at order 2. A 2D mode of polarization "Ez" is stored in
`e_fields` (V/m) and one of "Hz" in `h_fields` (A/m); each carries 1 J/m of
electric energy, twice the time-averaged electric energy that
`gfem.electric_energy` reads.
"""

import math

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import scipy.constants as const
from finite_differences import (
    assert_gradient_matches,
    unit_directions,
)
from rect2d import write_rect

import gfem
from gfem import _objective

A_MM, B_MM = 20.0, 10.0


#: Cutoff of the (m, n) mode of the PEC rectangle, in Hz.
def cutoff(m, n):
    return const.c / 2 * math.hypot(m / (A_MM * 1e-3), n / (B_MM * 1e-3))


F_EZ11 = cutoff(1, 1)  # first Ez mode (16.76 GHz)
F_HZ10 = cutoff(1, 0)  # first Hz mode (7.49 GHz)
F_HZ_PAIR = cutoff(2, 0)  # Hz (2, 0) and (0, 1): degenerate because a = 2 b
OPTIONS = gfem.SolverOptions(order=2)
PEC = tuple(gfem.PEC(s) for s in ("bottom", "east", "top", "west"))
#: Per polarization: a target just under the first mode.
TARGET = {"Ez": 0.95 * F_EZ11, "Hz": 0.95 * F_HZ10}
FIRST = {"Ez": F_EZ11, "Hz": F_HZ10}


@pytest.fixture(scope="module")
def mesh(tmp_path_factory):
    path = write_rect(tmp_path_factory.mktemp("rect") / "rect.msh", A_MM, B_MM, 8, 4)
    return gfem.Mesh.from_gmsh(path, length_unit="mm")


def box(mesh, boundaries=PEC, left=None, **extra):
    return gfem.Model(
        mesh,
        materials={"left": left or gfem.Material(), "right": gfem.Material()},
        boundaries=boundaries,
        **extra,
    )


@pytest.fixture(scope="module", params=["Ez", "Hz"])
def solved(request, mesh):
    pol = request.param
    problem = gfem.Eigenmode(target=TARGET[pol], n_modes=2, polarization=pol)
    model = box(mesh)
    return pol, model, gfem.solve(model, problem, options=OPTIONS)


# --- the polarization --------------------------------------------------------


def test_a_2d_eigenmode_needs_a_polarization(mesh):
    with pytest.raises(ValueError, match=r"2D mesh solves one polarization"):
        gfem.solve(box(mesh), gfem.Eigenmode(target=1e10), options=OPTIONS)


def test_a_3d_eigenmode_refuses_a_polarization(tmp_path):
    from eigen_cases import line, line_mesh

    model = line(line_mesh(tmp_path))
    problem = gfem.Eigenmode(target=8e9, polarization="Ez")
    with pytest.raises(ValueError, match=r"applies to a 2D mesh"):
        gfem.solve(model, problem)


def test_an_unknown_polarization_raises():
    with pytest.raises(ValueError, match=r"Eigenmode.polarization must be 'Ez'"):
        gfem.Eigenmode(target=1e10, polarization="TE")


# --- the result --------------------------------------------------------------


def test_ez_modes_are_e_fields_and_hz_modes_are_h_fields(solved):
    pol, _, result = solved
    assert result.polarization == pol
    mine, other = ("e", "h") if pol == "Ez" else ("h", "e")
    fields = getattr(result, f"{mine}_fields")
    assert len(fields) == 2
    assert getattr(result, f"{other}_fields") == ()
    unit = "V/m" if pol == "Ez" else "A/m"
    assert [f.unit for f in fields] == [unit, unit]
    assert fields[0].space == "h1"
    assert getattr(result, f"{mine}_field")(0) is fields[0]
    with pytest.raises(ValueError, match=rf"read result\.{mine}_field"):
        getattr(result, f"{other}_field")(0)


def test_each_mode_carries_one_joule_per_metre(solved):
    pol, model, result = solved
    fields = result.e_fields or result.h_fields
    for field in fields:
        w = gfem.electric_energy(field, model=model)
        # the time-averaged W_e is a quarter of the normalized 2 W_e = 1 J/m,
        # summed over regions; the solve's eigen tolerance and the quadrature
        # are round-off sized (1e-9 relative with margin)
        total = float(sum(jnp.asarray(v) for v in _regions(w)))
        np.testing.assert_allclose(total, 0.5, rtol=1e-9)
    # the lowest mode sits on the analytic cutoff within the order-2 error
    # of the 8 x 4 mesh (measured 5e-4 for Ez, 1.4e-5 for Hz; bound 2e-3)
    f = np.sort(np.asarray(result.frequency))
    np.testing.assert_allclose(f[0], FIRST[pol], rtol=2e-3)


def _regions(w):
    return list(w.values()) if hasattr(w, "values") else [w]


@pytest.mark.parametrize(
    "case", ["Ez_no_pec", "Hz_pec_box"], ids=["Ez_no_pec", "Hz_pec_box"]
)
def test_the_floating_constant_is_not_a_mode(mesh, case):
    # Ez with every wall natural (PMC), and Hz in a PEC box, both leave the
    # constant in the null space of the stiffness form: a target near zero
    # must return the Neumann modes, the first at f = c / (2 a)
    pol = case[:2]
    model = box(mesh, boundaries=() if pol == "Ez" else PEC)
    problem = gfem.Eigenmode(target=1e9, n_modes=3, polarization=pol)
    result = gfem.solve(model, problem, options=OPTIONS)
    f = np.sort(np.asarray(result.frequency))
    # the first Neumann mode of the rectangle, up to the order-2 error
    # (bound 2e-3, measured 1e-5)
    np.testing.assert_allclose(f[0], F_HZ10, rtol=2e-3)
    assert f[0] > 0.9 * F_HZ10


# --- gradients ----------------------------------------------------------------


@pytest.mark.parametrize("pol", ["Ez", "Hz"])
def test_omega_gradient_matches_central_differences(mesh, pol):
    n = len(mesh.elements("left"))
    problem = gfem.Eigenmode(target=TARGET[pol], n_modes=1, polarization=pol)

    def objective(eps):
        model = box(mesh, left=gfem.MaterialField(eps_r=eps))
        return gfem.solve(model, problem, options=OPTIONS).omega[0].real / 1e10

    eps = jnp.full(n, 1.5)
    directions = unit_directions(np.random.default_rng(3), (n,), 2)
    # omega is smooth in eps (relative scale 1); step 1e-2 as in the 3D
    # eigenmode checks, fourth-order truncation ~1e-8
    assert_gradient_matches(objective, eps, directions, step=1e-2)


def test_a_degenerate_pair_differentiates_only_symmetrically(mesh):
    # on the 2:1 rectangle Hz (2, 0) and (0, 1) share one frequency
    n = len(mesh.elements("left"))
    problem = gfem.Eigenmode(target=0.99 * F_HZ_PAIR, n_modes=2, polarization="Hz")

    def one(eps):
        model = box(mesh, left=gfem.MaterialField(eps_r=eps))
        return gfem.solve(model, problem, options=OPTIONS).omega[0].real

    def both(eps):
        model = box(mesh, left=gfem.MaterialField(eps_r=eps))
        return jnp.sum(gfem.solve(model, problem, options=OPTIONS).omega.real) / 1e10

    eps = jnp.ones(n)
    # the adjoint's host callback raises it; jax re-raises it wrapped in a
    # runtime error whose text carries the name (the type differs by version)
    with pytest.raises(Exception, match=r"DegenerateModeError.*degenerate cluster"):
        jax.grad(one)(eps)
    (direction,) = unit_directions(np.random.default_rng(5), (n,), 1)
    # the sum of the pair is smooth; step as for a simple mode
    assert_gradient_matches(both, eps, [direction], step=1e-2)


def test_jit_and_vmap_match_eager(mesh):
    n = len(mesh.elements("left"))
    problem = gfem.Eigenmode(target=TARGET["Ez"], n_modes=1, polarization="Ez")

    def omega(eps):
        model = box(mesh, left=gfem.MaterialField(eps_r=eps))
        return gfem.solve(model, problem, options=OPTIONS).omega[0].real

    batch = jnp.stack([jnp.full(n, 1.5), jnp.full(n, 2.0)])
    eager = np.array([float(omega(e)) for e in batch])
    # the same host solve runs in all three; ARPACK's tolerance (1e-10
    # default, relative) bounds the difference, so 1e-8 with margin
    np.testing.assert_allclose(float(jax.jit(omega)(batch[0])), eager[0], rtol=1e-8)
    np.testing.assert_allclose(np.asarray(jax.vmap(omega)(batch)), eager, rtol=1e-8)


# --- job, aligned view ----------------------------------------------------------


@pytest.mark.parametrize("pol", ["Ez", "Hz"])
def test_a_2d_eigen_job_round_trips(mesh, pol, tmp_path):
    model = box(mesh)
    problem = gfem.Eigenmode(target=TARGET[pol], n_modes=2, polarization=pol)
    job = gfem.Job.from_json(gfem.Job(model, problem).to_json(tmp_path / "job.json"))
    assert job.problem == problem
    result = job.run(out=tmp_path / "results")
    loaded = gfem.load_result(tmp_path / "results")
    assert type(loaded) is gfem.EigenmodeResult
    assert loaded.polarization == pol
    np.testing.assert_array_equal(loaded.omega, result.omega)
    mine = "e_fields" if pol == "Ez" else "h_fields"
    for a, b in zip(getattr(loaded, mine), getattr(result, mine), strict=True):
        np.testing.assert_array_equal(a.coefficients, b.coefficients)


def test_the_aligned_view_permutes_h_fields(mesh):
    problem = gfem.Eigenmode(target=TARGET["Hz"], n_modes=2, polarization="Hz")
    result = gfem.solve(box(mesh), problem, options=OPTIONS)
    view = _objective.aligned(result, {0: 1})
    np.testing.assert_array_equal(
        np.asarray(view.omega), np.asarray(result.omega)[[1, 0]]
    )
    assert view.h_fields[0] is result.h_fields[1]
    assert view.h_fields[1] is result.h_fields[0]


# --- refusals -------------------------------------------------------------------


def test_mode_field_gradients_are_refused_on_2d(mesh):
    n = len(mesh.elements("left"))
    problem = gfem.Eigenmode(target=TARGET["Ez"], n_modes=1, polarization="Ez")

    def objective(eps):
        model = box(mesh, left=gfem.MaterialField(eps_r=eps))
        result = gfem.solve(model, problem, options=OPTIONS)
        return jnp.sum(jnp.abs(result.e_fields[0].coefficients))

    with pytest.raises(gfem.NonDifferentiableError, match=r"2D mesh"):
        jax.grad(objective)(jnp.full(n, 1.5))


def test_laws_second_order_absorbing_and_symmetry_planes_are_refused(mesh):
    problem = gfem.Eigenmode(target=1e10, polarization="Ez")
    law = gfem.PermittivityLaw(
        eps_inf=1.0, terms=[gfem.Drude(plasma_frequency=2e10, damping=1e9)]
    )
    cases = {
        "law": (
            box(mesh, left=gfem.Material(eps_r=law)),
            (
                r"permittivity law on a 2D eigenmode solve in Ez.*constant eps_r.*"
                r"from_gmsh_cross_section"
            ),
        ),
        "order 2": (
            box(mesh, boundaries=(*PEC[:3], gfem.Absorbing("west", order=2))),
            r"second-order Absorbing line.*Absorbing\(\.\.\., order=1\).*Driven",
        ),
        "symmetry": (
            box(mesh, PEC[:3], symmetry_planes=gfem.SymmetryPlane("x", "PMC")),
            r"Symmetry planes on a 2D eigenmode.*symmetry_planes=\(\)",
        ),
    }
    for model, pattern in cases.values():
        with pytest.raises(NotImplementedError, match=pattern):
            gfem.solve(model, problem, options=OPTIONS)
