"""A Floquet face in front of a layered exterior, against closed forms and meshes.

T3: a flat cell whose bottom face looks into a stack of films ending in a
half-space medium, against the Airy form `periodic_cases.airy` with the last
thickness 0 (the port of the half-space medium sits on its interface): a
lossless film, a lossy film, Brewster incidence, total internal reflection and
frustrated total internal reflection, the face layer's rest `t0` zero and
positive, excited from either side. T4 meshes the exterior and compares.

Each discretization tolerance is 10 times the error measured on the lossless
baseline: the same cell and order with no stack, against its own closed form.
"""

import math

import numpy as np
import periodic_cases as pc
import pytest

import gfem

F = pc.F1_FREQUENCY
UM = pc.UM
OPTIONS = gfem.SolverOptions(order=3)
#: The two layers of the cell, um, three cells each (h about lambda / 3 at eps 1;
#: the fields are plane waves, so the cell resolves them to the baseline error).
D_LO, H_HI = 0.3, 0.3
CELLS = 3
LATERAL_CELLS = 2
POLARIZATIONS = ("TE", "TM")


def _cell(directory):
    layers = [("lo", D_LO, CELLS), ("hi", H_HI, CELLS)]
    return pc.flat_cell_mesh(directory, layers, LATERAL_CELLS)


def _model(mesh, face_eps, background=None):
    face = gfem.Material(eps_r=face_eps)
    return gfem.Model(
        mesh,
        materials={"lo": face, "hi": face},
        boundaries=[
            gfem.Periodic(("x_min", "x_max")),
            gfem.Periodic(("y_min", "y_max")),
        ],
        ports=[],
        background=background,
    )


def _stack(face_eps, films, half_space, t0):
    """The background beyond the bottom face, from the half-space medium up.

    ``films`` lists ``(eps_r, tan_delta, thickness um)`` from the face
    outward; the face layer continues ``t0`` um below the face.
    """
    materials = [gfem.Material(eps_r=half_space)]
    materials += [gfem.Material(eps_r=e, tan_delta=td) for e, td, _ in films[::-1]]
    materials += [gfem.Material(eps_r=face_eps)]
    lengths = [t0] + [t for _, _, t in films]
    planes = -np.cumsum(lengths)[::-1] * UM
    return gfem.Background(materials, interfaces=planes)


def _declare(model, theta):
    k = model.bloch_wave_vector("z_max", F, theta=math.radians(theta))
    ports = [
        port
        for surface in ("z_max", "z_min")
        for port in gfem.diffraction.floquet_ports(
            model, surface, F, wave_vector=k, options=OPTIONS
        )
    ]
    return model.replace(ports=ports), k


def _solve(model, k, pol):
    excite = [f"{surface} (0, 0) {pol}" for surface in ("z_max", "z_min")]
    problem = gfem.Driven(frequency=F, wave_vector=k, excite=excite)
    return gfem.solve(model, problem, options=OPTIONS).s


def _closed(face_eps, films, half_space, t0, kt, pol):
    """``(S11, S21, S22, S12)`` of the cell, from the top and from the bottom."""
    stack = [(face_eps, (D_LO + H_HI + t0) * UM)]
    stack += [(complex(e, -e * td) if td else e, t * UM) for e, td, t in films]
    # `airy` takes the principal root, e^{-i kz z} growing into an evanescent
    # half-space medium; a loss of 1e-12 (a relative 1e-12 perturbation of the
    # root) selects the decaying branch there
    k0 = 2 * math.pi * F / pc.C0
    evanescent = k0**2 * half_space < kt**2
    stack += [(complex(half_space, -1e-12) if evanescent else half_space, 0.0)]
    s11, s21 = pc.airy(F, kt, stack, pol)
    s22, s12 = pc.airy(F, kt, stack[::-1], pol)
    return s11, s21, s22, s12


@pytest.fixture(scope="module")
def mesh(tmp_path_factory):
    return _cell(tmp_path_factory.mktemp("layered"))


def _entries(s, pol):
    top, bottom = f"z_max (0, 0) {pol}", f"z_min (0, 0) {pol}"
    return {
        "s11": s[top, top][0],
        "s21": s[bottom, top][0],
        "s22": s[bottom, bottom][0],
        "s12": s[top, bottom][0],
    }


# --- T3: closed forms ---------------------------------------------------------

#: (face eps, films (eps, tan delta, um) from the face outward, half-space eps,
#: t0 um, theta degrees). TIR (face 2.25 over a gap of air at 50 degrees, the
#: critical angle being 41.8) has no order propagating in the half-space
#: medium: its port below carries no power, and S11 alone is read.
BREWSTER = math.degrees(math.atan(1.5))
CASES = {
    "film": (1.0, [(4.0, 0.0, 0.15)], 2.25, 0.2, 30.0),
    "face layer reaching the film": (1.0, [(4.0, 0.0, 0.15)], 2.25, 0.0, 30.0),
    "lossy film": (1.0, [(4.0, 0.1, 0.15)], 2.25, 0.2, 30.0),
    "brewster": (1.0, [(2.25, 0.0, 0.1)], 2.25, 0.1, BREWSTER),
    "tir": (2.25, [(1.0, 0.0, 0.1)], 1.0, 0.2, 50.0),
    "frustrated tir": (2.25, [(1.0, 0.0, 0.1)], 2.25, 0.2, 50.0),
}
#: |S - closed form| of the lossless baseline (the same cell with no stack: the
#: face medium on both sides, S11 = 0), the largest entry over TE and TM, and
#: ten times it rounded up to one digit. Measured: 1.6e-6 at 30 degrees in air,
#: 2.7e-6 at Brewster in air, 4.2e-5 at 50 degrees in eps 2.25 (the shorter
#: wavelength), all in S12, the entry that crosses the cell and the port gap.
DISCRETIZATION = {
    (1.0, 30.0): 2e-5,
    (1.0, BREWSTER): 3e-5,
    (2.25, 50.0): 5e-4,
}


def _tolerance(face_eps, theta):
    return DISCRETIZATION[(face_eps, theta)]


@pytest.fixture(scope="module")
def solved(mesh):
    """``solved(case, pol)``: (S entries, closed forms, tolerance), each solved once."""
    cache = {}

    def get(name, pol):
        face_eps, films, half_space, t0, theta = CASES[name]
        key = (name, pol)
        if key not in cache:
            model = _model(mesh, face_eps, _stack(face_eps, films, half_space, t0))
            model, k = _declare(model, theta)
            kt = float(np.linalg.norm(k))
            closed = _closed(face_eps, films, half_space, t0, kt, pol)
            if name == "tir":
                excite = [f"z_max (0, 0) {pol}"]
                problem = gfem.Driven(frequency=F, wave_vector=k, excite=excite)
                s = gfem.solve(model, problem, options=OPTIONS).s
                top = f"z_max (0, 0) {pol}"
                entries = {"s11": s[top, top][0]}
            else:
                entries = _entries(_solve(model, k, pol), pol)
            tol = _tolerance(face_eps, theta)
            cache[key] = (model, entries, dict(zip(entries, closed)), tol)
        return cache[key]

    return get


@pytest.mark.parametrize("pol", POLARIZATIONS)
@pytest.mark.parametrize("name", list(CASES))
def test_the_cell_matches_the_airy_form_of_its_stack(solved, name, pol):
    _, entries, closed, tol = solved(name, pol)
    for entry, value in entries.items():
        assert abs(complex(value) - closed[entry]) <= tol, entry


def test_brewster_incidence_through_a_film_of_the_half_space_medium_does_not_reflect(
    solved,
):
    _, entries, _, tol = solved("brewster", "TM")
    assert abs(complex(entries["s11"])) <= tol
    assert abs(complex(entries["s21"])) == pytest.approx(1.0, abs=tol)


def test_total_internal_reflection_reflects_everything_and_the_order_below_is_evanescent(
    solved,
):
    model, entries, _, tol = solved("tir", "TE")
    # the order is guided by the face layer: a modelled order, so a port
    below = [p.name for p in model.ports if p.name.startswith("z_min")]
    assert below == ["z_min (0, 0) TE", "z_min (0, 0) TM"]
    assert abs(complex(entries["s11"])) == pytest.approx(1.0, abs=tol)


def test_the_face_layer_reaching_the_film_is_the_limit_of_a_short_layer(mesh):
    """t0 = 0 and t0 = 1e-6 um give one S, to the distance's phase."""
    face_eps, films, half_space, _, theta = CASES["film"]
    out = []
    for t0 in (0.0, 1e-6):
        model = _model(mesh, face_eps, _stack(face_eps, films, half_space, t0))
        model, k = _declare(model, theta)
        out.append(_entries(_solve(model, k, "TE"), "TE"))
    # a layer of 1e-6 um moves a phase by k0 1e-6 um = 6e-6 rad at most, and
    # the discretization tolerance is the larger
    for entry in out[0]:
        assert abs(complex(out[0][entry]) - complex(out[1][entry])) <= 2e-5


# --- the exterior values cache, workers ------------------------------------------


def test_a_thickness_of_one_layer_changes_the_scattering(mesh):
    face_eps, films, half_space, t0, theta = CASES["film"]
    s = []
    for thickness in (0.15, 0.17):
        stack = _stack(face_eps, [(4.0, 0.0, thickness)], half_space, t0)
        model, k = _declare(_model(mesh, face_eps, stack), theta)
        s.append(_entries(_solve(model, k, "TE"), "TE"))
    # the closed forms of the two films differ by 0.04 or more in S11
    assert abs(complex(s[0]["s11"]) - complex(s[1]["s11"])) >= 1e-2


def test_two_frequency_workers_give_the_sequential_sweep(mesh):
    face_eps, films, half_space, t0, _ = CASES["film"]
    model = _model(mesh, face_eps, _stack(face_eps, films, half_space, t0))
    options = gfem.SolverOptions(order=2, linear_solver="direct")
    grid = (F, 1.1 * F)
    ports = [
        port
        for surface in ("z_max", "z_min")
        for port in gfem.diffraction.floquet_ports(
            model, surface, grid, options=options
        )
    ]
    model = model.replace(ports=ports)
    problem = gfem.Driven(frequency=grid, excite=["z_max (0, 0) TE"])
    one = gfem.solve(model, problem, options=options)
    two = gfem.solve(
        model,
        problem,
        options=gfem.SolverOptions(
            order=2, linear_solver="direct", frequency_workers=2
        ),
    )
    # the same factorizations of the same operators in two processes: rounding
    # only, 1e-16 times a conditioning of a few thousand
    np.testing.assert_allclose(two.s.values, one.s.values, rtol=0, atol=1e-11)
    np.testing.assert_allclose(two.s.z_ref, one.s.z_ref, rtol=1e-12)


# --- refusals ----------------------------------------------------------------


def _face(model, material=None):
    from gfem._floquet import _exterior_stack

    material = material or model.materials["lo"]
    return _exterior_stack(
        model, "z_min", "test", "lo", material, np.array([0.0, 0.0, 1.0]), np.zeros(3)
    )


def test_a_face_region_that_is_not_the_layer_it_lies_in_is_refused(mesh):
    stack = _stack(1.0, [(4.0, 0.0, 0.15)], 2.25, 0.2)
    model = _model(mesh, 1.5, stack)  # the layer the face lies in is eps 1
    with pytest.raises(ValueError, match="same gfem.Material"):
        _face(model)


def test_a_material_field_face_over_a_stack_is_refused(mesh):
    stack = _stack(1.0, [(4.0, 0.0, 0.15)], 2.25, 0.2)
    model = _model(mesh, 1.0, stack)
    with pytest.raises(NotImplementedError, match="MaterialField"):
        _face(model, gfem.MaterialField(eps_r=1.0))


def test_a_ground_plane_beyond_the_face_is_refused(mesh):
    layers = [gfem.Material(eps_r=2.25), gfem.Material(eps_r=1.0)]
    stack = gfem.Background(layers, interfaces=[-0.2 * UM], ground=-0.5 * UM)
    with pytest.raises(NotImplementedError, match="ground plane"):
        _face(_model(mesh, 1.0, stack))


def test_a_tilted_face_over_a_stack_is_refused(mesh):
    from gfem._floquet import _exterior_stack

    model = _model(mesh, 1.0, _stack(1.0, [(4.0, 0.0, 0.15)], 2.25, 0.2))
    tilted = np.array([0.5, 0.0, math.sqrt(0.75)])
    with pytest.raises(NotImplementedError, match="not normal to z"):
        _exterior_stack(
            model, "z_min", "test", "lo", model.materials["lo"], tilted, np.zeros(3)
        )


def test_a_background_with_no_layer_beyond_the_face_is_the_plain_face(mesh):
    layers = [gfem.Material(eps_r=1.0), gfem.Material(eps_r=2.25)]
    # the interface lies above the face: the face looks into the layer it lies in
    stack = gfem.Background(layers, interfaces=[(D_LO + H_HI + 0.1) * UM])
    assert _face(_model(mesh, 1.0, stack)) is None
