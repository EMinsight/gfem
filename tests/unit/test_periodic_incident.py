"""Incident fields on a Bloch cell: plane waves in a stack, PML or Floquet exteriors.

The cell is F1 of ``periodic_cases`` (an eps 4 slab on an eps 2.25 substrate,
lateral period 0.4 um, lambda0 = 1 um, Floquet ports on both open faces),
meshed coarsely (3 cells per side) and solved at p = 2 unless said otherwise.
A plane wave of the background stack must repeat across the cell with the
solve's Bloch phase: the tests pin that match and its refusals, and the
scattered field against two independent references (the port-excited fields of
the same cell and a PML exterior).

Tolerances, with their derivations at each test: the round-off ones are
``gamma n eps kappa`` for direct solves of n of about 5e3 unknowns (the load is
``A w`` and the solution ``A^-1 (A w)``), the truncation ones are budgets the
mesh of F1 already carries (``F1_COARSE_TOL``).
"""

from __future__ import annotations

import dataclasses
import functools
import math
import re

import jax
import jax.numpy as jnp
import numpy as np
import periodic_cases as pc
import pytest
import structured_meshes as sm
from scipy import constants as const

import gfem
from gfem._engine.driven import driven_operator

UM = 1e-6
C0 = const.c
ETA0 = const.physical_constants["characteristic impedance of vacuum"][0]
F = pc.F1_FREQUENCY
K0 = 2 * math.pi * F / C0
D = pc.F1_D * UM
H = pc.F1_H * UM
OPTIONS = gfem.SolverOptions(order=2, threads=1, linear_solver="direct")
SUB = gfem.Material(eps_r=pc.F1_EPS_SUB)
SLAB = gfem.Material(eps_r=pc.F1_EPS_SLAB)
AIR = gfem.Material()
THETA = math.radians(40.0)
PHI = math.radians(30.0)
#: The in-plane wave vector of a wave arriving at THETA, PHI from the air.
K_OBLIQUE = tuple(
    float(c) for c in K0 * math.sin(THETA) * np.array([math.cos(PHI), math.sin(PHI), 0])
)
#: Round-off of the identity x = A^-1 (A w) on about 5e3 unknowns: gamma n eps
#: kappa with the growth and the conditioning at 1e2 each, about 1e-9 at
#: worst; the measured values are 6e-15 (p = 2) and 3e-14 (p = 3). The gate is
#: that worst case rounded up, 1e-8, still seven decades under a wrong
#: restriction (0.13 measured for a diagonal one).
ROUNDOFF_GATE = 1e-8


def _wave(theta=0.0, phi=0.0, name="w", polarization="TE"):
    """A wave arriving from the air at ``theta`` from the top face's normal."""
    return gfem.PlaneWave(
        name, theta=math.pi - theta, phi=phi, polarization=polarization
    )


def _background(kind):
    return {
        "empty": gfem.Background([SUB, SLAB, AIR], interfaces=[D, D + H]),
        "slab": gfem.Background([SUB, AIR], interfaces=[D]),
        "air": AIR,
    }[kind]


@pytest.fixture(scope="module")
def mesh(tmp_path_factory):
    return pc.f1_mesh(tmp_path_factory.mktemp("f1"), (3, 3, 3, 3))


def _model(mesh, background):
    m = pc.f1(mesh)
    return gfem.Model(
        mesh,
        materials=m.materials,
        boundaries=m.boundaries,
        ports=m.ports,
        background=_background(background),
    )


def _problem(source, k, **kwargs):
    return gfem.Driven(
        [F],
        excite=kwargs.pop("excite", ()),
        sources=[source],
        wave_vector=k,
        keep_fields=True,
        **kwargs,
    )


def _norm(field):
    return float(np.linalg.norm(np.asarray(field.coefficients)))


# --- 1. an empty cell scatters nothing ---------------------------------------------


@pytest.mark.parametrize(
    ("theta", "phi", "k"),
    [(0.0, 0.0, None), (THETA, PHI, K_OBLIQUE)],
    ids=["normal", "oblique"],
)
def test_a_wave_of_the_whole_stack_scatters_nothing_on_a_floquet_cell(
    mesh, theta, phi, k
):
    # The background is the cell's own stack, so the total field is the incident
    # one: the load is A w, the solution A^-1 (A w) = w up to round-off, the
    # port waves of the scattered field vanish to the same level.
    model = _model(mesh, "empty")
    result = gfem.solve(
        model, _problem(_wave(theta, phi), k, excite=("R_TE",)), options=OPTIONS
    )
    total = result.e_field(F, "w")
    scattered = result.e_field(F, "w", part="scattered")
    assert _norm(scattered) <= ROUNDOFF_GATE * _norm(total)
    # the incident port power |E|^2 A / (2 eta0), the scale of a port wave
    scale = math.sqrt(pc.F1_A * pc.F1_A * UM * UM / (2 * ETA0))
    for port in ("R_TE", "R_TM", "T_TE", "T_TM"):
        assert abs(complex(np.asarray(result.port_wave(port, "w"))[0])) <= (
            ROUNDOFF_GATE * scale
        )


# --- 2. the restriction to the Bloch space -----------------------------------------


@pytest.mark.parametrize("k", [None, K_OBLIQUE], ids=["gamma", "bloch"])
def test_the_restriction_is_a_left_inverse_of_the_expansion(mesh, k):
    # P^H P is block diagonal with blocks of at most 2 x 2 (diagonal 1 to 4):
    # the least-squares left inverse has cond <= 4 and R P - I is round-off of a
    # solve of such a block, 1e-13 with margin over the exact 0 measured.
    model = _model(mesh, "slab")
    op = driven_operator(model, 2, wave_vector=k)
    expansion = op.expansion
    assert expansion is not None
    p = expansion.matrix
    rng = np.random.default_rng(3)
    x = rng.standard_normal(p.shape[1]) + 1j * rng.standard_normal(p.shape[1])
    back = expansion.restrict(p @ x[:, None])[:, 0]
    assert np.abs(back - x).max() <= 1e-13 * np.abs(x).max()
    # the diagonal of P^H P is not one: a row-selecting restriction is wrong
    gram = (p.conj().T @ p).tocsr()
    assert gram.diagonal().real.max() > 1.5


# --- 3. the slab as a scatterer against the port-excited fields --------------------


def _points():
    zs = np.linspace(0.02, 0.78, 9) * UM
    return np.stack([np.full_like(zs, 0.13 * UM), np.full_like(zs, 0.21 * UM), zs], 1)


@pytest.mark.parametrize(
    ("theta", "phi", "k"),
    [(0.0, 0.0, None), (THETA, PHI, K_OBLIQUE)],
    ids=["normal", "oblique"],
)
def test_a_slab_scatterer_in_a_stack_follows_the_port_excited_fields(
    mesh, theta, phi, k
):
    # The total field of the plane wave in the [sub | air] stack beside the slab
    # is a combination of the cell's port-excited fields (the wave of the
    # stack's reading in the Floquet orders): u = V alpha, alpha by least
    # squares. Both sides are one discretization of one field, and the
    # difference is the p = 2 truncation F1 carries (1.5e-3 measured at 40
    # degrees, 1.6e-3 at normal incidence), gated at F1_COARSE_TOL = 2e-2.
    model = _model(mesh, "slab")
    problem = _problem(_wave(theta, phi), k, excite=("R_TE", "R_TM"))
    r = gfem.solve(model, problem, options=OPTIONS)
    u = np.asarray(r.e_field(F, "w").coefficients)
    v = np.stack(
        [np.asarray(r.e_field(F, q).coefficients) for q in ("R_TE", "R_TM")], 1
    )
    alpha = np.linalg.lstsq(v, u, rcond=None)[0]
    pts = _points()
    eu = np.asarray(r.e_field(F, "w").at(pts))
    ev = sum(
        a * np.asarray(r.e_field(F, q).at(pts))
        for a, q in zip(alpha, ("R_TE", "R_TM"), strict=True)
    )
    assert np.abs(eu - ev).max() <= pc.F1_COARSE_TOL * np.abs(eu).max()
    # a TE wave stays TE: its TM content is the cross-polarised leak of the
    # truncation, at most the same budget
    assert abs(alpha[1]) <= pc.F1_COARSE_TOL * abs(alpha[0])


# --- 4. a PML exterior against a Floquet one ---------------------------------------


def test_a_pml_exterior_agrees_with_a_floquet_one_at_p3(tmp_path):
    # The same slab as a scatterer between PML layers (periodic in x and y)
    # and between Floquet ports. The gap is truncation of two discretizations
    # (1.6e-2 at p = 2, 1.4e-3 at p = 3 measured at 40 degrees, a drop of 11 for
    # one order), gated at 1e-2 at p = 3.
    d, h = pc.F1_D, pc.F1_H
    lat = np.linspace(0, pc.F1_A, 4)
    layer = 0.5
    z = np.concatenate(
        [
            np.linspace(-layer, 0, 4),
            np.linspace(0, d, 4)[1:],
            np.linspace(d, d + h, 4)[1:],
            np.linspace(d + h, 2 * d + h, 4)[1:],
            np.linspace(2 * d + h, 2 * d + h + layer, 4)[1:],
        ]
    )

    def volume(c):
        if c[2] < 0:
            return "pml_bot"
        if c[2] > 2 * d + h:
            return "pml_top"
        return "sub" if c[2] < d else ("slab" if c[2] < d + h else "air")

    pml_mesh = gfem.Mesh.from_gmsh(
        sm.write_msh22(
            tmp_path / "c.msh", sm.periodic_cell((lat, lat, z), volume, paired="xy")
        ),
        length_unit="um",
    )
    periodic = [gfem.Periodic(("x_min", "x_max")), gfem.Periodic(("y_min", "y_max"))]
    background = _background("slab")
    pml_model = gfem.Model(
        pml_mesh,
        materials={
            "pml_bot": SUB,
            "sub": SUB,
            "slab": SLAB,
            "air": AIR,
            "pml_top": AIR,
        },
        boundaries=periodic,
        pml=gfem.PML(("pml_bot", "pml_top")),
        background=background,
    )
    floquet_model = _model(pc.f1_mesh(tmp_path, (3, 3, 3, 3)), "slab")
    options = gfem.SolverOptions(order=3, threads=1, linear_solver="direct")
    wave = _wave(THETA, PHI)
    pts = _points()
    fields = {}
    for name, model in (("pml", pml_model), ("floquet", floquet_model)):
        r = gfem.solve(model, _problem(wave, K_OBLIQUE), options=options)
        fields[name] = np.asarray(r.e_field(F, "w").at(pts))
    gap = np.abs(fields["pml"] - fields["floquet"]).max()
    assert gap <= 1e-2 * np.abs(fields["floquet"]).max()


# --- 5. an IncidentField of the plane wave's formula -------------------------------


def _oblique_field(points, frequency, theta, phi):
    """The TE plane wave arriving at ``theta``, ``phi`` in air, written out."""
    k0 = 2 * math.pi * frequency / C0
    k = k0 * np.array(
        [
            math.sin(theta) * math.cos(phi),
            math.sin(theta) * math.sin(phi),
            -math.cos(theta),
        ]
    )
    e = np.array([-math.sin(phi), math.cos(phi), 0.0])
    return np.exp(-1j * (points @ k))[:, None] * e[None, :]


def _airy_slab(mesh):
    """The slab alone in air: a homogeneous background, no scatterer on a face."""
    model = _model(mesh, "air")
    return model.replace(materials={**model.materials, "sub": AIR})


def test_an_incident_field_of_the_plane_waves_formula_gives_its_columns(mesh):
    # Two evaluations of one exponential (k.r of order 10 rad: 10 eps each)
    # differ by 1e-15 in the load; the solve carries them with its condition
    # number: measured 1.2e-14, gate 1e-12 relative (80x margin).
    model = _airy_slab(mesh)
    field = gfem.IncidentField(
        "w", functools.partial(_oblique_field, theta=THETA, phi=PHI)
    )
    a = gfem.solve(model, _problem(_wave(THETA, PHI), K_OBLIQUE), options=OPTIONS)
    b = gfem.solve(model, _problem(field, K_OBLIQUE), options=OPTIONS)
    ua = np.asarray(a.e_field(F, "w").coefficients)
    ub = np.asarray(b.e_field(F, "w").coefficients)
    assert np.abs(ua - ub).max() <= 1e-12 * np.abs(ua).max()


def test_an_incident_field_with_the_wrong_phase_is_refused_with_its_residual(mesh):
    model = _airy_slab(mesh)
    field = gfem.IncidentField(
        "i", functools.partial(_oblique_field, theta=THETA, phi=PHI + 0.01)
    )
    with pytest.raises(
        ValueError,
        match=r"incident field 'i' does not repeat across the cell's periodic pairs",
    ):
        gfem.solve(model, _problem(field, K_OBLIQUE), options=OPTIONS)


# --- 6. refusals --------------------------------------------------------------------


def test_a_gaussian_beam_on_a_periodic_cell_is_refused_by_name(mesh):
    beam = gfem.GaussianBeam("g", waist=0.7 * UM, theta=math.pi, polarization="TE")
    with pytest.raises(
        NotImplementedError,
        match=r"GaussianBeam 'g' on a model with periodic pairs: a beam does not",
    ):
        gfem.solve(_model(mesh, "air"), _problem(beam, None), options=OPTIONS)


@pytest.mark.parametrize(
    "beam",
    [
        gfem.LaguerreGaussianBeam(
            "g", waist=0.7 * UM, theta=math.pi, charge=1, polarization="RCP"
        ),
        gfem.BesselBeam("g", cone_angle=0.3, theta=math.pi, polarization="TE"),
    ],
    ids=["laguerre", "bessel"],
)
def test_the_other_beams_are_refused_by_name_too(mesh, beam):
    with pytest.raises(NotImplementedError, match=type(beam).__name__):
        gfem.solve(_model(mesh, "air"), _problem(beam, None), options=OPTIONS)


def test_an_oblique_wave_with_no_wave_vector_is_refused_with_the_vector(mesh):
    model = _model(mesh, "slab")
    with pytest.raises(ValueError, match="different array") as info:
        gfem.solve(model, _problem(_wave(THETA, PHI), None), options=OPTIONS)
    text = str(info.value)
    assert "repeats across the cell with the Bloch wave vector" in text
    written = re.search(r"wave_vector=\(([^)]*)\)", text)
    assert written is not None
    got = np.array([float(c) for c in written.group(1).split(",")])
    want = np.asarray(model.bloch_wave_vector("z_max", F, theta=THETA, phi=PHI))
    # printed with repr (17 digits) and computed in two orders of the same
    # sin/cos/products: a few eps relative, 1e-12 with margin
    assert np.abs(got - want).max() <= 1e-12 * np.abs(want).max()


def test_a_wave_vector_off_by_a_reciprocal_lattice_vector_is_accepted(mesh):
    # exp(-i k.a) repeats with period 2 pi / a: the Driven's vector may differ
    # from the wave's by 2 pi / a along a pair's translation (the field lives
    # on the same Bloch space), so no refusal is raised before the solve.
    from gfem import problems

    shifted = (K_OBLIQUE[0] + 2 * math.pi / (pc.F1_A * UM), K_OBLIQUE[1], 0.0)
    model = _model(mesh, "slab")
    problem = _problem(_wave(THETA, PHI), shifted)
    problems._check_model_sources(problem, model)


def test_a_traced_wave_vector_is_refused_by_name(mesh):
    model = _model(mesh, "slab")

    def objective(kx):
        k = jnp.array([kx, K_OBLIQUE[1], 0.0])
        result = gfem.solve(model, _problem(_wave(THETA, PHI), k), options=OPTIONS)
        return jnp.real(result.port_wave("R_TE", "w")[0])

    with pytest.raises(gfem.NonDifferentiableError, match="cannot be traced by JAX"):
        jax.grad(objective)(K_OBLIQUE[0])


def test_a_scatterer_on_a_floquet_face_is_refused_by_name(mesh):
    # the substrate, a scatterer in an air background, owns the z_min face:
    # the scattered field would leave through it in the background's medium
    model = _model(mesh, "air")
    with pytest.raises(
        ValueError,
        match=r"incident field 'w' meets a scatterer on the Floquet surface 'z_min'",
    ):
        gfem.solve(model, _problem(_wave(), None), options=OPTIONS)


def test_a_closed_periodic_cell_names_the_missing_truncation(mesh):
    model = _model(mesh, "slab")
    closed = gfem.Model(
        model.mesh,
        materials=model.materials,
        boundaries=model.boundaries,
        background=model.background,
    )
    with pytest.raises(ValueError, match="needs a radiating truncation"):
        gfem.solve(closed, _problem(_wave(), None), options=OPTIONS)


def test_the_gradient_through_an_incident_field_on_a_periodic_cell_is_refused(mesh):
    model = _model(mesh, "slab")

    def objective(eps):
        base = gfem.MaterialField.uniform("slab", SLAB)
        field = dataclasses.replace(base, eps_r=eps)
        m = model.replace(materials={**model.materials, "slab": field})
        result = gfem.solve(m, _problem(_wave(), None), options=OPTIONS)
        return jnp.abs(result.port_wave("R_TE", "w")[0]) ** 2

    with pytest.raises(
        gfem.NonDifferentiableError,
        match=r"incident field 'w' on a periodic cell: its load is not differentiated",
    ):
        jax.grad(objective)(4.0)


def test_cross_sections_with_an_incident_field_on_a_periodic_cell_are_refused(mesh):
    model = _model(mesh, "slab")
    result = gfem.solve(model, _problem(_wave(), None), options=OPTIONS)
    with pytest.raises(NotImplementedError, match="periodic cell"):
        gfem.cross_sections(result, "w", model=model)


# --- 7. a fixed-angle sweep ---------------------------------------------------------


def test_a_fixed_angle_sweep_of_a_matched_wave_solves_each_frequency(mesh):
    # The wave's in-plane vector scales with f like the Driven's under
    # wave_vector_frequency: each frequency of the sweep is the matched solve of
    # that frequency alone. The two solves run the same operations on the same
    # operator, so they agree to the round-off of a direct solve (the empty
    # cell's gate); a wrong scaling would solve a different array at the second
    # frequency and fail the lattice check.
    model = _model(mesh, "empty")
    frequencies = [F, 1.05 * F]
    problem = gfem.Driven(
        frequencies,
        excite=(),
        sources=[_wave(THETA, PHI)],
        wave_vector=K_OBLIQUE,
        wave_vector_frequency=F,
        keep_fields=True,
    )
    result = gfem.solve(model, problem, options=OPTIONS)
    for f in frequencies:
        total = result.e_field(f, "w")
        scattered = result.e_field(f, "w", part="scattered")
        assert _norm(scattered) <= ROUNDOFF_GATE * _norm(total)


def test_a_sweep_with_a_fixed_wave_vector_refuses_the_frequency_it_does_not_match(mesh):
    # without wave_vector_frequency the Bloch vector is the same at 1.05 F, where
    # the wave's in-plane vector is 5 % larger: a phase gap of 0.05 k a with
    # k a = 4.0e6 rad/m * 0.4e-6 m = 1.6 rad, 8e-2 rad across the cell, far
    # above the 1e-9 rad of the check
    problem = gfem.Driven(
        [F, 1.05 * F],
        excite=(),
        sources=[_wave(THETA, PHI)],
        wave_vector=K_OBLIQUE,
    )
    with pytest.raises(ValueError, match="a different array"):
        gfem.solve(_model(mesh, "empty"), problem, options=OPTIONS)


# --- a lattice with a z translation ---------------------------------------------------


def _xz_cell(tmp_path, background):
    """A unit-um cell periodic along x and z, absorbing along y."""
    edges = tuple(np.linspace(0.0, 1.0, 3) for _ in range(3))
    cell = sm.periodic_cell(edges, paired="xz")
    path = sm.write_msh22(tmp_path / "xz.msh", cell)
    return gfem.Model(
        gfem.Mesh.from_gmsh(path, length_unit="um"),
        materials={"cell": gfem.Material()},
        boundaries=[
            gfem.Periodic(("x_min", "x_max")),
            gfem.Periodic(("z_min", "z_max")),
            gfem.Absorbing("y_min"),
            gfem.Absorbing("y_max"),
        ],
        background=background,
    )


@pytest.mark.filterwarnings("ignore::gfem.ObliqueAbsorberWarning")
def test_a_wave_on_a_cell_periodic_along_z_uses_its_full_vector(tmp_path):
    from gfem import problems

    f = pc.F1_FREQUENCY
    k0 = 2 * math.pi * f / C0
    theta = math.radians(60.0)
    wave = gfem.PlaneWave("w", theta=theta, phi=math.pi / 2, polarization="TE")
    model = _xz_cell(tmp_path, AIR)
    # k0 (sin t cos p, sin t sin p, cos t): the part along x and z is (0, 0, kz)
    right = (0.0, 0.0, k0 * math.cos(theta))
    problem = gfem.Driven([f], excite=(), sources=[wave], wave_vector=right)
    problems._check_model_sources(problem, model)
    gfem.solve(model, problem, options=gfem.SolverOptions(order=1, threads=1))
    # the in-plane-only vector (the old reading) is a different array: refused,
    # and the message names the vector with its z component
    wrong = gfem.Driven([f], excite=(), sources=[wave], wave_vector=(0.0, 0.0, 0.0))
    with pytest.raises(ValueError, match="different array") as info:
        problems._check_model_sources(wrong, model)
    written = re.search(r"wave_vector=\(([^)]*)\)", str(info.value))
    assert written is not None
    got = np.array([float(c) for c in written.group(1).split(",")])
    # printed with repr (17 digits) of a sin/cos product: a few eps, 1e-12 with margin
    assert np.abs(got - np.array(right)).max() <= 1e-12 * k0


def test_a_layered_background_refuses_a_lattice_translation_with_a_z_component(
    tmp_path,
):
    from gfem import problems

    stack = gfem.Background([SUB, AIR], interfaces=[0.5 * UM])
    model = _xz_cell(tmp_path, stack)
    wave = gfem.PlaneWave("w", theta=math.pi, polarization="TE")
    problem = gfem.Driven([F], excite=(), sources=[wave], wave_vector=(0.0, 0.0, 0.0))
    with pytest.raises(ValueError, match="layered background") as info:
        problems._check_model_sources(problem, model)
    assert "in-plane" in str(info.value)


# --- source_fields=False at Gamma ---------------------------------------------------


def _port_waves(result, ports, name):
    return np.array([complex(np.asarray(result.port_wave(p, name))[0]) for p in ports])


@pytest.mark.parametrize("polarization", ["TE", "TM"])
@pytest.mark.parametrize("with_dipole", [False, True], ids=["wave", "wave+dipole"])
def test_the_reciprocal_shortcut_reads_the_same_port_waves_at_gamma(
    mesh, polarization, with_dipole
):
    # At Gamma the operator is symmetric, so the port waves of a source come
    # from the ports' own solutions (source_fields=False) instead of its field
    # (True): the same numbers up to the two solves' round-off, gamma n eps
    # kappa on about 5e3 unknowns. Measured 2e-15 (wave) and 1.4e-14 (wave and
    # dipole); the gate 1e-10 is the ROUNDOFF_GATE, far under an error of the
    # shortcut itself (a missed conjugation or a wrong port weight is order 1).
    model = _model(mesh, "slab")
    ports = [p.name for p in model.ports]
    sources = [_wave(0.0, 0.3, polarization=polarization)]
    if with_dipole:
        sources.append(
            gfem.ElectricDipole(
                "d", position=np.array([0.13, 0.21, 0.5]) * UM, moment=(1e-28, 0, 0)
            )
        )
    kwargs = {"excite": (), "sources": sources}
    full = gfem.solve(model, gfem.Driven([F], **kwargs), options=OPTIONS)
    short = gfem.solve(
        model, gfem.Driven([F], source_fields=False, **kwargs), options=OPTIONS
    )
    for source in sources:
        a = _port_waves(full, ports, source.name)
        b = _port_waves(short, ports, source.name)
        assert np.abs(a).max() > 0
        assert np.abs(a - b).max() <= ROUNDOFF_GATE * np.abs(a).max()


def test_the_reciprocal_shortcut_is_refused_at_a_nonzero_bloch_vector():
    with pytest.raises(NotImplementedError, match=r"source_fields=False.*Bloch"):
        gfem.Driven(
            [F],
            excite=(),
            sources=[_wave(THETA, PHI)],
            wave_vector=K_OBLIQUE,
            source_fields=False,
        )
