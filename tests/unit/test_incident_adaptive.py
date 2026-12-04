r"""Incident fields on the adaptive sweep, against the uniform sweep on the same grid.

A lossy dielectric cube in an air box wrapped in a perfectly matched layer,
with a 50 ohm lumped port on the cube's +x face
(`free_space_cases.scatterer_box`, first-order elements: the checks are
identities of the formulation, not of the discretization), driven by two
plane waves and an electric dipole beside the excited port.

Error bounds. Let :math:`\tau` be ``adaptive_tolerance`` and ``tolerance``
:math:`\le 0.1\tau`, so the load's truncation :math:`\epsilon = 0.1\,`
``tolerance`` is a hundredth of :math:`\tau`. The sweep certifies :math:`\tau`
at its last samples only; between samples the rational interpolation's error
is not bounded by :math:`\tau`, and the one measured constant here is its
size on a resonant case, about :math:`50\tau`, so the kept total field is
held to :math:`10^2\tau` (relative, per grid frequency), twice that. The rest
is derived. Scattering is quadratic in :math:`e_s = u - \chi\Pi w` and
:math:`u` carries the error, so its relative error is at most
:math:`2\,\delta_u\,\rho` to first order, with :math:`\rho = \|u\|/\|e_s\|`
from the uniform fields (Cauchy-Schwarz on the flux form): the bound is
:math:`2\cdot10^2\tau\rho`. The port waves of an incident column are linear in
:math:`e_s`, and are held to the same bound against their largest value.
Absorption is held against extinction.
"""

import free_space_cases as fs
import jax
import jax.numpy as jnp
import numpy as np
import pml_cases as pc
import pytest
import scipy.constants

import gfem
from gfem._engine import incident_expansion

TAU = 1e-5
#: tolerance <= 0.1 tau: the load's truncation (a tenth of it) is 1e-2 tau.
OPTIONS = gfem.SolverOptions(
    order=1, linear_solver="direct", tolerance=1e-8, adaptive_tolerance=TAU
)
F = fs.F0 / 2
#: Nine frequencies over a 5 % band: the cube's phase spread over the band is
#: small, so the plane waves' expansion converges within the grid's nodes.
GRID = tuple(np.linspace(F, 1.05 * F, 9))
FIELD_BOUND = 1e2 * TAU
WAVE = gfem.PlaneWave("w", theta=0.4, phi=0.3, polarization="TM")
OTHER = gfem.PlaneWave("v", theta=1.0, phi=-0.5, polarization="TE")
DIPOLE = gfem.ElectricDipole(
    "d", position=fs.DIPOLE_POSITION, moment=(0.0, 1e-28, 0.3e-28)
)
#: Round-off of the same computation done twice (the exact incident part,
#: and the sum of parts): a few ulps of the largest entry, with a margin for
#: the interpolation's accumulation over some 1e4 DOFs.
ROUND_OFF = 1e-12


def _inside(c, lo, hi):
    return bool(((c > lo) & (c < hi)).all())


def _shell(c):
    """A cube "scat" in a shell of air "box", in air, in the layer."""
    if _inside(c, 0.25, 0.5):
        return "scat"
    if _inside(c, 0.25, 0.75):
        return "box"
    return "air" if _inside(c, 0, 1) else "pml"


LOSSY = gfem.Material(eps_r=fs.SCATTERER_EPS, tan_delta=0.05)
AIR = gfem.Material()


def _lossy_box(path):
    """The cube of `fs.scatterer_box`, lossy, with its 50 ohm port on "feed"."""
    mesh = gfem.Mesh.from_gmsh(fs.scatterer_box(path))
    return gfem.Model(
        mesh,
        materials={"air": AIR, "pml": AIR, "scat": LOSSY},
        ports=[gfem.LumpedPort("p1", "feed", "+z", resistance=50.0)],
        pml=gfem.PML("pml"),
        background=AIR,
    )


def _shelled_box(path):
    """The same cube in a shell of air, no port: the cross sections' mesh."""
    file = pc.box(path, pc.SIDES, thickness=0.25, cells=4, volume=_shell)
    return gfem.Model(
        gfem.Mesh.from_gmsh(file),
        materials={"air": AIR, "box": AIR, "pml": AIR, "scat": LOSSY},
        pml=gfem.PML("pml"),
        background=AIR,
    )


@pytest.fixture(scope="module")
def model(tmp_path_factory):
    return _lossy_box(tmp_path_factory.mktemp("box") / "b.msh")


@pytest.fixture(scope="module")
def bare(tmp_path_factory):
    """The box without its port: the measurements need none near their surface."""
    model = _shelled_box(tmp_path_factory.mktemp("bare") / "b.msh")
    sources = (WAVE, OTHER)
    return (
        model,
        _solve(model, "uniform", sources, excite=()),
        _solve(model, "adaptive", sources, excite=()),
    )


@pytest.fixture
def expansions(monkeypatch):
    """The expansions built by the solves of a test, in order."""
    built = []
    expand = incident_expansion.expand

    def spy(f, omegas, tail):
        built.append(expand(f, omegas, tail))
        return built[-1]

    monkeypatch.setattr(incident_expansion, "expand", spy)
    return built


def _solve(model, sweep, sources=(WAVE, OTHER, DIPOLE), excite=("p1",), grid=GRID):
    problem = gfem.Driven(
        grid, excite=excite, sources=sources, keep_fields=True, sweep=sweep
    )
    return gfem.solve(model, problem, options=OPTIONS)


@pytest.fixture(scope="module")
def solved(model):
    return _solve(model, "uniform"), _solve(model, "adaptive")


def _coefficients(result, f, name, part="total"):
    return np.asarray(result.e_field(f, name, part=part).coefficients)


def _relative(a, b):
    return float(np.linalg.norm(a - b) / np.linalg.norm(b))


def _rho(uniform, f, name):
    r""":math:`\rho = \|u\| / \|u - \chi\Pi w\|` of a source's field at ``f``."""
    return np.linalg.norm(_coefficients(uniform, f, name)) / np.linalg.norm(
        _coefficients(uniform, f, name, "scattered")
    )


def test_the_adaptive_sweep_leaves_frequencies_unsampled(solved):
    _, adaptive = solved
    assert not all(adaptive.sweep.solved)


def test_the_plane_waves_expand_within_the_grid(model, expansions):
    _solve(model, "adaptive", sources=(WAVE, OTHER))
    (series,) = expansions
    assert not series.tabulated
    assert series.nodes < len(GRID) + 1  # the nested nodes of one level, 2^3 + 1


def test_the_kept_total_fields_follow_the_uniform_sweep(solved):
    uniform, adaptive = solved
    for f in GRID:
        for name in ("w", "v", "p1", "d"):
            error = _relative(
                _coefficients(adaptive, f, name), _coefficients(uniform, f, name)
            )
            assert error <= FIELD_BOUND, (f, name)


def test_the_parts_of_an_incident_column_add_exactly(solved):
    uniform, adaptive = solved
    for f in GRID:
        for name in ("w", "v"):
            total, scattered, incident = (
                _coefficients(adaptive, f, name, part)
                for part in ("total", "scattered", "incident")
            )
            assert (
                np.abs(scattered + incident - total).max()
                <= ROUND_OFF * np.abs(total).max()
            )
            # the same source at the same frequency, rebuilt: not reduced
            want = _coefficients(uniform, f, name, "incident")
            assert np.abs(incident - want).max() <= ROUND_OFF * np.abs(want).max()


def test_the_scattered_fields_follow_the_uniform_sweep_to_the_bound_times_rho(solved):
    uniform, adaptive = solved
    for f in GRID:
        for name in ("w", "v"):
            scattered = _coefficients(uniform, f, name, "scattered")
            rho = _rho(uniform, f, name)
            error = _relative(_coefficients(adaptive, f, name, "scattered"), scattered)
            assert error <= FIELD_BOUND * rho, (f, name)


def test_s_and_the_dipole_power_follow_the_uniform_sweep(solved):
    uniform, adaptive = solved
    # S and the dipole's power are linear and quadratic functionals of the
    # port-excited and dipole columns: the field bound, against the largest
    for got, want in (
        (adaptive.s.values, uniform.s.values),
        (adaptive.emitted_power["d"], uniform.emitted_power["d"]),
    ):
        error = np.abs(np.asarray(got) - np.asarray(want)).max()
        assert error <= 2 * FIELD_BOUND * np.abs(np.asarray(want)).max()


def test_the_port_waves_of_incident_columns_read_the_scattered_field(solved):
    uniform, adaptive = solved
    got, want = np.asarray(adaptive.port_waves), np.asarray(uniform.port_waves)
    rho = max(_rho(uniform, f, name) for f in GRID for name in ("w", "v"))
    # the feed port sits inside the cube, where the incident field is of order
    # one: reading the total field instead of the scattered one is off by that
    # (the wave of the incident column, order one against the bound)
    assert np.abs(want[:, :, :2]).max() > 0
    assert np.abs(got - want).max() <= 2 * FIELD_BOUND * rho * np.abs(want).max()


@pytest.mark.slow
def test_the_cross_sections_follow_the_uniform_sweep(bare):
    model, uniform, adaptive = bare
    for name in ("w", "v"):
        got = gfem.cross_sections(adaptive, name, model=model)
        want = gfem.cross_sections(uniform, name, model=model)
        rho = np.array([_rho(uniform, f, name) for f in GRID])
        bound = 2 * FIELD_BOUND * rho
        for quantity in ("extinction", "scattering"):
            a, b = (
                np.asarray(getattr(got, quantity)),
                np.asarray(getattr(want, quantity)),
            )
            assert np.all(np.abs(a - b) <= bound * np.abs(b)), (name, quantity)
        a, b = np.asarray(got.absorption), np.asarray(want.absorption)
        assert (b > 0).all()
        assert np.all(np.abs(a - b) <= bound * np.abs(np.asarray(want.extinction)))


@pytest.mark.slow
def test_the_corrected_power_flow_reads_an_adaptive_field_as_a_uniform_one(bare):
    model, uniform, adaptive = bare
    f = GRID[4]
    for part, side in (("total", "scat"), ("scattered", "scat")):
        got = float(
            np.asarray(
                gfem.power_flow(adaptive.e_field(f, "w", part=part), side, model=model)
            )
        )
        want = float(
            np.asarray(
                gfem.power_flow(uniform.e_field(f, "w", part=part), side, model=model)
            )
        )
        scale = float(
            np.asarray(
                gfem.power_flow(
                    uniform.e_field(f, "w", part="scattered"), "scat", model=model
                )
            )
        )
        rho = _rho(uniform, f, "w")
        # a flux is quadratic in the field: twice the field's relative error
        assert abs(got - want) <= 2 * FIELD_BOUND * rho * abs(scale), part


@pytest.mark.slow
def test_the_far_field_multipoles_and_heating_follow_the_uniform_sweep(bare):
    model, uniform, adaptive = bare
    # the far field and the multipole coefficients are linear in the scattered
    # field, the dissipated power quadratic in the total one: the bound of the
    # cross sections, twice the field's times rho, holds for all
    rho = np.array([_rho(uniform, f, "w") for f in GRID])
    bound = 2 * FIELD_BOUND * rho
    angles = np.linspace(0.2, 2.8, 4)
    got = gfem.far_field(adaptive, "w", angles, 0.3, model=model)
    want = gfem.far_field(uniform, "w", angles, 0.3, model=model)
    for k in range(len(GRID)):
        for part in ("e_theta", "e_phi"):
            a, b = np.asarray(getattr(got, part))[k], np.asarray(getattr(want, part))[k]
            assert np.linalg.norm(a - b) <= bound[k] * np.linalg.norm(b), (k, part)
    got = gfem.multipoles(adaptive, "w", model=model, lmax=2)
    want = gfem.multipoles(uniform, "w", model=model, lmax=2)
    for part in ("alpha", "beta"):
        a, b = np.asarray(getattr(got, part)), np.asarray(getattr(want, part))
        for k in range(len(GRID)):
            assert np.linalg.norm(a[k] - b[k]) <= bound[k] * np.linalg.norm(b[k])
    # a frequency the sweep did not solve: the reduced model's own reading
    k = int(np.flatnonzero(~np.asarray(adaptive.sweep.solved))[0])
    got = adaptive.e_field(GRID[k], "w")
    want = uniform.e_field(GRID[k], "w")
    heat = [float(gfem.dissipated_power(f, model=model)["scat"]) for f in (got, want)]
    assert heat[1] > 0
    assert abs(heat[0] - heat[1]) <= bound[k] * heat[1]


def test_a_written_adaptive_result_rebuilds_its_parts(model, tmp_path):
    job = gfem.Job(
        model,
        gfem.Driven(
            GRID,
            excite=("p1",),
            sources=(WAVE, DIPOLE),
            keep_fields=GRID[2],
            sweep="adaptive",
        ),
        OPTIONS,
    )
    result = job.run(tmp_path / "out")
    back = gfem.load_result(tmp_path / "out")
    for part in ("total", "scattered", "incident"):
        # reading the same stored basis and coordinates, and rebuilding the
        # same source at the same frequency: the same operations
        np.testing.assert_array_equal(
            _coefficients(back, GRID[2], "w", part),
            _coefficients(result, GRID[2], "w", part),
        )
    assert back.e_field(GRID[2], "d")._incident is None


def _step(points, frequency):
    """A uniform field whose amplitude doubles above the middle of the band."""
    out = np.zeros((len(points), 3), complex)
    out[:, 1] = 1.0 if frequency < GRID[4] else 2.0
    return out


def test_a_step_in_frequency_is_tabulated_and_follows_the_uniform_sweep(
    model, expansions
):
    source = gfem.IncidentField("s", _step)
    uniform = _solve(model, "uniform", sources=source)
    adaptive = _solve(model, "adaptive", sources=source)
    (series,) = expansions
    assert series.tabulated
    # the load is exact at the grid, so the reduced model's error is the basis':
    # the same bound as for a smooth field
    for f in GRID:
        got = _coefficients(adaptive, f, "s")
        assert _relative(got, _coefficients(uniform, f, "s")) <= FIELD_BOUND, f
    assert (
        np.abs(np.asarray(adaptive.s.values) - np.asarray(uniform.s.values)).max()
        <= FIELD_BOUND
    )


# --- gradients -----------------------------------------------------------------


#: Three samples frozen on the grid, one of them the frequency read.
SAMPLES = (GRID[0], GRID[4], GRID[-1])


@pytest.fixture(scope="module")
def designed(tmp_path_factory):
    """The cube as a `MaterialField` beside its port, and its design size."""
    path = fs.scatterer_box(tmp_path_factory.mktemp("design") / "b.msh")
    model = fs.scatterer_model(path, field=True)
    return model, len(model.mesh.elements("scat"))


def _wave(model, eps, sweep, *, samples=None):
    """:math:`|b|^2` of the plane wave's port wave at the sample ``GRID[4]``."""
    problem = gfem.Driven(GRID, excite=(), sources=WAVE, sweep=sweep, samples=samples)
    moved = model.with_material("scat", gfem.MaterialField(eps_r=eps))
    result = gfem.solve(moved, problem, options=OPTIONS)
    return jnp.abs(result.port_wave("p1", "w")[4]) ** 2


def _gradients(designed):
    model, n = designed
    eps = jnp.full(n, fs.SCATTERER_EPS)
    want = jax.grad(lambda e: _wave(model, e, "uniform"))(eps)
    got = jax.grad(lambda e: _wave(model, e, "adaptive", samples=SAMPLES))(eps)
    return np.asarray(got), np.asarray(want)


def test_a_material_gradient_follows_the_uniform_sweep_at_a_sample(designed):
    got, want = _gradients(designed)
    assert np.abs(want).max() > 0
    # At a sample the basis holds the solution and the adjoint of the port
    # wave read there, so the frozen-basis gradient is the full one of the
    # system with the expanded load. The system and the readout are the
    # uniform sweep's, so the adjoint is the same and the only difference is
    # the field u the gradient is bilinear in: the load's truncation (a
    # relative tail of 0.1 `tolerance` of chi Pi w, mapped one to one onto the
    # field by the system's inverse, and onto the port's reading of the
    # scattered field u - chi Pi w by the same amount of the total u) and the
    # solve's own error (`tolerance`). The wave read is b = L^T (u - chi Pi w)
    # and the gradient 2 Re(conj(b) db/dp), with db/dp linear in u: both
    # factors carry the relative error 1.1 `tolerance` ||u|| / ||e_s|| = 1.1
    # `tolerance` rho at most, rho the ratio of the field to the scattered
    # field from the uniform solve (the feed port sits inside the cube, where
    # the incident field is of order one), so the gradient's relative error
    # is at most 2 * 1.1 `tolerance` rho.
    model, _ = designed
    lit = gfem.Driven(GRID[4], excite=(), sources=WAVE, keep_fields=True)
    rho = _rho(gfem.solve(model, lit, options=OPTIONS), GRID[4], "w")
    bound = 2 * 1.1 * OPTIONS.tolerance * rho
    assert np.abs(got - want).max() <= bound * np.abs(want).max()


# --- refusals, before anything is factored ---------------------------------------


@pytest.fixture
def unfactored(monkeypatch):
    """Fail the test when a forward starts: the refusals come first."""
    from gfem._engine import driven

    def started(*_args, **_kwargs):
        pytest.fail("the forward ran before the refusal")

    monkeypatch.setattr(driven.DrivenRule, "forward", started)


@pytest.mark.usefixtures("unfactored")
def test_node_coordinates_are_refused_beside_an_adaptive_incident_field(designed):
    model, _ = designed
    problem = gfem.Driven(
        GRID, excite=(), sources=WAVE, sweep="adaptive", samples=SAMPLES
    )
    structure = jax.tree_util.tree_structure(model.mesh)

    def objective(x):
        moved = model.replace(mesh=jax.tree_util.tree_unflatten(structure, [x]))
        result = gfem.solve(moved, problem, options=OPTIONS)
        return jnp.abs(result.port_wave("p1", "w")[4]) ** 2

    with pytest.raises(
        gfem.NonDifferentiableError,
        match=r"node coordinates are not available on an adaptive sweep with "
        r"the incident field 'w' in this version.*sweep=\"uniform\".*"
        r"jax\.lax\.stop_gradient",
    ):
        jax.grad(objective)(jnp.asarray(model.mesh.nodes))


@pytest.fixture(scope="module")
def waveguide(tmp_path_factory):
    """A line closed by a wave port, its "air" a design, driven by an incident field."""
    mesh = gfem.Mesh.from_gmsh(
        pc.slab_line(tmp_path_factory.mktemp("line") / "line.msh")
    )
    n = len(mesh.elements("slab"))
    return gfem.Model(
        mesh,
        materials={
            "air": gfem.MaterialField(eps_r=np.ones(len(mesh.elements("air")))),
            "pml": AIR,
            "slab": gfem.MaterialField(eps_r=np.ones(n)),
        },
        boundaries=[gfem.PEC("pec")],
        ports=[gfem.WavePort("p1", "port")],
        pml=gfem.PML("pml"),
        background=AIR,
    )


def _along_z(points, frequency):
    k = 2 * np.pi * frequency / scipy.constants.c
    e = np.exp(-1j * k * points[:, 2])
    return np.stack([0 * e, e, 0 * e], axis=1)


@pytest.mark.usefixtures("unfactored")
def test_a_design_at_a_wave_port_face_is_refused_beside_an_adaptive_incident_field(
    waveguide,
):
    band = tuple(np.linspace(pc.F0, 1.01 * pc.F0, 5))
    problem = gfem.Driven(
        band,
        excite=(),
        sources=gfem.IncidentField("g", _along_z),
        sweep="adaptive",
        samples=(band[0], band[-1]),
    )
    n = len(waveguide.mesh.elements("air"))

    def objective(eps):
        moved = waveguide.with_material("air", gfem.MaterialField(eps_r=eps))
        result = gfem.solve(moved, problem, options=OPTIONS)
        return jnp.abs(result.port_wave("p1", "g")[0]) ** 2

    with pytest.raises(
        gfem.NonDifferentiableError,
        match=r"design at wave port 'p1' are not available on an adaptive "
        r"sweep with the incident field 'g' in this version.*"
        r"sweep=\"uniform\".*jax\.lax\.stop_gradient",
    ):
        jax.grad(objective)(jnp.ones(n))


# --- a dispersive law in the layer ---------------------------------------------------


@pytest.fixture(scope="module")
def law_layer(model):
    """The lossy box with a Lorentz law as the layer's material, and no source.

    An incident field cannot meet such a layer: a law is always part of the
    scatterer (the incident background holds numbers only), so the layer would
    be a scatterer that the incident field enters; see the refusal below.
    """
    return model.with_material("pml", gfem.Material(eps_r=pc.lorentz_law()))


def test_a_plane_wave_is_refused_beside_a_law_in_the_layer(law_layer):
    # right: the plane wave of the air background is not a solution in a layer
    # whose medium is a law, which it reaches at the layer's face
    with pytest.raises(ValueError, match="enters the PML layer"):
        _solve(law_layer, "adaptive", sources=(WAVE,))


def test_an_adaptive_sweep_follows_the_uniform_one_with_a_law_in_the_layer(
    model, law_layer
):
    uniform = _solve(law_layer, "uniform", sources=())
    adaptive = _solve(law_layer, "adaptive", sources=())
    assert not all(adaptive.sweep.solved)
    got, want = np.asarray(adaptive.s.values), np.asarray(uniform.s.values)
    # S is linear in the port-excited column, whose field is held to
    # FIELD_BOUND (relative) at the grid frequencies, samples and between
    # them; the port functional adds at most that again, against the largest S
    assert np.abs(got - want).max() <= 2 * FIELD_BOUND * np.abs(want).max()
    # the law is felt: the same model with the layer in air differs far above
    # the bound (the stretched law piece is in the reduced operator)
    air = np.asarray(_solve(model, "uniform", sources=()).s.values)
    assert np.abs(air - want).max() > 100 * 2 * FIELD_BOUND * np.abs(want).max()
