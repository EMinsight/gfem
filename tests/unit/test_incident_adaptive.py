r"""Incident fields on the adaptive sweep, against the uniform sweep on the same grid.

A lossy dielectric cube in an air box wrapped in a perfectly matched layer,
with a 50 ohm lumped port on the cube's +x face
(`free_space_cases.scatterer_box`, first-order elements: the checks are
identities of the formulation, not of the discretization), driven by two
plane waves and an electric dipole beside the excited port.

Error bounds, derived (not tuned). Let :math:`\tau` be ``adaptive_tolerance``
and ``tolerance`` :math:`\le 0.1\tau`, so the load's truncation
:math:`\epsilon = 0.1\,` ``tolerance`` is a hundredth of :math:`\tau`. The
sweep certifies :math:`\tau` at its last samples only; between samples the
rational interpolation's error measured on a resonant case was about
:math:`50\tau`, so the kept total field is held to :math:`10^2\tau`
(relative, per grid frequency). Scattering is quadratic in
:math:`e_s = u - \chi\Pi w` and :math:`u` carries the error, so its relative
error is at most :math:`2\,\delta_u\,\rho` to first order, with
:math:`\rho = \|u\|/\|e_s\|` from the uniform fields (Cauchy-Schwarz on the
flux form): the bound is :math:`2\cdot10^2\tau\rho`. The port waves of an
incident column are linear in :math:`e_s`, and are held to the same bound
against their largest value. Absorption is held against extinction.
"""

import free_space_cases as fs
import numpy as np
import pml_cases as pc
import pytest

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
            rho = np.linalg.norm(_coefficients(uniform, f, name)) / np.linalg.norm(
                scattered
            )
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
    rho = max(
        np.linalg.norm(_coefficients(uniform, f, name))
        / np.linalg.norm(_coefficients(uniform, f, name, "scattered"))
        for f in GRID
        for name in ("w", "v")
    )
    # the feed port sits inside the cube, where the incident field is of order
    # one: reading the total field instead of the scattered one is off by that
    # (the wave of the incident column, order one against the bound)
    assert np.abs(want[:, :, :2]).max() > 0
    assert np.abs(got - want).max() <= 2 * FIELD_BOUND * rho * np.abs(want).max()


def test_the_cross_sections_follow_the_uniform_sweep(bare):
    model, uniform, adaptive = bare
    for name in ("w", "v"):
        got = gfem.cross_sections(adaptive, name, model=model)
        want = gfem.cross_sections(uniform, name, model=model)
        rho = np.array(
            [
                np.linalg.norm(_coefficients(uniform, f, name))
                / np.linalg.norm(_coefficients(uniform, f, name, "scattered"))
                for f in GRID
            ]
        )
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
        rho = np.linalg.norm(_coefficients(uniform, f, "w")) / np.linalg.norm(
            _coefficients(uniform, f, "w", "scattered")
        )
        # a flux is quadratic in the field: twice the field's relative error
        assert abs(got - want) <= 2 * FIELD_BOUND * rho * abs(scale), part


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
