r"""Line and surface currents against closed forms and reciprocity.

Order 3, :math:`h = \lambda/5` in the source's medium (the dipole cases'
mesh: the emitted power converges with the discretization of the whole
domain, not of the load):

- T-line: uniform line currents of :math:`kl = 0.05, 1, 3` along :math:`z`
  and obliquely, in vacuum and in :math:`\varepsilon_r = 4`, against the
  exact radiated power of the uniform line,
  :math:`P = \eta k^2|Il|^2/(16\pi)\int_0^\pi\sin^3\theta\,
  \operatorname{sinc}^2(kl\cos\theta/2)\,\mathrm d\theta`, which at
  :math:`kl\to0` is the Hertzian dipole's :math:`\eta k^2|Il|^2/(12\pi)`;
- T-sheet: a `gfem.SurfaceCurrent` across the section of a PEC/PMC
  parallel-plate guide, absorbed at both ends by wave ports, emits
  :math:`\eta|K|^2A/4`, each end's wave carries half of it, and the field is
  :math:`-\eta K/2\,e^{-ik|z-z_0|}`; the sheet lies on a face plane of the
  mesh and off it;
- T-recip: reciprocity of a line along mesh edges and a dipole in one solve;
- the port waves read by reciprocity (``source_fields=False``) equal the
  solved columns', and the adaptive sweep's emitted power the uniform
  sweep's.

Measured values are in the comments of each case.
"""

import itertools
import math

import free_space_cases as fsc
import numpy as np
import pml_cases as pc
import pytest
import scipy.constants as const
import structured_meshes as sm
from scipy.integrate import quad

import gfem

pytestmark = pytest.mark.verification

OPTIONS = gfem.SolverOptions(order=3, linear_solver="direct")
UM = fsc.UM
C0 = const.c
MU0 = const.mu_0
ETA0 = MU0 * C0


def _box(path, *, scale=1.0):
    """The dipole box (h = 0.2 um, 0.4 um layer), every length times ``scale``."""
    return pc.box(
        path,
        sides=pc.SIDES,
        thickness=0.4,
        cells=5,
        mapping=lambda x: x * scale,
    )


def _model(mesh, material=None):
    material = material or gfem.Material()
    return gfem.Model(
        mesh,
        materials={"air": material, "pml": material},
        pml=gfem.PML("pml"),
    )


#: Gate on a line's emitted power against the exact form: T8's. Measured
#: (relative to the exact power, order 3): vacuum -6.3e-4 to -3.1e-4,
#: eps_r = 4 -3.8e-5 to +3.8e-4, whatever the length (kl = 0.05, 1, 3) and axis.
REL_LINE = 3e-2

# --- T-line -------------------------------------------------------------------------


def line_power(kl, k, eps_r=1.0, current=1.0):
    r"""The exact power of a uniform line current :math:`I` of length :math:`l`, W.

    ``kl`` is the dimensionless length, ``k`` the wavenumber in the medium.
    """
    eta = ETA0 / math.sqrt(eps_r)
    value, _ = quad(
        lambda t: math.sin(t) ** 3 * np.sinc(kl * math.cos(t) / 2 / math.pi) ** 2,
        0.0,
        math.pi,
        epsabs=0.0,
        epsrel=1e-12,
    )
    l = kl / k
    return eta * k**2 * abs(current * l) ** 2 / (16 * math.pi) * value


#: The lines' kl and axes: z, and oblique (1, 2, 2) / 3.
AXES = {"z": np.array([0.0, 0.0, 1.0]), "oblique": np.array([1.0, 2.0, 2.0]) / 3.0}
CASES = (
    ("z005", "z", 0.05),
    ("z1", "z", 1.0),
    ("z3", "z", 3.0),
    ("o1", "oblique", 1.0),
)


def _lines(scale, k_um):
    """Lines of the cases through a generic centre (um); ``k_um`` in rad/um."""
    centre = np.array([0.47, 0.53, 0.56]) * scale
    out, kls = [], {}
    for name, axis, kl in CASES:
        half = 0.5 * kl / k_um * AXES[axis]
        out.append(
            gfem.LineCurrent(
                name,
                start=(centre - half) * UM,
                end=(centre + half) * UM,
                current=1.0,
            )
        )
        kls[name] = kl
    return out, kls


@pytest.mark.parametrize("eps_r", [1.0, 4.0])
def test_t_line_a_line_current_emits_the_power_of_its_array_factor(tmp_path, eps_r):
    scale = 1.0 / math.sqrt(eps_r)  # h = lambda_n / 5
    mesh = gfem.Mesh.from_gmsh(_box(tmp_path / "box.msh", scale=scale))
    model = _model(mesh, gfem.Material(eps_r=eps_r))
    k = math.sqrt(eps_r) * 2 * math.pi * fsc.F0 / C0
    lines, kls = _lines(scale, k * UM)
    result = gfem.solve(model, gfem.Driven(fsc.F0, sources=lines), options=OPTIONS)
    for line in lines:
        got = float(result.emitted_power[line.name][0])
        exact = line_power(kls[line.name], k, eps_r)
        assert got == pytest.approx(exact, rel=REL_LINE, abs=0), line.name


# --- T-sheet ------------------------------------------------------------------------

#: The guide's section (um), length (um) and cell: TEM between the plates
#: y = 0 and y = B, perfect magnetic walls at x = 0 and x = A.
A, B, LENGTH, H = 0.3, 0.3, 2.0, 0.1
#: The sheets' planes (um): one on the grid's z plane 1.0, one off it.
PLANES = {"on": 1.0, "off": 1.037}
#: The densities (A/m), along y (normal to the plates), a phase on the second.
DENSITIES = {"on": 1.0, "off": 0.6 - 0.8j}


def _guide(path):
    edges = (
        np.linspace(0.0, A, round(A / H) + 1),
        np.linspace(0.0, B, round(B / H) + 1),
        np.linspace(0.0, LENGTH, round(LENGTH / H) + 1),
    )
    eps = 1e-9

    def surface(c):
        if abs(c[2]) < eps:
            return "end1"
        if abs(c[2] - LENGTH) < eps:
            return "end2"
        return "plate" if min(abs(c[1]), abs(c[1] - B)) < eps else ""

    mesh = sm.structured(edges, lambda _: "air", surface)
    return sm.write_msh22(path, mesh)


def _guide_model(tmp_path):
    mesh = gfem.Mesh.from_gmsh(_guide(tmp_path / "guide.msh"))
    return gfem.Model(
        mesh,
        materials={"air": gfem.Material()},
        boundaries=[gfem.PEC("plate")],
        ports=[gfem.WavePort("end1", "end1"), gfem.WavePort("end2", "end2")],
    )


def _sheets():
    return [
        gfem.SurfaceCurrent(
            name,
            corner=(0.0, 0.0, z0 * UM),
            sides=((A * UM, 0.0, 0.0), (0.0, B * UM, 0.0)),
            density=(0.0, DENSITIES[name], 0.0),
        )
        for name, z0 in PLANES.items()
    ]


def _sheet_power(density):
    """:math:`\\eta|K|^2A/4` (W)."""
    return ETA0 * abs(density) ** 2 * (A * UM) * (B * UM) / 4


@pytest.fixture(scope="module")
def guide(tmp_path_factory):
    return _guide_model(tmp_path_factory.mktemp("guide"))


def _feed():
    """A line from plate to plate: it ends on the PEC faces."""
    return gfem.LineCurrent(
        "feed",
        start=(0.11 * UM, 0.0, 0.43 * UM),
        end=(0.11 * UM, B * UM, 0.43 * UM),
        current=0.8 - 0.3j,
    )


@pytest.fixture(scope="module")
def sheet_result(guide):
    problem = gfem.Driven(fsc.F0, excite=(), sources=_sheets(), keep_fields=True)
    return gfem.solve(guide, problem, options=OPTIONS)


#: Gates of the sheet in the guide, each the measured error times 3 (order 3,
#: h = 0.1 um, 20 cells per wavelength along the guide). Measured, on the grid
#: plane / off it: the power -> 2.6e-10 / -5.0e-5; a port wave's |a|^2 against
#: the solved P/2 -> 7.8e-10 / 2.4e-9; E_y against the TEM wave 2.4e-4 / 5.7e-4, the
#: other components over the wave 1.2e-3 / 6.4e-4.
REL_SHEET_POWER = 1.5e-4
#: The waves of the ports carry the accuracy of the wave ports' modes,
#: ``SolverOptions.port_mode_tolerance`` = 1e-6, not the mesh's: the measured
#: 2.4e-9 is the eigensolver's converged value, which differs by platform.
REL_SHEET_WAVE = 1e-6
REL_SHEET_FIELD = 1.7e-3
REL_SHEET_STRAY = 3.6e-3


@pytest.mark.parametrize("name", list(PLANES))
def test_t_sheet_a_sheet_across_a_guide_launches_the_tem_wave_both_ways(
    sheet_result, name
):
    result = sheet_result
    k = 2 * math.pi * fsc.F0 / C0
    xy = np.array([[0.11, 0.13], [0.2, 0.25], [0.04, 0.29]]) * UM
    z0, density = PLANES[name] * UM, DENSITIES[name]
    power = float(result.emitted_power[name][0])
    waves = [complex(result.port_wave(p, name)[0]) for p in ("end1", "end2")]
    z = (np.array([-0.7, -0.4, 0.45, 0.8]) + PLANES[name]) * UM
    points = np.array([(x, y, zz) for zz in z for x, y in xy])
    wave = -ETA0 * density / 2 * np.exp(-1j * k * np.abs(z - z0))
    expected = np.repeat(wave, len(xy))
    field = np.asarray(result.e_field(fsc.F0, name).at(points))
    exact = ETA0 * abs(density) ** 2 * (A * UM) * (B * UM) / 4
    assert power == pytest.approx(exact, rel=REL_SHEET_POWER, abs=0)
    for w in waves:
        assert abs(w) ** 2 == pytest.approx(power / 2, rel=REL_SHEET_WAVE, abs=0)
    np.testing.assert_allclose(field[:, 1], expected, rtol=REL_SHEET_FIELD, atol=0)
    stray = np.abs(field[:, [0, 2]]).max() / np.abs(wave).max()
    assert stray <= REL_SHEET_STRAY


# --- T-recip ------------------------------------------------------------------------


def test_t_recip_a_line_along_mesh_edges_and_a_dipole_are_reciprocal(tmp_path):
    """:math:`i\\omega\\,p\\cdot E_L(r_0) = I\\int_C \\hat t\\cdot E_p\\,dl`.

    The discrete operator is complex symmetric, so the two sides are one
    number in exact arithmetic: they differ by the direct solver's round-off,
    :math:`\\kappa\\varepsilon` with :math:`\\kappa \\lesssim 10^5` at
    :math:`h = \\lambda/5`, order 3 (2e-11), and the field reads add a few
    :math:`\\varepsilon`. Gate 1e-8; measured 1.4e-14. The line integral is
    by 3 Gauss points on each of the line's grid edges, exact for the
    degree-3 tangential field along an edge.
    """
    mesh = gfem.Mesh.from_gmsh(_box(tmp_path / "box.msh"))
    model = _model(mesh)
    current = 0.8 - 0.3j
    z_edges = np.linspace(0.2, 0.8, 4) * UM
    line = gfem.LineCurrent(
        "line",
        start=(0.4 * UM, 0.6 * UM, z_edges[0]),
        end=(0.4 * UM, 0.6 * UM, z_edges[-1]),
        current=current,
    )
    r0 = np.array([0.47, 0.53, 0.56]) * UM
    moment = np.array([0.3, -0.5, 1.0]) * 1e-30
    dipole = gfem.ElectricDipole("probe", position=r0, moment=moment)
    problem = gfem.Driven(fsc.F0, sources=[line, dipole], keep_fields=True)
    result = gfem.solve(model, problem, options=OPTIONS)
    omega = 2 * math.pi * fsc.F0
    e_line = np.asarray(result.e_field(fsc.F0, "line").at(r0[None]))[0]
    left = 1j * omega * (moment @ e_line)
    xi, w = np.polynomial.legendre.leggauss(3)
    total = 0.0
    for a, b in itertools.pairwise(z_edges):
        z = (a + b) / 2 + (b - a) / 2 * xi
        points = np.stack([np.full(3, 0.4 * UM), np.full(3, 0.6 * UM), z], axis=1)
        e_probe = np.asarray(result.e_field(fsc.F0, "probe").at(points))
        total += (b - a) / 2 * np.sum(w * e_probe[:, 2])
    assert left == pytest.approx(current * total, rel=1e-8, abs=0)


# --- port waves by reciprocity, adaptive sweep -------------------------------------


def test_port_waves_by_reciprocity_equal_the_solved_columns(guide):
    """A reciprocal port wave is :math:`g_i^T A^{-1} b` with the port's own
    solve :math:`A^{-1} g_i`, the solved one :math:`g_i^T (A^{-1} b)`: the same
    number to direct-solver round-off (:math:`\\kappa\\varepsilon \\lesssim
    2\\times10^{-11}`). Gate 1e-8; measured 1e-13.
    """
    sources = [*_sheets(), _feed()]
    solved = gfem.solve(
        guide, gfem.Driven(fsc.F0, excite=(), sources=sources), options=OPTIONS
    )
    reciprocal = gfem.solve(
        guide,
        gfem.Driven(fsc.F0, excite=(), sources=sources, source_fields=False),
        options=OPTIONS,
    )
    for source in sources:
        for port in ("end1", "end2"):
            a = complex(solved.port_wave(port, source.name)[0])
            b = complex(reciprocal.port_wave(port, source.name)[0])
            assert b == pytest.approx(a, rel=1e-8, abs=0), (source.name, port)


def test_adaptive_sweep_emitted_power_equals_the_uniform_sweeps(guide):
    """Gate: ``SolverOptions.adaptive_tolerance`` (1e-3), the sweep's target."""
    sources = [*_sheets(), _feed()]
    band = tuple(np.linspace(0.8, 1.2, 17) * fsc.F0)
    options = OPTIONS
    uniform = gfem.solve(
        guide, gfem.Driven(band, excite=(), sources=sources), options=options
    )
    adaptive = gfem.solve(
        guide,
        gfem.Driven(band, excite=(), sources=sources, sweep="adaptive"),
        options=options,
    )
    for source in sources:
        a = np.asarray(uniform.emitted_power[source.name])
        b = np.asarray(adaptive.emitted_power[source.name])
        np.testing.assert_allclose(b, a, rtol=OPTIONS.adaptive_tolerance, atol=0)
