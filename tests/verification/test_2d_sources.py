r"""The sources of a 2D model against the slab they are the cross-section of.

A dielectric disk ($\varepsilon_r = 4$) in a square (`source2d_cases`), read
twice from one ``.msh``: as a 2D model and, through
`gfem.Mesh.from_gmsh_cross_section`, as a slab one element thick. The slab's
front and back plates are `gfem.PEC` for Ez (the field :math:`E_z \hat z` is
normal to them) and left natural, perfect magnetic conductors, for Hz (the
field :math:`H_z \hat z` is normal to them). Both truncate with a first-order
`gfem.Absorbing` line (face), the same continuum condition in 2D and 3D, so
the two solves differ by their discretizations only: H1 against Nedelec on
the same triangles.
"""

import functools
import math

import dipole2d_cases
import numpy as np
import pytest
import slab2d
import source2d_cases
from scipy import special
from scipy.constants import c, mu_0
from scipy.special import h2vp, hankel2, jv, jvp

import gfem

F = 2e14  # Hz: a 1.5 um wavelength, 0.75 um in the disk
K = 2 * math.pi * F / c
PHI = 0.3  # rad: the plane wave's in-plane direction
AIR = gfem.Material()
MATERIALS = {"disk": gfem.Material(eps_r=4.0), "air": AIR}
# the 2D model's order, and the slab's by polarization: Hz reads the slab's
# H_z from the curl of its E, one order of accuracy lower
ORDER_2D = 3
ORDER_SLAB = {"Ez": 3, "Hz": 4}
# the slab's solves are direct: one factorization of a few 1e5 unknowns
DIRECT = {"linear_solver": "direct"}


def _models(path, solved, ports=()):
    plane_mesh = gfem.Mesh.from_gmsh(path, length_unit="um")
    slab_mesh = gfem.Mesh.from_gmsh_cross_section(path, "um")
    plates = [gfem.PEC("front"), gfem.PEC("back")] if solved == "Ez" else []
    absorbing = gfem.Absorbing("outer", order=1)

    def build(mesh, boundaries):
        return gfem.Model(
            mesh,
            materials=MATERIALS,
            boundaries=boundaries,
            ports=[gfem.WavePort(name, name, pec_edges=("outer",)) for name in ports],
            background=AIR,
        )

    return (
        build(plane_mesh, [absorbing]),
        build(slab_mesh, [absorbing, *plates]),
        slab_mesh.section_thickness,
    )


def _solve_both(path, solved, source, *, ports=(), order_slab):
    plane, slab, thickness = _models(path, solved, ports)
    plane_result = gfem.solve(
        plane,
        gfem.Driven(
            F, excite=(), sources=source, polarization=solved, keep_fields=True
        ),
        options=gfem.SolverOptions(order=ORDER_2D, **DIRECT),
    )
    slab_result = gfem.solve(
        slab,
        gfem.Driven(F, excite=(), sources=source, keep_fields=True),
        options=gfem.SolverOptions(order=order_slab, **DIRECT),
    )
    return plane_result, slab_result, thickness


def _read_2d(result, solved, label, xy):
    field = result.e_field if solved == "Ez" else result.h_field
    return np.asarray(field(F, label).at(xy))


def _read_slab(result, solved, label, xyz):
    """The slab's E_z, or its H_z = (curl E)_z / (-i omega mu_0) in air and disk."""
    field = result.e_field(F, label)
    if solved == "Ez":
        return np.asarray(field.at(xyz))[:, 2]
    return np.asarray(field.b().at(xyz))[:, 2] / mu_0


@pytest.mark.parametrize("solved", ["Ez", "Hz"])
def test_slab_column_equals_the_2d_column(solved):
    wave = gfem.PlaneWave(
        "w",
        theta=math.pi / 2,
        phi=PHI,
        polarization="TM" if solved == "Ez" else "TE",
        amplitude=2.0,
    )
    plane_result, slab_result, h = _solve_both(
        source2d_cases.disk_in_square(),
        solved,
        wave,
        order_slab=ORDER_SLAB[solved],
    )
    rng = np.random.default_rng(3)
    xy = rng.uniform(-1.8e-6, 1.8e-6, (50, 2))  # inside the square, off its lines
    got = _read_2d(plane_result, solved, "w", xy)
    want = _read_slab(
        slab_result, solved, "w", np.column_stack([xy, np.full(50, h / 2)])
    )
    error = np.abs(got - want).max() / np.abs(got).max()
    # the two discretizations of one continuum problem on the same triangles
    # (H1 order 3 against Nedelec order 3 (Ez) or 4 (Hz)); the error is that of
    # the coarser one on a disk with straight facets, and falls with the mesh
    # size (size 0.3 um: 3e-3 Ez, 3e-2 Hz; size 0.2 um, measured here: Ez
    # 7e-4 at slab order 3, Hz 9e-4 at slab order 4). Gate 2e-3 as the S
    # parameters of the bend against its slab.
    assert error <= 2e-3


def _beam(*, te):
    r"""A narrow beam along +y as an `gfem.IncidentField`: a Gaussian spectrum of waves.

    Each in-plane wave is an exact solution (:math:`E_z` for TM,
    :math:`\hat z \times \hat k` for TE), the field is z-uniform, and with an
    amplitude :math:`e^{-x^2/(2 W_0^2)}` at the waist it is below 3e-4 of its
    peak on lines at :math:`|x| = 5` um.
    """
    sigma = 1 / (K * 1.0e-6)  # the spectrum's angular width, rad
    angles = np.linspace(-4.5 * sigma, 4.5 * sigma, 61)
    weights = np.exp(-(angles**2) / (2 * sigma**2))
    weights /= weights.sum()

    def field(points, _frequency):
        out = np.zeros((len(points), 3), complex)
        for a, weight in zip(angles, weights, strict=True):
            phi = math.pi / 2 + a
            wave = weight * np.exp(
                -1j * K * (math.cos(phi) * points[:, 0] + math.sin(phi) * points[:, 1])
            )
            if te:
                out[:, 0] += -math.sin(phi) * wave
                out[:, 1] += math.cos(phi) * wave
            else:
                out[:, 2] += -wave
        return out

    return gfem.IncidentField("b", field)


@pytest.mark.parametrize("solved", ["Ez", "Hz"])
def test_slab_port_waves_equal_the_2d_port_waves(solved):
    plane_result, slab_result, h = _solve_both(
        source2d_cases.disk_in_square(ports=True),
        solved,
        _beam(te=solved == "Hz"),
        ports=("port1", "port2"),
        order_slab=3,
    )
    # a port wave is a power wave: the slab's is the 2D one times sqrt(h)
    got = np.asarray(plane_result.port_waves) * math.sqrt(h)
    want = np.asarray(slab_result.port_waves)
    assert got.shape == want.shape == (1, 2, 1)
    error = np.abs(got - want).max() / np.abs(want).max()
    # measured at slab order 3: Ez 1e-4, Hz 1.7e-3 (1.3e-3 at slab order 4, whose
    # 7 GB the test does not pay); a wrong sign of the Hz rows would give 2
    assert error <= 2e-3


# --- line dipoles ---------------------------------------------------------------------
#
# A homogeneous disk (`dipole2d_cases`) of radius 2.4 um, 3.6 wavelengths in
# eps_r = 2.25, truncated by a second-order absorbing circle. The field of a
# line dipole is a Hankel function of kr (Hankel2 of the outgoing wave under
# exp(+i omega t)); the four rows are the four moments of one z-uniform source.

LINE_LAMBDA = 1.0e-6  # m: vacuum wavelength
LINE_F = c / LINE_LAMBDA
LINE_OMEGA = 2 * math.pi * LINE_F
LINE_RADIUS = 3.6  # um
LINE_SIZE = 0.03  # um: 22 elements per wavelength in eps_r = 2.25
LINE_AT = (0.05e-6, 0.03e-6)  # off every node of the mesh
# per row: polarization, electric (else magnetic) moment, its moment per length
# (p' in C, m' in A m), a complex in-plane one for the in-plane rows
LINE_ROWS = {
    "Ez-z": ("Ez", True, (0, 0, 1e-18)),
    "Hz-in-plane": ("Hz", True, (6e-19, 8e-19j, 0)),
    "Hz-z": ("Hz", False, (0, 0, 1e-12)),
    "Ez-in-plane": ("Ez", False, (6e-13, 8e-13j, 0)),
}
LINE_CASES = [(row, 1.0) for row in LINE_ROWS] + [
    ("Ez-z", 2.0),
    ("Ez-in-plane", 2.0),
]


def _line_dipole(row):
    polarization, electric, moment = LINE_ROWS[row]
    cls = gfem.ElectricDipole if electric else gfem.MagneticDipole
    return polarization, electric, moment, cls("d", position=LINE_AT, moment=moment)


def _line_solve(row, mu_r, *, size=LINE_SIZE, radius=LINE_RADIUS, order=2):
    polarization, _, _, dipole = _line_dipole(row)
    mesh = gfem.Mesh.from_gmsh(dipole2d_cases.disk(radius, size), length_unit="um")
    model = gfem.Model(
        mesh,
        materials={"disk": gfem.Material(eps_r=2.25, mu_r=mu_r)},
        boundaries=[gfem.Absorbing("outer", order=2)],
    )
    problem = gfem.Driven(
        LINE_F, excite=(), sources=dipole, polarization=polarization, keep_fields=True
    )
    options = gfem.SolverOptions(order=order, linear_solver="direct")
    return model, gfem.solve(model, problem, options=options)


def _line_bulk_power(row, mu_r):
    r"""The four $P'_0$ in the unbounded medium, W/m."""
    _, electric, moment, _ = _line_dipole(row)
    m = np.asarray(moment)
    along = abs(m[2]) ** 2
    plane = np.vdot(m[:2], m[:2]).real
    if electric:
        return mu_0 * mu_r * LINE_OMEGA**3 * (along / 8 + plane / 16)
    return 2.25 * mu_0 * LINE_OMEGA**3 * (along / 8 + plane / 16) / c**2


def _line_hankel_field(row, mu_r, xy):
    """The outgoing Hankel field of the dipole at points ``xy`` (m)."""
    _, _, moment, _ = _line_dipole(row)
    m = np.asarray(moment)
    k = math.sqrt(2.25 * mu_r) * LINE_OMEGA / c
    dx, dy = xy[:, 0] - LINE_AT[0], xy[:, 1] - LINE_AT[1]
    rho = np.hypot(dx, dy)
    cross = (dx * m[1] - dy * m[0]) / rho  # (rho_hat x m)_z
    h0, h1 = special.hankel2(0, k * rho), special.hankel2(1, k * rho)
    if row == "Ez-z":
        return -1j * LINE_OMEGA**2 * mu_0 * mu_r / 4 * m[2] * h0
    if row == "Hz-in-plane":
        return -LINE_OMEGA * k / 4 * h1 * cross
    if row == "Hz-z":
        return -1j * k**2 / (4 * mu_r) * m[2] * h0
    return LINE_OMEGA * k * mu_0 / 4 * h1 * cross


def _annulus(n=300):
    """Random points of lambda/2 < rho < 1.5 lambda about the dipole, m."""
    wavelength = LINE_LAMBDA / math.sqrt(2.25)
    rng = np.random.default_rng(1)
    rho = rng.uniform(wavelength / 2, 1.5 * wavelength, n)
    theta = rng.uniform(0, 2 * math.pi, n)
    return np.column_stack(
        [LINE_AT[0] + rho * np.cos(theta), LINE_AT[1] + rho * np.sin(theta)]
    )


@pytest.mark.parametrize(("row", "mu_r"), LINE_CASES)
def test_line_dipole_matches_the_hankel_field(row, mu_r):
    model, result = _line_solve(row, mu_r)
    polarization = LINE_ROWS[row][0]
    power = float(np.asarray(result.emitted_power["d"])[0])
    bulk = _line_bulk_power(row, mu_r)
    xy = _annulus()
    field = (
        result.e_field(LINE_F, "d")
        if polarization == "Ez"
        else result.h_field(LINE_F, "d")
    )
    got = np.asarray(field.at(xy)).ravel()
    want = _line_hankel_field(row, mu_r, xy)
    error = np.linalg.norm(got - want) / np.linalg.norm(want)
    factor = float(np.asarray(gfem.purcell_factor(result, "d", model=model))[0])
    # P' and F against 1: the second-order absorbing circle of a cylindrical
    # wave reflects ~1e-2 of it, with a sign that turns with the radius (a sweep
    # of R from 1.8 to 5 um gives P'/P'_0 - 1 between -2e-2 and 2e-2, no
    # decay); this radius sits at a small value of that oscillation. Measured
    # here at h = 0.03 um, order 2: |P'/P'_0 - 1| <= 5.1e-3 over the six cases
    # (the in-plane rows the largest: their gradient reading adds 2e-3 at this
    # size). A wrong sign or factor of a load is a change of order 1.
    assert power == pytest.approx(bulk, rel=1e-2)
    assert factor == pytest.approx(1.0, abs=1e-2)
    # the factor is the emitted power over this bulk power, to round-off
    assert factor == pytest.approx(power / bulk, rel=1e-12)
    # the same reflection sets the field's relative L2 error: measured at most
    # 1.1e-2 here, 1.5e-2 at R = 2.4 um as h -> 0
    assert error <= 2e-2


# the sizes of the h-refinements, per row: the z rows converge at order 2; the
# in-plane rows read the P_k gradient at a point, which at order 2 jitters with
# the mesh (changes 7e-3 then 1.4e-2 on sizes 0.16, 0.08, 0.04 um), so they
# are refined at order 3
LINE_REFINEMENTS = [
    ("Ez-z", 2, (0.12, 0.06, 0.03)),
    ("Hz-in-plane", 3, (0.2, 0.1, 0.05)),
]


@pytest.mark.parametrize(("row", "order", "sizes"), LINE_REFINEMENTS)
def test_line_dipole_power_converges(row, order, sizes):
    power = [
        float(
            np.asarray(
                _line_solve(row, 1.0, size=h, radius=2.4, order=order)[1].emitted_power[
                    "d"
                ]
            )[0]
        )
        for h in sizes
    ]
    coarse, fine = abs(power[1] - power[0]), abs(power[2] - power[1])
    # measured: the change falls by 35 (Ez z, order 2) and 23 (Hz in-plane,
    # order 3) per halving of h; 4 is the factor of a second-order scheme
    assert fine <= coarse / 4


# A closed straight guide of two line ports (a 16 um long strip of vacuum, PEC
# walls) with one propagating mode: Ez needs 2 pi / W > k > pi / W (W = 0.82 um),
# Hz (a constant mode) needs pi / W > k (W = 0.45 um). The dipole is 3.5 um
# from the first port, where the evanescent modes are 1e-9 of the guided one.
GUIDE_THICKNESS = {"Ez": 0.72, "Hz": 0.35}
GUIDE_LENGTH = 16.0  # um
GUIDE_AT = (3.5e-6, 0.03e-6)
GUIDE_CUT = 12e-6  # m: the side x < 12 um holds the dipole, the lossy region, port1
TAN = 0.05


@pytest.fixture(scope="module")
def guides(tmp_path_factory):
    directory = tmp_path_factory.mktemp("guide")
    return {
        pol: gfem.Mesh.from_gmsh(
            slab2d.write_slab(
                directory / f"{pol}.msh",
                thick=thick,
                clear=0.05,
                h_core=0.05,
                h_clad=0.05,
                length=GUIDE_LENGTH,
                n_x=int(10 * GUIDE_LENGTH),
                split_core=True,
            ),
            length_unit="um",
        )
        for pol, thick in GUIDE_THICKNESS.items()
    }


def _guide(mesh, tan):
    """Vacuum, with loss ``tan`` in the middle half (``core_mid``)."""
    lossless = gfem.Material()
    return gfem.Model(
        mesh,
        materials={
            "core_left": lossless,
            "core_mid": gfem.Material(tan_delta=tan),
            "core_right": lossless,
            "clad": lossless,
        },
        boundaries=[gfem.PEC("outer")],
        ports=[
            gfem.WavePort("p1", "port1", pec_edges=("outer",)),
            gfem.WavePort("p2", "port2", pec_edges=("outer",)),
        ],
    )


def _guide_balance(mesh, row, tan):
    """Emitted power, port powers, losses and the side's flow of a dipole in a guide."""
    polarization, electric, moment, _ = _line_dipole(row)
    cls = gfem.ElectricDipole if electric else gfem.MagneticDipole
    dipole = cls("d", position=GUIDE_AT, moment=moment)
    model = _guide(mesh, tan)
    problem = gfem.Driven(
        LINE_F, excite=(), sources=dipole, polarization=polarization, keep_fields=True
    )
    result = gfem.solve(
        model, problem, options=gfem.SolverOptions(order=2, linear_solver="direct")
    )
    field = (
        result.e_field(LINE_F, "d")
        if polarization == "Ez"
        else result.h_field(LINE_F, "d")
    )
    flow = float(
        gfem.power_flow(field, lambda cent: cent[:, 0] < GUIDE_CUT, model=model)
    )
    loss = sum(float(v) for v in gfem.dissipated_power(field, model=model).values())
    emitted = float(np.asarray(result.emitted_power["d"])[0])
    b = np.asarray(result.port_waves)[0, :, 0]
    return emitted, np.abs(b) ** 2, loss, flow, model


def _port_deficit(mesh, polarization):
    """:math:`|1 - |S_{11}|^2 - |S_{21}|^2|` of the lossless guide fed at port 1."""
    result = gfem.solve(
        _guide(mesh, 0.0),
        gfem.Driven(LINE_F, excite="p1", polarization=polarization),
        options=gfem.SolverOptions(order=2, linear_solver="direct"),
    )
    s = np.asarray(result.s.values)[0, :, 0]
    return abs(1 - np.sum(np.abs(s) ** 2))


@pytest.mark.parametrize("row", list(LINE_ROWS))
def test_line_dipole_power_balance(guides, row):
    polarization = LINE_ROWS[row][0]
    mesh = guides[polarization]
    # The emitted power is -Im(b^H x) / (2 omega mu_0) with A x = b and A complex
    # symmetric with real stiffness and mass, so Im(b^H x) = -Im(x^H A x): the
    # power the ports' Robin terms and the losses take, to the direct solve's
    # round-off. What is not exact is the port's own reading: b is the field's
    # projection on the port mode, the Robin term absorbs its whole field, and
    # the two differ by the mode solver's discretization, which the port-driven
    # solve of the same guide shows as 1 - |S11|^2 - |S21|^2 (5.6e-8 in Ez,
    # 8.7e-8 in Hz, not 1e-8: it does not change with the guide's length or the
    # port mode tolerance). The balances below hold to that deficit (measured
    # half of it: 2.8e-8 and 4.4e-8 of the emitted power).
    deficit = _port_deficit(mesh, polarization)
    emitted, waves, _, _, _ = _guide_balance(mesh, row, 0.0)
    assert abs(waves.sum() - emitted) <= deficit * emitted
    emitted, waves, loss, flow, _ = _guide_balance(mesh, row, TAN)
    assert loss > 0.05 * emitted  # the lossy middle half takes a share
    # the side x < 12 um holds the dipole, the loss and port 1
    assert abs(flow + loss + waves[0] - emitted) <= deficit * emitted
    # beyond the side the guide is lossless: what leaves it is port 2's power
    assert abs(flow - waves[1]) <= deficit * emitted


# --- the cylinder series ---------------------------------------------------------

#: The size parameter k a of the cylinder and its index.
X = 1.5
#: The disk's radius, m, and the frequency at which k a = X.
A = source2d_cases.RADIUS * 1e-6
F_CYLINDER = c * X / A / (2 * math.pi)
#: The series' terms, -30 to 30: 61 terms, whose last coefficient is below 1e-30
#: at x = 1.5.
N_TERMS = 30
#: The widths of the series, k times sigma' (sca, ext, abs), by material and
#: polarization: the table of the series with 61 terms.
INDEX = {"lossless": 2.0, "lossy": 2.0 - 0.1j}


def _series_coefficients(m, polarization):
    r"""The scattered-field coefficients :math:`a_n` of a circular cylinder.

    Under :math:`e^{+i\omega t}` the incident wave
    :math:`e^{-ikx} = \sum_n (-i)^n J_n(kr)e^{in\varphi}` scatters into
    :math:`\sum_n (-i)^n a_n H^{(2)}_n(kr)e^{in\varphi}`, with :math:`a_n` from
    the continuity of the field and of :math:`\kappa\,\partial_r` across
    :math:`r = a`, :math:`\kappa = 1` for :math:`E_z` and :math:`1/m^2` for
    :math:`H_z`.
    """
    n = np.arange(-N_TERMS, N_TERMS + 1)
    kappa = m if polarization == "Ez" else 1 / m
    q = kappa * jvp(n, m * X) / jv(n, m * X)
    return n, -(jvp(n, X) - q * jv(n, X)) / (h2vp(n, X) - q * hankel2(n, X))


def _series_widths(m, polarization):
    r""":math:`k\sigma'` of (scattering, extinction, absorption)."""
    _, a = _series_coefficients(m, polarization)
    scattering = 4 * np.sum(np.abs(a) ** 2)
    extinction = -4 * np.sum(a.real)
    return scattering, extinction, extinction - scattering


@functools.cache
def _cylinder(solved, material):
    m = INDEX[material]
    eps = m**2
    disk = (
        gfem.Material(eps_r=eps.real, tan_delta=-eps.imag / eps.real)
        if np.imag(eps)
        else gfem.Material(eps_r=eps.real)
    )
    model = gfem.Model(
        gfem.Mesh.from_gmsh(source2d_cases.disk_in_circle(), "um"),
        materials={"disk": disk, "air": AIR},
        boundaries=[gfem.Absorbing("outer", order=2)],
        background=AIR,
    )
    wave = gfem.PlaneWave(
        "w",
        theta=math.pi / 2,
        phi=0.0,
        polarization="TM" if solved == "Ez" else "TE",
    )
    result = gfem.solve(
        model,
        gfem.Driven(
            F_CYLINDER,
            excite=(),
            sources=wave,
            polarization=solved,
            keep_fields=True,
        ),
        options=gfem.SolverOptions(order=2, **DIRECT),
    )
    return model, result


@pytest.mark.parametrize("solved", ["Ez", "Hz"])
@pytest.mark.parametrize("material", ["lossless", "lossy"])
def test_cylinder_total_field(solved, material):
    _, result = _cylinder(solved, material)
    read = result.e_field if solved == "Ez" else result.h_field
    theta = np.linspace(0, 2 * np.pi, 73)[:-1]
    xy = 2 * A * np.column_stack([np.cos(theta), np.sin(theta)])
    n, a = _series_coefficients(INDEX[material], solved)
    x = X * 2
    series = sum(
        (-1j) ** int(k) * (jv(k, x) + ak * hankel2(k, x)) * np.exp(1j * k * theta)
        for k, ak in zip(n, a, strict=True)
    )
    # the incident wave's complex amplitude (its polarization sign) from the
    # incident part itself, against the series' unit wave e^{-ikx}
    unit = np.exp(-1j * X * xy[:, 0] / A)
    incident = np.asarray(read(F_CYLINDER, "w", part="incident").at(xy))
    amplitude = np.vdot(unit, incident) / np.vdot(unit, unit)
    # the incident part is the plane wave of unit E amplitude: |E_z| = 1, or
    # |H_z| = 1 / eta_0; the interpolation of order 2 on 0.25 um elements
    # makes the fit good to better than 1e-3
    expected = 1.0 if solved == "Ez" else 1 / (mu_0 * c)
    assert abs(abs(amplitude) - expected) <= 1e-3 * expected
    got = np.asarray(read(F_CYLINDER, "w").at(xy)) / amplitude
    error = np.abs(got - series).max() / np.abs(series).max()
    # measured about 1 % (Ez 1.2 %, Hz 0.8 % to 1.0 %): the reflection of the
    # curvature-blind absorbing line 4.8 wavelengths out (2.9 % at 2.2
    # wavelengths); gate 3e-2
    assert error <= 3e-2


@pytest.mark.parametrize("solved", ["Ez", "Hz"])
@pytest.mark.parametrize("material", ["lossless", "lossy"])
def test_cylinder_widths(solved, material):
    model, result = _cylinder(solved, material)
    sections = gfem.cross_sections(result, "w", model=model)
    got = np.array(
        [
            float(np.asarray(getattr(sections, name))[0]) * X / A
            for name in ("scattering", "extinction", "absorption")
        ]
    )
    want = np.array(_series_widths(INDEX[material], solved))
    # the scattering and extinction widths: measured within 0.5 % of the
    # series (the absorbing line's reflection, which falls as 1/R, see
    # source2d_cases.CIRCLE, and the polygonal disk). The lossy absorption,
    # a difference of the two, is 0.7 % (Ez) and 0.3 % (Hz) low. Gate 1e-2
    # relative on each width.
    assert got[:2] == pytest.approx(want[:2], rel=1e-2)
    if material == "lossless":
        # absorption of a lossless disk: the difference of two flux terms of
        # the size of the scattering, round-off (measured 1e-15 relative)
        assert abs(got[2]) <= 1e-10 * got[0]
    else:
        assert got[2] == pytest.approx(want[2], rel=1e-2)


@pytest.mark.parametrize("solved", ["Ez", "Hz"])
def test_a_wide_beam_gives_the_plane_wave_widths(solved):
    model, plane = _cylinder(solved, "lossless")
    # kw0 = 20: the waist is 6 wavelengths wide against the 0.6 um cylinder, so
    # the beam is a plane wave over the scatterer up to a relative
    # (k a / k w0)^2 = 5.6e-3, and the widths, divided by the beam's own focal
    # intensity (the 2D beam's, W/m^2), are the plane wave's
    beam = gfem.GaussianBeam(
        "w",
        waist=20 / (2 * math.pi * F_CYLINDER / c),
        theta=math.pi / 2,
        phi=0.0,
        polarization="TM" if solved == "Ez" else "TE",
    )
    result = gfem.solve(
        model,
        gfem.Driven(
            F_CYLINDER, excite=(), sources=beam, polarization=solved, keep_fields=True
        ),
        options=gfem.SolverOptions(order=2, **DIRECT),
    )
    got = gfem.cross_sections(result, "w", model=model)
    want = gfem.cross_sections(plane, "w", model=model)
    for name in ("scattering", "extinction"):
        g = float(np.asarray(getattr(got, name))[0])
        w = float(np.asarray(getattr(want, name))[0])
        # measured -0.41 % (Ez) and -0.38 % (Hz), the size of the beam's
        # fall-off over the cylinder, (k a / k w0)^2 = 5.6e-3; gate 1e-2
        assert g == pytest.approx(w, rel=1e-2)
