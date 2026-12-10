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

import math

import numpy as np
import pytest
import source2d_cases
from scipy.constants import c, mu_0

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
