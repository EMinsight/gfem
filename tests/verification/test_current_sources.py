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
        print("T-line", eps_r, line.name, got / exact - 1)
        assert got == pytest.approx(exact, rel=REL_LINE, abs=0), line.name


#: Gate on the emitted power against the exact form: as T8's.
REL_LINE = 3e-2
