r"""The line port mode's node derivative: the closed form against differences.

A line form is a constant times a 1D integral on each affine segment, so the
pencil eigenvalue's derivative by a point :math:`t_k` is the sum of the
segment-length derivatives of the forms (`LineShape`). The cases cover what a
form can be: Ez and Hz, a lossy segment, an Hz conductive group, an Ez law
slot and an Ez law blend (a per-element law density).

Error budget of the fourth-order central difference of the eigenvalue
:math:`\lambda(t + h d)` along a unit direction :math:`d`, with
:math:`\ell` the shortest segment:

- truncation :math:`\le C(h/\ell)^4|\lambda'|`, :math:`C \le 32` (measured
  for this guide, order 3, at most 4e-11 at :math:`h = 10^{-3}\ell`);
- round-off :math:`\sim\delta|\lambda|/h` with :math:`\delta\sim10^{-14}` of
  the dense generalized eigensolve (any BLAS/LAPACK), so
  :math:`10^{-14}/(10^{-3}\ell)` relative to :math:`|\lambda'|\sim|\lambda|/\ell`
  is :math:`10^{-11}`.

Both are below the gate of 1e-8 by 3 orders. The power pair is linear in each
segment length (its vectors held), so a central difference of two samples
(step :math:`10^{-2}\ell`, round-off :math:`10^{-16}/10^{-2}`) is exact to
1e-10.
"""

import dataclasses

import jax.numpy as jnp
import line_port_cases as lpc
import numpy as np
import pytest
import scipy.constants as sc
import scipy.linalg as sla

import gfem
from gfem._engine.line_mode import LineModeSpace
from gfem._engine.line_mode_sensitivity import LinePair
from gfem._engine.line_mode_shape import LineShape, line_chain_to_nodes
from gfem._line_section import line_section

ORDER = 3
#: sigma / (omega eps0) = 0.4 at the guide's frequency
SIGMA = 0.4 * 2 * np.pi * lpc.FREQUENCY * sc.epsilon_0
LAW = gfem.PermittivityLaw(
    eps_inf=2.0,
    terms=[
        gfem.Lorentz(
            delta_eps=2.0,
            resonance_frequency=3 * lpc.FREQUENCY,
            damping=0.1 * lpc.FREQUENCY,
        )
    ],
)


def _blend(mesh):
    solid = gfem.Material(
        eps_r=gfem.PermittivityLaw(
            eps_inf=1.0,
            terms=[gfem.Drude(plasma_frequency=20e9, damping=1e9)],
        )
    )
    rho = jnp.linspace(0.2, 0.8, len(mesh.elements("core1")))
    return gfem.MaterialField.interpolate(
        rho, gfem.Material(eps_r=6.0), solid, scheme="linear"
    )


#: name -> (polarization, core1 material builder)
CASES = {
    "Ez lossless": ("Ez", lambda _mesh: gfem.Material(eps_r=6.0)),
    "Hz lossless": ("Hz", lambda _mesh: gfem.Material(eps_r=6.0)),
    "Ez lossy": ("Ez", lambda _mesh: gfem.Material(eps_r=6.0, tan_delta=0.05)),
    "Hz lossy": ("Hz", lambda _mesh: gfem.Material(eps_r=6.0, tan_delta=0.05)),
    "Hz conductive": ("Hz", lambda _mesh: gfem.Material(eps_r=6.0, conductivity=SIGMA)),
    "Ez law slot": ("Ez", lambda _mesh: gfem.Material(eps_r=LAW)),
    "Ez law blend": ("Ez", _blend),
}


@pytest.fixture(scope="module")
def mesh(tmp_path_factory):
    path = lpc.write_guide(tmp_path_factory.mktemp("guide") / "guide.msh")
    return gfem.Mesh.from_gmsh(path, length_unit="mm")


def _section(mesh, name):
    _, build = CASES[name]
    model = gfem.Model(
        mesh,
        materials={
            "clad": gfem.Material(),
            "core1": build(mesh),
            "core2": gfem.Material(eps_r=6.0),
        },
        boundaries=[gfem.PEC("side")],
        ports=[gfem.WavePort("p1", "port1"), gfem.WavePort("p2", "port2")],
    )
    return line_section(model, model.ports[0])


def _k0(section):
    return 2 * np.pi * lpc.FREQUENCY / sc.c * section.scale


def _eigen(space, k0, near=None):
    a, b = space.pencil.at(k0)
    lam, vecs = sla.eig(a.toarray(), b.toarray())
    i = int(np.argmin(lam.real if near is None else np.abs(lam - near)))
    return lam[i], vecs[:, i], b


@pytest.mark.parametrize("name", CASES)
def test_the_closed_form_matches_a_fourth_order_difference(mesh, name):
    polarization = CASES[name][0]
    section = _section(mesh, name)
    k0 = _k0(section)
    space = LineModeSpace(section, ORDER, polarization)
    lam, x, b = _eigen(space, k0)
    # the left eigenvector of a complex symmetric pencil is x itself: the
    # adjoint of the eigenvalue is x / (x^T B x)
    q = x / (x @ (b @ x))
    shape = LineShape(space)
    shape.add_pencil(q, x, lam, space.pencil.theta(k0))
    got = shape.result()
    rng = np.random.default_rng(7)
    direction = rng.standard_normal(len(section.points))
    direction /= np.linalg.norm(direction)
    ell = np.min(np.abs(np.diff(np.sort(section.points))))
    h = 1e-3 * ell
    f = []
    for t in (-2, -1, 1, 2):
        moved = dataclasses.replace(section, points=section.points + t * h * direction)
        f.append(_eigen(LineModeSpace(moved, ORDER, polarization), k0, near=lam)[0])
    fd = (8 * (f[2] - f[1]) - (f[3] - f[0])) / (12 * h)
    # the cotangent convention is dL = Re(q^T dpencil x): this is Re(lambda')
    assert abs(fd.real - got @ direction) <= 1e-8 * abs(fd.real)
    # the imaginary part through the cotangent i q (Re(-i lambda') = Im lambda'),
    # measured 3e-11 of |fd| at worst; a lossless mode's is zero
    shape = LineShape(space)
    shape.add_pencil(-1j * q, x, lam, space.pencil.theta(k0))
    assert abs(fd.imag - shape.result() @ direction) <= 1e-8 * abs(fd)
    # translation of the whole line changes no length
    # exact in real arithmetic; in floating point each entry is a sum of
    # products with cancellation up to ~100x its size, over ~30 entries: at
    # most 100 * 30 * 2.2e-16 = 7e-13 of the largest entry (measured 1.4e-16
    # at worst over the cases), gate 1e-12
    assert abs(got.sum()) <= 1e-12 * np.abs(got).max()


@pytest.mark.parametrize("name", ["Ez lossy", "Hz conductive"])
def test_a_power_pair_is_linear_in_the_segment_lengths(mesh, name):
    polarization = CASES[name][0]
    section = _section(mesh, name)
    k0 = _k0(section)
    space = LineModeSpace(section, ORDER, polarization)
    rng = np.random.default_rng(3)
    n = len(space.free)
    left = rng.standard_normal(n) + 1j * rng.standard_normal(n)
    right = rng.standard_normal(n) + 1j * rng.standard_normal(n)
    weight = complex(rng.standard_normal(), rng.standard_normal())
    pair = LinePair(left, right, weight, k0)
    shape = LineShape(space)
    shape.add_pair(pair)
    got = shape.result()
    # the gauge pair, a phase-only row, adds nothing
    shape.add_pair(LinePair(None, right, weight, k0))
    assert np.array_equal(shape.result(), got)

    def value(points):
        moved = dataclasses.replace(section, points=points)
        s = LineModeSpace(moved, ORDER, polarization)
        # the independent route: the assembled B of the moved line
        total = sum(t * m for t, m in zip(s.pencil.theta(k0), s.pencil.b, strict=True))
        return (weight * (left @ (total @ right))).real

    direction = rng.standard_normal(len(section.points))
    direction /= np.linalg.norm(direction)
    ell = np.min(np.abs(np.diff(np.sort(section.points))))
    h = 1e-2 * ell
    fd = (
        value(section.points + h * direction) - value(section.points - h * direction)
    ) / (2 * h)
    assert fd == pytest.approx(got @ direction, rel=1e-10)


def test_a_line_chain_puts_the_tangential_cotangent_on_the_lines_nodes(mesh):
    section = _section(mesh, "Ez lossless")
    cot = np.arange(1.0, len(section.points) + 1)
    n_nodes = len(mesh.imported_nodes)
    out = line_chain_to_nodes(section, mesh.surface_elements, cot, n_nodes)
    used = np.unique(np.asarray(mesh.surface_elements)[section.faces])
    off = np.setdiff1d(np.arange(n_nodes), used)
    # structural zeros: nodes off the line carry exactly nothing
    assert np.array_equal(out[off], np.zeros((len(off), 2)))
    expected = cot[:, None] * section.frame[0] / section.scale
    np.testing.assert_allclose(out[used], expected, rtol=1e-15)
