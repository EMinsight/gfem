r"""The error of a wave port's propagation constant, on the port's own 2D mesh.

The port mode problem (`gfem._engine.port_mode`) is the pencil
:math:`a(x, v) = \lambda\,b(x, v)` of :math:`x = (e_t, e_n) = (\gamma E_t,
E_n)` and :math:`\lambda = \gamma^2`, with

.. math::

    a(x, v) = (\nu_{nn}\operatorname{curl} e_t, \operatorname{curl} v_t)
        + (C_t e_t, v_t), \qquad
    b(x, v) = (\nu_{tt} w, w_v) + (c_n e_n, v_n), \quad
    w = e_t + \nabla e_n,

where :math:`C_t` and :math:`c_n` are the pencil's mass-and-conductivity
coefficients at :math:`k_0`. Both forms are complex symmetric, so the mode is
its own dual: for an exact eigenvector :math:`x` and :math:`e = x_h - x`,

.. math::

    (\lambda_h - \lambda)\,b(x_h, x_h) = a(e, e) - \lambda\,b(e, e)

exactly. The error :math:`e` is recovered at degree :math:`p - 1` by global
:math:`L^2` projection of the fluxes whose continuity the weak form implies:
:math:`q_1 = \nu_{nn}\operatorname{curl} e_t` into :math:`H^1`, and
:math:`q_2 = C_t e_t` and :math:`q_3 = \nu_{tt} w` into :math:`H(\operatorname{div})`.
With :math:`r_i = R(q_i) - q_i` and, per triangle :math:`K`,

.. math::

    t_{1,K} = \int_K \nu_{nn}^{-1} r_1^2, \quad
    t_{2,K} = \int_K r_2\cdot C_t^{-1} r_2, \quad
    t_{3,K} = \int_K r_3\cdot\nu_{tt}^{-1} r_3,

the estimate keeps the three sums apart so that they never cancel,

.. math::

    |\delta\lambda| = \frac{\left|\sum_K t_{1,K}\right|
        + \left|\sum_K t_{2,K}\right|
        + |\lambda_h|\left|\sum_K t_{3,K}\right|}{|b(x_h, x_h)|},

and carries it to :math:`\gamma` through the exact root bound
(`_gamma_bound`), which is :math:`|\delta\lambda| / (2|\gamma_h|)` to leading
order. The triangle weights are the first-order ones, :math:`w_K =
|t_{1,K} + t_{2,K} - \lambda_h t_{3,K}| / (2|\gamma_h||b(x_h, x_h)|)`. The
:math:`c_n e_n` term converges one order faster and is dropped. The
:math:`H^1` recovery and the normal traces of both
:math:`H(\operatorname{div})` recoveries are held at zero on a section's
natural edges (the magnetic walls: no boundary segment), where the mode's own
:math:`H_n` and normal :math:`D` and :math:`H_t` vanish.
"""

from __future__ import annotations

import dataclasses
from typing import Any

import ngsolve as ngs
import numpy as np
import scipy.constants

from gfem._engine.runtime import serial_spaces

__all__ = ["PortGammaEstimate", "PortRecovery", "port_mode_error"]


@dataclasses.dataclass(frozen=True)
class PortGammaEstimate:
    r"""The port mode estimate at each frequency.

    Attributes:
        eta: ``(n_freq,)`` the estimate of :math:`|\gamma_h - \gamma|`, 1/m.
        weights: ``(n_freq, n_triangles)`` the per-triangle weights, 1/m, in
            the order of the section's triangles (`PortSection.triangles`).
    """

    eta: np.ndarray
    weights: np.ndarray


class PortRecovery:
    r"""The recovery spaces of one port section's mesh, factorized once.

    Global :math:`L^2` projections into :math:`H^1` and
    :math:`H(\operatorname{div})` at degree ``order - 1`` (at least 1 for
    :math:`H^1`), with the DOFs of the section's natural edges held at zero.
    The factors do not depend on frequency or on the mode.
    """

    def __init__(self, space: Any) -> None:
        self.space = space
        self.mesh = space.mesh
        degree = space.order - 1
        self.dx = ngs.dx(bonus_intorder=4)
        self.natural_edges = _natural_edges(self.mesh)
        with serial_spaces():
            h1 = ngs.H1(self.mesh, order=max(degree, 1), complex=True)
            hdiv = ngs.HDiv(self.mesh, order=degree, complex=True)
            self.p0 = ngs.L2(self.mesh, order=0, complex=True)
        self.h1 = self._factor(h1)
        self.hdiv = self._factor(hdiv)

    def natural_dofs(self, fes: ngs.FESpace) -> list[int]:
        """The DOFs of ``fes`` on the natural edges (edge and end vertices)."""
        dofs: set[int] = set()
        for e in self.natural_edges:
            dofs.update(d for d in fes.GetDofNrs(ngs.NodeId(ngs.EDGE, e)) if d >= 0)
            for v in self.mesh.edges[e].vertices:
                dofs.update(d for d in fes.GetDofNrs(v) if d >= 0)
        return sorted(dofs)

    def _factor(self, fes: ngs.FESpace) -> tuple[ngs.FESpace, Any]:
        free = ngs.BitArray(fes.FreeDofs())
        for d in self.natural_dofs(fes):
            free[d] = False
        u, v = fes.TnT()
        mass = ngs.BilinearForm(fes, symmetric=True)
        mass += u * v * self.dx
        mass.Assemble()
        return fes, mass.mat.Inverse(free, inverse="sparsecholesky")

    def _project(
        self, which: tuple[ngs.FESpace, Any], flux: ngs.CoefficientFunction
    ) -> ngs.GridFunction:
        fes, inverse = which
        rhs = ngs.LinearForm(fes)
        rhs += flux * fes.TestFunction() * self.dx
        rhs.Assemble()
        out = ngs.GridFunction(fes)
        out.vec.data = inverse * rhs.vec
        return out

    def project_h1(self, flux: ngs.CoefficientFunction) -> ngs.GridFunction:
        """``flux`` projected into :math:`H^1`, zero on the natural edges."""
        return self._project(self.h1, flux)

    def project_hdiv(self, flux: ngs.CoefficientFunction) -> ngs.GridFunction:
        r"""``flux`` projected into :math:`H(\operatorname{div})`.

        The normal flux is zero on the natural edges.
        """
        return self._project(self.hdiv, flux)

    def per_triangle(self, density: ngs.CoefficientFunction) -> np.ndarray:
        """The integral of ``density`` over each triangle."""
        form = ngs.LinearForm(self.p0)
        form += density * self.p0.TestFunction() * self.dx
        form.Assemble()
        return np.array(form.vec.FV().NumPy())


def _natural_edges(mesh: ngs.Mesh) -> list[int]:
    """The boundary edges of the section mesh that carry no boundary segment."""
    with_segment = {e.nr for el in mesh.Elements(ngs.BND) for e in el.edges}
    count: dict[int, int] = {}
    for el in mesh.Elements(ngs.VOL):
        for e in el.edges:
            count[e.nr] = count.get(e.nr, 0) + 1
    return sorted(e for e, c in count.items() if c == 1 and e not in with_segment)


def _coefficients(space: Any, k0: float) -> dict[tuple[str, str], Any]:
    """The pencil's ``dx`` coefficient of each form kind at ``k0``.

    Every item of a (side, kind) adds its slot's weight at ``k0`` times its
    coefficient (laws, blends and the bend's metric included).
    """
    theta = space.pencil.theta(k0)
    out: dict[tuple[str, str], Any] = {}
    for item in space.form_items:
        if item.region != "dx":
            continue
        c = 1.0 if item.coefficient is None else item.coefficient
        if item.weight is not None:
            c = item.weight * c
        if item.kind in ("value_t", "grad_t") and ngs.CoefficientFunction(c).dim == 1:
            # a law's tangential piece is a scalar indicator beside the
            # section's 2x2 tensors: lift it so the items sum
            c = c * ngs.Id(2)
        term = complex(theta[item.slot]) * c
        key = (item.side, item.kind)
        out[key] = term if key not in out else out[key] + term
    return out


def _inverse(c: Any) -> ngs.CoefficientFunction:
    c = ngs.CoefficientFunction(c)
    return ngs.Inv(c) if c.dim > 1 else 1 / c


def _mode_error(
    recovery: PortRecovery, vector: np.ndarray, gamma: complex, k0: float
) -> tuple[float, np.ndarray]:
    """``(eta_local, weights_local)`` of one mode, per local unit."""
    space = recovery.space
    lam = gamma * gamma
    full = np.zeros(space.space.ndof, complex)
    full[space.free] = vector
    gf = ngs.GridFunction(space.space)
    gf.vec.FV().NumPy()[:] = full
    et, en = gf.components
    co = _coefficients(space, k0)
    c_curl = ngs.CoefficientFunction(co[("A", "curl")])
    c_mass = ngs.CoefficientFunction(co[("A", "value_t")])
    c_grad = ngs.CoefficientFunction(co[("B", "grad_t")])
    q1 = c_curl * ngs.curl(et)
    q2 = c_mass * et
    q3 = c_grad * (et + ngs.grad(en))
    r1 = recovery.project_h1(q1) - q1
    r2 = recovery.project_hdiv(q2) - q2
    r3 = recovery.project_hdiv(q3) - q3
    t1 = recovery.per_triangle(r1 * _inverse(c_curl) * r1)
    t2 = recovery.per_triangle(r2 * (_inverse(c_mass) * r2))
    t3 = recovery.per_triangle(r3 * (_inverse(c_grad) * r3))
    _, b_mat = space.pencil.at(k0)
    b_h = complex(vector @ (b_mat @ vector))
    denominator = 2 * abs(gamma) * abs(b_h)
    delta = (abs(t1.sum()) + abs(t2.sum()) + abs(lam) * abs(t3.sum())) / abs(b_h)
    return _gamma_bound(delta, abs(gamma)), np.abs(t1 + t2 - lam * t3) / denominator


def _gamma_bound(delta: float, gamma: float) -> float:
    r"""The bound on :math:`|\gamma_h - \gamma|` from :math:`|\delta\lambda|`.

    Exactly :math:`|\gamma_h - \gamma||\gamma_h + \gamma| = |\delta\lambda|`
    and :math:`|\gamma_h + \gamma| \ge 2|\gamma_h| - |\gamma_h - \gamma|`, so
    the error is at most the smaller root of
    :math:`\eta^2 - 2|\gamma_h|\eta + |\delta\lambda| = 0`, written in
    its rationalized form (no cancellation),

    .. math::

        \eta_\gamma = \frac{|\delta\lambda|}{|\gamma_h|
            + \sqrt{\max(|\gamma_h|^2 - |\delta\lambda|, 0)}}.

    It equals :math:`|\delta\lambda| / (2|\gamma_h|)` to leading order and
    stays finite when :math:`|\delta\lambda| > |\gamma_h|^2` (a mode near
    cutoff), where it is :math:`\sqrt{|\delta\lambda|}`, the largest the
    root form allows.
    """
    return delta / (gamma + np.sqrt(max(gamma * gamma - delta, 0.0)))


def port_mode_error(
    cache: Any,
    space: Any,
    basis: np.ndarray,
    coords: np.ndarray,
    *,
    gamma: np.ndarray,
    frequency: tuple[float, ...] | np.ndarray,
) -> PortGammaEstimate:
    r"""The estimate of :math:`|\gamma_h - \gamma|` of a wave port's mode.

    Args:
        cache: The `RecoveryCache` of the estimate (it holds the section's
            recovery factors).
        space: The port's `PortModeSpace`.
        basis: Its mode basis, ``(ndof, n_basis)``.
        coords: The mode's coordinates, ``(n_freq, n_basis)``: the field
            :math:`(E_t, E_n)` is ``basis @ coords[i]``.
        gamma: The mode's propagation constant, ``(n_freq,)``, 1/m.
        frequency: ``(n_freq,)`` Hz.

    Returns:
        The estimate in 1/m and the per-triangle weights in 1/m.
    """
    recovery = cache.port_recovery(space)
    scale = space.section.scale
    frequency = np.asarray(frequency, float)
    etas = np.empty(len(frequency))
    weights = np.empty((len(frequency), space.mesh.ne))
    for i, f in enumerate(frequency):
        # the pencil's units are the mesh's: k0 and gamma per local unit
        k0 = 2 * np.pi * f / scipy.constants.c * scale
        local = complex(gamma[i]) * scale
        # the pencil vector (gamma E_t, E_n) from the field (E_t, E_n)
        vector = np.asarray(basis @ coords[i])[space.free].astype(complex)
        vector[space.free < space.n_t] *= local
        eta, w = _mode_error(recovery, vector, local, k0)
        etas[i], weights[i] = eta / scale, w / scale
    return PortGammaEstimate(etas, weights)
