r"""Electro-thermal rule: the current and the temperature at their joint steady state.

The unknowns are the potential $\varphi$ on the conductors' H1 space (fixed on
the terminals and the ground), the absolute temperature $T$ on the thermal
space (fixed as `SteadyThermalRule`'s) and, for a current or power drive, the
terminal voltages $V_i$ with $\varphi = \varphi_0 + \sum_i V_i \chi_i$ ($\chi_i$
the unit lift of terminal $i$). In the mesh's file unit (``scale`` metres, as
the thermal module doc) the residual is

.. math::

    R_\varphi = \int \sigma(T) \nabla\varphi \cdot \nabla w, \qquad
    R_T = R_T^\mathrm{thermal}(T) - \int \sigma(T)\,|\nabla\varphi|^2\,v,

and, per terminal, $R_{V_i} = \mathrm{scale}\int \sigma \nabla\varphi \cdot
\nabla\chi_i - I_i$ (a power drive: $V I - P$). The Joule load takes no
factor: a heat density $\sigma |\nabla\varphi|^2 / \mathrm{scale}^2$ (W/m^3,
the gradient in file units) loads the thermal row with $\mathrm{scale}^2$ times
it, which is $\sigma |\nabla\varphi|^2$ in file units.

$\sigma$ and $k$ are evaluated at the points of the pinned rule
(`gfem._engine.points.rule_space`), as `gfem._engine.thermal._Conduction` does
for $k$, whose thermal part this module reuses: the conduction operator and its
slope term, the convection mass and the boundary and source loads. The four
blocks of the Jacobian that couple the fields come from forms whose trial and
test functions live on different spaces; they are assembled by NGSolve, taken
to SciPy and factored as one nonsymmetric matrix.
"""

from __future__ import annotations

import dataclasses
import math
import warnings
from types import SimpleNamespace
from typing import Any, ClassVar

import jax
import jax.numpy as jnp
import ngsolve as ngs
import numpy as np
import scipy.sparse

from gfem._checks import is_traced
from gfem._engine import newton, points, quadrature
from gfem._engine.cache import Entry
from gfem._engine.coefficients import element_values, p0
from gfem._engine.dc_conduction import (
    _check_apart,
    _check_surface,
    conductors,
    free_dofs,
)
from gfem._engine.domain import boundary_region
from gfem._engine.fields import dirichlet_h1, fe_space, support_region
from gfem._engine.input_kinds import input_role
from gfem._engine.mesh import EngineMesh
from gfem._engine.runtime import task_manager
from gfem._engine.sensitivity import (
    Derivative,
    FieldPair,
    Integrated,
    LoadField,
    Term,
    is_thermal_value,
)
from gfem._engine.solve_request import SolveRequest
from gfem._engine.thermal import (
    _UNREAD,
    LOAD_KINDS,
    Loads,
    SteadyThermalRule,
    ThermalRule,
    _add,
    _check_sinks,
    _Conduction,
    _region_of,
    _sparse,
    check_properties,
    source_density,
    source_face_density,
)
from gfem._linalg import factorize
from gfem._linalg.base import free_mask
from gfem._materials import Material, MaterialField
from gfem._pytree import register_fields
from gfem._temperature_law import TemperatureLaw, law_leaves, temperature_law_regions
from gfem.errors import TemperatureRangeWarning, ThermalConvergenceError
from gfem.model import Model
from gfem.options import SolverOptions
from gfem.problems import ElectroThermal
from gfem.results import ElectroThermalResult, Field
from gfem.thermal import _check_per_length, _tet_volumes, _triangle_areas

__all__ = ["DRIVE_KIND", "ElectroLoads", "ElectroThermalRule"]

#: The input kind of the drive's amount (`ElectroLoads.drive`).
DRIVE_KIND = ("problem", ".drive")
#: The physics key of the conductors' solve domain.
_DC = "dc_conduction"
EPS = float(np.finfo(float).eps)
#: A state that criterion (b) of `newton.newton` calls converged must also
#: leave its scaled residual 2-norm below this. A full step of at most
#: $\sqrt\epsilon\,\|x\|_\infty$ leaves a residual of the order of the
#: rounding of the assembly (the scaled 2-norm ~1e-13 here); a singular
#: Jacobian, as near a runaway fold, gives a tiny finite step whose residual
#: is still of the order of the scale. $\sqrt\epsilon$ sits about five orders
#: above the first and as far below the second.
_STEP_GUARD = math.sqrt(EPS)
#: The drive amplitude of the starting state of a ramp (a power drive has no
#: usable zero state: its voltage row is singular there).
_RAMP_START = 2.0**-10


def _is_tensor(material: Any) -> bool:
    """Whether a material gives its conductivity as principal values or axes."""
    if isinstance(material, Material):
        return isinstance(material.conductivity, tuple)
    return (
        isinstance(material, MaterialField)
        and material.conductivity is not None
        and material.axes is not None
    )


@dataclasses.dataclass(frozen=True, eq=False)
class ElectroLoads(Loads):
    """An electro-thermal problem as `gfem._adjoint.solve_vjp` sees it.

    The summed heat densities (`Loads`) and the drive's amount, the problem's
    other differentiable leaf: its input kind is ``("problem", ".drive")``
    (`DRIVE_KIND`).

    Attributes:
        drive: The amount of the problem's drive (`gfem.ElectroThermal.drive`):
            a number or one per terminal, in the problem's own unit (``power``
            in W, ``power_per_length`` in W/m).
    """

    drive: Any = None


register_fields(ElectroLoads, ("density", "face_density", "scales", "traces", "drive"))


class _Scaled:
    """A factorized matrix equilibrated by powers of two (exact scalings).

    The Jacobian mixes volts, kelvin and amperes: its entries span many
    decades, which LU pivoting by rows alone does not fully absorb.
    ``S = D_r J D_c`` is factored; ``D_r`` and ``D_c`` are powers of two that
    bring the largest entry of each row, then of each column, near one, so
    the scalings add no rounding.
    """

    def __init__(self, matrix: scipy.sparse.csr_matrix) -> None:
        a = abs(matrix)
        rows = np.asarray(a.max(axis=1).todense()).ravel()
        self.rows = 2.0 ** -np.round(np.log2(np.where(rows > 0, rows, 1.0)))
        m = scipy.sparse.diags(self.rows) @ matrix
        cols = np.asarray(abs(m).max(axis=0).todense()).ravel()
        self.cols = 2.0 ** -np.round(np.log2(np.where(cols > 0, cols, 1.0)))
        scaled = scipy.sparse.csr_matrix(m @ scipy.sparse.diags(self.cols))
        self._handle = factorize(scaled, general=True)

    def solve(self, b: np.ndarray, *, transpose: bool = False) -> np.ndarray:
        """``J^-1 b`` (``transpose``: ``J^-T b``)."""
        b = np.asarray(b, dtype=float)
        if transpose:
            return self.rows * self._handle.solve(self.cols * b, transpose=True)
        return self.cols * self._handle.solve(self.rows * b)

    def free(self) -> None:
        """Free the factors."""
        self._handle.free()


class _Coupled:
    r"""The coupled residual and Jacobian of an `ElectroThermalRule` solve.

    Holds the two spaces, the rule-point coefficients of $\sigma$ and
    $\sigma'$, and the forms of the Joule load and of the four coupling
    blocks. The state vector is ``[phi_free, T_free, V]`` (``V`` only when the
    drive makes the terminal voltages unknown); ``s`` is the drive amplitude of
    a continuation step (1: the full drive).
    """

    def __init__(
        self,
        rule: ElectroThermalRule,
        model: Model,
        built: EngineMesh,
        *,
        space: ngs.FESpace,
        phi_space: ngs.FESpace,
        thermal: _Conduction,
        load: np.ndarray,
        lift: np.ndarray,
    ) -> None:
        self.rule = rule
        self.built = built
        self.space = space
        self.phi_space = phi_space
        self.thermal = thermal
        self.load = load
        self.lift_t = lift
        self.scale = built.scale
        problem = rule.spec
        order = rule.options.order
        self.drive = problem.drive
        self.n_terminals = len(problem.terminals)
        # the unknown voltages (current and power drives)
        self.unknown_v = self.drive != "voltage"
        free_phi = free_mask(rule._phi_free(phi_space), phi_space.ndof)  # noqa: SLF001
        self.free_phi = free_phi
        self.i_phi = np.flatnonzero(free_phi)
        self.i_t = np.flatnonzero(thermal.free)
        self.chi = np.zeros((phi_space.ndof, self.n_terminals))
        for i, (_, surfaces) in enumerate(problem.terminals):
            gf = ngs.GridFunction(phi_space)
            gf.Set(ngs.CF(1.0), definedon=boundary_region(built, surfaces))
            self.chi[:, i] = gf.vec.FV().NumPy()
        # the rule-point coefficients
        rule_space = points.rule_space(model, order, is_complex=False)
        per_cell = rule_space.ndof // len(built.cell_order)
        constant = element_values(
            model, "conductivity", per_axis=0.0, temperature_law=np.nan
        )
        constant = np.where(rule.domain.conducting, constant, 0.0)
        self._constant = np.repeat(constant[built.cell_order], per_cell)
        mesh = model.mesh
        self.laws: list[tuple[str, TemperatureLaw, np.ndarray]] = []
        for region, law in rule._conductor_laws(model).items():  # noqa: SLF001
            mine = np.zeros(len(mesh.volume_elements), bool)
            mine[mesh.elements(region)] = True
            mine &= rule.domain.conducting
            cells = np.flatnonzero(mine[built.cell_order])
            dofs = (cells[:, None] * per_cell + np.arange(per_cell)).ravel()
            self.laws.append((region, law, dofs))
        self.sigma_q = ngs.GridFunction(rule_space)
        self.dsigma_q = ngs.GridFunction(rule_space)
        self.phi = ngs.GridFunction(phi_space)
        self._forms(model, order)
        self._sigma_state: tuple[dict[str, Any], dict[str, Any]] | None = None
        self._handle: _Scaled | None = None

    def _forms(self, model: Model, order: int) -> None:
        """The Joule load, the potential stiffness and the three coupling blocks."""
        rule, built, space, phi_space = (
            self.rule,
            self.built,
            self.space,
            self.phi_space,
        )
        conduct = support_region(
            built, model.mesh, rule.domain.regions, rule.domain.excluded
        )
        dx = quadrature.dx(order, definedon=conduct)
        u, w = phi_space.TnT()
        t_trial, t_test = space.TnT()
        grad = ngs.grad
        self._stiffness = ngs.BilinearForm(phi_space)
        self._stiffness += self.sigma_q * grad(u) * grad(w) * quadrature.dx(order)
        self._joule = ngs.LinearForm(space)
        self._joule += self.sigma_q * grad(self.phi) * grad(self.phi) * t_test * dx
        # J_phi,T: test functions of phi, trial functions of T
        self._phi_t = ngs.BilinearForm(trialspace=space, testspace=phi_space)
        self._phi_t += self.dsigma_q * t_trial * (grad(self.phi) * grad(w)) * dx
        # J_T,phi: test functions of T, trial functions of phi
        self._t_phi = ngs.BilinearForm(trialspace=phi_space, testspace=space)
        self._t_phi += -2.0 * self.sigma_q * (grad(self.phi) * grad(u)) * t_test * dx
        self._t_t = ngs.BilinearForm(space)
        self._t_t += (
            -self.dsigma_q * t_trial * (grad(self.phi) * grad(self.phi)) * t_test * dx
        )

    # --- the state at a temperature ------------------------------------------

    def sigma(self, t_full: np.ndarray) -> dict[str, Any]:
        """The conductivity at the rule points of ``t_full``; ``ok`` False if none.

        Admissible when the thermal conductivity is (`_Conduction`) and every
        conductivity law value is finite and positive, its slope finite.
        """
        base = self.thermal._at(t_full)  # noqa: SLF001
        if self._sigma_state is not None and self._sigma_state[0] is base:
            return self._sigma_state[1]
        state: dict[str, Any] = {"ok": False}
        self._sigma_state = (base, state)
        if not base["ok"]:
            return state
        sigma = self._constant.copy()
        dsigma = np.zeros_like(sigma)
        for _, law, dofs in self.laws:
            t_q = base["t_q"][dofs]
            with np.errstate(all="ignore"):
                sigma[dofs] = law._evaluate(t_q, xp=np)  # noqa: SLF001
                dsigma[dofs] = law._slope(t_q, xp=np)  # noqa: SLF001
            if not (np.isfinite(sigma[dofs]).all() and (sigma[dofs] > 0).all()):
                return state
            if not np.isfinite(dsigma[dofs]).all():
                return state
        state.update(ok=True, sigma=sigma, dsigma=dsigma, t_q=base["t_q"])
        return state

    def _stiff(self, state: dict[str, Any]) -> scipy.sparse.csr_matrix:
        """``A(T) = int sigma grad u . grad w`` on every potential DOF."""
        if "A" not in state:
            self.sigma_q.vec.FV().NumPy()[:] = state["sigma"]
            self._stiffness.Assemble()
            state["A"] = scipy.sparse.csr_matrix(_sparse(self._stiffness.mat))
        return state["A"]

    def _set_phi(self, phi: np.ndarray) -> None:
        self.phi.vec.FV().NumPy()[:] = phi

    # --- vectors ---------------------------------------------------------------

    def t_full(self, free: np.ndarray) -> np.ndarray:
        full = self.lift_t.copy()
        full[self.i_t] = free
        return full

    def volts(self, x: np.ndarray, s: float) -> np.ndarray:
        """The terminal voltages of state ``x`` at drive amplitude ``s``."""
        if self.unknown_v:
            return x[len(self.i_phi) + len(self.i_t) :]
        return s * np.asarray(self.rule._drive_values(), float)  # noqa: SLF001

    def phi_full(self, x: np.ndarray, s: float) -> np.ndarray:
        phi = self.chi @ self.volts(x, s)
        phi[self.i_phi] = x[: len(self.i_phi)]
        return phi

    def target(self, s: float) -> np.ndarray:
        """The drive's target of the voltage rows at amplitude ``s``.

        A current drive: the terminal currents (A) scaled by ``s``; a power
        drive: the power (W) scaled by ``s**2``, an amplitude ``s`` of the
        voltage, and so of the potential, that makes the power go as ``s**2``.
        """
        value = np.asarray(self.rule._drive_values(), float)  # noqa: SLF001
        return (
            s * s * value if self.drive in ("power", "power_per_length") else s * value
        )

    def joule_load(self, state: dict[str, Any], phi: np.ndarray) -> np.ndarray:
        r""":math:`\int \sigma |\nabla\varphi|^2 v` on every thermal DOF."""
        self.sigma_q.vec.FV().NumPy()[:] = state["sigma"]
        self._set_phi(phi)
        self._joule.Assemble()
        return self._joule.vec.FV().NumPy().copy()

    # --- residual and scale ----------------------------------------------------

    def residual(self, x: np.ndarray, s: float) -> tuple[np.ndarray, np.ndarray]:
        """The residual of the free rows and their scales (``newton.newton``'s)."""
        n_phi, n_t = len(self.i_phi), len(self.i_t)
        t_full = self.t_full(x[n_phi : n_phi + n_t])
        state = self.sigma(t_full)
        phi = self.phi_full(x, s)
        a = self._stiff(state)
        a_phi = a @ phi
        a_abs = abs(a) @ np.abs(phi)
        k = self.thermal.stiffness(t_full)
        joule = self.joule_load(state, phi)
        thermal = k @ t_full - self.load - joule
        t_scale = abs(k) @ np.abs(t_full) + np.abs(self.load) + np.abs(joule)
        rows = [a_phi[self.i_phi], thermal[self.i_t]]
        scales = [a_abs[self.i_phi], t_scale[self.i_t]]
        if self.unknown_v:
            volts = self.volts(x, s)
            current = self.scale * (self.chi.T @ a_phi)
            reach = self.scale * (np.abs(self.chi).T @ a_abs)
            target = self.target(s)
            if self.drive == "current":
                rows.append(current - target)
                scales.append(reach + np.abs(target))
            else:
                rows.append(volts * current - target)
                scales.append(np.abs(volts) * reach + np.abs(target))
        return np.concatenate(rows), np.concatenate(scales)

    # --- Jacobian ---------------------------------------------------------------

    def blocks(self, x: np.ndarray, s: float) -> SimpleNamespace:
        r"""The blocks of the Jacobian on every DOF, and the state they are at.

        ``a`` (potential stiffness), ``phi_t`` (:math:`J_{\varphi T}`, zero
        without a conductivity slope), ``t_phi`` (:math:`J_{T\varphi}`) and
        ``j_t`` (:math:`J_{TT}`), each on all the DOFs of its two spaces,
        with the state ``sigma``, ``phi`` (full) and ``volts``.
        """
        n_phi = len(self.i_phi)
        t_full = self.t_full(x[n_phi : n_phi + len(self.i_t)])
        state = self.sigma(t_full)
        phi = self.phi_full(x, s)
        a = self._stiff(state)
        self.sigma_q.vec.FV().NumPy()[:] = state["sigma"]
        self.dsigma_q.vec.FV().NumPy()[:] = state["dsigma"]
        self._set_phi(phi)
        self._t_phi.Assemble()
        t_phi = scipy.sparse.csr_matrix(_sparse(self._t_phi.mat))
        j_t = self.thermal.jacobian(t_full)
        slope = bool(state["dsigma"].any())
        if slope:
            self._phi_t.Assemble()
            phi_t = scipy.sparse.csr_matrix(_sparse(self._phi_t.mat))
            self._t_t.Assemble()
            j_t = scipy.sparse.csr_matrix(j_t + _sparse(self._t_t.mat))
        else:
            phi_t = scipy.sparse.csr_matrix((self.phi_space.ndof, self.space.ndof))
        return SimpleNamespace(
            a=a,
            phi_t=phi_t,
            t_phi=t_phi,
            j_t=j_t,
            state=state,
            t_full=t_full,
            phi=phi,
            volts=self.volts(x, s),
        )

    def jacobian(self, x: np.ndarray, s: float) -> scipy.sparse.csr_matrix:
        """The block Jacobian of the free rows at ``x`` (see the module doc)."""
        i_phi, i_t = self.i_phi, self.i_t
        b = self.blocks(x, s)
        a, phi_t, t_phi, j_t, phi, volts = b.a, b.phi_t, b.t_phi, b.j_t, b.phi, b.volts
        blocks = [
            [a[i_phi][:, i_phi], phi_t[i_phi][:, i_t]],
            [t_phi[i_t][:, i_phi], j_t[i_t][:, i_t]],
        ]
        if self.unknown_v:
            a_chi = a @ self.chi
            blocks[0].append(scipy.sparse.csr_matrix(a_chi[i_phi]))
            blocks[1].append(scipy.sparse.csr_matrix((t_phi @ self.chi)[i_t]))
            c = self.scale * self.chi.T
            row_phi = c @ a[:, i_phi]
            row_t = c @ phi_t[:, i_t]
            diag = self.scale * (self.chi.T @ a_chi)
            if self.drive != "current":
                # R = V I - P: dR = I dV + V dI
                current = self.scale * (self.chi.T @ (a @ phi))
                row_phi = volts[:, None] * row_phi
                row_t = volts[:, None] * row_t
                diag = np.diag(current) + volts[:, None] * diag
            blocks.append(
                [
                    scipy.sparse.csr_matrix(row_phi),
                    scipy.sparse.csr_matrix(row_t),
                    scipy.sparse.csr_matrix(diag),
                ]
            )
        return scipy.sparse.bmat(blocks, format="csr")

    # --- Newton -----------------------------------------------------------------

    def admissible(self, x: np.ndarray, s: float) -> bool:
        """Whether ``x`` is a state the laws can evaluate."""
        if not np.isfinite(x).all():
            return False
        n_phi = len(self.i_phi)
        t_full = self.t_full(x[n_phi : n_phi + len(self.i_t)])
        if not self.sigma(t_full)["ok"]:
            return False
        if self.drive in ("power", "power_per_length"):
            return bool((self.volts(x, s) > 0).all())
        return True

    def free_handle(self) -> None:
        if self._handle is not None:
            self._handle.free()
            self._handle = None

    def solve_at(self, s: float, x: np.ndarray) -> newton.NewtonOutcome:
        """`newton.newton` at drive amplitude ``s`` from ``x``."""

        def residual(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            return self.residual(x, s)

        def factor(x: np.ndarray) -> _Scaled:
            self.free_handle()
            self._handle = _Scaled(self.jacobian(x, s))
            return self._handle

        def accept(x: np.ndarray) -> bool:
            # criterion (b) compares the step with the largest entry of x,
            # which mixes volts and kelvin: a small step is a solution only
            # where the scaled residual is small too (a singular Jacobian
            # gives a small finite step that is no convergence)
            r, scale = self.residual(x, s)
            return float(np.linalg.norm(newton.scaled(r, scale))) <= _STEP_GUARD

        return newton.newton(
            residual,
            factor,
            x,
            admissible=lambda x: self.admissible(x, s),
            accept=accept,
            problem=self.rule.problem_name,
        )

    # --- the initial guess ------------------------------------------------------

    def guess(self, t0: np.ndarray, s: float) -> np.ndarray | None:
        r"""The state after one Picard step from the source-free ``t0``.

        The potentials of the unit terminal voltages with
        :math:`\sigma(T_0)` give the conductance, hence the voltages the
        drive asks for at amplitude ``s``, hence the potential; one thermal
        solve with the conductivity frozen at ``t0`` then takes its Joule
        heat. ``None`` when ``t0`` or the result is no admissible state.
        """
        state = self.sigma(t0)
        if not state["ok"]:
            return None
        a = self._stiff(state)
        i = self.i_phi
        units = np.zeros_like(self.chi)
        if i.size:
            handle = factorize(a[i][:, i], general=True)
            try:
                units[i] = handle.solve(-(a @ self.chi)[i])
            finally:
                handle.free()
        units += self.chi
        if self.unknown_v:
            g = self.scale * (units.T @ (a @ units))
            volts = self._volts_for(g, s)
        else:
            volts = s * np.asarray(self.rule._drive_values(), float)  # noqa: SLF001
        phi = units @ volts
        joule = self.joule_load(state, phi)
        start = t0.copy()
        t1 = self.thermal._linear_guess(  # noqa: SLF001
            t0, start, self.load + joule
        )
        if t1 is None:
            t1 = start
        x = np.concatenate([phi[i], t1[self.i_t]])
        if self.unknown_v:
            x = np.concatenate([x, volts])
        return x if self.admissible(x, s) else None

    def _volts_for(self, g: np.ndarray, s: float) -> np.ndarray:
        """The terminal voltages that make the drive at amplitude ``s``."""
        value = np.asarray(self.rule._drive_values(), float)  # noqa: SLF001
        if self.drive == "current":
            return np.linalg.solve(g, s * value)
        return np.array([math.sqrt(s * s * float(value[0]) / g[0, 0])])


class _Adjoint:
    r"""The backward of one `ElectroThermalRule` solve at its converged state.

    The state $x = (\varphi_f, T_f, V)$ is the root of the residual $R(x; p)$
    of `_Coupled`; for output cotangents $c$ the multiplier solves
    $J^T \Lambda = g$ with $g = (\partial y / \partial x)^T c$ on the Jacobian
    $J$ at the converged state, and an input $p$ takes
    $c \cdot \partial_p y - \Lambda^T \partial_p R$. With the outputs
    $y = (T, \Delta T, \varphi, V, I, q_e)$ (the rise $\Delta T = T -
    T_\mathrm{sf}$ reads a second, thermal root, as `SteadyThermalRule` does),
    $I = \mathrm{scale}\,\chi^T A(T) \varphi$ and the Joule density per element
    $q_e = \int_e \sigma |\nabla\varphi|^2 / (\mathrm{scale}^2 |e|)$, whose
    cotangent is the P0 weight $w$:

    .. math::

        g_\varphi = [c_\varphi + u_\varphi + \mathrm{scale}\,A^T \chi c_I]_f,
        \quad
        g_T = [c_T + c_r + u_T + \mathrm{scale}\,J_{\varphi T}^T \chi c_I]_f,

    .. math::

        g_V = c_V + \chi^T (c_\varphi + u_\varphi)
            + \mathrm{scale}\,\chi^T A^T \chi c_I,

    with $u_\varphi = 2\int w\sigma\nabla\varphi\cdot\nabla v$ and $u_T =
    \int w\sigma' |\nabla\varphi|^2 v$ the Joule output's own derivatives. A
    conductivity $\sigma$ (its law's parameter, or a constant region's value)
    enters through

    .. math::

        \int \partial_p\sigma\,\bigl(\nabla\varphi\cdot\nabla\Psi
            + (\Lambda_T + w)|\nabla\varphi|^2\bigr),\quad
        \Psi = \mathrm{scale}\,\chi (c_I - m\Lambda_V) - \Lambda_\varphi,

    ($m = 1$ for a current drive, $V$ for a power drive, no $V$ term for a
    voltage drive). The thermal conductivity, the heat sources and the thermal
    boundary values act on the thermal row alone, as for `SteadyThermalRule`
    with the multiplier $\Lambda_T$; a fixed temperature also moves the
    other rows through $J_{\varphi T}$ and the output $I$.
    """

    def __init__(  # noqa: PLR0917
        self,
        rule: ElectroThermalRule,
        model: Model,
        built: EngineMesh,
        system: _Coupled,
        entry: Entry,
        cotangents: dict[str, np.ndarray],
        wanted: frozenset,
    ) -> None:
        self.rule, self.model, self.built, self.system = rule, model, built, system
        self.entry, self.wanted = entry, wanted
        self.cotangents = cotangents
        self.explicit: dict[tuple, np.ndarray] = {}
        self.pairs: list[FieldPair | LoadField | Integrated] = []

    def ct(self, name: str, size: int) -> np.ndarray:
        """The cotangent of output ``name`` (zeros if absent)."""
        if name not in self.cotangents:
            return np.zeros(size)
        return np.asarray(self.cotangents[name], dtype=float)

    # --- the Joule output --------------------------------------------------------

    def _joule_weights(self) -> np.ndarray | None:
        r"""The per-element weight of a Joule density cotangent, gfem order.

        :math:`q_e = \int_e \sigma |\nabla\varphi|^2 / (\mathrm{scale}^2 |e|)`
        (`ElectroThermalRule._joule_density`), so a cotangent :math:`c_e` weighs
        the element's integral by :math:`c_e / (\mathrm{scale}^2 |e|)`.
        """
        rule, built = self.rule, self.built
        n = len(self.model.mesh.tetrahedra)
        c = self.ct("joule", n).copy()
        c[~rule.domain.conducting] = 0.0
        if not c.any():
            return None
        l2 = ngs.L2(built.mesh, order=0)
        q = l2.TestFunction()
        volume = ngs.LinearForm(l2)
        volume += q * quadrature.dx(rule.options.order)
        volume.Assemble()
        per_volume = 1.0 / (volume.vec.FV().NumPy() * built.scale**2)
        w = np.zeros(n)
        w[built.cell_order] = c[built.cell_order] * per_volume
        return w

    # --- the pass --------------------------------------------------------------

    def run(self) -> None:  # noqa: PLR0915
        """Compute ``pairs`` and ``explicit``."""
        rule, model, built, system = self.rule, self.model, self.built, self.system
        scale = system.scale
        space, phi_space = system.space, system.phi_space
        i_phi, i_t, chi = system.i_phi, system.i_t, system.chi
        n_phi, n_t, n_term = len(i_phi), len(i_t), system.n_terminals
        fields = self.entry.fields
        temperature, rise = fields["temperature"], fields["rise"]
        x = np.concatenate([fields["potential"][i_phi], temperature[i_t]])
        if system.unknown_v:
            x = np.concatenate([x, np.asarray(fields["voltage"], dtype=float)])
        b = system.blocks(x, 1.0)
        a, phi_t = b.a, b.phi_t
        volts = np.asarray(b.volts, dtype=float)
        order = rule.options.order
        c_t, c_r = self.ct("temperature", space.ndof), self.ct("rise", space.ndof)
        c_phi = self.ct("potential", phi_space.ndof)
        c_v, c_i = self.ct("voltage", n_term), self.ct("current", n_term)
        w = self._joule_weights()
        wcf = p0(built, np.zeros(len(model.mesh.tetrahedra)) if w is None else w)
        u_phi, u_t = np.zeros(phi_space.ndof), np.zeros(space.ndof)
        if w is not None:
            conduct = support_region(
                built, model.mesh, rule.domain.regions, rule.domain.excluded
            )
            dx = quadrature.dx(order, definedon=conduct)
            grad = ngs.grad
            f_phi = ngs.LinearForm(phi_space)
            f_phi += (
                2.0 * wcf * system.sigma_q * grad(system.phi)
                * grad(phi_space.TestFunction()) * dx
            )  # fmt: skip
            f_phi.Assemble()
            u_phi = f_phi.vec.FV().NumPy().copy()
            f_t = ngs.LinearForm(space)
            f_t += (
                wcf * system.dsigma_q * (grad(system.phi) * grad(system.phi))
                * space.TestFunction() * dx
            )  # fmt: skip
            f_t.Assemble()
            u_t = f_t.vec.FV().NumPy().copy()
        # the direct (explicit-in-state) parts of the output cotangents
        chi_ci = chi @ c_i
        phi_out = c_phi + u_phi
        g_phi = phi_out[i_phi] + scale * (a.T @ chi_ci)[i_phi]
        d_t = c_t + c_r + u_t + scale * (phi_t.T @ chi_ci)
        d_v = c_v + chi.T @ phi_out + scale * (chi.T @ (a.T @ chi_ci))
        parts = [g_phi, d_t[i_t]]
        if system.unknown_v:
            parts.append(d_v)
        g = np.concatenate(parts)
        lam = np.zeros(len(g))
        if g.any():
            handle = _Scaled(system.jacobian(x, 1.0))
            try:
                lam = handle.solve(g, transpose=True)
            finally:
                handle.free()
        lam_phi = np.zeros(phi_space.ndof)
        lam_phi[i_phi] = lam[:n_phi]
        lam_t = np.zeros(space.ndof)
        lam_t[i_t] = lam[n_phi : n_phi + n_t]
        lam_v = lam[n_phi + n_t :] if system.unknown_v else np.zeros(n_term)
        # dR_V / d(volts) multiplier of a power drive's row (V I - P)
        m_v = volts if system.drive in ("power", "power_per_length") else 1.0
        self._thermal_side(temperature, rise, lam_t, d_t, b, lam_phi, lam_v * m_v)
        self._drive(lam_v, d_v, lam_phi, lam_t, b)
        self._conductivity(b, lam_t, w, scale * (chi @ (c_i - m_v * lam_v)) - lam_phi)

    # --- the drive ---------------------------------------------------------------

    def _drive(
        self,
        lam_v: np.ndarray,
        d_v: np.ndarray,
        lam_phi: np.ndarray,
        lam_t: np.ndarray,
        b: SimpleNamespace,
    ) -> None:
        """The drive amount's cotangent (``DRIVE_KIND``)."""
        if DRIVE_KIND not in self.wanted:
            return
        system, rule = self.system, self.rule
        if system.unknown_v:
            # R_V = I - I_target (or V I - P_target): dR_V/dd = -1
            value = lam_v
        else:
            # V = d: the potential's lift and the outputs read it; the rows of
            # the potential and the temperature through chi
            a_chi = (b.a @ system.chi)[system.i_phi]
            t_chi = (b.t_phi @ system.chi)[system.i_t]
            value = d_v - a_chi.T @ lam_phi[system.i_phi] - t_chi.T @ lam_t[system.i_t]
        if system.drive == "power_per_length":
            value = value * rule._mesh.section_thickness  # noqa: SLF001
        self.explicit[DRIVE_KIND] = np.asarray(value, dtype=float)

    # --- conductivities ----------------------------------------------------------

    def _conductivity(
        self,
        b: SimpleNamespace,
        lam_t: np.ndarray,
        w: np.ndarray | None,
        psi: np.ndarray,
    ) -> None:
        r"""The electrical conductivity's law parameters and constant regions.

        The integrand is $\nabla\varphi\cdot\nabla\Psi + (\Lambda_T + w)
        |\nabla\varphi|^2$ (see the class doc), per element for a constant
        region, per rule point for a law's parameters.
        """
        rule, model, built, system = self.rule, self.model, self.built, self.system
        props = {k[2] for k in self.wanted if k[0] == "material"}
        kinds = [
            k
            for k in self.wanted
            if k[0] == "temperature_law" and k[2] == "conductivity"
        ]
        if "conductivity" not in props and not kinds:
            return
        order = rule.options.order
        conduct = support_region(
            built, model.mesh, rule.domain.regions, rule.domain.excluded
        )
        dx = quadrature.dx(order, definedon=conduct)
        phi_gf, psi_gf = (
            ngs.GridFunction(system.phi_space),
            ngs.GridFunction(system.phi_space),
        )
        phi_gf.vec.FV().NumPy()[:] = b.phi
        psi_gf.vec.FV().NumPy()[:] = psi
        lam_gf = ngs.GridFunction(system.space)
        lam_gf.vec.FV().NumPy()[:] = lam_t
        wcf = p0(built, np.zeros(len(model.mesh.tetrahedra)) if w is None else w)
        grad = ngs.grad
        integrand = (
            grad(phi_gf) * grad(psi_gf)
            + (lam_gf + wcf) * (grad(phi_gf) * grad(phi_gf))
        )  # fmt: skip
        if "conductivity" in props:
            l2 = ngs.L2(built.mesh, order=0)
            q = l2.TestFunction()
            form = ngs.LinearForm(l2)
            form += integrand * q * dx
            form.Assemble()
            per_element = np.zeros(len(model.mesh.tetrahedra))
            per_element[built.cell_order] = form.vec.FV().NumPy()
            self.pairs.append(Integrated({"joule": per_element}))
        if not kinds:
            return
        irs = system.sigma_q.space
        form = ngs.LinearForm(irs)
        form += integrand * irs.TestFunction() * dx
        form.Assemble()
        weighted = form.vec.FV().NumPy().copy()
        t_q = system.sigma(b.t_full)["t_q"]
        for region, law, dofs in system.laws:
            mine = [k for k in kinds if k[1] == region]
            if not mine:
                continue
            leaves = {
                name: jnp.asarray(value, dtype=float) for name, value in law_leaves(law)
            }
            at = jnp.asarray(t_q[dofs])

            def value(
                leaves: dict[str, Any], law: TemperatureLaw = law, at: Any = at
            ) -> Any:
                return dataclasses.replace(law, **leaves)._evaluate(at, xp=jnp)  # noqa: SLF001

            _, pull = jax.vjp(value, leaves)
            (grads,) = pull(jnp.asarray(weighted[dofs]))
            for kind in mine:
                self.explicit[kind] = np.asarray(grads[kind[3]])

    # --- the thermal side ----------------------------------------------------------

    def _thermal_side(  # noqa: PLR0917
        self,
        temperature: np.ndarray,
        rise: np.ndarray,
        lam_t: np.ndarray,
        d_t: np.ndarray,
        b: SimpleNamespace,
        lam_phi: np.ndarray,
        lam_v: np.ndarray,
    ) -> None:
        """The thermal conductivity, the heat sources and the thermal boundary values.

        ``lam_v`` is the voltage rows' multiplier already times the row's
        slope in the voltage (see `run`). The heated state carries the
        multiplier ``lam_t`` and the direct cotangent ``d_t``; the
        source-free state, a thermal root of its own, the multiplier of
        ``-c_rise`` on `_Conduction`.
        """
        rule, model, built, system = self.rule, self.model, self.built, self.system
        thermal, space = system.thermal, system.space
        order = rule.options.order
        props = {k[2] for k in self.wanted if k[0] == "material"}
        law_kinds = [k for k in self.wanted if k[0] == "temperature_law"]
        thermal_kinds = {k for k in self.wanted if is_thermal_value(k)}
        domain = rule._domain(model, built)  # noqa: SLF001
        if "thermal_conductivity" in props:
            self.pairs.append(
                FieldPair(
                    space=space,
                    left=-lam_t[:, None],
                    right=temperature[:, None],
                    weights={"conduction": 1.0},
                    order=order,
                    domain=domain,
                )
            )
        if LOAD_KINDS & self.wanted:
            self.pairs.append(LoadField(space, lam_t, order, domain, length_power=2))
        _add(
            self.explicit, thermal.law_cotangents(domain, temperature, lam_t, law_kinds)
        )
        plain = {
            k
            for k in thermal_kinds
            if k[2] in ("coefficient", "ambient", "flux", "emissivity")
        }
        fixed = thermal_kinds - plain
        if plain:
            _add(
                self.explicit,
                rule._newton_boundary(  # noqa: SLF001
                    model, built, space, thermal, temperature, lam_t, d_t, plain
                ),
            )
        for kind in fixed:
            surface = model.boundaries[kind[1]].surface
            chi_s = rule._unit_lift(built, space, surface)  # noqa: SLF001
            read = d_t @ chi_s
            i_phi, i_t = system.i_phi, system.i_t
            through = lam_phi[i_phi] @ (b.phi_t[i_phi] @ chi_s)
            through += lam_t[i_t] @ (b.j_t[i_t] @ chi_s)
            if system.unknown_v:
                through += lam_v @ (system.scale * (system.chi.T @ (b.phi_t @ chi_s)))
            _add(self.explicit, {kind: np.asarray(read - through)})
        # the source-free state: the rise is the heated state less its own root
        c_r = self.ct("rise", space.ndof)
        uniform = rule.boundaries.uniform is not None
        reads_sf = bool(thermal_kinds) or (
            not uniform and ("thermal_conductivity" in props or law_kinds)
        )
        if not (c_r.any() and reads_sf):
            return
        t_sf = temperature - rise
        mu = thermal.adjoint(t_sf, -c_r)
        if not uniform:
            if "thermal_conductivity" in props:
                self.pairs.append(
                    FieldPair(
                        space=space,
                        left=-mu[:, None],
                        right=t_sf[:, None],
                        weights={"conduction": 1.0},
                        order=order,
                        domain=domain,
                    )
                )
            _add(self.explicit, thermal.law_cotangents(domain, t_sf, mu, law_kinds))
        if thermal_kinds:
            _add(
                self.explicit,
                rule._newton_boundary(  # noqa: SLF001
                    model, built, space, thermal, t_sf, mu, -c_r, thermal_kinds
                ),
            )


class ElectroThermalRule(SteadyThermalRule):
    """Host-side forward of an `ElectroThermal` problem on a `Model`.

    It is a `SteadyThermalRule` for what the two share (the boundary data,
    the thermal space and loads, the source-free temperature) but builds the
    system itself: the Newton iteration is on the potential, the temperature
    and the terminal voltages together.
    """

    form = "electro_thermal"
    problem_name = "electro-thermal"
    #: Both conductivities may follow the temperature.
    temperature_laws: ClassVar[frozenset[str]] = frozenset(
        {"thermal_conductivity", "conductivity"}
    )
    #: Outputs whose cotangents the backward pass handles.
    differentiable_outputs: frozenset[str] = frozenset(
        {"temperature", "rise", "potential", "voltage", "current", "joule"}
    )
    spec: ElectroThermal

    def __init__(
        self, model: Model, problem: ElectroThermal, options: SolverOptions
    ) -> None:
        """Check that the problem fits the model (see `gfem.ElectroThermal`).

        Raises:
            TypeError: ``problem`` is not an `ElectroThermal`.
            NotImplementedError: An explicit iterative linear solver, a
                periodic pair, a GPU, or a tensor conductivity.
            MissingMaterialPropertyError: A region of the thermal domain has
                no ``thermal_conductivity``.
            ValueError: A drive that does not fit the mesh; no conductor, a
                terminal off the conductors, a conductor outside the thermal
                domain, a conductor of zero conductivity; a piece of the
                thermal domain with no heat sink; a heat source on an
                excluded region.
        """
        if not isinstance(problem, ElectroThermal):
            raise TypeError(f"Expected gfem.ElectroThermal, got {problem!r}.")
        if options.linear_solver not in ("auto", "direct"):
            raise NotImplementedError(
                "ElectroThermal solves by Newton on a nonsymmetric Jacobian, which "
                "only the direct linear solver factors: got "
                f"linear_solver={options.linear_solver!r}. Use "
                "SolverOptions(linear_solver='direct') (or 'auto')."
            )
        # the base class's checks, not SteadyThermalRule's (which reads a
        # SteadyThermal)
        ThermalRule.__init__(self, model, problem, options)
        _check_sinks(model, self.active, self.boundaries.sinks)
        mesh = model.mesh
        _check_per_length(
            problem.drive,
            mesh.section_thickness,
            "ElectroThermal",
            extensive=("voltage", "power"),
            per_length="power_per_length",
            total="power",
            mesh_3d="this model's mesh is 3D",
        )
        for _, surfaces in problem.terminals:
            for s in surfaces:
                _check_surface(model, s, "terminal", "ElectroThermal")
        for s in problem.ground:
            _check_surface(model, s, "ground", "ElectroThermal")
        _check_apart(model, problem.terminals, problem.ground, "ElectroThermal")
        #: Surfaces at a fixed potential: the terminals and the ground.
        self.fixed = tuple(
            sorted({s for _, ss in problem.terminals for s in ss}.union(problem.ground))
        )
        self.domain = conductors(model, problem, owner="ElectroThermal")
        self._check_conductors(model)

    def _check_conductors(self, model: Model) -> None:
        """The conductors lie in the thermal domain and are scalar and positive.

        Raises:
            ValueError: A conductor outside the thermal domain, or an element
                of a conductor with no positive conductivity.
            NotImplementedError: A conductor with a tensor conductivity.
        """
        mesh = model.mesh
        outside = self.domain.conducting & ~self.active
        if outside.any():
            where = _region_of(mesh, np.flatnonzero(outside))
            raise ValueError(
                f"ElectroThermal: the conductor {where!r} is excluded from "
                "thermal problems, so its Joule heat would have nowhere to go. "
                f"Keep {where!r} in the thermal domain (drop it from "
                'excluded={"thermal": ...}), or from DC conduction '
                '(excluded={"dc_conduction": ...}) if it carries no current.'
            )
        for region, material in model.materials.items():
            if (
                region in mesh.volumes
                and self.domain.conducting[mesh.elements(region)].any()
                and _is_tensor(material)
            ):
                raise NotImplementedError(
                    f"ElectroThermal reads a scalar conductivity, but region "
                    f"{region!r} gives principal values or axes (a tensor). Give "
                    "it one value, or solve gfem.DCConduction and "
                    "gfem.joule_heating, which take a tensor."
                )
        if is_traced(tuple(model.materials.values())):
            return
        values = element_values(
            model, "conductivity", per_axis=0.0, temperature_law=np.nan
        )
        # a law element is NaN here: positive by construction
        bad = self.domain.conducting & ~np.isnan(values) & ~(values > 0)
        if bad.any():
            where = _region_of(mesh, np.flatnonzero(bad))
            raise ValueError(
                f"ElectroThermal: {int(bad.sum())} element(s) of the conducting "
                f"volume {where!r} have conductivity <= 0, which leaves their "
                "potential undetermined. Give every element of a conductor a "
                "positive conductivity, or exclude the region from DC conduction "
                f'(excluded={{"dc_conduction": ({where!r},)}}) if it carries no '
                "current."
            )

    def _conductor_laws(self, model: Model) -> dict[str, TemperatureLaw]:
        """The temperature laws of the conductors' conductivity, by region."""
        mesh = model.mesh
        laws: dict[str, TemperatureLaw] = {}
        for region in temperature_law_regions(model, "conductivity"):
            law = model.materials[region].conductivity
            if (
                isinstance(law, TemperatureLaw)
                and region in mesh.volumes
                and self.domain.conducting[mesh.elements(region)].any()
            ):
                laws[region] = law
        return laws

    def _drive_values(self) -> np.ndarray:
        """The drive's amounts as a host array: per terminal, or the one power (W)."""
        spec = self.spec
        # a transformed solve's host copy holds the drive as a leaf of its
        # `ElectroLoads`; its `spec` holds the tracers
        problem = self.problem
        value = (
            problem.drive
            if isinstance(problem, ElectroLoads)
            else getattr(spec, spec.drive)
        )
        total = np.atleast_1d(np.asarray(value, dtype=float))
        if spec.drive == "power_per_length":
            total = total * self._mesh.section_thickness
        return total

    def _phi_free(self, space: ngs.FESpace) -> ngs.BitArray:
        return free_dofs(space, self._mesh, self.domain.pinned)

    def _phi_space(self, model: Model) -> ngs.FESpace:
        space, _ = dirichlet_h1(
            model.mesh,
            _DC,
            self.domain.regions,
            self.domain.excluded,
            order=self.options.order,
            fixed=self.fixed,
        )
        return space

    # --- the solve --------------------------------------------------------------

    def vjp_problem(self, problem: Any) -> ElectroLoads:
        """The problem's differentiable leaves: the heat densities and the drive."""
        loads = super().vjp_problem(problem)
        drive = jnp.asarray(getattr(problem, problem.drive), jnp.float64)
        return ElectroLoads(loads.density, loads.face_density, drive=drive)

    def role(self, kind: tuple) -> str:
        """``"read"`` if the solve depends on input ``kind``.

        As `ThermalRule.role`, with the potential's ``conductivity`` read too.
        """
        return input_role(
            kind,
            unread=_UNREAD,
            properties=("thermal_conductivity", "conductivity"),
        )

    def forward(
        self, model: Model, *, keep: bool, request: SolveRequest | None = None
    ) -> tuple[dict[str, np.ndarray], Entry | None]:
        """Solve the coupled system.

        Returns:
            The outputs ``temperature`` and ``rise`` (K, thermal DOFs),
            ``potential`` (V, conductor DOFs), ``voltage`` (V) and
            ``current`` (A) per terminal and ``joule`` (W/m^3, per
            tetrahedron), and the cache entry (``fields``: temperature and
            rise) or ``None``.

        Raises:
            ThermalConvergenceError: Newton, with drive continuation, did not
                converge.
        """
        del request
        self._bind(model)
        mesh = model.mesh
        check_properties(model, self.active, self.reads)
        density, face = self._checked_loads(mesh)
        self._check_conductors(model)
        with task_manager(self.options.threads):
            space, built = self._space(model)
            phi_space = self._phi_space(model)
            free = free_mask(space.FreeDofs(), space.ndof)
            source = self._source_load(built, space, density, face)
            lift, boundary = self._boundary_data(built, space)
            thermal = _Conduction(self, model, built, space, free)
            system = _Coupled(
                self,
                model,
                built,
                space=space,
                phi_space=phi_space,
                thermal=thermal,
                load=source + boundary,
                lift=lift,
            )
            try:
                t0 = self._source_free_state(thermal, built, space, lift, boundary)
                x = self._newton(system, t0)
                outputs = self._outputs(model, system, t0, x)
                # the source-free state is solved (and read) only when the
                # boundary data differ; a uniform one is a constant
                solved = [] if self.boundaries.uniform is not None else [t0]
                self._warn_ranges(system, outputs["temperature"], *solved)
            finally:
                system.free_handle()
                thermal.release()
        entry = None
        if keep:
            entry = Entry(
                physics=self.physics,
                handle=None,
                fields={
                    "temperature": outputs["temperature"],
                    "rise": outputs["rise"],
                    "potential": outputs["potential"],
                    "voltage": outputs["voltage"],
                },
            )
        return outputs, entry

    # --- the gradients ----------------------------------------------------------

    def terms(self, model: Model, *, nodes: bool) -> list[Term]:  # noqa: ARG002
        """The two conductivities' forms: ``conduction`` (thermal) and ``joule``.

        A law region's elements take the placeholder 0, as no conduction or
        joule pair reads them: the law parameters are `_Adjoint`'s own terms.
        """
        _, built = self._space(model)
        k = element_values(model, "thermal_conductivity", temperature_law=0.0)
        sigma = element_values(model, "conductivity", per_axis=0.0, temperature_law=0.0)
        return [
            Term(
                "conduction",
                "gradient",
                coefficient=p0(built, np.where(self.active, k, 0.0)),
                derivatives={
                    "thermal_conductivity": Derivative(1.0, holomorphic=False)
                },
            ),
            Term(
                "joule",
                "gradient",
                coefficient=p0(built, np.where(self.domain.conducting, sigma, 0.0)),
                derivatives={"conductivity": Derivative(1.0, holomorphic=False)},
            ),
        ]

    def backward(
        self,
        model: Model,
        entry: Entry,
        cotangents: dict[str, np.ndarray],
        *,
        wanted: frozenset | None = None,
    ) -> list[FieldPair | LoadField | Integrated]:  # ty: ignore[invalid-method-override]
        r"""Fold the output cotangents into pairs, a load and explicit terms.

        One transpose solve of the converged block Jacobian (`_Adjoint`), and a
        thermal one for the source-free temperature under a rise cotangent.
        The conduction and joule pairs, the heat load and the
        conductivity integrals are the returned list; the law parameters,
        the drive and the thermal boundary values are `explicit_problem`'s.
        """
        self._bind(model)
        wanted = wanted or frozenset()
        with task_manager(self.options.threads):
            space, built = self._space(model)
            phi_space = self._phi_space(model)
            free = free_mask(space.FreeDofs(), space.ndof)
            lift, _ = self._boundary_data(built, space)
            thermal = _Conduction(self, model, built, space, free)
            system = _Coupled(
                self,
                model,
                built,
                space=space,
                phi_space=phi_space,
                thermal=thermal,
                load=np.zeros(space.ndof),
                lift=lift,
            )
            adjoint = _Adjoint(self, model, built, system, entry, cotangents, wanted)
            try:
                adjoint.run()
            finally:
                system.free_handle()
                thermal.release()
        self._explicit = adjoint.explicit
        return adjoint.pairs

    def _source_free_state(
        self,
        thermal: _Conduction,
        built: EngineMesh,
        space: ngs.FESpace,
        lift: np.ndarray,
        load: np.ndarray,
    ) -> np.ndarray:
        """The temperature of the boundary data alone (drive off, ``heat`` off).

        The uniform constant when the boundary data share one value (exactly,
        as `SteadyThermal`'s), else a Newton solve with the sources off, from
        the linear solve at the mean of the fixed temperatures and ambients.
        """
        uniform = self.boundaries.uniform
        if uniform is not None:
            return self._constant(space, uniform)
        flat = self._constant(space, self._mean_temperature(built))
        boundary_mass = thermal.boundary_operator(flat) @ flat

        def lift_at(s: float) -> np.ndarray:
            return flat + s * (lift - flat)

        def force_at(s: float) -> np.ndarray:
            return s * load + (1.0 - s) * boundary_mass

        return thermal.solve(
            lift_at, force_at, base=flat, reference=flat, what="source-free"
        )

    def _newton(self, system: _Coupled, t0: np.ndarray) -> np.ndarray:
        """The solved state ``[phi_free, T_free, V]``.

        Starts from the Picard guess of the full drive; a failure ramps the
        drive amplitude from the zero state (`newton.continuation`).
        """
        zero = self._zero_state(system, t0)
        guess = system.guess(t0, 1.0)
        first = [True]

        def solve_at(s: float, x: np.ndarray) -> newton.NewtonOutcome:
            if first[0] and s == 1.0 and guess is not None:
                x = guess
            first[0] = False
            return system.solve_at(s, x)

        out = newton.continuation(solve_at, zero, problem=self.problem_name)
        if not out.converged:
            raise ThermalConvergenceError(self._failure(system, out))
        return out.x

    def _zero_state(self, system: _Coupled, t0: np.ndarray) -> np.ndarray:
        """The state a ramp starts from: the drive off, ``t0`` and no potential.

        A current or power drive starts from the Picard state of a small
        amplitude instead: at no potential the potential rows have a null
        scale, which would make every step of the ramp look infinitely bad
        to `newton.newton`, and a power drive's voltage row is singular there.
        """
        if system.unknown_v:
            small = system.guess(t0, _RAMP_START)
            if small is not None:
                return small
        n_phi = len(system.i_phi)
        x = np.zeros(
            n_phi + len(system.i_t) + (system.n_terminals if system.unknown_v else 0)
        )
        x[n_phi : n_phi + len(system.i_t)] = t0[system.i_t]
        return x

    def _failure(self, system: _Coupled, out: newton.ContinuationOutcome) -> str:
        n_phi = len(system.i_phi)
        t_full = system.t_full(out.x[n_phi : n_phi + len(system.i_t)])
        peak = float(np.max(t_full[system.thermal._vertices]))  # noqa: SLF001
        drive = self.spec.drive
        steps = out.smallest_step
        message = (
            f"ElectroThermal: Newton did not converge after {out.iterations} "
            f"iterations; last scaled residual {out.outcome.scaled_residual:.3e}, "
            f"highest temperature reached {peak:.6g} K. Drive continuation was "
            f"tried (smallest step {steps:g}, solved up to {out.reached:g} of the "
            f"{drive}). "
        )
        rising = [
            region
            for region, law, _ in system.laws
            if float(np.min(law._slope(np.array([max(peak, 1.0)]), xp=np))) < 0  # noqa: SLF001
        ]
        if drive in ("current", "power", "power_per_length") and rising:
            message += (
                "Thermal runaway: the resistance of "
                f"{', '.join(repr(r) for r in rising)} grows with the "
                "temperature, so beyond a critical drive the heat it makes "
                "outgrows what the device can remove and no steady state exists. "
                "Lower the current or the power, drive by voltage (which limits "
                "itself), or cool the device (a larger heat transfer coefficient "
                "or a nearer fixed temperature). "
            )
        message += (
            "Otherwise refine the mesh, lower the drive, or check the range of "
            "the temperature laws."
        )
        return message

    def _outputs(
        self, model: Model, system: _Coupled, t0: np.ndarray, x: np.ndarray
    ) -> dict[str, np.ndarray]:
        n_phi, n_t = len(system.i_phi), len(system.i_t)
        t_full = system.t_full(x[n_phi : n_phi + n_t])
        phi = system.phi_full(x, 1.0)
        state = system.sigma(t_full)
        a = system._stiff(state)  # noqa: SLF001
        current = system.scale * (system.chi.T @ (a @ phi))
        return {
            "temperature": t_full,
            "rise": t_full - t0,
            "potential": phi,
            "voltage": np.asarray(system.volts(x, 1.0), float).copy(),
            "current": np.asarray(current, float),
            "joule": self._joule_density(model, system, state, phi),
        }

    def _joule_density(
        self, model: Model, system: _Coupled, state: dict[str, Any], phi: np.ndarray
    ) -> np.ndarray:
        """The Joule power density per tetrahedron (W/m^3), the exact element mean.

        One P0 linear form on the pinned rule over the element volume, as
        `DCConductionRule` does for its dissipation; zero off the conductors.
        """
        built = system.built
        order = self.options.order
        l2 = ngs.L2(built.mesh, order=0)
        q = l2.TestFunction()
        system.sigma_q.vec.FV().NumPy()[:] = state["sigma"]
        system._set_phi(phi)  # noqa: SLF001
        form = ngs.LinearForm(l2)
        form += (
            system.sigma_q
            * ngs.grad(system.phi)
            * ngs.grad(system.phi)
            * q
            * quadrature.dx(order)
        )
        form.Assemble()
        volume = ngs.LinearForm(l2)
        volume += q * quadrature.dx(order)
        volume.Assemble()
        # file units: int_e sigma grad . grad / |e| is in S/m per file unit^2
        per_volume = 1.0 / (volume.vec.FV().NumPy() * built.scale**2)
        out = np.zeros(len(model.mesh.tetrahedra))
        out[built.cell_order] = form.vec.FV().NumPy() * per_volume
        out[~self.domain.conducting] = 0.0
        return out

    def _warn_ranges(
        self, system: _Coupled, temperature: np.ndarray, *others: np.ndarray
    ) -> None:
        """Warn once when a table law is read outside its temperatures.

        ``temperature`` is the heated state; ``others`` are the further solved
        states (the source-free one), whose reads count in the same warning.
        """
        rows = [
            (region, "thermal_conductivity", law, dofs)
            for region, law, dofs in system.thermal.laws
        ] + [(region, "conductivity", law, dofs) for region, law, dofs in system.laws]
        spans: dict[tuple[str, str], tuple[Any, float, float]] = {}
        for full in (temperature, *others):
            state = system.sigma(full)
            if not state["ok"]:
                continue
            for region, name, law, dofs in rows:
                if law._range is None:  # noqa: SLF001
                    continue
                t_q = state["t_q"][dofs]
                low, high = float(t_q.min()), float(t_q.max())
                old = spans.get((region, name))
                spans[region, name] = (
                    law,
                    low if old is None else min(low, old[1]),
                    high if old is None else max(high, old[2]),
                )
        lines = []
        for (region, name), (law, low, high) in spans.items():
            span = law._range  # noqa: SLF001
            if low < span[0] or high > span[1]:
                lines.append(
                    f"region {region!r} {name}: table {span[0]:g} to "
                    f"{span[1]:g} K, solved {low:.6g} to {high:.6g} K"
                )
        if lines:
            warnings.warn(
                "ElectroThermal read a temperature-dependent property outside its "
                "table, where the table holds its end value: "
                + "; ".join(lines)
                + ". Extend the table over the temperatures reached, or filter "
                "gfem.TemperatureRangeWarning.",
                TemperatureRangeWarning,
                stacklevel=5,
            )

    # --- the result ------------------------------------------------------------

    def output_specs(self, model: Model) -> dict[str, jax.ShapeDtypeStruct]:
        """Shape and dtype of each forward output (from the mesh topology)."""
        n = self._ndof()
        mesh = model.mesh
        still = self.still_mesh()
        with task_manager(self.options.threads):
            _, phi_space, _ = fe_space(
                still,
                self.domain.regions,
                self.domain.excluded,
                "h1",
                self.options.order,
            )
        count = len(self.spec.terminals)
        return {
            "temperature": jax.ShapeDtypeStruct((n,), jnp.float64),
            "rise": jax.ShapeDtypeStruct((n,), jnp.float64),
            "potential": jax.ShapeDtypeStruct((phi_space.ndof,), jnp.float64),
            "voltage": jax.ShapeDtypeStruct((count,), jnp.float64),
            "current": jax.ShapeDtypeStruct((count,), jnp.float64),
            "joule": jax.ShapeDtypeStruct((len(mesh.tetrahedra),), jnp.float64),
        }

    def result(self, outputs: dict) -> ElectroThermalResult:
        """The public result from the forward outputs."""
        mesh = self._mesh
        problem = self.spec
        joule = jnp.asarray(outputs["joule"])
        density = joule + source_density(problem, mesh)
        face = source_face_density(problem, mesh)
        heat = Field(
            coefficients=density[self.heat_order()],
            mesh=mesh,
            quantity="q",
            unit="W/m^3",
            space="l2",
            order=0,
            support=self.regions,
            _excluded=self._excluded,
        )
        power = jnp.sum(density * _tet_volumes(mesh)) + jnp.sum(
            face * _triangle_areas(mesh)
        )
        sheets = any(s._face_density is not None for s in problem.heat)  # noqa: SLF001
        potential = Field(
            coefficients=jnp.asarray(outputs["potential"]),
            mesh=mesh,
            quantity="V",
            unit="V",
            space="h1",
            order=self.options.order,
            support=self.domain.regions,
            _excluded=self.domain.excluded,
        )
        return ElectroThermalResult(
            temperature=self._field(outputs["temperature"], "T"),
            rise=self._field(outputs["rise"], "dT"),
            heat=heat,
            power=power,
            _thickness=mesh.section_thickness,
            _face_heat=face if sheets else None,
            potential=potential,
            terminals=problem.terminal_names,
            voltage=jnp.asarray(outputs["voltage"]),
            current=jnp.asarray(outputs["current"]),
        )
