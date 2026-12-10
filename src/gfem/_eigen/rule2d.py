r"""Eigenmode rule of a 2D mesh: the scalar field normal to the plane, in H1.

A 2D eigenmode solve runs the eigen search of `gfem._eigen.rule` on the scalar
operator of `gfem._engine.driven2d`, for the polarization of
``Eigenmode(polarization=...)``. The seed, the shift-invert solves, the
refinement and the backward pass for :math:`\omega` are the 3D ones; what
differs is the operator, the null space the search keeps out, the electric
energy and the result:

- The static null space of :math:`T(0)` is not a set of gradients but the
  constant of every component of the solve domain that nothing fixes: a
  component with no essential DOF and no absorbing line (Hz inside perfect
  conductors, Ez with the default magnetic walls). The constant solves
  :math:`T(k) x = 0` at :math:`k = 0` and would come back as a mode at a
  target below the first one. `FloatingConstants` projects it out, the
  :math:`M`-orthogonal analogue of the divergence-free projection, with
  :math:`M` the phase form (:math:`\operatorname{Re}\varepsilon_r` in Ez,
  :math:`\operatorname{Re}\mu_r` in Hz): a mode is :math:`M`-orthogonal to
  the constant because :math:`\mathbf 1^T T(k) x = -k^2\,\mathbf 1^T M x`.
- The electric energy of a mode per metre along :math:`z` is
  :math:`\tfrac12\varepsilon_0\int\operatorname{Re}\varepsilon_r|E_z|^2\,dA`
  in Ez and
  :math:`\int \operatorname{Re}\varepsilon_c\,|\nabla H_z|^2\,dA /
  (2\omega^2\varepsilon_0|\varepsilon_c|^2)` in Hz, with
  :math:`\varepsilon_c` and :math:`\omega` at the mode's
  :math:`\operatorname{Re}\omega`.
"""

from __future__ import annotations

import dataclasses
from typing import Any

import ngsolve as ngs
import numpy as np
import scipy.constants as const
import scipy.sparse as sp
from scipy.sparse.csgraph import connected_components

from gfem._boundaries import Absorbing, WavePort
from gfem._dim2 import _named, _refusal, refuse_anisotropic
from gfem._eigen.rule import _MODE_FIELD, EigenmodeRule
from gfem._engine import dispersion, points, quadrature
from gfem._engine.coefficients import coefficient, element_values
from gfem._engine.driven import DrivenOperator, PortDesign
from gfem._engine.driven2d import (
    _HZ_FREQUENCY_DEPENDENT,
    _NO_GRADIENTS,
    _check_lines,
    _check_materials,
    _constant_ends,
    driven2d_operator,
)
from gfem._engine.eigen import element_energy, matvec, real_eps
from gfem._pml import Stretch
from gfem.model import Model
from gfem.options import SolverOptions
from gfem.problems import _POLARIZATIONS, Eigenmode
from gfem.results import EigenmodeResult

__all__ = ["Eigenmode2DRule", "FloatingConstants"]

_PORT_REMEDY = (
    "Close the line with gfem.Absorbing for the resonance's Q, or sweep "
    "gfem.Driven(polarization=...) across the band and read the resonance "
    "from result.s.fit_rational().poles."
)


class FloatingConstants:
    r"""``x -> x - 1_c (1_c^T M x) / (1_c^T M 1_c)`` per floating component ``c``.

    A component of the solve domain's triangles (joined by shared vertices)
    floats when none of its vertices is a fixed DOF and none lies on an
    `Absorbing` line: there the constant is a null vector of every
    gradient form, and :math:`k = 0` a root. ``1_c`` is its H1 constant
    (the vertex DOFs 1, the higher-order DOFs 0), ``M`` the phase form.
    Every other component is left alone, as is the whole space when none
    floats. `energy` is :math:`M x`, which the phase rule reads.

    Args:
        model: The model.
        op: The scalar operator (its space and mesh).
        polarization: ``"Ez"`` or ``"Hz"``.
    """

    def __init__(self, model: Model, op: DrivenOperator, polarization: str) -> None:
        space, built = op.space, op.built
        weight = (
            real_eps(model)
            if polarization == "Ez"
            else np.real(element_values(model, "mu_r"))
        )
        u, v = space.TnT()
        form = ngs.BilinearForm(space, symmetric=True)
        form += (coefficient(built, weight) * u) * v * quadrature.dx(op.order)
        form.Assemble()
        self._mass = form.mat
        self._ones: list[np.ndarray] = []
        self._loads: list[np.ndarray] = []
        self._norms: list[float] = []
        for ones in self._floating(model, op):
            load = matvec(self._mass, ones).real
            self._ones.append(ones)
            self._loads.append(load)
            self._norms.append(float(ones @ load))

    @staticmethod
    def _floating(model: Model, op: DrivenOperator) -> list[np.ndarray]:
        """The H1 constant of each floating component, on the solve space."""
        mesh = model.mesh
        topology = mesh._topology  # noqa: SLF001
        cells = mesh.volume_elements[model._domain.active]  # noqa: SLF001
        if not len(cells):
            return []
        nodes = len(mesh.nodes)
        rows = cells[:, [0, 1, 2]].reshape(-1)
        cols = cells[:, [1, 2, 0]].reshape(-1)
        graph = sp.coo_matrix((np.ones(len(rows)), (rows, cols)), shape=(nodes, nodes))
        _, label = connected_components(graph, directed=False)
        used = np.unique(cells)
        lossy_tags = [
            mesh.region(b.surface).tag
            for b in model.boundaries
            if isinstance(b, Absorbing)
        ]
        lossy = np.unique(
            topology.surface_elements[np.isin(topology.surface_tags, lossy_tags)]
        )
        space, built = op.space, op.built
        # the engine's vertex number of each gfem node
        vertex = np.empty(len(built.node_order), np.int64)
        vertex[built.node_order] = np.arange(len(built.node_order))
        free = np.array(list(space.FreeDofs()), bool)  # ty: ignore[invalid-argument-type]
        dof = np.full(nodes, -1, np.int64)
        for node in used:
            dof[node] = space.GetDofNrs(ngs.NodeId(ngs.VERTEX, int(vertex[node])))[0]
        out = []
        for component in np.unique(label[used]):
            members = used[label[used] == component]
            if np.isin(members, lossy).any() or not free[dof[members]].all():
                continue
            ones = np.zeros(space.ndof)
            ones[dof[members]] = 1.0
            out.append(ones)
        return out

    def __call__(self, x: np.ndarray) -> np.ndarray:
        """``x`` without its floating constants."""
        for ones, load, norm in zip(self._ones, self._loads, self._norms, strict=True):
            x = x - ones * ((load @ x) / norm)
        return x

    def energy(self, x: np.ndarray) -> np.ndarray:
        """``M x``: the load of the phase form."""
        return matvec(self._mass, x)

    def free(self) -> None:
        """Nothing to release: the form is assembled."""


def _gradient_density(op: DrivenOperator):
    """``x -> ∫ |grad u|^2`` per element of the engine mesh (file-unit free)."""
    built = op.built
    gf = ngs.GridFunction(op.space)

    def density(x: np.ndarray) -> np.ndarray:
        gf.vec.FV().NumPy()[:] = x
        norm = ngs.Norm(ngs.grad(gf))
        return ngs.Integrate(
            norm * norm, built.mesh, order=2 * op.order, element_wise=True
        ).NumPy()

    return density


class Eigenmode2DRule(EigenmodeRule):
    """Host-side forward of an `Eigenmode` problem on a 2D `Model`.

    The eigen search of `EigenmodeRule` on the scalar operator of the
    problem's polarization, in H1, with `FloatingConstants` for the null
    space. See the module docstring.
    """

    field_space = "h1"

    def __init__(
        self,
        model: Model,
        problem: Eigenmode,
        options: SolverOptions,
        *,
        comm: Any = None,
    ) -> None:
        """Check that the problem fits the 2D model.

        Raises:
            ValueError: A natural condition on an interior line.
            NotImplementedError: A line wave port, an anisotropic material,
                an Hz material field whose permittivity depends on the
                frequency, a permittivity law, a second-order `Absorbing`
                line or symmetry planes.
        """
        if not isinstance(problem, Eigenmode):
            raise TypeError(f"Expected gfem.Eigenmode, got {problem!r}.")
        polarization = problem.polarization
        if polarization is None or polarization not in _POLARIZATIONS:
            # the solve entry checks it first
            raise ValueError(f"Unknown polarization {polarization!r}.")
        self.polarization: str = polarization
        refuse_anisotropic(model)
        for port in model.ports:
            if isinstance(port, WavePort):
                raise _refusal(f"A line {_named(port)}", _PORT_REMEDY)
        _check_lines(model, polarization)
        _check_materials(model, polarization)
        self._placeholders(model)
        #: The layer grids of two constant ends, whose pixels Hz differentiates.
        self._constant_grids = frozenset(
            r
            for r, f in points.point_blends(model).items()
            if f.blend_ends is not None and _constant_ends(f.blend_ends)
        )
        super().__init__(model, problem, options, comm=comm)

    def _placeholders(self, model: Model) -> None:
        """Refuse what the 2D eigenmode solve does not take yet.

        Raises:
            NotImplementedError: A permittivity law, a second-order
                `Absorbing` line, or symmetry planes.
        """
        if dispersion.law_regions(model):
            raise NotImplementedError(
                f"A permittivity law on a 2D eigenmode solve in {self.polarization} "
                "is not available: give the region a constant eps_r (its value at "
                "the target), or read the section as a slab with "
                "gfem.Mesh.from_gmsh_cross_section."
            )
        if any(isinstance(b, Absorbing) and b.order == 2 for b in model.boundaries):
            raise NotImplementedError(
                "A second-order Absorbing line on a 2D eigenmode solve is not "
                "available: use Absorbing(..., order=1), or gfem.Driven."
            )
        if model.symmetry_planes:
            raise NotImplementedError(
                "Symmetry planes on a 2D eigenmode solve are not available: "
                "model.replace(symmetry_planes=()) and mesh the full section."
            )

    # --- the hooks of the 3D rule -----------------------------------------------

    def _nodes_unsupported(self, model: Model) -> str | None:
        del model
        return _NO_GRADIENTS

    def _port_design(self, model: Model) -> PortDesign:
        return PortDesign.of(model, sheets=False)

    def _driven_operator(self, model: Model, stretch: Stretch | None) -> DrivenOperator:
        del stretch
        return driven2d_operator(model, self.options.order, self.polarization)  # ty: ignore[invalid-argument-type]

    def _projector(
        self, model: Model, op: DrivenOperator, stretch: Stretch | None
    ) -> FloatingConstants:
        del stretch
        return FloatingConstants(model, op, self.polarization)

    def _element_energy(
        self, model: Model, op: DrivenOperator, x: np.ndarray, k: complex
    ) -> np.ndarray:
        r"""The electric energy of ``x`` per triangle (gfem order), J/m, at ``k``.

        Ez: :math:`\tfrac12\varepsilon_0 s^2 \int\operatorname{Re}\varepsilon_r
        |E_z|^2`, the area in file units times :math:`s^2`. Hz:
        :math:`\operatorname{Re}\varepsilon_c/(2\omega^2\varepsilon_0
        |\varepsilon_c|^2) \int|\nabla H_z|^2` with :math:`\varepsilon_c` at
        :math:`\omega = \operatorname{Re} k\,c/s` (the file unit cancels).
        """
        scale = op.built.scale
        n = len(model.mesh.volume_elements)
        out = np.zeros(n)
        density = self._density.get(op)
        if self.polarization == "Ez":
            if density is None:
                density = self._density[op] = element_energy(model, op)
            out[op.built.cell_order] = (
                0.5 * const.epsilon_0 * scale**2 * np.real(density(x))
            )
            return out * self._law_factor(model, k, scale)
        if density is None:
            density = self._density[op] = _gradient_density(op)
        omega = k.real * const.c / scale
        eps = element_values(model, "eps_r").real
        tan = element_values(model, "tan_delta").real
        sigma = element_values(model, "conductivity").real
        epsc = eps * (1 - 1j * tan) - 1j * sigma / (omega * const.epsilon_0)
        weight = epsc.real / np.abs(epsc) ** 2 / (2 * omega**2 * const.epsilon_0)
        out[op.built.cell_order] = np.real(density(x))
        return out * weight

    # --- the solve_vjp interface ------------------------------------------------

    def unsupported_input(self, kind: tuple) -> str | None:
        """Why a read input cannot be differentiated here, or ``None``.

        A `MaterialField`'s values are differentiated (in Hz but a law blend's
        density, which the forward refuses); node coordinates, law parameters
        and boundary values are not.
        """
        if kind[0] != "material":
            return _NO_GRADIENTS
        if (
            self.polarization == "Hz"
            and kind[2] == "blend"
            and kind[1] not in self._constant_grids
        ):
            return _HZ_FREQUENCY_DEPENDENT
        return super().unsupported_input(kind)

    def nondifferentiable_output(
        self, name: str, kinds: frozenset[tuple] | set[tuple] = frozenset()
    ) -> str | None:
        """Why a cotangent on output ``name`` cannot be pulled back, or ``None``.

        The eigenfrequencies differentiate; the mode fields and the ratios
        do not yet on a 2D mesh.
        """
        if name in _MODE_FIELD:
            public = _MODE_FIELD[name]
            if name == "e_field" and self.polarization == "Hz":
                public = "h_fields (the normalized mode fields)"
            return (
                f"gfem cannot differentiate the eigenmode output {public!r} on a "
                "2D mesh; differentiate omega (frequency, q). Wrap it in "
                "jax.lax.stop_gradient to use its value without its derivative."
            )
        return super().nondifferentiable_output(name, kinds)

    def result(self, outputs: dict) -> EigenmodeResult:
        """The public result: Ez modes in ``e_fields``, Hz modes in ``h_fields``."""
        result = super().result(outputs)
        hz = self.polarization == "Hz"
        fields = tuple(
            dataclasses.replace(
                f, quantity=self.polarization, unit="A/m" if hz else "V/m"
            )
            for f in result.e_fields
        )
        return dataclasses.replace(
            result,
            e_fields=() if hz else fields,
            h_fields=fields if hz else (),
            polarization=self.polarization,
        )
