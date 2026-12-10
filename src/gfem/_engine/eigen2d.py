r"""NGSolve pieces of the 2D eigenmode rule.

The floating-constant projector and the per-element gradient density.

On a 2D mesh the scalar field has no gradient null space to project out, but a
component of the domain with no fixed DOF floats: its constant is a root at
:math:`k = 0`. `FloatingConstants` removes it, as the divergence-free
projection removes the gradients of a 3D field.
"""

from __future__ import annotations

from collections.abc import Callable

import ngsolve as ngs
import numpy as np
import scipy.sparse as sp
from scipy.sparse.csgraph import connected_components

from gfem._boundaries import Absorbing
from gfem._engine import quadrature
from gfem._engine.coefficients import coefficient, element_values
from gfem._engine.driven import DrivenOperator
from gfem._engine.eigen import matvec, real_eps
from gfem.model import Model

__all__ = ["FloatingConstants", "gradient_density"]


class FloatingConstants:
    r""":math:`x \mapsto x - 1_c (1_c^T M x) / (1_c^T M 1_c)` per floating :math:`c`.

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


def gradient_density(op: DrivenOperator) -> Callable[[np.ndarray], np.ndarray]:
    r""":math:`x \mapsto \int |\nabla u|^2` per element (file-unit free)."""
    built = op.built
    gf = ngs.GridFunction(op.space)

    def density(x: np.ndarray) -> np.ndarray:
        gf.vec.FV().NumPy()[:] = x
        norm = ngs.Norm(ngs.grad(gf))
        return ngs.Integrate(
            norm * norm, built.mesh, order=2 * op.order, element_wise=True
        ).NumPy()

    return density
