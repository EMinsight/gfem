r"""The electric energy a solved field stores in each region, as unit-weight integrals.

The host half of `gfem.electric_energy` (`gfem._energy`): per physical
region :math:`r`, :math:`\frac{1}{4} \varepsilon_0 \int_r w\, E \cdot \bar E`
over the region's tetrahedra in the solve domain, at quadrature order
``2 order``, exact for the discrete field and an element-wise permittivity.
The weight :math:`w` is :math:`\mathrm{Re}(\varepsilon_r)` (the full real
tensor) off a permittivity law region and 1 on one: the region's Brillouin
weight :math:`\mathrm{Re}\, d(\omega \varepsilon)/d\omega` is a function of
the law and the field's frequency, which JAX multiplies in, so that the host
reads no law parameter. A region with a permittivity law per principal axis
has no one weight: its entry is 0 and its three axis integrals
:math:`\frac{1}{4} \varepsilon_0 \int_r |a_k \cdot E|^2` are apart, for JAX
to weigh each with its own entry. A perfectly matched layer's regions get no
entry.
The field's coefficients are on the unpaired space of the driven operator,
also on a model with `gfem.Periodic` pairs.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING, Any

import ngsolve as ngs
import numpy as np
import scipy.constants as const

from gfem import _mpi
from gfem._engine import dispersion
from gfem._engine.coefficients import coefficient
from gfem._engine.driven import driven_operator
from gfem._engine.eigen import (
    EnergyPart,
    element_energy,
    law_scale,
    real_eps,
    scale_per_tetrahedron,
)
from gfem._linalg.layout import ONE_PROCESS
from gfem._pml import physical_regions

if TYPE_CHECKING:
    from gfem._engine.driven import DrivenOperator
    from gfem.model import Model

__all__ = ["EnergyParts", "build", "regions"]


def regions(model: Model, support: np.ndarray) -> tuple[str, ...]:
    """The physical volume regions with an element in ``support``, in mesh order.

    A layer region holds no energy of the device (`element_energy`).
    """
    mesh = model.mesh
    out = []
    for region in physical_regions(mesh.volumes, model.pml):
        tets = mesh.elements(region)
        if support[tets].any():
            out.append(region)
    return tuple(out)


class EnergyParts:
    r"""The unit-weight energy integrals of a model's regions.

    Attributes:
        op: The driven operator whose unpaired space the field lives on
            (nothing assembled).
        unit: :math:`\frac{1}{4} \varepsilon_0` times the operator's scale:
            the integral of a part's form is ``unit`` times the energy in J.
        regions: The regions, in the output's order.
        parts: Each region's `EnergyPart`: the form
            :math:`\int w\, u \cdot v` on its tetrahedra of the support
            (zero on a region with a law per principal axis).
        laws: The regions with a permittivity law (their weight is 1).
        tensors: The regions of ``regions`` with a permittivity law per
            principal axis, in that order.
        axis_parts: Each of ``tensors``' three `EnergyPart` along its
            principal axes :math:`a_k`: the form
            :math:`\int (a_k \cdot u)(a_k \cdot v)` on its tetrahedra of
            the support.
    """

    def __init__(
        self,
        model: Model,
        order: int,
        support: np.ndarray,
        names: tuple[str, ...],
        comm: Any = None,
    ) -> None:
        mesh = model.mesh
        self.model = model
        self.comm = comm
        # only the space is read: no piece is assembled
        self.op: DrivenOperator = driven_operator(
            model,
            order,
            elements=np.zeros(len(mesh.tetrahedra), bool),
            faces=np.zeros(len(mesh.triangles), bool),
            paired=False,
            comm=comm,
        )
        self.unit = 0.25 * const.epsilon_0 * self.op.built.scale
        self.regions = names
        self.laws = frozenset(lr.region for lr in dispersion.law_regions(model))
        self.tensors = tuple(
            r for r in names if dispersion.tensor_laws(model.materials.get(r))
        )
        eps = real_eps(model)
        if self.laws:
            # real_eps holds eps_inf on a law region, whose weight is 1; a
            # tensor of laws has no one weight: its axis parts hold it
            unit_law = scale_per_tetrahedron(
                model, law_scale(model, 1.0, lambda *_: 1.0)
            )
            for region in self.tensors:
                unit_law[mesh.elements(region)] = 0.0
            eps = eps * unit_law.reshape((-1,) + (1,) * (eps.ndim - 1))
        else:
            unit_law = np.ones(len(mesh.tetrahedra))
        self._unit_law = unit_law
        shape = (-1,) + (1,) * (eps.ndim - 1)
        insides = {}
        self.parts = []
        for region in names:
            inside = np.zeros(len(mesh.tetrahedra), bool)
            tets = mesh.elements(region)
            inside[tets[support[tets]]] = True
            insides[region] = inside
            self.parts.append(
                EnergyPart(self.op, np.where(inside.reshape(shape), eps, 0.0), inside)
            )
        self._density = element_energy(model, self.op)
        self.axis_parts = [
            [
                EnergyPart(self.op, projector * insides[r][:, None, None], insides[r])
                for projector in _projectors(model, r)
            ]
            for r in self.tensors
        ]
        self._axis_density = (
            _axis_energy(
                self.op,
                [
                    np.sum([axes[k].values for axes in self.axis_parts], axis=0)
                    for k in range(3)
                ],
            )
            if self.tensors
            else None
        )

    def energies(self, e: np.ndarray) -> np.ndarray:
        """The regions' unit-weight energies of the coefficients ``e``, J.

        Under ranks ``e`` is the rank's piece cut to ``op.space.ndof``: each
        rank integrates its own tetrahedra (each has one holder) and one
        reduction of ``n_regions`` values gives every rank the same energies.
        """
        per_tet = np.zeros(len(self.model.mesh.tetrahedra))
        per_tet[self.op.built.cell_order] = self.unit * np.real(self._density(e))
        per_tet *= self._unit_law
        local = np.array([per_tet[part.elements].sum() for part in self.parts])
        if self.comm is None:
            return local
        return np.asarray(_mpi.reduce_bcast(self.comm, local))

    def axis_energies(self, e: np.ndarray) -> np.ndarray:
        """``tensors``' energies along each principal axis at weight 1, J, ``(n, 3)``.

        Ranks as for `energies`.
        """
        if self._axis_density is None:
            return np.zeros((0, 3))
        per_tet = np.zeros((len(self.model.mesh.tetrahedra), 3))
        per_tet[self.op.built.cell_order] = self.unit * np.real(self._axis_density(e))
        local = np.array(
            [
                [per_tet[part.elements, k].sum() for k, part in enumerate(axes)]
                for axes in self.axis_parts
            ]
        )
        if self.comm is None:
            return local
        return np.asarray(_mpi.reduce_bcast(self.comm, local))


def _projectors(model: Model, region: str) -> np.ndarray:
    r""":math:`a_k a_k^\mathsf{T}` of ``region``'s principal axes, ``(3, 3, 3)``."""
    axes = model.materials[region].axes
    a = np.eye(3) if axes is None else np.asarray(axes, dtype=float)
    return np.einsum("ki,kj->kij", a, a)


def _axis_energy(
    op: DrivenOperator, values: list[np.ndarray]
) -> Callable[[np.ndarray], np.ndarray]:
    """``x -> ∫ C_k x . conj(x)`` per element (engine order) and axis, ``(n, 3)``.

    ``values`` holds :math:`C_k` per gfem tetrahedron, ``(n, 3, 3)`` for each
    axis ``k``; quadrature and ranks as `gfem._engine.eigen.element_energy`.
    """
    built = op.built
    weights = [coefficient(built, v) for v in values]
    gf = ngs.GridFunction(op.space)
    layout = op.layout or ONE_PROCESS

    def density(x: np.ndarray) -> np.ndarray:
        gf.vec.FV().NumPy()[:] = x
        layout.mark_state(gf.vec)
        return np.stack(
            [
                ngs.Integrate(
                    (w * gf) * ngs.Conj(gf),
                    built.mesh,
                    order=2 * op.order,
                    element_wise=True,
                ).NumPy()
                for w in weights
            ],
            axis=1,
        )

    return density


def build(
    model: Model,
    order: int,
    support: np.ndarray,
    names: tuple[str, ...],
    comm: Any = None,
) -> EnergyParts:
    """The `EnergyParts` of ``names`` on ``model`` and a field's ``support``.

    ``comm`` is the communicator of a field across ranks, ``None`` otherwise.
    """
    return EnergyParts(model, order, support, names, comm)
