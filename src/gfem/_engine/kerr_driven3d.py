r"""The self-consistent Kerr driven solve on a 3D model of Nédélec elements.

The engine of `gfem._engine.kerr_driven` on a vector field. With
:math:`E = \Phi x / L` the field of the element's basis :math:`\Phi` (the
covariant Piola image of the reference field, :math:`L` metres per file unit)
the residual is

.. math::

    R(x, a) = A(\omega)\,x + W(\omega)\,x
        - \mu_0 L^3\omega^2 \sum_q w_q\,\Phi_q^\mathsf{T} P_\mathrm{NL}(E_q) - a\,b,

and the Jacobian's Kerr blocks are, per element,

.. math::

    B_e = \sum_q w_q\,\Phi_q^\mathsf{T} D_q\,\Phi_q ,\qquad
    D = \partial_E P_\mathrm{NL}\ \text{or}\ \partial_{\bar E} P_\mathrm{NL},

scattered into the stiffness pattern. No global map :math:`M` is assembled: the
tables of the shared element basis (`gfem._engine.volume_loads`) give the
field, the load and the blocks a few elements at a time.

The polarization is the Wirtinger gradient of the quartic integrand
:math:`Q` of `gfem.kerr_coupling`,
:math:`P_\mathrm{NL} = \frac{\varepsilon_0\hat\chi}{8}\,\partial Q/\partial\bar E`,
with :math:`\hat\chi = \frac43 c\varepsilon_0\tilde n_2`:

- isotropic, :math:`Q = n^4[2|E|^4 + |E\cdot E|^2]`:
  :math:`P_\mathrm{NL} = \frac{\varepsilon_0\kappa}{3}\,
  [2(\bar E\cdot E)E + (E\cdot E)\bar E]`
  with :math:`\kappa = n^2 c\varepsilon_0\tilde n_2`;
- crystal :math:`\rho`: :math:`\rho` times that, plus
  :math:`(1-\rho)\varepsilon_0\kappa\sum_s|a_s\cdot E|^2(a_s\cdot E)\,a_s` over the
  cubic axes :math:`a_s`;
- birefringent :math:`N = \sum_k n_k a_k a_k^\mathsf{T}`,
  :math:`Q = 2(\bar E^\mathsf{T}NE)^2 + |E^\mathsf{T}NE|^2`:
  :math:`P_\mathrm{NL} = \frac{\varepsilon_0\kappa}{3}\,[2(\bar E^\mathsf{T}NE)\,NE +
  (E^\mathsf{T}NE)\,N\bar E]` with :math:`\kappa = c\varepsilon_0\tilde n_2`.
"""

from __future__ import annotations

import dataclasses
import math
from collections.abc import Iterator
from typing import TYPE_CHECKING, Any, ClassVar

import ngsolve as ngs
import numpy as np
import scipy.constants as const
import scipy.sparse as sp

from gfem._engine.driven import LOW_FREQUENCY_FLOOR, LowFrequencyFloor
from gfem._engine.gauge import GaugeChoice
from gfem._engine.kerr_driven import (
    Export,
    KerrSystem,
    _kerr_region_names,
    _KerrRule,
    _per_element,
    _real_permittivity,
    refuse_unsolvable,
    tensor_law_refusal,
)
from gfem._engine.volume_loads import _Rule, _Tables, _tables
from gfem._materials import Material, MaterialField, _is_law_tuple
from gfem.kerr import _birefringent
from gfem.problems import Driven, KerrDriven

if TYPE_CHECKING:
    from gfem.model import Model
    from gfem.options import SolverOptions

__all__ = ["KerrDrivenRule", "VectorLaw", "VectorPointField", "kerr_law"]


# --- the vector field at the points -------------------------------------------------


@dataclasses.dataclass(frozen=True, eq=False)
class VectorPointField:
    r"""A Nédélec field at the points of the pinned rule, by per-element tables.

    ``tables`` holds the basis of the chosen elements at the rule points
    (`gfem._engine.volume_loads._Tables`); ``local`` the free-DOF index of
    each element's DOFs (``n`` for a fixed or a padded one, which reads zero
    and is dropped). ``entry`` is the position of each element's
    :math:`k\times k` block entries in `pattern` (its length where the pair
    is dropped), so a block is a gather of per-element blocks and one
    ``bincount``.
    """

    tables: _Tables
    local: np.ndarray
    n: int
    scale: float
    cell: np.ndarray
    weights: np.ndarray
    pattern: sp.coo_array
    entry: np.ndarray
    dimension: ClassVar[int] = 3

    @property
    def dual(self) -> float:
        r""":math:`L^2`: the load carries :math:`L`, the field :math:`1/L`."""
        return self.scale**2

    @classmethod
    def build(
        cls,
        space: ngs.FESpace,
        free: np.ndarray,
        order: int,
        cells: np.ndarray,
        scale: float,
    ) -> VectorPointField:
        """The points of the NGSolve elements ``cells`` (indices), on ``space``."""
        tables = _tables(_Rule(space, order), cells)
        n = int(free.sum())
        index = np.full(len(free), n, np.int64)
        index[np.flatnonzero(free)] = np.arange(n)
        # a padded entry has a zero basis in every table of its class
        used = np.any(tables.reference != 0, axis=(1, 2))[tables.classes]
        local = np.where(used, index[tables.dofs], n)
        n_q = tables.weights.shape[1]
        rows, cols = local[:, :, None], local[:, None, :]
        keys = np.where((rows < n) & (cols < n), rows * n + cols, -1)
        unique = np.unique(keys[keys >= 0])
        entry = np.where(keys >= 0, np.searchsorted(unique, keys), len(unique))
        pattern = sp.coo_array(
            (np.ones(len(unique)), (unique // n, unique % n)), shape=(n, n)
        )
        return cls(
            tables,
            local,
            n,
            scale,
            np.repeat(cells, n_q),
            tables.weights.reshape(-1),
            pattern,
            entry.astype(np.int32),
        )

    def _parts(self) -> Iterator[tuple[slice, np.ndarray]]:
        """The element groups of `_Tables._parts` and their basis."""
        for part in self.tables._parts():  # noqa: SLF001
            yield part, self.tables._basis(part)  # noqa: SLF001

    def evaluate(self, x: np.ndarray) -> np.ndarray:
        r""":math:`E = \Phi x / L` at the points, ``(n_points, 3)``."""
        padded = np.append(x, 0.0)
        out = np.empty((len(self.local), self.tables.weights.shape[1], 3), complex)
        for part, basis in self._parts():
            out[part] = np.einsum("eqck,ek->eqc", basis, padded[self.local[part]])
        return out.reshape(-1, 3) / self.scale

    def load(self, values: np.ndarray) -> np.ndarray:
        r""":math:`L\sum_q w_q\Phi_q^\mathsf{T} v_q` on the free DOFs."""
        v = np.asarray(values).reshape(len(self.local), -1, 3)
        weights = self.tables.weights
        out = np.zeros(self.n + 1, complex)
        for part, basis in self._parts():
            local = np.einsum("eq,eqc,eqck->ek", weights[part], v[part], basis)
            dofs = self.local[part].ravel()
            out += np.bincount(dofs, local.real.ravel(), minlength=self.n + 1)
            out += 1j * np.bincount(dofs, local.imag.ravel(), minlength=self.n + 1)
        return self.scale * out[: self.n]

    def blocks(
        self, direct: np.ndarray, conjugate: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        r""":math:`\sum_q w_q\Phi_q^\mathsf{T}D_q\Phi_q` per element, on `pattern`."""
        d = (
            np.asarray(direct).reshape(len(self.local), -1, 3, 3),
            np.asarray(conjugate).reshape(len(self.local), -1, 3, 3),
        )
        size = self.pattern.nnz + 1
        out = [np.zeros(size, complex), np.zeros(size, complex)]
        weights = self.tables.weights
        for part, basis in self._parts():
            at = self.entry[part].ravel()
            weighted = weights[part][:, :, None, None] * basis
            for k, coefficient in enumerate(d):
                moved = np.einsum("eqab,eqbl->eqal", coefficient[part], basis)
                block = np.einsum("eqak,eqal->ekl", weighted, moved).ravel()
                out[k] += np.bincount(at, block.real, minlength=size)
                out[k] += 1j * np.bincount(at, block.imag, minlength=size)
        return out[0][:-1], out[1][:-1]


# --- the polarization law ----------------------------------------------------------


def _dot(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """The unconjugated dot product over the last axis, kept as an axis."""
    return np.sum(a * b, axis=-1, keepdims=True)


@dataclasses.dataclass(frozen=True, eq=False)
class VectorLaw:
    r"""The 3D polarization :math:`P_\mathrm{NL}/\varepsilon_0` of the module docstring.

    Attributes:
        kappa: ``(n_el,)`` the coefficient :math:`\kappa` of each element.
        n_q: Points per element.
        index: ``(n_el, 3, 3)`` the index matrix :math:`N` (the identity of an
            isotropic element), or ``None`` when no element is birefringent.
        rho: ``(n_el,)`` :math:`\rho` (1 for an isotropic element), or ``None``.
        axes: ``(n_el, 3, 3)`` the crystal axes :math:`a_s` as rows, with ``rho``.
    """

    kappa: np.ndarray
    n_q: int
    index: np.ndarray | None = None
    rho: np.ndarray | None = None
    axes: np.ndarray | None = None

    def _points(self, q: np.ndarray) -> np.ndarray:
        return q.reshape(len(self.kappa), self.n_q, 3)

    @staticmethod
    def _per(a: np.ndarray) -> np.ndarray:
        """A per-element scalar against the ``(n_el, n_q, 3)`` points."""
        return a.reshape(-1, 1, 1)

    def _shape(self, e: np.ndarray, *, absolute: bool = False) -> np.ndarray:
        r""":math:`P/(\varepsilon_0\kappa)` of ``(n_el, n_q, 3)`` points.

        With ``absolute`` every sign is dropped (``e`` real, :math:`N` and the
        axes in magnitude): a bound of the terms of the sum.
        """
        if self.index is not None:
            n = np.abs(self.index) if absolute else self.index
            ne = np.einsum("eab,eqb->eqa", n, e)
            g = _dot(np.conj(e), ne)
            t = _dot(e, ne)
            return (2 * g * ne + t * np.conj(ne)) / 3
        hh = _dot(np.conj(e), e)
        ee = _dot(e, e)
        out = (2 * hh * e + ee * np.conj(e)) / 3
        if self.rho is None or self.axes is None:
            return out
        axes = np.abs(self.axes) if absolute else self.axes
        rho = np.abs(self.rho) if absolute else self.rho
        p = np.einsum("esc,eqc->eqs", axes, e)
        cubic = np.einsum("eqs,esc->eqc", np.abs(p) ** 2 * p, axes)
        other = np.abs(1 - self.rho) if absolute else 1 - self.rho
        return self._per(rho) * out + self._per(other) * cubic

    def shape(self, q: np.ndarray) -> np.ndarray:
        return self._shape(self._points(q)).reshape(-1, 3)

    def polarization(self, q: np.ndarray) -> np.ndarray:
        return (self._per(self.kappa) * self._shape(self._points(q))).reshape(-1, 3)

    def magnitude(self, q: np.ndarray) -> np.ndarray:
        shape = self._shape(self._points(q).astype(float), absolute=True)
        return (self._per(np.abs(self.kappa)) * np.abs(shape)).reshape(-1, 3)

    def slopes(self, q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        r""":math:`\partial_E P` and :math:`\partial_{\bar E} P`, ``(n_points, 3, 3)``.

        In the isotropic form
        :math:`D_{ij} = 2\bar E_jE_i + 2|E|^2\delta_{ij} + 2E_j\bar E_i` and
        :math:`K_{ij} = 2E_jE_i + (E\cdot E)\delta_{ij}`; with :math:`N`,
        :math:`E' = NE` replaces the factors of :math:`E` that :math:`N` meets
        and :math:`N_{ij}` the :math:`\delta_{ij}`; the cubic part of the
        :math:`\rho` form adds
        :math:`\sum_s 2|p_s|^2 a_{si}a_{sj}` and :math:`\sum_s p_s^2 a_{si}a_{sj}`,
        :math:`p_s = a_s\cdot E`.
        """
        e = self._points(q)
        eye = np.eye(3)
        if self.index is not None:
            n = self.index[:, None]
            ne = np.einsum("eab,eqb->eqa", self.index, e)
            g = _dot(np.conj(e), ne)[..., None]
            t = _dot(e, ne)[..., None]
            bar = np.conj(ne)
            direct = (
                2
                * (
                    bar[:, :, None, :] * ne[:, :, :, None]
                    + ne[:, :, None, :] * bar[:, :, :, None]
                    + g * n
                )
                / 3
            )
            conj = (2 * ne[:, :, None, :] * ne[:, :, :, None] + t * n) / 3
        else:
            g = _dot(np.conj(e), e)[..., None]
            t = _dot(e, e)[..., None]
            bar = np.conj(e)
            direct = (
                2
                * (
                    bar[:, :, None, :] * e[:, :, :, None]
                    + e[:, :, None, :] * bar[:, :, :, None]
                    + g * eye
                )
                / 3
            )
            conj = (2 * e[:, :, None, :] * e[:, :, :, None] + t * eye) / 3
            if self.rho is not None and self.axes is not None:
                p = np.einsum("esc,eqc->eqs", self.axes, e)
                rho = self.rho.reshape(-1, 1, 1, 1)
                cubic_direct = np.einsum(
                    "eqs,esi,esj->eqij", 2 * np.abs(p) ** 2, self.axes, self.axes
                )
                cubic_conj = np.einsum("eqs,esi,esj->eqij", p**2, self.axes, self.axes)
                direct = rho * direct + (1 - rho) * cubic_direct
                conj = rho * conj + (1 - rho) * cubic_conj
        kappa = self.kappa.reshape(-1, 1, 1, 1)
        return (kappa * direct).reshape(-1, 3, 3), (kappa * conj).reshape(-1, 3, 3)


def _frames(material: Material | MaterialField) -> np.ndarray:
    """The crystal axes of a material as rows (the identity without ``axes``)."""
    axes = getattr(material, "axes", None)
    return np.eye(3) if axes is None else np.asarray(axes, float)


def _refuse_mixed_forms(model: Model, regions: tuple[str, ...]) -> None:
    """Raise if a ``nonlinear_anisotropy`` and a birefringent ``eps_r`` meet."""
    materials = [model.materials[r] for r in regions]
    rho = [
        r
        for r, m in zip(regions, materials, strict=True)
        if isinstance(m, Material) and m.nonlinear_anisotropy is not None
    ]
    birefringent = [
        r for r, m in zip(regions, materials, strict=True) if _birefringent(m)
    ]
    if rho and birefringent:
        raise NotImplementedError(
            f"KerrDriven: region {rho[0]!r} has a nonlinear_anisotropy and region "
            f"{birefringent[0]!r} a birefringent eps_r: the two forms are not "
            "combined in this version. Give the model one or the other."
        )


def kerr_law(model: Model, frequency: float, cells: np.ndarray, built: Any, n_q: int):
    r"""The `VectorLaw` of the NGSolve elements ``cells`` (indices) at ``frequency``.

    :math:`\kappa = n^2 c\varepsilon_0\tilde n_2` with
    :math:`n^2 = \mathrm{Re}\,\varepsilon_r(\omega)` of the element and
    :math:`\tilde n_2 = n_2 - i\beta c/(2\omega)`, zero where the term is off
    (elements of a perfectly matched layer, which carry the stretched field).
    A region of a `gfem.Material` with three principal values of ``eps_r``
    is birefringent: its :math:`N` carries the index and its :math:`\kappa`
    only :math:`c\varepsilon_0\tilde n_2`; its ``axes`` orient it.

    Raises:
        NotImplementedError: A Kerr region is an anisotropic
            `gfem.MaterialField`, has a permittivity that is not a
            per-element value, or the model mixes the :math:`\rho` and the
            birefringent forms.
    """
    mesh = model.mesh
    omega = 2 * math.pi * frequency
    count = len(mesh.volume_elements)
    kappa = np.zeros(count, complex)
    layers = set() if model.pml is None else set(model.pml.regions)
    regions = tuple(r for r in _kerr_region_names(model) if r not in layers)
    _refuse_mixed_forms(model, regions)
    index = np.tile(np.eye(3), (count, 1, 1))
    rho = np.ones(count)
    axes = np.tile(np.eye(3), (count, 1, 1))
    any_index = any_rho = False
    for region in regions:
        material = model.materials[region]
        if isinstance(material, MaterialField) and material.axes is not None:
            raise NotImplementedError(
                f"KerrDriven: region {region!r} is an anisotropic gfem.MaterialField "
                "and carries a Kerr property: the index matrix is read from a "
                "constant gfem.Material only. Give the region a gfem.Material "
                "with a three-value eps_r and axes, or an isotropic eps_r."
            )
        elements = mesh.elements(region)
        size = len(elements)
        if _is_law_tuple(material.eps_r):
            raise NotImplementedError(tensor_law_refusal(region))
        n2 = material.nonlinear_index
        beta = material.two_photon_absorption
        n2_values = np.zeros(size) if n2 is None else _per_element(n2, size)
        beta_values = np.zeros(size) if beta is None else _per_element(beta, size)
        n2_tilde = n2_values - 1j * beta_values * const.c / (2 * omega)
        unit = const.c * const.epsilon_0 * n2_tilde
        if _birefringent(material):
            values = np.sqrt(np.real(np.asarray(material.eps_r, dtype=complex)))
            frames = _frames(material)
            index[elements] = np.einsum("k,ki,kj->ij", values, frames, frames)
            kappa[elements] = unit
            any_index = True
            continue
        kappa[elements] = _real_permittivity(material, size, frequency, region) * unit
        if isinstance(material, Material) and material.nonlinear_anisotropy is not None:
            rho[elements] = material.nonlinear_anisotropy
            axes[elements] = _frames(material)
            any_rho = True
    pick = built.cell_order[cells]
    return VectorLaw(
        kappa[pick],
        n_q,
        index[pick] if any_index else None,
        rho[pick] if any_rho else None,
        axes[pick] if any_rho else None,
    )


def vector_system(
    model: Model, export: Export, frequency: float, order: int, cells: np.ndarray
) -> KerrSystem:
    """The `KerrSystem` of a 3D model: ``cells`` is the mask of the Kerr elements."""
    from gfem._engine.cache import discretization

    built = discretization(model.mesh, model._periodic).built  # noqa: SLF001
    where = np.flatnonzero(cells)
    field = VectorPointField.build(
        export.space, export.free, order, where, float(built.scale)
    )
    law = kerr_law(model, frequency, where, built, field.tables.weights.shape[1])
    return KerrSystem(export, field, law)


# --- the rule ----------------------------------------------------------------------


class KerrDrivenRule(_KerrRule):
    r"""`KerrDriven` on a 3D model: a vector field of Nédélec elements, fed by one port.

    The 3D driven rule's checks and operator, ungauged (the Newton Jacobian
    is factored as one real sparse matrix, which the tree-cotree gauge does
    not carry), and the engine of `gfem._engine.kerr_driven` on a vector
    point field.
    """

    field_kind: ClassVar[tuple[str, str, str | None]] = ("E", "hcurl", None)

    def __init__(
        self,
        model: Model,
        problem: KerrDriven,
        options: SolverOptions,
        *,
        comm: Any = None,
    ) -> None:
        """Check the model and problem (see `gfem.KerrDriven`).

        Raises:
            TypeError: ``problem`` is not a `gfem.KerrDriven`.
            NotImplementedError: A periodic pair, a Floquet port or an MPI
                communicator.
            ValueError: ``excite`` is not a port, no region is nonlinear, a
                nonlinear region touches a port face, ``linear_solver`` is not
                ``"auto"`` or ``"direct"``, ``frequency_workers`` is above 1,
                ``gauge`` is ``"tree_cotree"``, or the frequency is below the
                mesh's low-frequency floor.
        """
        if not isinstance(problem, KerrDriven):
            raise TypeError(f"Expected gfem.KerrDriven, got {problem!r}.")
        if model.mesh.dim != 3:
            raise NotImplementedError(
                "KerrDrivenRule solves 3D models; a 2D mesh is solved by "
                "KerrDriven2DRule."
            )
        refuse_unsolvable(model, problem, options, comm)
        if options.gauge == "tree_cotree":
            raise ValueError(
                "KerrDriven solves ungauged: its Newton Jacobian is a real sparse "
                "matrix that the tree-cotree gauge does not carry. Use "
                "gauge='auto' or gauge='none'."
            )
        floor = LowFrequencyFloor.of(model)
        k0h = floor.k0h(problem.frequency)
        if k0h < LOW_FREQUENCY_FLOOR:
            raise ValueError(
                f"KerrDriven: {problem.frequency:.4g} Hz is below "
                f"{floor.describe(k0h)}. The solve is ungauged, so its digits "
                "go there; raise the frequency or coarsen the mesh."
            )
        proxy = Driven(problem.frequency, excite=problem.excite)
        super().__init__(
            model,
            proxy,
            options,
            comm=comm,
            gauge=GaugeChoice(on=False, reason="KerrDriven solves ungauged"),
        )
        self.problem: Any = problem
        self.spec = problem
        self.keep_fields = problem.keep_fields
        self._model = model

    def unsupported_input(self, kind: tuple) -> str | None:
        """As in 2D, and the permittivity of a birefringent region.

        The index matrix :math:`N` of a birefringent region carries its
        ``eps_r`` and its ``axes``, which the Kerr term reads through no
        coefficient the engine differentiates. A guard for a differentiable
        permittivity leaf of a constant `Material`, which has none today.
        """
        if (
            kind[0] == "material"
            and kind[2] in ("eps_r", "axes")
            and kind[1] in _kerr_region_names(self._model)
            and _birefringent(self._model.materials[kind[1]])
        ):
            return (
                f"the permittivity and axes of the birefringent Kerr region "
                f"{kind[1]!r} set its index matrix, which this version does not "
                "differentiate"
            )
        return super().unsupported_input(kind)
