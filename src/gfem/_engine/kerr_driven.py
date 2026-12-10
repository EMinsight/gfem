r"""The self-consistent Kerr driven solve on a 2D :math:`E_z` model.

A Kerr medium shifts its permittivity with the field,
:math:`\Delta\varepsilon_r = \kappa f_\rho |u|^2` with
:math:`\kappa = n^2 c\varepsilon_0\tilde n_2`, :math:`n^2 = \mathrm{Re}\,\varepsilon_r`
and :math:`\tilde n_2 = n_2 - i\beta c / (2\omega)` (the :math:`e^{+i\omega t}`
convention, as `gfem.kerr_coupling` before its final conjugation). A wave port
of power :math:`P` drives the amplitude :math:`a = \sqrt P` of its unit-power
column :math:`b`, and the field :math:`x` solves

.. math::

    R(x, a) = A(\omega)\,x + W(\omega)\,x
        - k_0^2 M^\mathsf{T} \mathrm{diag}(w)\,\kappa f_\rho |Mx|^2 Mx - a\,b = 0,

with :math:`A` the driven rule's stiffness minus its mass and port Robin
pieces, :math:`W` its low-rank wave-port correction, and :math:`M` the map
from the free DOFs to the field at the points of the pinned degree-:math:`2p`
rule of the forms (weights :math:`w`). The system is exported from the linear
driven rule, so the Kerr term is exactly the term a rule-space coefficient
form would assemble, and the linear limit is the linear solve.

The Kerr term is not complex-differentiable (it contains :math:`\bar x`), so
Newton runs on the real embedding :math:`(\Re x, \Im x)`. With
:math:`J_K = -k_0^2 M^\mathsf{T}\mathrm{diag}(2w\kappa f|q|^2)M` and
:math:`K = -k_0^2 M^\mathsf{T}\mathrm{diag}(w\kappa f q^2)M` (:math:`q = Mx`) the
Jacobian is :math:`\mathcal R_2(A + J_K, K) + \mathcal R(W)`. The response
curve :math:`a(x)` is followed by pseudo-arclength continuation through its
turning points, and the states a slow power ramp reaches are read off it.

A 3D model (Nédélec elements) runs the same engine on a vector field: the
polarization is :math:`P_\mathrm{NL} = \frac{\varepsilon_0\kappa}{3}
[2(\bar E\cdot E)E + (E\cdot E)\bar E]` and its :math:`\rho` and birefringent
:math:`N` forms (`gfem._engine.kerr_driven3d`), and the maps :math:`M` are the
per-element tables of the elements' bases.
"""

from __future__ import annotations

import dataclasses
import logging
import math
from typing import TYPE_CHECKING, Any, ClassVar, Protocol

import jax
import jax.numpy as jnp
import ngsolve as ngs
import numpy as np
import scipy.constants as const
import scipy.sparse as sp

from gfem import _mpi
from gfem._boundaries import WavePort
from gfem._checks import is_traced
from gfem._engine import points
from gfem._engine.cache import Entry, discretization
from gfem._engine.dispersion import refuse_mu_laws
from gfem._engine.domain import em_region
from gfem._engine.driven import DrivenRule, operator_terms
from gfem._engine.driven2d import Driven2DRule
from gfem._engine.input_kinds import input_role
from gfem._engine.sensitivity import (
    Derivative,
    FieldPair,
    Integrated,
    Term,
)
from gfem._floquet import floquet_ports_in
from gfem._linalg import factorize
from gfem._linalg.base import free_mask
from gfem._materials import MaterialField, PermittivityLaw, _is_law_tuple
from gfem.errors import KerrConvergenceError, NonDifferentiableError
from gfem.options import SolverOptions
from gfem.problems import Driven, KerrDriven
from gfem.results import Field, KerrDrivenResult

if TYPE_CHECKING:
    from gfem._engine.solve_request import SolveRequest
    from gfem._linalg import Handle
    from gfem.model import Model

__all__ = [
    "Curve",
    "KerrDriven2DRule",
    "KerrLaw",
    "KerrSolution",
    "KerrSystem",
    "PointField",
    "RampState",
    "ScalarLaw",
    "ScalarPointField",
    "TurningPoint",
    "kerr_coefficients",
    "solve_kerr",
]

_log = logging.getLogger("gfem.solver")

EPS = float(np.finfo(float).eps)
#: Newton iterations from a cold start, and inside a continuation step.
MAX_ITERATIONS = 25
STEP_ITERATIONS = 8
#: A state is converged when every row of the residual is within this many
#: ulp of the sum of its terms' magnitudes (the representable state nearest
#: the solution leaves half an ulp, the evaluation a few per term), or when
#: the update is this small relative to the field.
FLOOR_ULPS = 64
UPDATE_TOLERANCE = 1e-10
#: A step's relative change of the field; the first step's size, relative to
#: the largest amplitude; the step below which the continuation gives up.
RELATIVE_STEP_CAP = 0.2
FIRST_STEP = 0.05
STEP_FLOOR = 1e-9
MAX_STEPS = 2000
#: A turning point is located to this relative amplitude (so its power to
#: about twice it), in at most this many corrector solves.
FOLD_TOLERANCE = 1e-6
FOLD_EVALUATIONS = 20


# --- real embedding -----------------------------------------------------------------


def to_real(z: np.ndarray) -> np.ndarray:
    r""":math:`(\Re z, \Im z)` stacked."""
    return np.concatenate([z.real, z.imag])


def to_complex(x: np.ndarray) -> np.ndarray:
    """The complex vector of a stacked real one."""
    n = len(x) // 2
    return x[:n] + 1j * x[n:]


# --- the point field: the seam between the element type and the Kerr law ------------


class PointField(Protocol):
    r"""The field of an element type at the rule's points, and its adjoint.

    The Kerr term reads the field at the points :math:`q` of the solve's rule
    and returns a load, so it needs only these three operations; a vector
    element type (3D) implements them with per-element tables instead of a
    global matrix.

    Attributes:
        weights: ``(n_points,)`` the rule weights times the element
            Jacobians, in file units of area (of volume in 3D).
        cell: ``(n_points,)`` the NGSolve element of each point.
        pattern: The structure of the blocks of `blocks`, as a COO matrix
            without duplicates.
        dimension: 2 or 3: the weights' SI measure is the metres per file
            unit to this power.
        dual: The factor of the adjointness of `load` and `evaluate`,
            :math:`\langle x, \mathrm{load}(v)\rangle = \mathrm{dual}
            \sum_q w_q\,\mathrm{evaluate}(x)_q\cdot v_q`.
    """

    @property
    def weights(self) -> np.ndarray: ...

    @property
    def dimension(self) -> int: ...

    @property
    def dual(self) -> float: ...

    @property
    def cell(self) -> np.ndarray: ...

    @property
    def pattern(self) -> Any: ...

    def evaluate(self, x: np.ndarray) -> np.ndarray:
        """The field at the points from the free-DOF vector ``x``."""
        ...

    def load(self, values: np.ndarray) -> np.ndarray:
        r""":math:`M^\mathsf{T}(w\,\cdot)`: the weighted point values as a load."""
        ...

    def blocks(
        self, direct: np.ndarray, conjugate: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        r""":math:`M^\mathsf{T}\mathrm{diag}(w\,d)M` for the two point coefficients.

        Returns the values, on the entries of `pattern` in its order, of the
        matrices for ``direct`` (the :math:`J_K` block) and ``conjugate`` (the
        :math:`K` block), complex, in the free DOFs.
        """
        ...


@dataclasses.dataclass(frozen=True, eq=False)
class ScalarPointField:
    r"""A scalar H1 field at the points of the pinned rule: one global sparse :math:`M`.

    The rule space (`gfem._engine.points.rule_space`) has the rule's points as
    degrees of freedom, element by element. A bilinear form of the field and
    the rule space's test function, integrated on the rule with
    ``simd_evaluate=False`` (the vectorized path would evaluate elsewhere),
    gives :math:`w_q\,\varphi_j(x_q)`; dividing by the rule space's mass
    diagonal :math:`w_q` leaves the interpolation matrix :math:`M`.

    ``pairs`` maps the point values to the Kerr blocks' entries: its row of
    the entry :math:`(i, j)` of `pattern` holds :math:`M_{qi} w_q M_{qj}` for
    each point :math:`q`, so a block costs one sparse product, never a sparse
    matrix-matrix product per Newton step.
    """

    matrix: sp.csr_array
    transpose: sp.csr_array
    weights: np.ndarray
    cell: np.ndarray
    pattern: sp.coo_array
    pairs: sp.csr_array
    dimension: ClassVar[int] = 2
    dual: ClassVar[float] = 1.0

    @classmethod
    def build(
        cls,
        model: Model,
        order: int,
        space: ngs.FESpace,
        free: np.ndarray,
        cells: np.ndarray,
    ) -> ScalarPointField:
        """The points of the NGSolve elements flagged in ``cells``, for ``space``."""
        rule_space = points.rule_space(model, order, is_complex=False)
        rule = ngs.IntegrationRule(ngs.ET.TRIG, 2 * order)
        per_cell = rule_space.ndof // len(cells)
        mine = np.flatnonzero(cells)
        dofs = (mine[:, None] * per_cell + np.arange(per_cell)).ravel()
        defined = ngs.BitArray(cells.tolist())
        form = ngs.BilinearForm(space, rule_space)
        form += ngs.SymbolicBFI(
            space.TrialFunction() * rule_space.TestFunction(),
            ngs.VOL,
            intrule=rule,
            simd_evaluate=False,
            definedonelements=defined,
        )
        form.Assemble()
        r, c, v = form.mat.COO()
        weighted = sp.csr_array(
            (np.asarray(v), (np.asarray(r), np.asarray(c))),
            shape=(rule_space.ndof, space.ndof),
        )
        mass = ngs.BilinearForm(rule_space)
        mass += ngs.SymbolicBFI(
            rule_space.TrialFunction() * rule_space.TestFunction(),
            ngs.VOL,
            intrule=rule,
            simd_evaluate=False,
            definedonelements=defined,
        )
        mass.Assemble()
        r, c, v = (np.asarray(t) for t in mass.mat.COO())
        # the rule space's mass matrix is diagonal: each point is its own DOF
        weights = np.zeros(rule_space.ndof)
        weights[r[r == c]] = np.real(v[r == c])
        w = weights[dofs]
        matrix = sp.csr_array(sp.diags(1 / w) @ weighted[dofs][:, np.flatnonzero(free)])
        transpose = sp.csr_array(matrix.T)
        pattern, pairs = _point_pairs(matrix, w)
        return cls(matrix, transpose, w, np.repeat(mine, per_cell), pattern, pairs)

    def evaluate(self, x: np.ndarray) -> np.ndarray:
        return self.matrix @ x

    def load(self, values: np.ndarray) -> np.ndarray:
        return self.transpose @ (self.weights * values)

    def blocks(
        self, direct: np.ndarray, conjugate: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        return self.pairs @ direct, self.pairs @ conjugate


def _point_pairs(
    matrix: sp.csr_array, weights: np.ndarray
) -> tuple[sp.coo_array, sp.csr_array]:
    r"""The structure of :math:`M^\mathsf{T}\mathrm{diag}(w\,d)M` and its point map.

    Every pair :math:`(i, j)` of DOFs that one point :math:`q` reads gives
    :math:`M_{qi} w_q M_{qj}`. Returns the pattern (each pair once, sorted)
    and the ``(n_pairs, n_points)`` map from point values to its entries.
    """
    matrix = sp.csr_array(matrix)
    matrix.sort_indices()
    n_points, n = matrix.shape
    counts = np.diff(matrix.indptr)
    point = np.repeat(np.arange(n_points), counts)  # the point of each entry
    width = counts[point]  # entries of that point's row, per entry
    first = np.repeat(np.arange(matrix.nnz), width)
    start = np.repeat(np.cumsum(width) - width, width)
    second = matrix.indptr[point[first]] + np.arange(len(first)) - start
    rows, cols = matrix.indices[first], matrix.indices[second]
    values = matrix.data[first] * weights[point[first]] * matrix.data[second]
    keys, entry = np.unique(rows.astype(np.int64) * n + cols, return_inverse=True)
    pattern = sp.coo_array((np.ones(len(keys)), (keys // n, keys % n)), shape=(n, n))
    pairs = sp.csr_array(
        (values, (entry.ravel(), point[first])), shape=(len(keys), n_points)
    )
    return pattern, pairs


# --- the Kerr law at the points ------------------------------------------------------


class KerrLaw(Protocol):
    r"""The polarization of the field at the points, per :math:`\varepsilon_0`.

    ``q`` is the field `PointField.evaluate` returns: ``(n_points,)`` for a
    scalar field, ``(n_points, 3)`` for a vector one. The arrays the law
    returns are the coefficients `PointField.blocks` takes: ``(n_points,)``
    for a scalar field, ``(n_points, 3, 3)`` for a vector one.
    """

    def polarization(self, q: np.ndarray) -> np.ndarray:
        r""":math:`P_\mathrm{NL}/\varepsilon_0` at the points, the shape of ``q``."""
        ...

    def shape(self, q: np.ndarray) -> np.ndarray:
        r""":math:`P_\mathrm{NL}/(\varepsilon_0\kappa)` per point.

        The polarization per unit of the coefficient of its element.
        """
        ...

    def slopes(self, q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        r""":math:`\partial P/\partial q` and :math:`\partial P/\partial\bar q`."""
        ...

    def magnitude(self, q: np.ndarray) -> np.ndarray:
        r"""A bound of the terms of :math:`|P|` from the magnitudes ``q`` (real)."""
        ...


@dataclasses.dataclass(frozen=True, eq=False)
class ScalarLaw:
    r"""The 2D :math:`E_z` law, :math:`P/\varepsilon_0 = \kappa f_\rho|q|^2 q`.

    ``kappa`` is :math:`\kappa f_\rho` at each point.
    """

    kappa: np.ndarray

    def polarization(self, q: np.ndarray) -> np.ndarray:
        return self.kappa * np.abs(q) ** 2 * q

    def shape(self, q: np.ndarray) -> np.ndarray:
        return np.abs(q) ** 2 * q

    def slopes(self, q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        return 2 * self.kappa * np.abs(q) ** 2, self.kappa * q**2

    def magnitude(self, q: np.ndarray) -> np.ndarray:
        return np.abs(self.kappa) * q**3


# --- the Kerr coefficient of each element -------------------------------------------


def _per_element(value: Any, count: int) -> np.ndarray:
    """A property as one real value per element of its region."""
    arr = np.asarray(value, dtype=float)
    return np.full(count, float(arr)) if arr.ndim == 0 else arr


def _real_permittivity(material: Any, count: int, frequency: float, region: str):
    r""":math:`\mathrm{Re}\,\varepsilon_r` of a region at ``frequency``, per element."""
    eps = material.eps_r
    if _is_law_tuple(eps):
        raise NotImplementedError(tensor_law_refusal(region))
    if isinstance(eps, PermittivityLaw):
        return np.full(
            count, float(np.real(np.asarray(eps(np.asarray([frequency])))[0]))
        )
    if eps is None and getattr(material, "blend", None) is None:
        # a region without a permittivity is vacuum-like for the linear solve
        # (eps_r = 1), so n^2 = Re eps_r = 1
        return np.ones(count)
    if eps is None:
        raise NotImplementedError(
            f"Region {region!r} carries a Kerr property but its permittivity is a "
            "density blend with a permittivity-law end or a layer grid, which has no "
            "per-element value. Give the Kerr elements a region of their own with a "
            "constant gfem.Material."
        )
    return _per_element(np.real(np.asarray(eps)), count)


def tensor_law_refusal(region: str) -> str:
    """Why a Kerr region cannot hold a permittivity law per principal axis."""
    return (
        f"Region {region!r} carries a Kerr property and holds a permittivity law "
        "per principal axis: the Kerr coefficient needs its index at the "
        "frequency, which this version of gfem reads from one law or from "
        "constant principal values. Give the region constant principal values "
        "(the permittivity at the frequency of interest) or a scalar law."
    )


def kerr_coefficients(model: Model, frequency: float) -> np.ndarray:
    r""":math:`\kappa f_\rho` per element (gfem order), zero where the term is off.

    :math:`\kappa = n^2 c\varepsilon_0\tilde n_2` with
    :math:`n^2 = \mathrm{Re}\,\varepsilon_r(\omega)` of the element and
    :math:`\tilde n_2 = n_2 - i\beta c/(2\omega)`, so that
    :math:`\Delta\varepsilon_r = \kappa f_\rho |u|^2`. The anisotropy factor of a
    crystal with cubic axes :math:`a_s` is
    :math:`f_\rho = \rho + (1 - \rho)\sum_s a_{s,z}^4` (1 when isotropic): the
    field of an :math:`E_z` solve points along :math:`\hat z`. Elements of a
    perfectly matched layer carry no Kerr term: their material arrays hold the
    background while the field there is the stretched one.

    Raises:
        NotImplementedError: A region carrying a Kerr property is a density
            blend without a per-element permittivity.
    """
    mesh = model.mesh
    omega = 2 * math.pi * frequency
    kappa = np.zeros(len(mesh.volume_elements), complex)
    layers = set() if model.pml is None else set(model.pml.regions)
    for region, material in model.materials.items():
        n2 = getattr(material, "nonlinear_index", None)
        beta = getattr(material, "two_photon_absorption", None)
        if (n2 is None and beta is None) or region in layers:
            continue
        elements = mesh.elements(region)
        count = len(elements)
        n2_values = np.zeros(count) if n2 is None else _per_element(n2, count)
        beta_values = np.zeros(count) if beta is None else _per_element(beta, count)
        index_squared = _real_permittivity(material, count, frequency, region)
        n2_tilde = n2_values - 1j * beta_values * const.c / (2 * omega)
        value = index_squared * const.c * const.epsilon_0 * n2_tilde
        rho = (
            None
            if isinstance(material, MaterialField)
            else getattr(material, "nonlinear_anisotropy", None)
        )
        if rho is not None:
            axes = getattr(material, "axes", None)
            along_z = 1.0 if axes is None else np.sum(np.asarray(axes)[:, 2] ** 4)
            value = value * (rho + (1 - rho) * along_z)
        kappa[elements] = value
    return kappa


def kerr_derivatives(model: Model, frequency: float) -> dict[str, np.ndarray]:
    r"""The slopes of :math:`\kappa` by the design properties, per element.

    For each :math:`\kappa = n^2 c\varepsilon_0\tilde n_2` of a `MaterialField`
    region (zero elsewhere, in gfem order), with
    :math:`\tilde n_2 = n_2 - i\beta c/(2\omega)` and
    :math:`n^2 = \mathrm{Re}\,\varepsilon_r`:

    - ``"nonlinear_index"``: :math:`\partial\kappa/\partial n_2 = n^2 c\varepsilon_0`;
    - ``"two_photon_absorption"``:
      :math:`\partial\kappa/\partial\beta = -i n^2 c\varepsilon_0\, c/(2\omega)`;
    - ``"eps_r"``: :math:`\partial\kappa/\partial\,\mathrm{Re}\,\varepsilon_r
      = c\varepsilon_0\tilde n_2`, the slope by the real part (the imaginary
      part of :math:`\varepsilon_r` is not read by the Kerr term).

    The anisotropy factor is 1 on a `MaterialField` (its crystal constant is
    not read there).
    """
    mesh = model.mesh
    omega = 2 * math.pi * frequency
    count = len(mesh.volume_elements)
    out = {
        "nonlinear_index": np.zeros(count),
        "two_photon_absorption": np.zeros(count, complex),
        "eps_r": np.zeros(count, complex),
    }
    layers = set() if model.pml is None else set(model.pml.regions)
    for region, material in model.materials.items():
        if not isinstance(material, MaterialField) or region in layers:
            continue
        n2 = material.nonlinear_index
        beta = material.two_photon_absorption
        if n2 is None and beta is None:
            continue
        elements = mesh.elements(region)
        size = len(elements)
        n2_values = np.zeros(size) if n2 is None else _per_element(n2, size)
        beta_values = np.zeros(size) if beta is None else _per_element(beta, size)
        index_squared = _real_permittivity(material, size, frequency, region)
        n2_tilde = n2_values - 1j * beta_values * const.c / (2 * omega)
        unit = const.c * const.epsilon_0
        out["nonlinear_index"][elements] = index_squared * unit
        out["two_photon_absorption"][elements] = (
            -1j * index_squared * unit * const.c / (2 * omega)
        )
        out["eps_r"][elements] = unit * n2_tilde
    return out


# --- the exported linear system -----------------------------------------------------


@dataclasses.dataclass(frozen=True, eq=False)
class Export:
    r"""The linear driven system of a model at one frequency, on the free DOFs.

    Attributes:
        omega: Angular frequency.
        k0_squared: :math:`(\omega L / c)^2` for :math:`L` metres per file unit.
        scale: :math:`L`, metres per file unit.
        space: The finite element space.
        free: ``(ndof,)`` the free DOFs.
        matrix: :math:`A_{ff}`, complex CSR.
        left, coefficients, right: The wave-port correction
            :math:`W = U C V^\mathsf{T}` (``right`` is ``left`` when the
            rule gives none).
        load: ``(n,)`` the 1 W (1 W/m in 2D) column of the excited port.
        ports: The `PortNetwork`.
        excite: Index of the excited port among the ports.
        system: The `SystemOperator`, which the adjoint pairs read.
    """

    omega: float
    k0_squared: float
    scale: float
    space: Any
    free: np.ndarray
    matrix: sp.csr_matrix
    left: np.ndarray
    coefficients: np.ndarray
    right: np.ndarray
    load: np.ndarray
    ports: Any
    excite: int
    system: Any


def export_driven(
    model: Model,
    frequency: float,
    excite: str,
    order: int,
    options: SolverOptions | None = None,
) -> Export:
    """Export the linear system of the driven rule: ``A``, ``W``, the load, the ports.

    The same objects the linear forward assembles
    (`DrivenSystemBuilder`): the Kerr solve differs from it only by the term
    added to the residual, so its linear limit is the linear solve. A 3D
    model is exported ungauged: the Newton Jacobian is not a gauged piece sum.
    The user's ``options`` (port mode tolerance, threads, device) are kept; the
    order, the direct solver and (3D) the gauge are set here.
    """
    if model.mesh.dim == 2:
        proxy = Driven((frequency,), excite=excite, polarization="Ez")
        options = dataclasses.replace(
            options or SolverOptions(), order=order, linear_solver="direct"
        )
        rule: DrivenRule = Driven2DRule(model, proxy, options)
    else:
        proxy = Driven((frequency,), excite=excite)
        options = dataclasses.replace(
            options or SolverOptions(),
            order=order,
            linear_solver="direct",
            gauge="none",
        )
        rule = DrivenRule(model, proxy, options)
    system, ports = rule.system(model)
    omega = 2 * math.pi * frequency
    space = system.operator.space
    free = free_mask(space.FreeDofs(), space.ndof)
    pieces = system.operator_at(omega).piece_sum
    assert pieces is not None  # noqa: S101 - the driven operator is piece-built
    stiffness = pieces.matrix()
    assert stiffness is not None  # noqa: S101
    r, c, v = stiffness.COO()  # ty: ignore[unresolved-attribute]
    full = sp.csr_array(
        (np.asarray(v), (np.asarray(r), np.asarray(c))), shape=(space.ndof, space.ndof)
    )
    if system.corrected:
        term = system.corrections(omega)
        left = term.left[free]
        coefficients = np.asarray(term.coefficients)
        right = left if term.right is None else term.right[free]
    else:  # lumped ports only: their Robin pieces are in A
        left = np.zeros((int(free.sum()), 0), complex)
        coefficients, right = np.zeros((0, 0), complex), left
    names = [p.name for p in model.ports]
    index = names.index(excite)
    load = ports.rhs(omega)
    built = discretization(model.mesh, model._periodic).built  # noqa: SLF001
    return Export(
        omega=omega,
        k0_squared=(omega * built.scale / const.c) ** 2,
        scale=built.scale,
        space=space,
        free=free,
        matrix=sp.csr_matrix(full[free][:, free]),
        left=left,
        coefficients=coefficients,
        right=right,
        load=load[free][:, 0 if load.shape[1] == 1 else index],
        ports=ports,
        excite=index,
        system=system,
    )


# --- the system: residual, Jacobian, factorization ----------------------------------


class KerrSystem:
    r"""The Kerr residual :math:`R(x, a)` of an `Export` and its real Jacobian.

    ``x`` is the complex field on the free DOFs and ``a`` the real amplitude
    :math:`\sqrt{P}` of the unit-power port column, in :math:`\sqrt{\mathrm{W/m}}`.
    The Jacobian is :math:`\mathcal R_2(A + J_K, K) + \mathcal R(W)` of the module
    docstring; ``factor`` factorizes it as one real :math:`2n` sparse matrix,
    the port term assembled. A 2D wave port's :math:`W` couples only the DOFs
    of its own line, so it adds a small dense block per port, while a
    Woodbury update would add :math:`2p` solve columns to every
    factorization, about as much as the factorization itself.

    The real matrix has one structure for every ``x``: the entries of
    :math:`A`, the Kerr blocks' and the ports', in both diagonal blocks, and
    in the off-diagonal blocks only where :math:`\mathrm{Im}\,A`, the Kerr
    blocks or the ports have entries (elsewhere they are structurally zero,
    and explicit zeros there would only add fill). It is built once, with the
    order of its CSR entries, so a Jacobian is a gather of new values.

    Attributes:
        n: Number of free DOFs.
        law: The `KerrLaw` at the Kerr points.
        kappa: ``(n_points,)`` :math:`\kappa f_\rho` at the Kerr points of a
            scalar law, else ``None``.
        scale_x: :math:`\|x_\mathrm{lin}\|` of the linear solve at ``a = 1``, the
            arclength scale of the field.
        factorizations: Real :math:`2n` factorizations so far.
    """

    def __init__(
        self, export: Export, field: PointField, law: KerrLaw | np.ndarray
    ) -> None:
        self.export = export
        self.field = field
        #: The law at the points; an array is the scalar law of those
        #: coefficients.
        self.law: KerrLaw = ScalarLaw(law) if isinstance(law, np.ndarray) else law
        self.kappa = law if isinstance(law, np.ndarray) else None
        self.n = int(export.free.sum())
        self.factorizations = 0
        #: The unit of the incident power.
        self.power_unit = "W/m" if field.dimension == 2 else "W"
        self._abs_matrix = abs(export.matrix)
        self._abs_term = (abs(export.left), abs(export.coefficients), abs(export.right))
        self._abs_load = np.abs(export.load)
        self._plan_structure()
        self._load_real = -to_real(export.load)
        linear = self.factor(np.zeros(self.n, complex))
        self.linear_field = to_complex(linear.solve(to_real(export.load)))
        linear.free()
        self.scale_x = float(np.linalg.norm(self.linear_field))

    # physics
    def port_term(self, x: np.ndarray) -> np.ndarray:
        r""":math:`W x = U C V^\mathsf{T} x`."""
        e = self.export
        return e.left @ (e.coefficients @ (e.right.T @ x))

    def kerr_load(self, x: np.ndarray) -> np.ndarray:
        r""":math:`k_0^2 M^\mathsf{T} w\,\kappa f |q|^2 q`: the Kerr term."""
        return self.export.k0_squared * self.field.load(
            self.law.polarization(self.field.evaluate(x))
        )

    def residual(self, x: np.ndarray, a: float) -> np.ndarray:
        """:math:`R(x, a)`, complex."""
        e = self.export
        return e.matrix @ x + self.port_term(x) - self.kerr_load(x) - a * e.load

    def row_scale(self, x: np.ndarray, a: float) -> np.ndarray:
        """Per row, the scale of the residual's terms, for the round-off floor.

        The linear and port parts sum magnitudes. The Kerr part goes through
        the signed mass entries and quadrature values (a quadratic basis
        function can be negative), so cancellation can make a row's scale
        smaller than the sum of magnitudes: the residual test is then stricter
        on that row, never looser, and the update-norm test backs it up.
        """
        left, coefficients, right = self._abs_term
        ax = np.abs(x)
        kerr = np.real(
            self.field.load(self.law.magnitude(np.abs(self.field.evaluate(x))))
        )
        return (
            self._abs_matrix @ ax
            + left @ (coefficients @ (right.T @ ax))
            + self.export.k0_squared * kerr
            + abs(a) * self._abs_load
        )

    def at_floor(self, x: np.ndarray, a: float, residual: np.ndarray) -> bool:
        """Whether every row is within `FLOOR_ULPS` ulp of its terms' magnitudes."""
        return bool(np.all(np.abs(residual) <= FLOOR_ULPS * EPS * self.row_scale(x, a)))

    def _plan_structure(self) -> None:
        """The real Jacobian's fixed structure and the order of its CSR entries.

        Every block's values live on one complex ``(n, n)`` pattern, the union
        of :math:`A`'s, the Kerr blocks' and the ports' entries: ``_linear``
        holds :math:`A` on it, ``_ported`` :math:`A + W`, and ``_kerr`` the
        position of each Kerr entry.
        """
        e, n = self.export, self.n
        a = e.matrix.tocoo()
        kerr = self.field.pattern
        # the structure of W = U C V^T, from the structures of its factors
        u_rows = np.flatnonzero(np.any(e.left != 0, axis=1))
        v_rows = np.flatnonzero(np.any(e.right != 0, axis=1))
        u = (e.left[u_rows] != 0).astype(float)
        c = (e.coefficients != 0).astype(float)
        v = (e.right[v_rows] != 0).astype(float)
        w_r, w_c = np.nonzero(u @ c @ v.T)
        w_values = (e.left[u_rows] @ e.coefficients @ e.right[v_rows].T)[w_r, w_c]
        w_r, w_c = u_rows[w_r], v_rows[w_c]

        def keys(rows: np.ndarray, cols: np.ndarray) -> np.ndarray:
            return rows.astype(np.int64) * n + cols

        union = np.unique(
            np.concatenate(
                [keys(a.row, a.col), keys(kerr.row, kerr.col), keys(w_r, w_c)]
            )
        )
        at_a = np.searchsorted(union, keys(a.row, a.col))
        at_w = np.searchsorted(union, keys(w_r, w_c))
        self._kerr = np.searchsorted(union, keys(kerr.row, kerr.col))
        self._linear = np.zeros(len(union), complex)
        np.add.at(self._linear, at_a, a.data)
        self._ported = self._linear.copy()
        np.add.at(self._ported, at_w, w_values)
        off = self._linear.imag != 0
        off[self._kerr] = True
        off[at_w] = True
        self._off = off
        # the Kerr entries' positions among the off-diagonal blocks' entries
        self._kerr_off = (np.cumsum(off) - 1)[self._kerr]
        rows, cols = union // n, union % n
        all_rows = np.concatenate([rows, rows[off], rows[off] + n, rows + n])
        all_cols = np.concatenate([cols, cols[off] + n, cols[off], cols + n])
        self._order = np.lexsort((all_cols, all_rows))
        self._indices = all_cols[self._order]
        self._indptr = np.concatenate(
            [[0], np.cumsum(np.bincount(all_rows, minlength=2 * n))]
        )

    def _slopes(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        r""":math:`\partial_q P` and :math:`\partial_{\bar q} P` per point."""
        return self.law.slopes(self.field.evaluate(x))

    def jacobian_matrix(self, x: np.ndarray, *, ports: bool = False) -> sp.csr_matrix:
        r""":math:`\mathcal R_2(A + J_K, K)` as real CSR.

        With ``ports``, plus the port term :math:`\mathcal R(W)`. The
        structure is independent of ``x`` and of ``ports`` (explicit zeros,
        see the class docstring), so a later numeric-only refactorization can
        keep its symbolic analysis.
        """
        k0sq = self.export.k0_squared
        d_direct, d_conjugate = self._slopes(x)
        j_k, k = self.field.blocks(-k0sq * d_direct, -k0sq * d_conjugate)
        j = (self._ported if ports else self._linear).copy()
        j[self._kerr] += j_k
        # J enters as [[Re J, -Im J], [Im J, Re J]], K as [[Re K, Im K], [Im K, -Re K]]
        top_left, bottom_right = j.real.copy(), j.real.copy()
        top_left[self._kerr] += k.real
        bottom_right[self._kerr] -= k.real
        top_right, bottom_left = -j.imag[self._off], j.imag[self._off]
        top_right[self._kerr_off] += k.imag
        bottom_left[self._kerr_off] += k.imag
        data = np.concatenate([top_left, top_right, bottom_left, bottom_right])
        return sp.csr_matrix(
            (data[self._order], self._indices, self._indptr),
            shape=(2 * self.n, 2 * self.n),
        )

    def jacobian_apply(self, x: np.ndarray, direction: np.ndarray) -> np.ndarray:
        r""":math:`\mathcal J(x)\,d` for a real :math:`2n` direction, ports included."""
        return self.jacobian_matrix(x, ports=True) @ direction

    def factor(self, x: np.ndarray) -> Handle:
        r"""The factored real Jacobian at ``x``, ports included: one LU.

        The caller frees it.
        """
        handle = factorize(self.jacobian_matrix(x, ports=True), general=True)
        self.factorizations += 1
        return handle

    # outputs
    def waves(self, x: np.ndarray, a: float) -> np.ndarray:
        r"""Each port's outgoing wave, absolute, in :math:`\sqrt{\mathrm{W/m}}`.

        The incident wave :math:`a` is subtracted at the excited port, so the
        entries are reflected and transmitted waves.
        """
        e = self.export
        full = np.zeros((len(e.free), 1), complex)
        full[e.free, 0] = x
        out = np.asarray(e.ports.outgoing(e.omega, full))[:, 0].copy()
        out[e.excite] -= a
        return out

    def tpa_power(self, x: np.ndarray) -> float:
        r"""The power the two-photon absorption removes, W/m, on the solve's rule.

        .. math::

            P_\mathrm{TPA} = -\frac\omega2\mathrm{Im}\sum_q w_q\bar E_q P_{\mathrm{NL}q}

        with :math:`P_\mathrm{NL} = \varepsilon_0\kappa f|q|^2 q` (:math:`\bar q\cdot P`
        a dot product on a vector field), the sum on the
        rule the residual uses (areas in file units squared times
        :math:`L^2`, volumes times :math:`L^3`), so the balance
        :math:`P - \sum|b|^2 = P_\mathrm{lin} + P_\mathrm{TPA}` holds to the Newton
        residual.
        """
        e = self.export
        q = self.field.evaluate(x)
        density = np.conj(q) * const.epsilon_0 * self.law.polarization(q)
        # the vector field's dot product
        density = density.reshape(len(density), -1).sum(axis=1)
        measure = e.scale**self.field.dimension
        return float(
            -0.5 * e.omega * measure * np.sum(self.field.weights * density.imag)
        )


def build_system(
    model: Model,
    frequency: float,
    *,
    excite: str,
    order: int,
    options: SolverOptions | None = None,
) -> KerrSystem:
    """Export the driven system and build the Kerr point field on its elements.

    Raises:
        ValueError: No element outside a perfectly matched layer carries a
            Kerr property.
        NotImplementedError: A Kerr region has no per-element permittivity, or
            (3D) a form of the polarization this version does not solve.
    """
    export = export_driven(model, frequency, excite, order, options)
    built = discretization(model.mesh, model._periodic).built  # noqa: SLF001
    if model.mesh.dim == 2:
        per_element = kerr_coefficients(model, frequency)
        kappa_cell = per_element[built.cell_order]
    else:
        kappa_cell = None
    # every element of a nonlinear region carries points, even where its
    # coefficient is zero now: the gradient by n2 or beta of such an element
    # is not zero
    in_region = np.zeros(len(model.mesh.volume_elements), bool)
    for region in _kerr_region_names(model):
        in_region[model.mesh.elements(region)] = True
    cells = in_region[built.cell_order]
    if kappa_cell is not None:
        cells |= kappa_cell != 0
    if not cells.any():
        raise ValueError(
            "No element outside a perfectly matched layer carries a Kerr property: "
            "give a region a nonlinear_index or a two_photon_absorption."
        )
    if kappa_cell is None:
        from gfem._engine.kerr_driven3d import vector_system

        return vector_system(model, export, frequency, order, cells)
    field = ScalarPointField.build(model, order, export.space, export.free, cells)
    return KerrSystem(export, field, kappa_cell[field.cell])


# --- Newton -------------------------------------------------------------------------


def newton(
    system: KerrSystem,
    x: np.ndarray,
    a: float,
    max_iterations: int = MAX_ITERATIONS,
) -> tuple[np.ndarray, int, bool]:
    r"""Full Newton steps on :math:`R(\cdot, a) = 0` from ``x``.

    No line search: a failed step is handled by the caller (a smaller
    continuation step). Returns the field, the iterations used and whether it
    converged: every row at its floor (`FLOOR_ULPS`), or the update below
    `UPDATE_TOLERANCE` of the field.
    """
    residual = system.residual(x, a)
    for iteration in range(1, max_iterations + 1):
        if system.at_floor(x, a, residual):
            return x, iteration - 1, True
        handle = system.factor(x)
        step = to_complex(handle.solve(-to_real(residual)))
        handle.free()
        x = x + step
        residual = system.residual(x, a)
        if np.max(np.abs(step)) <= UPDATE_TOLERANCE * np.max(np.abs(x)):
            return x, iteration, True
    return x, max_iterations, False


# --- pseudo-arclength continuation --------------------------------------------------


@dataclasses.dataclass(frozen=True)
class TurningPoint:
    """A turning point of the response curve: where the power stops rising or falling.

    Attributes:
        power: Incident power :math:`a^2`, W/m.
        amplitude: :math:`a`.
        x: The field there.
        waves: The port waves there.
    """

    power: float
    amplitude: float
    x: np.ndarray
    waves: np.ndarray


@dataclasses.dataclass(frozen=True)
class Curve:
    """The response curve from zero power, in arclength order.

    Attributes:
        amplitude: ``(n,)`` :math:`a`; the power is its square.
        x: ``(n, n_dof)`` the fields.
        waves: ``(n, n_ports)`` the port waves.
        branch: ``(n,)`` the folds passed since zero power. A point at a turning
            point carries the branch it ends.
        turning_points: In curve order.
        steps: Accepted continuation steps.
        iterations: The most Newton iterations an accepted corrector used.
    """

    amplitude: np.ndarray
    x: np.ndarray
    waves: np.ndarray
    branch: np.ndarray
    turning_points: tuple[TurningPoint, ...]
    steps: int
    iterations: int = 0

    @property
    def power(self) -> np.ndarray:
        return self.amplitude**2


def _not_monotone(slope0: float, slope1: float, rise: float) -> bool:
    r"""Whether the cubic Hermite interpolant on :math:`[0, 1]` turns back.

    The interpolant rises by ``rise`` with the end slopes ``slope0`` and
    ``slope1`` (both non-negative, in the same units): it is
    :math:`p(\tau) = A\tau^3 + B\tau^2 + m_0\tau` with :math:`A = m_0 + m_1 - 2r`
    and :math:`B = 3r - 2m_0 - m_1`, and turns back when :math:`p' < 0`
    somewhere, at the vertex :math:`\tau^* = -B/(3A)` of :math:`p'` (a minimum
    when :math:`A > 0`), :math:`p'(\tau^*) = m_0 - B^2/(3A)`.
    """
    if rise <= 0:
        return True
    cubic, quadratic = slope0 + slope1 - 2 * rise, 3 * rise - 2 * slope0 - slope1
    if cubic <= 0:
        return False
    vertex = -quadratic / (3 * cubic)
    return bool(0 < vertex < 1 and slope0 - quadratic**2 / (3 * cubic) < 0)


class _Tracer:
    """Pseudo-arclength continuation in :math:`(x, a)` with Keller bordering.

    The unknown is the real field stacked with the amplitude, scaled as
    :math:`(x/x_s, a)` so that neither dominates the arclength; ``t`` is the unit
    tangent in the scaled variables, :math:`t_a = da/ds`.
    """

    def __init__(self, system: KerrSystem) -> None:
        self.system = system
        self.scale = system.scale_x

    def tangent(self, x: np.ndarray, previous: np.ndarray | None = None) -> np.ndarray:
        r"""The unit tangent at ``x``: :math:`t_x = -\mathcal J^{-1}F_a\,t_a`.

        Oriented along ``previous`` so the curve is not retraced. One
        factorization, whose sign of :math:`t_a` is the fold detector: it
        changes exactly where :math:`\mathcal J` is singular.
        """
        handle = self.system.factor(to_complex(x))
        y = handle.solve(self.system._load_real)  # noqa: SLF001
        handle.free()
        t = np.concatenate([-y / self.scale, [1.0]])
        t /= np.linalg.norm(t)
        if previous is not None and t @ previous < 0:
            t = -t
        return t

    def corrector(
        self, x0: np.ndarray, a0: float, t: np.ndarray, ds: float
    ) -> tuple[np.ndarray, float, int, bool]:
        r"""Newton on :math:`(R, g) = 0` from the tangent predictor at arclength ``ds``.

        :math:`g = t\cdot(\text{point} - \text{start})/\text{scale} - ds` fixes the
        distance along the tangent. Each step solves the bordered system by
        two solves on the Jacobian, :math:`y_1 = -\mathcal J^{-1}F` and
        :math:`y_2 = \mathcal J^{-1}F_a`, then
        :math:`\Delta a = (-g - t_x\cdot y_1)/(t_a - t_x\cdot y_2)`: no singular
        matrix at a fold.
        """
        sys_, scale = self.system, self.scale
        xc, ac = x0 + ds * scale * t[:-1], a0 + ds * t[-1]
        for iteration in range(1, STEP_ITERATIONS + 1):
            u = to_complex(xc)
            f = to_real(sys_.residual(u, ac))
            g = (t[:-1] @ (xc - x0)) / scale + t[-1] * (ac - a0) - ds
            if (
                iteration > 1
                and sys_.at_floor(u, ac, to_complex(f))
                and abs(g) < 1e-12 * max(abs(ds), 1e-30)
            ):
                return xc, ac, iteration - 1, True
            handle = sys_.factor(u)
            y = handle.solve(np.stack([-f, sys_._load_real], 1))  # noqa: SLF001
            handle.free()
            tx = t[:-1] / scale
            da = (-g - tx @ y[:, 0]) / (t[-1] - tx @ y[:, 1])
            dx = y[:, 0] - da * y[:, 1]
            xc, ac = xc + dx, ac + da
            if np.max(np.abs(dx)) <= UPDATE_TOLERANCE * np.max(np.abs(xc)) and abs(
                da
            ) <= 1e-12 * abs(ac):
                return xc, ac, iteration, True
        return xc, ac, STEP_ITERATIONS, False

    def fold(
        self, x0: np.ndarray, a0: float, t0: np.ndarray, ds: float
    ) -> tuple[np.ndarray, float]:
        r"""The turning point inside a step: Illinois regula falsi on :math:`t_a`.

        :math:`\sigma \in [0, ds]` is the distance along the step's tangent
        :math:`t_0` (the corrector's hyperplane), and :math:`t_a` changes sign
        between its ends; each evaluation is a corrector solve at a trial
        :math:`\sigma` and the tangent there. The iterates keep a bracket
        :math:`[\sigma_-, \sigma_+]` of the sign change: :math:`\sigma_-` on the
        branch the fold ends (:math:`t_a` of the sign of :math:`t_{0,a}`),
        :math:`\sigma_+` past it. With
        :math:`g = da/d\sigma = t_a/(t\cdot t_0)` at :math:`\sigma_-`, falling to
        zero at the fold, the fold's amplitude is within
        :math:`|g|\,(\sigma_+ - \sigma_-)` of :math:`a(\sigma_-)`; the state at
        :math:`\sigma_-` is returned once that bound is `FOLD_TOLERANCE` of
        :math:`a`, so the reported power :math:`a^2` is within about twice it.

        Raises:
            KerrConvergenceError: A corrector fails, or `FOLD_EVALUATIONS` solves
                do not reach the tolerance.
        """
        sign = np.sign(t0[-1])
        # the end before the fold: sigma, state, amplitude, tangent
        low, x_low, a_low, t_low = 0.0, x0, a0, t0
        high = ds
        x_high, a_high, _, ok = self.corrector(x0, a0, t0, high)
        if not ok:
            raise self._lost(a_high)
        # the ends' values in the false position; Illinois halves the value of
        # an end the iterates leave in place twice running, so the false
        # position cannot stall there
        w_low, w_high, kept = t0[-1], self.tangent(x_high, t0)[-1], 0
        for _ in range(FOLD_EVALUATIONS):
            s = high - w_high * (high - low) / (w_high - w_low)
            x_s, a_s, _, ok = self.corrector(x0, a0, t0, s)
            if not ok:
                raise self._lost(a_s)
            t_s = self.tangent(x_s, t0)
            if sign * t_s[-1] > 0:
                low, x_low, a_low, t_low, w_low = s, x_s, a_s, t_s, t_s[-1]
                if kept == 1:
                    w_high /= 2
                kept = 1
            else:
                high, w_high = s, t_s[-1]
                if kept == -1:
                    w_low /= 2
                kept = -1
            slope = abs(t_low[-1]) / max(t_low @ t0, EPS)
            if slope * (high - low) <= FOLD_TOLERANCE * abs(a_low):
                return x_low, a_low
        raise KerrConvergenceError(
            f"The turning point near an incident power of {a0**2:.6g} "
            f"{self.system.power_unit} was not "
            f"located to {FOLD_TOLERANCE:g} in {FOLD_EVALUATIONS} evaluations. "
            "Refine the mesh where the field is strongest."
        )

    def _lost(self, amplitude: float) -> KerrConvergenceError:
        return KerrConvergenceError(
            f"The Newton corrector failed while locating a turning point near an "
            f"incident power of {amplitude**2:.6g} {self.system.power_unit}. "
            "Refine the mesh where the "
            "field is strongest."
        )

    def hides_folds(
        self,
        start: tuple[np.ndarray, float, np.ndarray],
        end: tuple[np.ndarray, float, np.ndarray],
    ) -> bool:
        r"""Whether a step with no sign change of :math:`t_a` may hide two folds.

        Two folds inside one step (a narrow loop near the onset of
        bistability) leave :math:`t_a` of one sign at both ends, so its sign
        alone misses them; so would the sign of :math:`\det\mathcal J`, which
        changes with :math:`t_a`. The ends' values and slopes show them: the
        step is unresolved when the cubic Hermite interpolant of the power
        :math:`P = a^2` between them is not monotone. The variable is the
        field's energy :math:`E = \|x/x_s\|^2`: one resonance's response is
        the cubic :math:`P = E\,((\delta - \kappa E)^2 + \gamma^2)` (up to
        constants), on which the interpolant is exact and finds a loop of any
        width. Where :math:`E` does not rise along the step (zero power, or a
        field that redistributes), the variable is the distance along the
        step's chord instead, and a step along whose chord a tangent turns
        by a right angle or more is unresolved as well. The caller halves an
        unresolved step.

        Args:
            start: The step's start: field, amplitude and unit tangent.
            end: Its end, likewise.
        """
        (x0, a0, t0), (x1, a1, t1) = start, end
        sign = np.sign(t0[-1])
        y0, y1 = x0 / self.scale, x1 / self.scale
        e0, e1 = float(y0 @ y0), float(y1 @ y1)
        # half dE/ds at the ends; dP/ds = 2 a t_a
        d0, d1 = float(y0 @ t0[:-1]), float(y1 @ t1[:-1])
        if a0 > 0 and d0 > 0 and d1 > 0 and e1 > e0:
            span = e1 - e0
            return _not_monotone(
                sign * a0 * t0[-1] / d0 * span,
                sign * a1 * t1[-1] / d1 * span,
                sign * (a1 * a1 - a0 * a0),
            )
        chord = np.concatenate([(x1 - x0) / self.scale, [a1 - a0]])
        length = float(np.linalg.norm(chord))
        if length == 0:
            return False
        chord /= length
        along0, along1 = float(t0 @ chord), float(t1 @ chord)
        if along0 <= 0 or along1 <= 0:
            return True
        return _not_monotone(
            sign * t0[-1] / along0, sign * t1[-1] / along1, sign * chord[-1]
        )

    def trace(self, a_max: float) -> Curve:
        r"""Follow the curve from :math:`(0, 0)` until it passes ``a_max`` rising.

        The step starts at `FIRST_STEP` of ``a_max`` in arclength; it halves
        when the corrector fails (more than `STEP_ITERATIONS` iterations) or
        when its ends may hide two folds (`hides_folds`), and grows by 1.5
        after at most 4 iterations, up to `RELATIVE_STEP_CAP` of ``a_max`` in
        :math:`a` and of the field in :math:`x`. A step across one fold is
        refined by `fold`.

        Raises:
            KerrConvergenceError: The step falls below `STEP_FLOOR` of ``a_max``
                (a loop too narrow to resolve included), `MAX_STEPS` steps do
                not reach it, or a turning point cannot be located.
        """
        sys_ = self.system
        x, a = np.zeros(2 * sys_.n), 0.0
        t = self.tangent(x)
        step, step_cap = FIRST_STEP * a_max, RELATIVE_STEP_CAP * a_max
        amplitudes, fields, branches = [0.0], [to_complex(x)], [0]
        turning: list[TurningPoint] = []
        steps = most = 0
        while not (a > a_max and t[-1] > 0):
            if steps >= MAX_STEPS:
                raise KerrConvergenceError(
                    f"The response curve did not reach an incident power of "
                    f"{a_max**2:.6g} {sys_.power_unit} in {MAX_STEPS} steps."
                )
            xc, ac, iterations, ok = self.corrector(x, a, t, step)
            tn = self.tangent(xc, t) if ok else t
            crossed = ok and np.sign(tn[-1]) != np.sign(t[-1])
            hidden = ok and not crossed and self.hides_folds((x, a, t), (xc, ac, tn))
            if not ok or hidden:
                step /= 2
                if step < STEP_FLOOR * a_max and hidden:
                    raise KerrConvergenceError(
                        f"Two turning points near an incident power of {a**2:.6g} "
                        f"{sys_.power_unit} are closer than the smallest continuation "
                        "step: the drive is at the onset of bistability, where the "
                        "loop cannot be resolved. Move the frequency away from it."
                    )
                if step < STEP_FLOOR * a_max:
                    raise KerrConvergenceError(
                        f"The continuation step fell below its floor at an incident "
                        f"power of {a**2:.6g} {sys_.power_unit}. Refine the mesh "
                        "where the field "
                        "is strongest, or lower the largest requested power."
                    )
                continue
            most = max(most, iterations)
            if crossed:
                x_fold, a_fold = self.fold(x, a, t, step)
                u_fold = to_complex(x_fold)
                waves = sys_.waves(u_fold, a_fold)
                turning.append(TurningPoint(a_fold**2, a_fold, u_fold, waves))
                amplitudes.append(a_fold)
                fields.append(u_fold)
                branches.append(len(turning) - 1)
            relative = np.linalg.norm(xc - x) / max(np.linalg.norm(xc), 1e-300)
            x, a, t = xc, ac, tn
            amplitudes.append(a)
            fields.append(to_complex(x))
            branches.append(len(turning))
            steps += 1
            step = min(step * (1.5 if iterations <= 4 else 1.0), step_cap)
            if relative > RELATIVE_STEP_CAP:
                step *= RELATIVE_STEP_CAP / relative
        fields_arr = np.array(fields)
        amplitude = np.array(amplitudes)
        waves = np.array(
            [sys_.waves(f, s) for f, s in zip(fields, amplitude, strict=True)]
        )
        return Curve(
            amplitude,
            fields_arr,
            waves,
            np.array(branches),
            tuple(turning),
            steps,
            most,
        )


# --- ramp states --------------------------------------------------------------------


@dataclasses.dataclass(eq=False)
class RampState:
    r"""The converged state at a requested power.

    Attributes:
        power: Requested incident power, W/m.
        amplitude: :math:`a = \sqrt{P}`.
        x: The field on the free DOFs, :math:`\sqrt{\mathrm{W/m}}`-scaled (V/m).
        waves: ``(n_ports,)`` the port waves, :math:`\sqrt{\mathrm{W/m}}`.
        factor: The factored Jacobian at the state (real :math:`2n`, ports
            included), for the adjoint; `free` releases it. ``None`` when the
            solve is forward-only (no backward pass will run).
        iterations: Newton iterations of the final fixed-power polish.
        branch: The folds passed from zero power on the state's branch (the
            curve's ``branch`` at the crossing).
    """

    power: float
    amplitude: float
    x: np.ndarray
    waves: np.ndarray
    factor: Handle | None
    iterations: int = 0
    branch: int = 0

    def free(self) -> None:
        """Release the kept factorization, if any."""
        if self.factor is not None:
            self.factor.free()


def _polish(
    system: KerrSystem, curve: Curve, segment: int, amplitude: float
) -> tuple[np.ndarray, int]:
    """Newton at the fixed ``amplitude`` from the curve interpolated on ``segment``.

    Returns the field and the iterations used.
    """
    a0, a1 = curve.amplitude[segment], curve.amplitude[segment + 1]
    weight = (amplitude - a0) / (a1 - a0)
    start = curve.x[segment] + weight * (curve.x[segment + 1] - curve.x[segment])
    x, iterations, ok = newton(system, start, amplitude)
    if not ok:
        raise KerrConvergenceError(
            f"Newton did not converge at an incident power of {amplitude**2:.6g} "
            f"{system.power_unit} in {iterations} iterations."
        )
    return x, iterations


def ramp_states(
    system: KerrSystem, curve: Curve, powers: np.ndarray, *, keep: bool = True
) -> list[tuple[RampState, RampState]]:
    r"""The up-ramp and down-ramp state at each requested power.

    The up-ramp state is the first crossing of the power along the curve (a
    slow ramp up from zero), the down-ramp state the last (a slow ramp down
    from the largest requested power, since the curve stops where it first
    passes it rising). Each crossing is polished by Newton at fixed power
    from the interpolated curve point. When both are the same crossing the two
    entries are the same object. The states carry their real :math:`2n`
    factorization (the adjoint's) only with ``keep``: a forward-only solve
    has no use for it, and one factor is the size of the Jacobian's LU.
    """
    a = curve.amplitude
    out = []
    for power in powers:
        amplitude = math.sqrt(power)
        crossing = np.flatnonzero(
            ((a[:-1] - amplitude) * (a[1:] - amplitude) <= 0) & (a[:-1] != a[1:])
        )
        first, last = int(crossing[0]), int(crossing[-1])
        states = []
        for segment in dict.fromkeys((first, last)):
            x, iterations = _polish(system, curve, segment, amplitude)
            states.append(
                RampState(
                    float(power),
                    amplitude,
                    x,
                    system.waves(x, amplitude),
                    system.factor(x) if keep else None,
                    iterations,
                    int(curve.branch[segment + 1]),
                )
            )
        out.append((states[0], states[-1]))
    return out


@dataclasses.dataclass(eq=False)
class KerrSolution:
    """The ramp states at every requested power and the response curve."""

    system: KerrSystem
    powers: np.ndarray
    up: list[RampState]
    down: list[RampState]
    curve: Curve

    def free(self) -> None:
        """Release the kept factorizations."""
        freed: set[int] = set()
        for state in (*self.up, *self.down):
            if state.factor is not None and id(state.factor) not in freed:
                freed.add(id(state.factor))
                state.free()


def solve_kerr(system: KerrSystem, powers: Any, *, keep: bool = True) -> KerrSolution:
    """Trace the response curve and read the ramp states at ``powers``, W/m.

    With ``keep`` the states keep their factored Jacobians for the adjoint;
    without it they keep none.

    Raises:
        ValueError: A power is negative or not finite.
        KerrConvergenceError: Newton, the continuation or a turning-point
            refinement failed.
    """
    powers = np.atleast_1d(np.asarray(powers, float))
    if np.any(powers < 0) or not np.all(np.isfinite(powers)):
        raise ValueError(f"Incident powers must be finite and non-negative: {powers}.")
    a_max = math.sqrt(float(powers.max()))
    if a_max == 0:
        zero = np.zeros(system.n, complex)
        waves = system.waves(zero, 0.0)
        curve = Curve(np.zeros(1), zero[None], waves[None], np.zeros(1, int), (), 0)
        factor = system.factor(zero) if keep else None
        # one factor serves every power (the states are the same zero field);
        # `KerrSolution.free` releases a shared handle once
        states = [RampState(0.0, 0.0, zero, waves, factor) for _ in powers]
        return KerrSolution(system, powers, states, states, curve)
    curve = _Tracer(system).trace(a_max)
    pairs = ramp_states(system, curve, powers, keep=keep)
    return KerrSolution(
        system, powers, [u for u, _ in pairs], [d for _, d in pairs], curve
    )


# --- the rule -----------------------------------------------------------------------

#: The ports' outputs of a ramp state, and the kept fields.
_NO_NODES = (
    "shape gradients of KerrDriven are not supported: the Kerr term is evaluated "
    "on the mesh's quadrature points, which this version does not move"
)
#: A requested power this close (relative, in the amplitude) to a turning
#: point has no usable derivative: the Jacobian is singular there.
FOLD_GUARD = 1e-6


@dataclasses.dataclass(eq=False)
class _Kept:
    """A forward's system and ramp states, kept for its backward pass.

    The cache entry's ``handle`` (`gfem._engine.cache.Entry`): the factored
    Jacobians of the states a backward solves on.
    """

    system: KerrSystem
    solution: KerrSolution
    _freed: bool = False

    @property
    def nbytes(self) -> int:
        """Host memory held, in bytes: the factors and the fields."""
        if self._freed:
            return 0
        return sum(
            int(state.factor.nbytes if state.factor else 0) + int(state.x.nbytes)
            for state in _distinct(self.solution)
        )

    def free(self) -> None:
        """Release the factorizations."""
        if not self._freed:
            self.solution.free()
            self._freed = True


def _distinct(solution: KerrSolution) -> list[RampState]:
    """The ramp states once each (an up and a down state may be one object)."""
    seen: dict[int, RampState] = {}
    for state in (*solution.up, *solution.down):
        seen.setdefault(id(state), state)
    return list(seen.values())


def _kerr_region_names(model: Model) -> tuple[str, ...]:
    """The regions whose material gives a Kerr property, in the model's order."""
    layers = set() if model.pml is None else set(model.pml.regions)
    return tuple(
        r
        for r, material in model.materials.items()
        if r not in layers
        and (
            getattr(material, "nonlinear_index", None) is not None
            or getattr(material, "two_photon_absorption", None) is not None
        )
    )


def refuse_unsolvable(
    model: Model, problem: KerrDriven, options: SolverOptions, comm: Any = None
) -> None:
    """The refusals the 2D and 3D Kerr rules share, before anything is assembled.

    Raises:
        NotImplementedError: A periodic pair, a Floquet port, a permeability
            law, a wave port with a de-embedding offset or an MPI communicator.
        NonDifferentiableError: A wave port's offset is traced.
        ValueError: ``excite`` is not a port, no region is nonlinear, a
            nonlinear region touches a port face, ``linear_solver`` is not
            ``"auto"`` or ``"direct"``, or ``frequency_workers`` is above 1.
    """
    if model._periodic or floquet_ports_in(model.ports):  # noqa: SLF001
        raise NotImplementedError(
            "KerrDriven on a periodic cell (gfem.Periodic pairs or a "
            "gfem.FloquetPort) comes later."
        )
    refuse_mu_laws(model, "KerrDriven")
    if comm is not None:
        raise NotImplementedError(
            "KerrDriven does not run across MPI ranks: its Newton Jacobian is "
            "factored on one process. Solve without mpiexec or srun."
        )
    if options.linear_solver not in ("auto", "direct"):
        raise ValueError(
            "KerrDriven factors its Newton Jacobian with linear_solver='direct' "
            f"on the CPU, got linear_solver={options.linear_solver!r}."
        )
    if options.frequency_workers > 1:
        raise ValueError(
            "KerrDriven solves one frequency in this process: leave "
            f"frequency_workers at 1, got {options.frequency_workers}."
        )
    if problem.excite not in model.port_names:
        raise ValueError(
            f"KerrDriven.excite names port {problem.excite!r}, but the "
            f"model's ports are {', '.join(map(repr, model.port_names))}."
        )
    nonlinear = _kerr_region_names(model)
    if not nonlinear:
        raise ValueError(
            "No nonlinear region: solve gfem.Driven, or give a material "
            "nonlinear_index or two_photon_absorption."
        )
    for port in model.ports:
        if not isinstance(port, WavePort):
            continue
        if is_traced(port.offset):
            raise NonDifferentiableError(
                f"KerrDriven does not de-embed WavePort {port.name!r}, so a "
                "traced offset has no meaning there: the port waves are read at "
                "the port surface. Leave the offset at 0."
            )
        if float(port.offset) != 0:
            raise NotImplementedError(
                f"KerrDriven does not de-embed WavePort {port.name!r} (offset="
                f"{float(port.offset):.6g}): the port waves are read at the port "
                "surface. Leave the offset at 0."
            )
        touched = [
            r for r in model.mesh.adjacent_volumes(port.surface) if r in nonlinear
        ]
        if touched:
            raise ValueError(
                f"Region {touched[0]!r} (nonlinear) touches port {port.name!r}: "
                "the port mode would depend on intensity. Give the lead next to "
                "the port its own region whose material has no nonlinear_index "
                "or two_photon_absorption."
            )


#: The input families a Kerr solve does not read (the background planes are
#: read by incident fields alone).
_UNREAD = frozenset({"port offset", "background"})


class _KerrRule(DrivenRule):
    r"""Host-side forward and backward of a `KerrDriven` problem, on any mesh.

    The checks and the linear operator are the driven rule's of the mesh's
    dimension (`Driven2DRule`, `DrivenRule`); the solve is `solve_kerr`: the
    response curve from zero power, and the up-ramp and down-ramp state at
    each requested power. Gradients are the implicit function theorem's at
    those states (`backward`): one transposed real :math:`2n` solve per state
    on the Jacobian its forward kept.
    """

    form = "kerr driven"
    #: Its result reads no port offset: a Kerr solve takes none.
    result_reads_model = False
    differentiable_outputs = frozenset({"port_waves", "fields"})
    input_aware = False
    pieces = frozenset()
    #: What a kept field is: its `Field` quantity, space and the problem's
    #: polarization (``None`` on a 3D model).
    field_kind: ClassVar[tuple[str, str, str | None]] = ("Ez", "h1", "Ez")
    #: The Kerr problem and model, bound by the subclass's ``__init__`` beside
    #: the driven proxy the base class was built on.
    problem: Any
    spec: KerrDriven
    keep_fields: bool
    _model: Model

    # --- the solve ------------------------------------------------------------------

    def forward(
        self, model: Model, *, keep: bool = False, request: SolveRequest | None = None
    ) -> tuple[dict[str, Any], Entry | None]:
        """Trace the response curve and read the ramp states.

        Returns the outputs (the traced solve's are ``port_waves`` and
        ``fields``; the curve's host arrays ride along) and, with ``keep``, the
        entry holding the states' factored Jacobians for the backward.
        """
        del request
        problem = self.problem
        powers = np.atleast_1d(np.asarray(problem._powers, float))  # noqa: SLF001
        system = build_system(
            model,
            problem.frequency,
            excite=problem.excite,
            order=self.options.order,
            options=self.options,
        )
        solution = solve_kerr(system, powers, keep=keep)
        try:
            self._log(solution)
            waves = np.array(
                [[s.waves for s in solution.up], [s.waves for s in solution.down]]
            )
            outputs: dict[str, Any] = {"port_waves": waves}
            if self.keep_fields:
                free = system.export.free
                fields = np.zeros((2, len(powers), len(free)), complex)
                for r, states in enumerate((solution.up, solution.down)):
                    for k, state in enumerate(states):
                        fields[r, k, free] = state.x
                outputs["fields"] = fields
            curve = solution.curve
            outputs["curve_power"] = curve.power
            outputs["curve_branch"] = curve.branch.astype(int)
            outputs["curve_waves"] = curve.waves
            outputs["turning_points"] = np.array(
                [t.power for t in curve.turning_points]
            )
        except BaseException:
            solution.free()
            raise
        if not keep:
            solution.free()
            return outputs, None
        return outputs, Entry("em", _Kept(system, solution))

    @staticmethod
    def _log(solution: KerrSolution) -> None:
        """One INFO record per solve, one DEBUG record per requested state."""
        system, curve = solution.system, solution.curve
        _log.info(
            "kerr driven solve: %d continuation steps, %d factorizations, %d "
            "turning points, at most %d iterations per corrector",
            curve.steps,
            system.factorizations,
            len(curve.turning_points),
            curve.iterations,
        )
        if not _log.isEnabledFor(logging.DEBUG):
            return
        for ramp, states in (("up", solution.up), ("down", solution.down)):
            for state in states:
                residual = system.residual(state.x, state.amplitude)
                scale = system.row_scale(state.x, state.amplitude)
                worst = float(np.max(np.abs(residual) / np.maximum(scale.real, 1e-300)))
                _log.debug(
                    "kerr driven %s-ramp state at %.6g %s: %d iterations, "
                    "relative residual %.3g",
                    ramp,
                    state.power,
                    system.power_unit,
                    state.iterations,
                    worst,
                )

    # --- the differentiation interface ----------------------------------------------

    def role(self, kind: tuple) -> str:
        """Every input kind is read by the solve, but a port's offset and the stack.

        A traced offset is refused at the rule's construction, where the
        waves are read at the port surface. The background stack's planes are
        read by incident fields alone, which a Kerr solve has none of.
        """
        return input_role(kind, unread=_UNREAD)

    def unsupported_input(self, kind: tuple) -> str | None:
        """Why a read input cannot be differentiated, or ``None``.

        The node coordinates, the nonlinear anisotropy (a crystal constant),
        the parameters of a permittivity law of a nonlinear region (the Kerr
        coefficient reads :math:`n^2` through it) and anything a wave port's
        mode reads (the port pass does not follow the intensity-dependent
        solve) are refused.
        """
        if kind[0] == "nodes":
            return _NO_NODES
        if kind[0] not in ("material", "law", "problem"):
            return (
                "boundary and port values are not differentiated for KerrDriven in "
                "this version"
            )
        # a guard for a differentiable anisotropy leaf, which no material has
        # today: a constant `Material` holds it as a static value
        if kind[0] == "material" and kind[2] == "nonlinear_anisotropy":
            return "the nonlinear anisotropy is a crystal constant"
        if kind[0] == "law" and kind[1] in _kerr_region_names(self._model):
            return (
                f"the permittivity law of the nonlinear region {kind[1]!r} sets its "
                "Kerr coefficient through the index, which this version does not "
                "differentiate"
            )
        ports = self.port_design.reading(kind)
        if ports:
            return (
                f"the mode of wave port {ports[0]!r} reads it, and gradients with "
                "respect to a design at a wave port face are not available for "
                "KerrDriven in this version. Keep the design away from wave port "
                "faces"
            )
        return None

    def nondifferentiable_output(self, name: str, kinds: Any = None) -> str:
        """The error message for a cotangent on output ``name``."""
        del kinds
        return (
            f"gfem cannot differentiate the kerr driven output {name!r}. Wrap it "
            "in jax.lax.stop_gradient to use its value without its derivative."
        )

    def output_specs(self, model: Model) -> dict[str, jax.ShapeDtypeStruct]:
        """Shape and dtype of each traced output: the ramp states."""
        n = self.spec.n_powers
        specs = {
            "port_waves": jax.ShapeDtypeStruct(
                (2, n, len(self.port_names)), jnp.complex128
            )
        }
        if self.keep_fields:
            ndof = self._field_shape(model)[1]
            specs["fields"] = jax.ShapeDtypeStruct((2, n, ndof), jnp.complex128)
        return specs

    def terms(self, model: Model, *, nodes: bool) -> list[Term]:
        r"""The driven pieces and the Kerr term, as the kernel sees them.

        The Kerr term has no form of its own: the rule contracts it
        (`backward`, as `Integrated` values), so only its slopes
        :math:`\partial\kappa/\partial p` by the design properties are given
        (`kerr_derivatives`).
        """
        linear = operator_terms(model, self.operator(model), nodes=nodes, waves=None)
        slopes = kerr_derivatives(model, self.spec.frequency)
        kerr = Term(
            "kerr",
            "value",
            derivatives={
                "nonlinear_index": Derivative(
                    lambda: slopes["nonlinear_index"], holomorphic=True
                ),
                "two_photon_absorption": Derivative(
                    lambda: slopes["two_photon_absorption"], holomorphic=True
                ),
                "eps_r": Derivative(lambda: slopes["eps_r"], holomorphic=False),
            },
        )
        return [*linear, kerr]

    def backward(  # ty: ignore[invalid-method-override]  # noqa: PLR0915
        self, model: Model, entry: Entry, cotangents: dict[str, Any], *, wanted: Any
    ) -> list[FieldPair | Integrated]:
        r"""Fold the port-wave and field cotangents into one field pair.

        At a ramp state :math:`x` of power :math:`a^2`, with :math:`\mathcal J`
        the real Jacobian of the module docstring and :math:`g` the complex load
        of the cotangents (:math:`dL = \mathrm{Re}(g^\mathsf{T} dx)`: the ports'
        functionals :math:`f_i` times the waves' cotangents, which are never the
        linear solve's reciprocity shortcut since :math:`\mathcal J\neq A`, plus
        the kept fields' cotangents), the adjoint solves
        :math:`\mathcal J^\mathsf{T}\lambda = (\mathrm{Re}\,g, -\mathrm{Im}\,g)`
        and :math:`\lambda_\mathrm{top} - i\lambda_\mathrm{bot}` pairs with
        :math:`x` like a complex adjoint:
        :math:`\mathrm{Re}(\ldots)` of :math:`-\lambda^\mathsf{T}\,\partial_p R`
        is the real inner product of the real adjoint with the real residual.
        The linear pieces take the pair :math:`(-\lambda, x)`. The Kerr term
        is contracted here: its per-element integral
        :math:`I_e = k_0^2\sum_{q\in e} w_q\,s(q_x)\cdot(M\lambda)_q`, with
        :math:`s = P_\mathrm{NL}/(\varepsilon_0\kappa)` (:math:`|q|^2 q` in 2D), meets
        the
        slope of :math:`\kappa` by each property in the kernel. The amplitude
        :math:`a` enters through the load (:math:`R` has :math:`-a b`) and the
        excited port's wave (:math:`-a`), so
        :math:`\bar P = \mathrm{Re}(\lambda^\mathsf{T} b - \bar w_\mathrm{exc})/(2a)`.

        An up and a down state that are one state load one adjoint.

        Raises:
            ValueError: A state with a cotangent sits within `FOLD_GUARD` of a
                turning point, or at zero power while the power is wanted.
        """
        kept: _Kept = entry.handle
        system, solution = kept.system, kept.solution
        export = system.export
        omega, free = export.omega, export.free
        ct_w = cotangents.get("port_waves")
        ct_f = cotangents.get("fields")
        problem_kind = ("problem", "._powers")
        want_power = wanted is None or problem_kind in wanted
        n_powers = len(solution.powers)
        functional = np.asarray(export.ports.functional(omega))[free]
        loads: dict[int, tuple[RampState, int, np.ndarray, float]] = {}
        for r, states in enumerate((solution.up, solution.down)):
            for k, state in enumerate(states):
                g = np.zeros(system.n, complex)
                direct = 0.0
                if ct_w is not None:
                    ct = np.asarray(ct_w)[r, k]
                    g = g + functional @ ct
                    direct = -float(np.real(ct[export.excite]))
                if ct_f is not None:
                    g = g + np.asarray(ct_f)[r, k][free]
                if not (np.any(g) or direct):
                    continue
                held = loads.get(id(state))
                loads[id(state)] = (
                    state,
                    k,
                    g if held is None else held[2] + g,
                    direct + (0.0 if held is None else held[3]),
                )
        power_bar = np.zeros(n_powers)
        adjoints, solutions = [], []
        integrals = np.zeros(len(model.mesh.volume_elements), complex)
        built = discretization(model.mesh, model._periodic).built  # noqa: SLF001
        owners = built.cell_order[system.field.cell]
        field_weights = system.field.weights
        for state, k, g, direct in loads.values():
            self._check_fold(solution, state)
            if state.factor is None:  # a backward needs the kept factors
                raise RuntimeError("the forward kept no factorization to differentiate")
            lam = state.factor.solve(np.concatenate([g.real, -g.imag]), transpose=True)
            adjoint = lam[: system.n] - 1j * lam[system.n :]
            full_adjoint = np.zeros(len(free), complex)
            full_adjoint[free] = adjoint
            full_x = np.zeros(len(free), complex)
            full_x[free] = state.x
            adjoints.append(full_adjoint)
            solutions.append(full_x)
            shape = system.law.shape(system.field.evaluate(state.x))
            m_adjoint = system.field.evaluate(adjoint)
            # a vector field's dot product, without conjugation
            inner = (shape * m_adjoint).reshape(len(shape), -1).sum(axis=1)
            weight = export.k0_squared * system.field.dual * field_weights * inner
            np.add.at(integrals, owners, weight)
            if want_power:
                if state.amplitude == 0:
                    raise ValueError(
                        "the incident power is wanted at zero power, where the "
                        "waves go as its square root and the derivative is "
                        "infinite; request a power above zero"
                    )
                value = np.real(adjoint @ export.load) + direct
                power_bar[k] += value / (2 * state.amplitude)
        self._explicit_problem = {problem_kind: power_bar} if want_power else {}
        if not loads:
            return []
        op = export.system.operator
        laws = wanted is None or any(k[0] == "law" for k in wanted)
        pair = op.pair(
            -np.stack(adjoints, axis=1),
            np.stack(solutions, axis=1),
            weights=op.weights(omega, laws=laws),
            domain=em_region(model, op.built),
        )
        return [pair, Integrated({"kerr": integrals})]

    @staticmethod
    def _check_fold(solution: KerrSolution, state: RampState) -> None:
        """Refuse a state on a turning point, where the Jacobian is singular."""
        # a guard on a bare curve (no system behind it) reads the 2D unit
        unit = getattr(getattr(solution, "system", None), "power_unit", "W/m")
        for index, point in enumerate(solution.curve.turning_points):
            if abs(state.amplitude - point.amplitude) > FOLD_GUARD * point.amplitude:
                continue
            # the same power on a branch the fold does not join is a regular
            # state: the fold between branches j and j + 1 is met only by
            # a state on one of them
            if state.branch in (index, index + 1):
                raise ValueError(
                    f"the state at {state.power:.6g} {unit} sits on the turning point "
                    f"at {point.power:.6g} {unit}, where it has no derivative; move "
                    "the power"
                )

    def explicit_problem(self) -> dict[tuple, np.ndarray]:
        """The incident powers' cotangents of the last backward, by input kind."""
        return getattr(self, "_explicit_problem", {})

    def result(  # ty: ignore[invalid-method-override]
        self, outputs: dict[str, Any]
    ) -> KerrDrivenResult:
        """The public result from the forward outputs.

        The response curve is in the outputs of an eager solve only: a traced
        solve returns the fixed-shape ramp states.
        """
        problem = self.spec
        quantity, space, polarization = self.field_kind
        fields: tuple[Field, ...] = ()
        if "fields" in outputs:
            coefficients = outputs["fields"]
            omega = jnp.asarray(2 * math.pi * problem.frequency)
            fields = tuple(
                Field(
                    coefficients=coefficients[r, k],
                    mesh=self._mesh,
                    quantity=quantity,
                    unit="V/m",
                    space=space,
                    order=self.options.order,
                    support=self.regions,
                    omega=omega,
                    _excluded=self._excluded,
                    _comm=_mpi.static_comm(self.comm),
                    _reference_frequency=None
                    if space == "h1"
                    else self._reference_frequency,
                )
                for r in range(2)
                for k in range(problem.n_powers)
            )
        eager = "curve_power" in outputs
        return KerrDrivenResult(
            frequency=problem.frequency,
            excite=problem.excite,
            ports=self.port_names,
            incident_power=problem._powers,  # noqa: SLF001
            port_waves=jnp.asarray(outputs["port_waves"]),
            e_fields=fields,
            polarization=polarization,
            curve_power=np.asarray(outputs["curve_power"]) if eager else None,
            curve_branch=np.asarray(outputs["curve_branch"]) if eager else None,
            turning_points=np.asarray(outputs["turning_points"]) if eager else None,
            _curve_waves=np.asarray(outputs["curve_waves"]) if eager else None,
        )


class KerrDriven2DRule(_KerrRule, Driven2DRule):  # ty: ignore[invalid-method-override]
    r"""`KerrDriven` on a 2D :math:`E_z` model: the scalar field normal to the plane."""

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
            NotImplementedError: A 3D mesh (`KerrDrivenRule` solves those), a
                periodic pair, a Floquet port or an MPI communicator.
            ValueError: ``excite`` is not a port, no region is nonlinear, a
                nonlinear region touches a port face, ``linear_solver`` is not
                ``"auto"`` or ``"direct"``, or ``frequency_workers`` is above 1.
        """
        if not isinstance(problem, KerrDriven):
            raise TypeError(f"Expected gfem.KerrDriven, got {problem!r}.")
        if model.mesh.dim != 2:
            raise NotImplementedError(
                "KerrDriven2DRule solves 2D models (polarization='Ez'); a 3D "
                "mesh is solved by KerrDrivenRule."
            )
        refuse_unsolvable(model, problem, options, comm)
        proxy = Driven(problem.frequency, excite=problem.excite, polarization="Ez")
        super().__init__(model, proxy, options, comm=comm)
        #: The problem, or its values on a host call (`solve_vjp` replaces it).
        self.problem: Any = problem
        #: The problem as built: static shapes and flags.
        self.spec = problem
        self.keep_fields = problem.keep_fields
        self._model = model
