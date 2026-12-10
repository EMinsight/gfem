r"""Incident fields on a 2D model: the H1 moment interpolant, checks and columns.

On a 2D model an incident field enters as in 3D, through the exact
total/scattered change of variables of the scalar operator,

.. math::

    b = A_\mathrm{bg}(\Pi w),

with :math:`w` the component of the 3D incident field the problem solves
(:math:`E_z` or :math:`H_z`, read at :math:`z = 0`) and :math:`\Pi` the H1
moment interpolant (`h1_interpolant`). A 2D model has no perfectly matched
layer, so every degree of freedom keeps the total field and the
`gfem.Absorbing` lines act on the scattered part.
"""

from __future__ import annotations

import dataclasses
import hashlib
import math
import time
from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

import ngsolve as ngs
import numpy as np
import scipy.sparse as sp

from gfem import _beam2d, _incident
from gfem._background import Background
from gfem._boundaries import Absorbing, surfaces_of
from gfem._checks import is_traced
from gfem._engine.cache import discretization
from gfem._engine.fields import fe_space
from gfem._engine.incident import (
    CONTACT,
    IncidentColumns,
    _Check,
    _ratio,
    _robin,
    background_model,
    scatterer_elements,
)
from gfem._engine.mesh import EngineMesh
from gfem._engine.moments import _first_holders, _monomials, _Parts, _rule
from gfem._incident import Incident, IncidentPart, layered
from gfem._linalg.base import free_mask
from gfem._linalg.layout import ONE_PROCESS
from gfem._sources import GaussianBeam, IncidentField
from gfem.mesh import Mesh
from gfem.model import Model

if TYPE_CHECKING:
    from gfem._engine.system_operator import SystemOperator
    from gfem._field import Field
    from gfem.problems import Polarization

__all__ = [
    "H1Interpolant",
    "IncidentColumns2D",
    "check_components_2d",
    "check_contact_2d",
    "check_incident_model_2d",
    "h1_interpolant",
    "incident_coefficients_2d",
]

#: NGSolve's reference triangle: vertex ``i`` at row ``i``.
_REFERENCE = np.array([[1.0, 0.0], [0.0, 1.0], [0.0, 0.0]])


@dataclasses.dataclass(frozen=True, eq=False)
class H1Interpolant:
    """The moment interpolant of an H1 space, order and element set.

    Attributes:
        points: The moment points, ``(n, 2)`` in metres: the vertices, and
            the points of the rules on the edges and cells of the element set
            that carry degrees of freedom.
        matrix: :math:`P`, ``(ndof, n)``: the coefficients of the H1 space of
            the order from the scalar values at `points`.
        setup_time: Seconds spent building it.
    """

    points: np.ndarray
    matrix: sp.csr_array
    setup_time: float

    def __call__(self, values: np.ndarray) -> np.ndarray:
        """The coefficients of the field of ``values`` (``(n,)``) at `points`."""
        return self.matrix @ np.asarray(values).reshape(-1)

    def transposed(self, cotangent: np.ndarray) -> np.ndarray:
        r""":math:`P^\mathsf{T}y`: the cotangent of the values, ``(n,)``."""
        return self.matrix.T @ np.asarray(cotangent, complex)


def h1_interpolant(
    mesh: Mesh,
    support: tuple[str, ...],
    excluded: tuple[tuple[int, int], ...],
    order: int,
    *,
    elements: np.ndarray | None = None,
) -> H1Interpolant:
    r"""The `H1Interpolant` of a field's H1 space, from its layout alone.

    The degrees of freedom of the canonical interpolation are the vertex
    values, the moments on each edge against :math:`P_{p-2}(e)` and the moments
    in each cell against :math:`P_{p-3}(T)`, integrated with Gauss rules of
    order :math:`2p`. Edge coefficients come from the vertex values and the
    edge moments, cell coefficients last: a block-triangular local solve.
    The space is the one of a `gfem.Field` on ``support`` minus ``excluded``
    (`gfem._engine.fields.fe_space`), the numbering of a 2D driven solve on
    the same domain. Cached with the discretization, like the Nédélec
    interpolant (`gfem._engine.moments.field_interpolant`).

    Args:
        mesh: A 2D mesh.
        support: The areas of the field.
        excluded: The excluded area entities.
        order: The polynomial order :math:`p`, 1 or more.
        elements: One boolean per gfem area element: the elements whose
            entities get moment points (``None``: every element of the
            support).
    """
    built, space, _ = fe_space(mesh, support, excluded, "h1", order)
    names = mesh._region_names()  # noqa: SLF001
    wanted, out = set(support), set(excluded)
    domains = np.array(
        [names[tag] in wanted and (tag, e) not in out for tag, e in built.domains],
        bool,
    )
    if elements is None:
        mask_key = None
    else:
        mask = np.asarray(elements, bool)
        mask_key = (len(mask), hashlib.sha256(np.packbits(mask).tobytes()).hexdigest())
    disc = discretization(mesh, (), None)
    key = (("field", tuple(support), tuple(excluded)), "h1", order)
    return disc.space(
        (*key, "h1 interpolant", mask_key),
        lambda: _build(space, built, order, domains, elements),
    )


def _local_dofs(space: ngs.FESpace, built: EngineMesh, domains, elements):
    """The chosen elements: NGSolve vertices ``(n, 3)``, DOFs ``(n, n_local)``."""
    ngmesh = built.mesh.ngmesh
    table = ngmesh.Elements2D().NumPy()
    vertices = np.asarray(table["nodes"], np.int64)[:, :3] - 1
    chosen = domains[np.asarray(table["index"], np.int64) - 1]
    if elements is not None:
        chosen &= np.asarray(elements, bool)[built.cell_order]
    numbers = np.flatnonzero(chosen)
    dofs = np.array(
        [space.GetDofNrs(ngs.ElementId(ngs.VOL, int(i))) for i in numbers], np.int64
    ).reshape(len(numbers), -1)
    return numbers, vertices[numbers], dofs


def _local_edges(space: ngs.FESpace, number: int) -> list[tuple[int, int]]:
    """The local vertex pairs of a triangle's edges, in NGSolve's local edge order."""
    mesh = space.mesh
    element = mesh[ngs.ElementId(ngs.VOL, number)]
    vertices = [v.nr for v in element.vertices]
    pairs = []
    for e in element.edges:
        a, b = sorted(vertices.index(v.nr) for v in mesh[e].vertices)
        pairs.append((a, b))
    return pairs


def _build(
    space: ngs.FESpace,
    built: EngineMesh,
    order: int,
    domains: np.ndarray,
    elements: np.ndarray | None,
) -> H1Interpolant:
    """Build the `H1Interpolant` of ``space`` (H1, ``order``, straight triangles)."""
    start = time.perf_counter()
    p = order
    numbers, vertices, dofs = _local_dofs(space, built, domains, elements)
    if not len(numbers):
        return H1Interpolant(np.zeros((0, 2)), sp.csr_array((space.ndof, 0)), 0.0)
    edges = _local_edges(space, int(numbers[0]))
    n_edge = p - 1
    edge_dofs = [list(range(3 + k * n_edge, 3 + (k + 1) * n_edge)) for k in range(3)]
    cell_dofs = list(range(3 + 3 * n_edge, dofs.shape[1]))
    coordinates = np.array(built.mesh.ngmesh.Coordinates(), float)[:, :2]
    held = {
        "vertex": _first_holders(dofs[:, :3]),
        "edge": _first_holders(dofs[:, [d[0] for d in edge_dofs]])
        if n_edge
        else np.zeros((len(numbers), 3), bool),
    }
    direct = {s: _Parts() for s in ("vertex", "edge", "cell")}
    lower = {s: _Parts() for s in ("edge", "cell")}
    points: list[np.ndarray] = []
    n_points = 0
    # an orientation class: the relative order of the NGSolve vertex numbers,
    # which fixes the element's reference shapes
    codes = np.argsort(vertices, axis=1) @ np.array([9, 3, 1])
    for code in np.unique(codes):
        members = np.flatnonzero(codes == code)
        fe = space.GetFE(ngs.ElementId(ngs.VOL, int(numbers[members[0]])))
        x = coordinates[vertices[members]]  # (n, 3, 2)
        for stage, local_dofs, reference, weights, tests, low, mine in _entities(
            p, edges, edge_dofs, cell_dofs, held, members
        ):
            pick = np.flatnonzero(mine)
            if not len(pick):
                continue
            nq = len(reference)
            index = n_points + np.arange(len(pick) * nq).reshape(len(pick), nq)
            where = np.column_stack([reference, 1 - reference.sum(axis=1)])
            points.append(np.einsum("qi,nic->nqc", where, x[pick]).reshape(-1, 2))
            n_points += len(pick) * nq
            rows = dofs[members[pick]][:, local_dofs]
            if stage == "vertex":
                direct[stage].add(
                    rows[:, :, None], index[:, None, :], np.ones((len(pick), 1, 1))
                )
                continue
            shapes = np.array([np.array(fe.CalcShape(*r)) for r in reference])
            weighted = (weights[:, None] * tests).T  # (m, nq)
            solve = np.linalg.solve(weighted @ shapes[:, local_dofs], weighted)
            carried = solve @ shapes[:, low]
            shape = (len(pick), *solve.shape)
            direct[stage].add(
                rows[:, :, None], index[:, None, :], np.broadcast_to(solve, shape)
            )
            lower[stage].add(
                rows[:, :, None],
                dofs[members[pick]][:, None, low],
                np.broadcast_to(carried, (len(pick), *carried.shape)),
            )
    shape = (space.ndof, n_points)
    out = direct["vertex"].matrix(shape)
    for stage in ("edge", "cell"):
        out = (
            out
            + direct[stage].matrix(shape)
            - lower[stage].matrix((space.ndof, space.ndof)) @ out
        )
    scale = built.scale
    return H1Interpolant(
        np.concatenate(points) * scale if points else np.zeros((0, 2)),
        sp.csr_array(out),
        time.perf_counter() - start,
    )


def _entities(p, edges, edge_dofs, cell_dofs, held, members):  # noqa: PLR0917 - the local data of one class
    """The local entities of one orientation class, with their moment data.

    Yields ``(stage, own, reference points, weights, tests, lower, held)``:
    the entity's local DOFs, its rule's points on the reference triangle, the
    weights and the test polynomials at them, the local DOFs of the lower
    entities whose shapes it must correct, and which members compute it.
    """
    for k in range(3):
        yield (
            "vertex",
            [k],
            _REFERENCE[[k]],
            np.ones(1),
            np.ones((1, 1)),
            [],
            held["vertex"][members, k],
        )
    if p > 1:
        s, w = _rule(ngs.ET.SEGM, 2 * p, 1)
        tests = _monomials(s, p - 2)
        for k, (i, j) in enumerate(edges):
            reference = (1 - s) * _REFERENCE[i] + s * _REFERENCE[j]
            yield (
                "edge",
                edge_dofs[k],
                reference,
                w,
                tests,
                [i, j],
                held["edge"][members, k],
            )
    if cell_dofs:
        s, w = _rule(ngs.ET.TRIG, 2 * p, 2)
        low = list(range(3 + 3 * (p - 1)))
        yield (
            "cell",
            cell_dofs,
            s,
            w,
            _monomials(s, p - 3),
            low,
            np.ones(len(members), bool),
        )


# --- the scalar component of an incident field -------------------------------------


def _component(
    source: Incident,
    background: Background,
    points: np.ndarray,
    frequency: float,
    polarization: Polarization,
) -> np.ndarray:
    r"""The scalar a 2D solve reads of ``source`` at ``(n, 2)`` points, ``(n,)``.

    The points are taken at :math:`z = 0`. Ez reads :math:`E_z` and Hz reads
    :math:`H_z`, of the 3D field the source describes.
    """
    points = np.asarray(points, float)
    if isinstance(source, GaussianBeam):
        return _beam2d.scalar(source, background, points, frequency, polarization)
    padded = np.zeros((len(points), 3))
    padded[:, :2] = points
    if polarization == "Hz":
        return _incident.magnetic(source, background, padded, frequency)[:, 2]
    return _incident.values(source, background, padded, frequency)[:, 2]


def _electric(
    source: Incident, background: Background, points: np.ndarray, frequency: float
) -> np.ndarray:
    """The electric field of ``source`` at ``(n, 3)`` points (:math:`z = 0`), V/m.

    A `gfem.GaussianBeam` is the beam of the plane (`gfem._beam2d.fields`);
    any other source is read as in 3D.
    """
    if isinstance(source, GaussianBeam):
        return _beam2d.fields(source, background, points[:, :2], frequency)[0]
    return _incident.values(source, background, points, frequency)


def _magnetic(
    source: Incident, background: Background, points: np.ndarray, frequency: float
) -> np.ndarray:
    """The magnetic field of ``source`` at ``(n, 3)`` points, A/m (see `_electric`)."""
    if isinstance(source, GaussianBeam):
        return _beam2d.fields(source, background, points[:, :2], frequency)[1]
    return _incident.magnetic(source, background, points, frequency)


# --- columns -------------------------------------------------------------------------


class IncidentColumns2D(IncidentColumns):
    r"""The loads :math:`A_\mathrm{bg}(\Pi w)` of incident sources on a 2D model.

    The scalar counterpart of `IncidentColumns`: :math:`w` is the component
    the polarization solves (`_component`), :math:`\Pi` the H1 moment
    interpolant (`h1_interpolant`) on the kept field's own space, and every
    degree of freedom keeps the total field (a 2D model has no perfectly
    matched layer). The transposed load, the port waves and the load itself
    are those of `IncidentColumns`: they read the operator's pieces, its
    corrections and the layout only.
    """

    def __init__(
        self,
        model: Model,
        system: SystemOperator,
        sources: Sequence[Incident],
        *,
        order: int,
        polarization: Polarization,
        layout: Any,
    ) -> None:
        """Prepare the loads (`check_contact_2d` has run on the model).

        ``layout`` is the kept fields' layout (`gfem._engine.probe.Layout`),
        whose space the interpolant is built on.
        """
        from gfem._engine.driven2d import driven2d_operator

        background = model.background
        assert background is not None  # noqa: S101 - checked at the rule
        self.sources = tuple(sources)
        self.background = background
        self.model = model
        self.polarization = polarization
        self.interpolant = h1_interpolant(
            model.mesh, layout.support, layout.excluded, order
        )
        op = system.operator
        self.layout = ONE_PROCESS if op.layout is None else op.layout
        bg_model = background_model(model, background)
        bg = driven2d_operator(bg_model, order, polarization)
        if bg.space is not op.space:  # pragma: no cover - same key by construction
            raise RuntimeError("The background operator is not on the solve space.")
        if self.interpolant.matrix.shape[0] != op.space.ndof:  # pragma: no cover
            raise RuntimeError("The interpolant is not on the solve space.")
        self.bg_model, self.bg = bg_model, bg
        robin = [p for c in system.surfaces for p in _robin(c)]
        self.operator = dataclasses.replace(bg, pieces=[*bg.pieces, *robin], fixed=None)
        self.system = system
        self.free = free_mask(op.space.FreeDofs(), op.space.ndof)
        # a 2D model has no periodic pairs: the loads stay on the solve space
        self.expansion = None
        self._last: tuple[float, np.ndarray] | None = None

    def _values(self, source: Incident, points: np.ndarray, f: float) -> np.ndarray:
        """The scalar field of ``source`` at the ``(n, 2)`` moment points, ``(n,)``."""
        return _component(source, self.background, points, f, self.polarization)


def incident_coefficients_2d(field: Field, part: IncidentPart) -> np.ndarray:
    r""":math:`\Pi w` on a 2D ``field``'s space and rows.

    The H1 moment interpolant of the part's source at the field's frequency,
    on the field's own support, for the component the field's quantity names
    (``"Ez"`` or ``"Hz"``).
    """
    interpolant = h1_interpolant(
        field.mesh,
        field.support,
        field._excluded,  # noqa: SLF001
        field.order,
    )
    f = float(np.real(np.asarray(field.omega))) / (2 * math.pi)
    solved: Polarization = "Hz" if field.quantity == "Hz" else "Ez"
    return interpolant(
        _component(part.source, part.background, interpolant.points, f, solved)
    )


# --- checks --------------------------------------------------------------------------


def _label(source: Incident) -> str:
    return f"{type(source).__name__} {source.name!r}"


def check_incident_model_2d(model: Model, sources: Sequence[Incident]) -> None:
    """The refusals the 2D model's topology alone shows, before any assembly.

    Raises:
        ValueError: The model has no `gfem.Absorbing` line.
        NotImplementedError: A layered background or a ground plane, a model
            with symmetry planes, or a source the background does not allow
            (`gfem._incident.check_solvable`).
    """
    if not sources:
        return
    background = model.background
    if background is None:  # pragma: no cover - refused at solve
        raise ValueError("An incident field needs Model(background=...).")
    if layered(background):
        raise NotImplementedError(
            "A layered background on a 2D model: its planes are normal to z, the "
            "axis a 2D model is uniform along. Give one Material; layered 2D "
            "backgrounds are not in this version."
        )
    for source in sources:
        _incident.check_solvable(source, background)
    if model.symmetry_planes:
        raise NotImplementedError(
            "An incident field on a 2D model with symmetry planes is not available "
            "in this version. Solve the whole model."
        )
    if not any(isinstance(b, Absorbing) for b in model.boundaries):
        raise ValueError(
            f"The {_label(sources[0])} needs a radiating truncation: the 2D model "
            "has no Absorbing line. A closed model takes line sources only."
        )


_ABSORBING_REMEDY = (
    "Keep scatterers off absorbing lines under an incident field, or move the "
    "scatterer or the beam."
)
_PORT_REMEDY = (
    "Ports read the scattered field and must lie outside the incident field. "
    "Move the port or the beam; for a receiving antenna, drive the port and "
    "use the far field (reciprocity)."
)
_WALL_REMEDY = (
    "With an incident field an exterior wall must be a symmetry plane of the "
    "incident field; put an Absorbing line there."
)

#: The local nodes of the three edges of a triangle.
_EDGE_NODES = np.array([[1, 2], [0, 2], [0, 1]])


@dataclasses.dataclass(frozen=True, eq=False)
class _Edges:
    """Every edge of the solve domain's triangles, once.

    Attributes:
        nodes: ``(n, 2)`` node numbers.
        owner: ``(n,)`` an active triangle on the edge.
        boundary: Whether exactly one active triangle holds it.
        hull: Whether exactly one triangle of the whole mesh holds it.
        surfaces: Per edge, the names of the mesh lines holding it.
    """

    nodes: np.ndarray
    owner: np.ndarray
    boundary: np.ndarray
    hull: np.ndarray
    surfaces: list[tuple[str, ...]]

    @classmethod
    def of(cls, model: Model) -> _Edges:
        mesh = model.mesh
        active = model._domain.active  # noqa: SLF001
        n = len(mesh.imported_nodes)
        tris = np.asarray(mesh.volume_elements)
        local = np.sort(tris[:, _EDGE_NODES].reshape(-1, 2), axis=1).astype(np.int64)
        keys = local[:, 0] * n + local[:, 1]
        cell = np.repeat(np.arange(len(tris)), 3)
        unique, inverse, counts = np.unique(
            keys, return_inverse=True, return_counts=True
        )
        on = active[cell]
        held = np.bincount(inverse[on], minlength=len(unique))
        owner = np.full(len(unique), -1)
        owner[inverse[on]] = cell[on]
        names = mesh._region_names(surfaces=True)  # noqa: SLF001
        lines = np.sort(np.asarray(mesh.surface_elements), axis=1).astype(np.int64)
        by_key: dict[int, list[str]] = {}
        for key, tag in zip(
            lines[:, 0] * n + lines[:, 1],
            mesh._topology.surface_tags,  # noqa: SLF001
            strict=True,
        ):
            by_key.setdefault(int(key), []).append(names[int(tag)])
        keep = held > 0
        return cls(
            nodes=np.stack([unique // n, unique % n], axis=1)[keep],
            owner=owner[keep],
            boundary=(held == 1)[keep],
            hull=(counts == 1)[keep],
            surfaces=[tuple(by_key.get(int(k), ())) for k in unique[keep]],
        )


def _edge_points(nodes: np.ndarray, edges: np.ndarray) -> np.ndarray:
    """Vertices and midpoint of each edge, padded to :math:`z = 0`: ``(n, 3, 3)``."""
    x = nodes[edges]  # (n, 2, 2)
    pts = np.concatenate([x, x.mean(axis=1, keepdims=True)], axis=1)
    return np.concatenate([pts, np.zeros((*pts.shape[:2], 1))], axis=2)


def _edge_normals(nodes: np.ndarray, edges: np.ndarray) -> np.ndarray:
    """Unit in-plane normals of each edge, ``(n, 3)``."""
    x = nodes[edges]
    t = x[:, 1] - x[:, 0]
    n = np.stack([t[:, 1], -t[:, 0], np.zeros(len(t))], axis=1)
    return n / np.linalg.norm(n, axis=1, keepdims=True)


def _line_checks(model: Model, background: Background) -> list[_Check]:
    """Every line where the incident field must be negligible, or hold a wall."""
    mesh = model.mesh
    nodes = np.asarray(
        mesh.imported_nodes if is_traced(mesh.nodes) else mesh.nodes, float
    )
    edges = _Edges.of(model)
    scatterer = scatterer_elements(model, background)
    kinds: dict[str, str] = {}
    for b in (*model.boundaries, *model.ports):
        for s in surfaces_of(b):
            kinds.setdefault(s, type(b).__name__)
    in_scatterer = scatterer[np.maximum(edges.owner, 0)] & (edges.owner >= 0)
    out: list[_Check] = []

    def add(what: str, remedy: str, rows: np.ndarray, **kw: Any) -> None:
        if rows.any():
            out.append(
                _Check(what, remedy, _edge_points(nodes, edges.nodes[rows]), **kw)
            )

    names = sorted({s for held in edges.surfaces for s in held})
    for surface in names:
        rows = np.array([surface in held for held in edges.surfaces], bool)
        kind = kinds.get(surface)
        if kind == "Absorbing":
            add(
                f"reaches a scatterer on the absorbing line {surface!r}: |E_inc| there",
                _ABSORBING_REMEDY,
                rows & in_scatterer,
            )
        elif kind == "WavePort":
            add(
                f"reaches wave port line {surface!r}: |E_inc| on the port line",
                _PORT_REMEDY,
                rows,
            )
        # the walls: the lines of the domain's boundary
        rows = rows & edges.boundary
        if kind == "PEC":
            rows = rows & edges.hull  # a conductor's shell is in the scatterer
            add(
                f"does not satisfy the PEC line {surface!r}: |n x E_inc|",
                _WALL_REMEDY,
                rows,
                normals=_edge_normals(nodes, edges.nodes[rows]) if rows.any() else None,
            )
        elif kind in (None, "PMC"):
            where = (
                f"the PMC line {surface!r}"
                if kind == "PMC"
                else f"the exterior line {surface!r} (PMC by default)"
            )
            add(
                f"does not satisfy {where}: eta |n x H_inc|",
                _WALL_REMEDY,
                rows,
                normals=_edge_normals(nodes, edges.nodes[rows]) if rows.any() else None,
                magnetic=True,
            )
    named = np.array([bool(held) for held in edges.surfaces], bool)
    rows = edges.boundary & ~named
    add(
        "does not satisfy an unnamed exterior line (PMC by default): eta |n x H_inc|",
        _WALL_REMEDY,
        rows,
        normals=_edge_normals(nodes, edges.nodes[rows]) if rows.any() else None,
        magnetic=True,
    )
    return out


def check_contact_2d(
    model: Model, sources: Sequence[Incident], frequencies: Sequence[float]
) -> None:
    r"""Raise where an incident field is not negligible on a 2D model.

    The lines of the 3D rules: an absorbing line a scatterer touches, a wave
    port line, and the exterior walls (a PEC line holds :math:`|n \times E|`,
    a PMC or default one :math:`\eta|n \times H|`), each relative to the
    field's peak over the physical vertices, below `CONTACT`.

    Raises:
        ValueError: Naming the line, the measured ratio and the remedy; a
            `gfem.GaussianBeam` too tight to normalize at one of
            ``frequencies``.
    """
    background = model.background
    if not sources or background is None:
        return
    for source in sources:
        if isinstance(source, GaussianBeam):
            continue  # a 2D beam has no waist floor (its power does not cancel)
        for f in frequencies:
            _incident.check_frequency(source, background, f)
    checks = _line_checks(model, background)
    if not checks:
        return
    mesh = model.mesh
    active = model._domain.active  # noqa: SLF001
    nodes = np.asarray(
        mesh.imported_nodes if is_traced(mesh.nodes) else mesh.nodes, float
    )
    used = np.unique(np.asarray(mesh.volume_elements)[active])
    peak_points = np.zeros((len(used), 3))
    peak_points[:, :2] = nodes[used]
    for source in sources:
        for f in frequencies:
            peak = np.abs(_electric(source, background, peak_points, f)).max()
            if peak == 0:
                continue
            for check in checks:
                ratio = (
                    _ratio(
                        check,
                        source,
                        background,
                        f,
                        electric=_electric,
                        magnetic=_magnetic,
                    )
                    / peak
                )
                if ratio > CONTACT:
                    raise ValueError(
                        f"The {_label(source)} {check.what} is {ratio:.1e} of its "
                        f"peak in the physical region, above {CONTACT:.0e}. "
                        f"{check.remedy}"
                    )


def check_components_2d(
    sources: Sequence[Incident],
    background: Background,
    polarization: Polarization,
    frequency: float,
    points: np.ndarray,
) -> None:
    r"""Raise when an `gfem.IncidentField` has the other polarization's component.

    Read at ``points`` (``(n, 2)``, the moment points) at ``frequency``: Ez
    needs :math:`\max|E_{x,y}| \le` `CONTACT` :math:`\max|E|`, Hz needs
    :math:`\max|E_z| \le` `CONTACT` :math:`\max|E|`.

    Raises:
        ValueError: The field has the other polarization's electric field.
    """
    padded = np.zeros((len(points), 3))
    padded[:, :2] = points
    for source in sources:
        if not isinstance(source, IncidentField):
            continue
        e = np.abs(_incident.values(source, background, padded, frequency))
        peak = e.max()
        if peak == 0:
            continue
        if polarization == "Ez":
            ratio = float(e[:, :2].max() / peak)
            if ratio > CONTACT:
                raise ValueError(
                    f"The IncidentField {source.name!r} has an in-plane electric "
                    f"field, {ratio:.1e} of its peak, above {CONTACT:.0e}: a 2D "
                    "model that solves Ez reads E_z only. Return a field along z, "
                    "or solve its magnetic part with Driven(polarization='Hz')."
                )
        else:
            ratio = float(e[:, 2].max() / peak)
            if ratio > CONTACT:
                raise ValueError(
                    f"The IncidentField {source.name!r} has an electric field along "
                    f"z, {ratio:.1e} of its peak, above {CONTACT:.0e}: a 2D model "
                    "that solves Hz reads H_z, which an in-plane E gives. Return a "
                    "field in the plane, or solve it with Driven(polarization='Ez')."
                )
