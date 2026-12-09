r"""The sector split of a model with symmetry planes declared ``wall="both"``.

A split plane picks no parity. The device is symmetric, so every field is the
sum of its parts of each parity, :math:`E = \sum_s E_s`, and the part of
sector :math:`s` solves on the meshed side with its own wall on every split
plane (PMC for the even part, PEC for the odd one) under the part
:math:`P_s J` of the drive, with the parity projector

.. math::

    P_s = \prod_i \frac{1 + \chi_{s,i}\, g_i}{2}

over the split planes :math:`i`, :math:`g_i` the reflection through plane
:math:`i` and :math:`\chi_{s,i} = \pm 1` the sector's character (+1 for PMC,
-1 for PEC). This module builds the sector models (`_sector`), projects the
sources (`project_sources`) and solves and adds the sectors (`solve_split`);
every sector is an ordinary solve of a model whose planes all have a wall, so
the engines and the readers never see a split plane.

Only the planes of ``Model.symmetry_planes`` with ``wall="both"`` split; the
fixed planes keep their wall in every sector. The characters are tuples of
:math:`\pm 1` over the split planes in axis order, and the sectors run in
binary order with the first split plane most significant and PMC before PEC.
"""

from __future__ import annotations

import copy
import dataclasses
import itertools
import weakref
from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

import jax.numpy as jnp
import numpy as np

from gfem import _symmetry
from gfem._boundaries import LumpedPort, WavePort
from gfem._checks import is_traced
from gfem._symmetry import is_split

if TYPE_CHECKING:
    from gfem._solve_cache import SolveCache
    from gfem.model import Model
    from gfem.options import SolverOptions
    from gfem.results import DrivenResult

#: A sector's character: :math:`+1` (PMC) or :math:`-1` (PEC) per split plane.
type Chi = tuple[int, ...]

_AXES = "xyz"

#: The sector models of a split model, by character and Robin leads: built once
#: so that the operator and layout caches, which key on the model's parts, hit
#: across the solve and the readers. Weak on the split model, so a sector lives
#: as long as it does; a sector holds no reference back to its split model.
_SECTORS: weakref.WeakKeyDictionary[Any, dict[tuple, Any]] = weakref.WeakKeyDictionary()


# --- characters and sector models ----------------------------------------------


def split_planes(model: Model) -> tuple[_symmetry.SymmetryPlane, ...]:
    """The split planes of ``model`` (``wall="both"``), in axis order."""
    return tuple(p for p in model.symmetry_planes if is_split(p))


def is_split_model(model: Model) -> bool:
    """Whether ``model`` has a split plane, that is, goes through `solve_split`."""
    return any(is_split(p) for p in model.symmetry_planes)


def sectors(model: Model) -> tuple[Chi, ...]:
    """The characters of the sectors of ``model``, in sector order.

    Binary order over the split planes sorted by axis, the first most
    significant and PMC (+1) before PEC (-1): for two planes
    ``(+1, +1), (+1, -1), (-1, +1), (-1, -1)``. A model without a split plane
    has one sector, the empty character.
    """
    return tuple(itertools.product((1, -1), repeat=len(split_planes(model))))


def _sector(
    model: Model,
    chi: Chi,
    *,
    robin_leads: tuple = (),
    ports: Sequence[Any] | None = None,
) -> Model:
    """The model of sector ``chi``: the split planes made walls, nothing else changed.

    A copy built like ``Model.tree_unflatten`` does, not ``Model.replace``,
    which would run the build checks again (some refuse in the other sector,
    and some read traced values). It keeps the mesh, the solve domains, the
    layers and the materials by identity, so the plane layout and the
    operator caches hit, and changes the planes (each split one gets the wall
    of its character), the walls derived for them, the ports when ``ports`` is
    given, and two private records: the planes as declared and ``robin_leads``.

    Memoized per ``(model, chi, robin_leads, ports)``, the ports by name and
    mode: a sector's ports are the split model's, with the sector's ranks.

    Args:
        model: A model with split planes.
        chi: The character, one sign per split plane (`sectors`).
        robin_leads: The wave-port Robin leads borrowed from other sectors.
        ports: The ports of the sector (the split model's, filtered and
            re-ranked: `PortPlan.ports`); ``None`` keeps all of them.

    Raises:
        ValueError: ``chi`` does not give one sign per split plane.
    """
    count = len(split_planes(model))
    if len(chi) != count or any(c not in (1, -1) for c in chi):
        raise ValueError(
            f"a character is one sign, +1 (PMC) or -1 (PEC), per split plane: "
            f"this model has {count}, got {chi!r}."
        )
    memo = _SECTORS.setdefault(model, {})
    held = (
        None
        if ports is None
        else tuple((p.name, getattr(p, "mode", None)) for p in ports)
    )
    key = (tuple(chi), robin_leads, held)
    found = memo.get(key)
    if found is None:
        found = memo[key] = _build(model, tuple(chi), robin_leads, ports)
    return found


def sibling(sector: Model, chi: Chi) -> Model:
    """The model of sector ``chi`` of the split model that ``sector`` belongs to.

    Built from the sector model itself (a sector keeps the declared planes,
    and no reference back to its split model), with the same mesh, ports and
    materials: only the walls on the split planes differ. A borrowing
    sector's ghost lead sweeps its port section on it. Its Robin leads are
    empty, and it is memoized per ``(sector, chi)`` like `_sector`.

    Args:
        sector: A sector model (`_sector`).
        chi: The character of the sector wanted.

    Raises:
        ValueError: ``sector`` is not a sector model, or ``chi`` does not give
            one sign per split plane.
    """
    if not sector._split:  # noqa: SLF001
        raise ValueError(
            "a sibling sector needs a sector model (one with split planes)."
        )
    count = sum(1 for p in sector._split if is_split(p))  # noqa: SLF001
    if len(chi) != count or any(c not in (1, -1) for c in chi):
        raise ValueError(
            f"a character is one sign, +1 (PMC) or -1 (PEC), per split plane: "
            f"this model has {count}, got {chi!r}."
        )
    memo = _SECTORS.setdefault(sector, {})
    key = ("sibling", tuple(chi))
    found = memo.get(key)
    if found is None:
        found = memo[key] = _build(sector, tuple(chi), ())
    return found


def _build(
    model: Model,
    chi: Chi,
    robin_leads: tuple,
    ports: Sequence[Any] | None = None,
) -> Model:
    from gfem.model import Model

    signs = iter(chi)
    # a sector model keeps the planes as declared, a split model has them
    declared = model._split or model.symmetry_planes  # noqa: SLF001
    planes = tuple(
        dataclasses.replace(p, wall="PMC" if next(signs) > 0 else "PEC")
        if is_split(p)
        else p
        for p in declared
    )
    user = model._user_boundaries  # noqa: SLF001
    walls = _symmetry.derive_walls(model.mesh, planes, user, model.ports)
    new = object.__new__(Model)
    new.__dict__.update(model.__dict__)
    set_ = object.__setattr__
    set_(new, "symmetry_planes", planes)
    set_(new, "boundaries", (*user, *walls))
    set_(new, "_derived_walls", tuple(w.surface for w in walls))
    set_(new, "_split", declared)
    set_(new, "_robin_leads", robin_leads)
    if ports is not None:
        set_(new, "ports", tuple(ports))
    return new


# --- sources -------------------------------------------------------------------


def _in_plane(point: Any, plane: _symmetry.SymmetryPlane, tol: float) -> bool:
    return abs(float(point[_AXES.index(plane.axis)]) - plane.position) <= tol


def _far_side(
    model: Model, source: Any, points: np.ndarray, planes: Sequence[Any]
) -> None:
    """Refuse a source with a point beyond a split plane, with the mirror remedy.

    Raises:
        ValueError: A point lies on the far side of a split plane, farther
            from it than its ``tol``.
    """
    for plane, info in planes:
        k = _AXES.index(plane.axis)
        if (info.sigma * (points[:, k] - plane.position) < -info.tol).any():
            raise ValueError(
                f"{type(source).__name__} {source.name!r} lies outside the mesh: "
                f"it is beyond {_symmetry.describe(plane, model.mesh)}, on the "
                "side the mesh does not hold. The device is symmetric: place the "
                "source's mirror image on the meshed side."
            )


def _scaled(source: Any, factor: float) -> Any:
    """A copy of a current ``source`` with its amplitude times ``factor``.

    The amplitude leaves are scaled where they are, so a traced current stays
    traced and differentiates through the factor.
    """
    names = (
        ("current_re", "current_im")
        if hasattr(source, "current_re")
        else (
            "density_re",
            "density_im",
        )
    )
    out = copy.copy(source)
    for name in names:
        leaf = getattr(source, name)
        value = factor * leaf
        object.__setattr__(
            out, name, value if is_traced(value) else _readonly(np.asarray(value))
        )
    return out


def _readonly(a: np.ndarray) -> np.ndarray:
    from gfem._pytree import readonly

    return readonly(a)


def _project_dipole(
    source: Any, planes: Sequence[Any], chi: Chi, magnetic: bool
) -> Any | None:
    """A dipole's moment projected on sector ``chi``; ``None`` where it is zero."""
    position = np.asarray(source.position, float)
    moment = np.asarray(source.moment, complex)
    kept = moment.copy()
    share = 1.0
    for (plane, info), c in zip(planes, chi, strict=True):
        k = _AXES.index(plane.axis)
        if not _in_plane(position, plane, info.tol):
            share *= 0.5  # the other half is the image
            continue
        # the electric moment keeps its normal part under a PEC wall and its
        # tangential part under a PMC wall; the magnetic moment the opposite
        keeps_normal = (c < 0) != magnetic
        if keeps_normal:
            rest = np.zeros(3, complex)
            rest[k] = kept[k]
            kept = rest
        else:
            kept[k] = 0.0
    kept = share * kept
    if np.linalg.norm(kept) <= _symmetry.COMPONENT_TOL * np.linalg.norm(moment):
        return None
    return dataclasses.replace(source, moment=tuple(complex(v) for v in kept))


def _project_current(
    source: Any, model: Model, planes: Sequence[Any], chi: Chi
) -> Any | None:
    """A current's share in sector ``chi``; ``None`` where it is zero."""
    corner, flat = _symmetry.current_geometry(source)
    factor = 1.0
    for (plane, info), c in zip(planes, chi, strict=True):
        if not _symmetry.current_in_plane(corner, flat, plane, info):
            factor *= 0.5  # off the plane, or touching it: half, and its image
            continue
        if flat is not None:
            raise NotImplementedError(
                f"SurfaceCurrent {source.name!r} lies in "
                f"{_symmetry.describe(plane, model.mesh)}: a surface current in "
                "a split symmetry plane is not supported in this gfem version. "
                "Move it off the plane, or solve the full model "
                "(model.replace(symmetry_planes=()))."
            )
        if c < 0:
            return None  # a PEC wall shorts a line lying in it
    return source if factor == 1.0 else _scaled(source, factor)


def _points(source: Any) -> np.ndarray:
    """The points a source's location is read from, ``(n, 3)``, in m."""
    corner, flat = _symmetry.current_geometry(source)
    if flat is None:
        return corner
    a, b = (np.asarray(v, float) for v in source.sides)
    return corner + np.stack([np.zeros(3), a, b, a + b])


def check_sources(model: Model, sources: Sequence[Any]) -> None:
    """Refuse the sources a split cannot project, before any sector is solved.

    Raises:
        ValueError: A point source lies beyond a split plane.
        NotImplementedError: An incident field, a `PolarizationSource`, a
            surface current in a split plane, or a current with traced
            positions.
    """
    from gfem._sources import CURRENTS, DIPOLES, INCIDENT, POLARIZATION

    planes = _symmetry.split_infos(model)
    for source in sources:
        if isinstance(source, INCIDENT):
            raise NotImplementedError(
                f"The {type(source).__name__} {source.name!r}: an incident field "
                "on a split symmetry plane is not supported in this gfem version: "
                "declare the wall the field satisfies on the plane, or solve "
                "without the plane."
            )
        if isinstance(source, POLARIZATION):
            _symmetry.check_source(source, model)  # refused, as under fixed planes
        if isinstance(source, DIPOLES):
            _far_side(model, source, np.asarray(source.position, float)[None], planes)
        elif isinstance(source, CURRENTS):
            try:
                points = _points(source)
            except TypeError:
                raise NotImplementedError(
                    f"{type(source).__name__} {source.name!r} has positions "
                    "staged by jax.jit or jax.vmap: whether it "
                    "lies in a split symmetry plane cannot be read from them. "
                    "Pass concrete positions (the current may be traced)."
                ) from None
            _far_side(model, source, points, planes)


def project_sources(model: Model, sources: Sequence[Any], chi: Chi) -> tuple[Any, ...]:
    r"""The part :math:`P_s J` of ``sources`` that sector ``chi`` carries.

    Per source and per split plane, multiplied over the planes:

    - a point dipole in the plane keeps the moment its sector's wall lets
      through (the electric one the tangential part in a PMC sector and the
      normal part in a PEC one, the magnetic one the opposite) at weight 1;
    - a line current lying in the plane is loaded as it is in a PMC sector and
      dropped in a PEC one;
    - anything off the plane, or touching it, is scaled by :math:`1/2`: the
      sector's load of ``J`` at :math:`x` already is
      :math:`J + \chi\,gJ`, which is twice :math:`P_s J` for that plane.

    A source whose projection is zero is left out. The amplitudes are scaled
    where they are held, so traced ones stay traced. ``check_sources`` has
    already refused what cannot be projected.
    """
    from gfem._sources import CURRENTS, DIPOLES

    planes = _symmetry.split_infos(model)
    out = []
    for source in sources:
        if isinstance(source, DIPOLES):
            magnetic = type(source).__name__ == "MagneticDipole"
            kept = _project_dipole(source, planes, chi, magnetic)
        elif isinstance(source, CURRENTS):
            kept = _project_current(source, model, planes, chi)
        else:  # pragma: no cover - check_sources refuses the rest
            kept = source
        if kept is not None:
            out.append(kept)
    return tuple(out)


# --- wave-port ranks -----------------------------------------------------------


def merge_modes(
    lists: Sequence[tuple[Any, int]],
    count: int,
    *,
    shift: float,
    surface: str = "",
) -> tuple[tuple[int, int], ...]:
    r"""The full port's mode ranks from each sector's candidates.

    Every sector lists its candidates of the first exact port mode solve in its
    own rank order (`gfem._sweep.port_mode.lowest_modes`). The full port ranks
    all of them by the key of one sweep: the propagating ones by descending
    :math:`\mathrm{Re}\,1/(\lambda - \sigma)`, then the evanescent ones by
    ascending :math:`\mathrm{Re}\,\lambda`. Modes of different sectors whose
    propagation constants agree to the degeneracy tolerance of the port mode
    sweep have no order by value (their parity is the only difference): they
    are ranked in sector order, PMC first.

    Args:
        lists: Per sector, in sector order, the candidates'
            :math:`\lambda = \gamma^2` (best rank first) and how many of them
            propagate.
        count: How many full ranks are wanted.
        shift: The rank key's shift :math:`\sigma`, below every
            :math:`\lambda`.
        surface: The port surface, named in errors.

    Returns:
        ``(sector, rank)`` of full ranks ``1..count``: the index of the sector
        in ``lists`` and the mode's rank in that sector (from 1).

    Raises:
        PortModeError: Fewer than ``count`` candidates in all, or two
            candidates of one sector with the same propagation constant among
            the ranks wanted.
    """
    from gfem._sweep.port_mode import _DEGENERATE, _DEGENERATE_REMEDY
    from gfem.errors import PortModeError

    entries = []
    for sector, (lam, n_propagating) in enumerate(lists):
        for i, value in enumerate(np.asarray(lam, complex)):
            propagating = i < n_propagating
            key = -(1 / (value - shift)).real if propagating else value.real
            beta = np.sqrt(-value + 0j)
            entries.append((not propagating, float(key), sector, i + 1, beta))
    entries.sort(key=lambda e: e[:4])
    if len(entries) < count:
        raise PortModeError(
            f"surface {surface!r} has {len(entries)} modes at the lowest "
            f"frequency, fewer than the {count} ranks its wave ports request."
        )
    ordered: list[tuple[bool, float, int, int, Any]] = []
    run: list[Any] = []

    def flush() -> None:
        run.sort(key=lambda e: (e[2], e[3]))
        ordered.extend(run)
        run.clear()

    for entry in entries:
        if run and (
            entry[0] != run[-1][0]
            or abs(entry[4] - run[-1][4]) > _DEGENERATE * abs(run[-1][4])
        ):
            flush()
        run.append(entry)
    flush()
    # a run is contiguous, so a same-sector pair in one is two neighbours
    # in a row of equal propagation constants
    start = 0
    while start < len(entries):
        stop = start + 1
        while stop < len(entries) and abs(entries[stop][4] - entries[stop - 1][4]) <= (
            _DEGENERATE * abs(entries[stop - 1][4])
        ):
            stop += 1
        sectors_in_run = [e[2] for e in entries[start:stop]]
        if start < count and len(set(sectors_in_run)) < len(sectors_in_run):
            raise PortModeError(
                f"surface {surface!r}: two modes of one parity sector have the "
                "same propagation constant at the lowest frequency, so their "
                "fields are not defined. " + _DEGENERATE_REMEDY
            )
        start = stop
    return tuple((e[2], e[3]) for e in ordered[:count])


@dataclasses.dataclass(frozen=True)
class PortPlan:
    """Where each wave port of a split model lives, and what its sectors hold.

    Attributes:
        home: Per port name, ``(character, rank)``: the sector that carries the
            port's mode and the mode's rank among that sector's modes.
        ports: Per character, the sector's wave ports (the split model's, in
            its order, with the sector's ranks).
        leads: Per character, the Robin leads the sector borrows from other
            sectors (`Model._robin_leads`).
    """

    home: dict[str, tuple[Chi, int]]
    ports: dict[Chi, tuple[Any, ...]]
    leads: dict[Chi, tuple]


def plan_ports(model: Model, problem: Any, *, options: SolverOptions) -> PortPlan:
    """Rank the modes of every wave port surface of a split model over its sectors.

    Per surface, each sector solves the port mode problem once at the lowest
    frequency of the sweep, the candidates are merged into the full port's ranks
    (`merge_modes`), and each wave port goes to the sector and sector rank of
    its full rank. The surface's lead (its lowest mode) is the Robin lead that
    every sector not holding it borrows.

    Args:
        model: The split model, its ports at full ranks.
        problem: The `Driven` problem: its frequencies and polarization.
        options: The solver options (element order of the port mode problem).

    Raises:
        NotImplementedError: A traced frequency.
        PortModeError: As `merge_modes`.
    """
    from gfem import _pml
    from gfem._boundaries import lead_port, wave_port_surfaces
    from gfem._engine.line_mode import mode_space
    from gfem._port_section import port_section
    from gfem._sweep.port_mode import lowest_modes

    if is_traced(problem.frequency):
        raise NotImplementedError(
            "wave ports on a model with a split symmetry plane under a "
            "frequency staged by jax.jit or jax.vmap: the ranks of the ports' "
            "modes are read from the lowest frequency. Pass concrete "
            "frequencies, or solve one sector (declare the plane's wall)."
        )
    grid = tuple(float(f) for f in np.asarray(problem.frequency, float).ravel())
    order = sectors(model)
    models = {chi: _sector(model, chi) for chi in order}
    home: dict[str, tuple[Chi, int]] = {}
    lead_of: dict[str, tuple[Chi, Any]] = {}
    for surface, group in wave_port_surfaces(model.ports).items():
        wanted = max(p.mode for p in group)
        lists = []
        shifts = []
        for chi in order:
            sector = models[chi]
            section = port_section(sector, lead_port(group), _pml.stretch(sector, grid))
            space = mode_space(section, options.order, problem.polarization)
            lam, n_propagating, shift = lowest_modes(
                space, min(grid), wanted, ports=list(group)
            )
            lists.append((lam, n_propagating))
            shifts.append(shift)
        merged = merge_modes(lists, wanted, shift=shifts[0], surface=surface)
        for port in group:
            sector, rank = merged[port.mode - 1]
            home[port.name] = (order[sector], rank)
        lead = lead_port(group)
        chi, rank = home[lead.name]
        lead_of[surface] = (chi, dataclasses.replace(lead, mode=rank))
    # a cut lumped port is excited in the one sector whose parity keeps its
    # voltage; the other sectors keep its sheet, passive
    for port in model.ports:
        if isinstance(port, LumpedPort):
            home[port.name] = (_symmetry.lumped_character(model, port), 0)
    ports: dict[Chi, tuple[Any, ...]] = {
        chi: tuple(
            p
            if isinstance(p, LumpedPort)
            else dataclasses.replace(p, mode=home[p.name][1])
            for p in model.ports
            if isinstance(p, LumpedPort) or home[p.name][0] == chi
        )
        for chi in order
    }
    leads = {
        chi: tuple(
            (surface, lead, lead_chi)
            for surface, (lead_chi, lead) in lead_of.items()
            if lead_chi != chi
        )
        for chi in order
    }
    return PortPlan(home, ports, leads)


# --- the solve -----------------------------------------------------------------


def _planned(
    model: Model, problem: Any, options: SolverOptions, comm: Any
) -> tuple[PortPlan | None, tuple[str, ...]]:
    """The port plan and the full excited list; ``(None, ())`` without ports.

    Validates ``excite`` against the full port list and warns the skipped
    modes once, on the full ranks (the sectors have ranks of their own).
    """
    if not model.ports:
        return None, ()
    _symmetry.check_split_ports(model)
    names = model.port_names
    excited = names if problem.excite is None else tuple(problem.excite)
    for name in excited:
        if name not in names:
            raise ValueError(
                f"Driven.excite names port {name!r}, but the model's ports are "
                f"{', '.join(map(repr, names))}."
            )
    plan = plan_ports(model, problem, options=options)
    from gfem._engine.driven import _check_skipped_port_modes

    _check_skipped_port_modes(model, stacklevel=5, comm=comm)
    return plan, excited


def _loads(
    model: Model, problem: Any, plan: PortPlan | None, excited: tuple[str, ...]
) -> list[tuple[Chi, tuple[Any, ...], tuple[str, ...] | None]]:
    """The sectors to solve: ``(character, sources, excited ports)``.

    A sector with nothing to excite, no source and no port is left out. One
    that holds ports and has nothing to excite is solved with its first port
    fed, only to read its ports' reference impedance and mode: that column
    is not in S. If none is left, the first sector stands in, so that the
    solve raises what it raises for a problem with nothing to solve.
    """
    solved: list[tuple[Chi, tuple[Any, ...], tuple[str, ...] | None]] = []
    for chi in sectors(model):
        sources = project_sources(model, problem.sources, chi)
        if plan is None:
            if sources:
                solved.append((chi, sources, None))
            continue
        mine = tuple(n for n in excited if plan.home[n][0] == chi)
        if sources or mine:
            solved.append((chi, sources, mine))
        else:
            own = [p for p in plan.ports[chi] if plan.home[p.name][0] == chi]
            if own:
                # nothing to feed, but the sector's ports still owe their
                # reference impedance and mode: one column of its own, never
                # read as S (a passive sheet owes nothing: the sector is left
                # out when it holds no port of its own)
                solved.append((chi, sources, (own[0].name,)))
    if not solved:
        solved = [(sectors(model)[0], (), () if plan is not None else None)]
    return solved


def solve_split(
    model: Model,
    problem: Any,
    *,
    options: SolverOptions,
    comm: Any,
    adjoint_loads: Any,
    cache: SolveCache | None,
) -> tuple[DrivenResult, None]:
    r"""Solve every sector of a split model and add them: the full device's answer.

    A static loop over the sectors, each an ordinary solve of the sector model
    under the sector's part of the sources and its share of the ports, so jit,
    grad, vmap, MPI and the solve cache pass through unchanged. The sources'
    emitted power is added over the sectors column by column (the projectors
    are orthogonal and commute with the operator, so the sectors have no cross
    terms).

    With wave ports and lumped ports that every split plane cuts, each port is
    the mode (or the voltage) of one sector (`plan_ports`), so the full
    device's scattering matrix is block diagonal over the sectors:
    :math:`S_{kl}` is the sector's own :math:`S^{(s)}_{kl}` where ports
    :math:`k` and :math:`l` share sector :math:`s`, and zero otherwise; the
    wave at port :math:`k` for a source is that of the sector holding
    :math:`k`.

    Raises:
        NotImplementedError: A problem other than `Driven`, ``adjoint_loads``,
            ``keep_fields``, a wave port or a lumped port a split plane does
            not cut, an incident field or a surface current in a split plane.
        ValueError: A source lies beyond a split plane, or ``excite`` names a
            port the model lacks.
        PortModeError: As `plan_ports`.
    """
    from gfem.problems import _check_symmetry_planes
    from gfem.solve import _solve

    _check_symmetry_planes(problem, model)
    if adjoint_loads is not None:
        _symmetry.refuse_split(model, "solve(adjoint_loads=...)", "a follow-up")
    if problem.keep_fields is not False and problem.keep_fields != ():
        raise NotImplementedError(
            "keep_fields on a model with a split symmetry plane: the kept fields "
            "of a split model come with the split field type in a later gfem "
            "version. Use keep_fields=False, or declare the plane's wall to solve "
            "one sector."
        )
    check_sources(model, problem.sources)
    plan, excited = _planned(model, problem, options, comm)
    solved = _loads(model, problem, plan, excited)
    children: list[SolveCache] = []
    results = {}
    for chi, sources, mine in solved:
        if plan is None:
            sector = _sector(model, chi)
            part = dataclasses.replace(problem, sources=sources)
        else:
            sector = _sector(
                model, chi, robin_leads=plan.leads[chi], ports=plan.ports[chi]
            )
            part = dataclasses.replace(problem, sources=sources, excite=mine)
        child = None if cache is None else cache.sector(model, chi)
        results[chi] = _solve(sector, part, options=options, comm=comm, cache=child)[0]
        if child is not None:
            children.append(child)
    if cache is not None:
        cache.absorb(children, model, problem, options)
    return _combined(model, problem, plan, results, excited), None


def _added(results: Sequence[Any], problem: Any) -> Any:
    """The first result with the user's sources and the emitted powers added."""
    power: dict[str, Any] = {}
    for result in results:
        for name, value in result.emitted_power.items():
            power[name] = value if name not in power else power[name] + value
    # the user's order, not the order the sectors met them
    ordered = {s.name: power[s.name] for s in problem.sources if s.name in power}
    return dataclasses.replace(
        results[0],
        sources={s.name: s for s in problem.sources},
        emitted_power={k: jnp.asarray(v) for k, v in ordered.items()},
        sweep=_sweep_union([r.sweep for r in results]),
    )


def _sweep_union(sweeps: Sequence[Any]) -> Any:
    """The sweep record of the sectors together: the union of their samples.

    A frequency is solved when any sector solved it; the samples are sorted
    and deduplicated, each with the largest error any sector measured there
    and the iterations of every sector that sampled it. The sweep has
    converged when every sector's has; the basis is the sectors' bases
    together. Sweeps over a frequency staged by JAX (no sample values) keep
    the first sector's record.
    """
    from gfem.results import SweepInfo

    first = sweeps[0]
    if len(sweeps) == 1 or any(not s.sampled_frequencies for s in sweeps):
        return first
    freqs = sorted({f for s in sweeps for f in s.sampled_frequencies})

    def gather(attr: str) -> list[dict[float, Any]]:
        return [
            dict(zip(s.sampled_frequencies, getattr(s, attr), strict=True))
            if getattr(s, attr) is not None
            else {}
            for s in sweeps
        ]

    errors = gather("sample_errors")
    its = gather("iterations")
    reused = gather("preconditioner_reused")
    solved = tuple(any(col) for col in zip(*(s.solved for s in sweeps), strict=True))
    traced_none = any(s.sample_errors is None for s in sweeps)
    return SweepInfo(
        kind=first.kind,
        solved=solved,
        sampled_frequencies=tuple(freqs),
        sample_errors=None
        if traced_none
        else tuple(max(e[f] for e in errors if f in e) for f in freqs),
        converged=None
        if any(s.converged is None for s in sweeps)
        else all(s.converged for s in sweeps),
        tolerance=first.tolerance,
        basis_size=None
        if any(s.basis_size is None for s in sweeps)
        else sum(s.basis_size for s in sweeps),
        iterations=None
        if any(s.iterations is None for s in sweeps)
        else tuple(tuple(i for d in its if f in d for i in d[f]) for f in freqs),
        preconditioner_reused=None
        if any(s.preconditioner_reused is None for s in sweeps)
        else tuple(any(d.get(f, False) for d in reused) for f in freqs),
    )


def _combined(
    model: Model,
    problem: Any,
    plan: PortPlan | None,
    results: dict[Chi, Any],
    excited: tuple[str, ...],
) -> Any:
    r"""The full device's result from the solved sectors' results.

    Without ports the sectors only add (`_added`). With them, S, the reference
    impedances, the port waves, the port modes (at their full ranks, with the
    walls of their sector) and the offsets are read from the sector that holds
    each port: static indexing of the sectors' arrays, so they differentiate.
    Ports of different sectors do not couple: their entries of S are zero.
    """
    out = _added(list(results.values()), problem)
    if plan is None:
        return out
    names = model.port_names
    first = next(iter(results.values()))
    nf = len(first.s.frequency)

    def where(name: str) -> tuple[Any, int]:
        """The solved sector result of a port and the port's row there."""
        result = results[plan.home[name][0]]
        return result, result.s.ports.index(name)

    values = first.s.values
    zero = jnp.zeros((nf,), values.dtype)
    rows = []
    for k in names:
        result, i = where(k)
        cells = []
        for column in excited:
            if plan.home[column][0] != plan.home[k][0]:
                cells.append(zero)
                continue
            cells.append(result.s.values[:, i, result.s.excited.index(column)])
        rows.append(
            jnp.stack(cells, axis=-1) if cells else jnp.zeros((nf, 0), values.dtype)
        )
    z_ref = jnp.stack([where(k)[0].s.z_ref[:, where(k)[1]] for k in names], axis=1)
    s = dataclasses.replace(
        first.s,
        values=jnp.stack(rows, axis=1),
        z_ref=z_ref,
        ports=names,
        excited=excited,
    )
    modes, offsets = _port_records(model, plan, where)
    return dataclasses.replace(
        out,
        s=s,
        port_waves=_port_waves(problem, names, results, where, nf),
        port_modes=modes,
        offsets=offsets,
    )


def _port_waves(
    problem: Any, names: tuple[str, ...], results: dict[Chi, Any], where: Any, nf: int
) -> Any:
    """The port waves ``(n_freq, n_ports, n_sources)`` of the sectors, or ``None``.

    The wave at a port for a source is the one of the sector holding the port;
    zero where the source has no part in that sector.
    """
    held = [r.port_waves for r in results.values() if r.port_waves is not None]
    if not problem.sources or not held:
        return None
    zero = jnp.zeros((nf,), held[0].dtype)
    columns = []
    for k in names:
        result, i = where(k)
        cells = []
        for source in problem.sources:
            if result.port_waves is None or source.name not in result.sources:
                cells.append(zero)
            else:
                cells.append(
                    result.port_waves[:, i, list(result.sources).index(source.name)]
                )
        columns.append(jnp.stack(cells, axis=-1))
    return jnp.stack(columns, axis=1)


def _port_records(
    model: Model, plan: PortPlan, where: Any
) -> tuple[dict[str, Any], tuple[tuple[str, Any], ...]]:
    """The wave ports' ``port_modes`` (full rank, sector walls) and ``offsets``."""
    axes = [p.axis for p in split_planes(model)]
    plan_mode = {p.name: getattr(p, "mode", 0) for p in model.ports}
    modes = {}
    offsets = []
    for port in model.ports:
        if not isinstance(port, WavePort):  # a lumped port has no mode or offset
            continue
        result = where(port.name)[0]
        walls = {
            axis: "PMC" if sign > 0 else "PEC"
            for axis, sign in zip(axes, plan.home[port.name][0], strict=True)
        }
        modes[port.name] = dataclasses.replace(
            result.port_modes[port.name], mode=plan_mode[port.name], walls=walls
        )
        offsets.append((port.name, dict(result.offsets)[port.name]))
    return modes, tuple(offsets)
