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


def _sector(model: Model, chi: Chi, *, robin_leads: tuple = ()) -> Model:
    """The model of sector ``chi``: the split planes made walls, nothing else changed.

    A copy built like ``Model.tree_unflatten`` does, not ``Model.replace``,
    which would run the build checks again (some refuse in the other sector,
    and some read traced values). It keeps the mesh, the solve domains, the
    layers and the materials by identity, so the plane layout and the
    operator caches hit, and changes the planes (each split one gets the wall
    of its character), the walls derived for them, and two private records:
    the planes as declared and ``robin_leads``.

    Memoized per ``(model, chi, robin_leads)``.

    Args:
        model: A model with split planes.
        chi: The character, one sign per split plane (`sectors`).
        robin_leads: The wave-port Robin leads borrowed from other sectors.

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
    key = (tuple(chi), robin_leads)
    found = memo.get(key)
    if found is None:
        found = memo[key] = _build(model, tuple(chi), robin_leads)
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


def _build(model: Model, chi: Chi, robin_leads: tuple) -> Model:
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


# --- the solve -----------------------------------------------------------------


def solve_split(
    model: Model,
    problem: Any,
    *,
    options: SolverOptions,
    comm: Any,
    adjoint_loads: Any,
    cache: SolveCache | None,
) -> tuple[DrivenResult, None]:
    """Solve every sector of a split model and add them: the full device's answer.

    A static loop over the sectors, each an ordinary solve of the sector model
    under the sector's part of the sources, so jit, grad, vmap, MPI and the
    solve cache pass through unchanged. The result is the first solved
    sector's with the user's sources and the emitted power added over the
    sectors column by column (the projectors are orthogonal and commute with
    the operator, so the sectors have no cross terms).

    Raises:
        NotImplementedError: A problem other than `Driven`, ``adjoint_loads``,
            a port, ``keep_fields``, an incident field or a surface current
            in a split plane.
        ValueError: A source lies beyond a split plane.
    """
    from gfem.problems import _check_symmetry_planes
    from gfem.solve import _solve

    _check_symmetry_planes(problem, model)
    if adjoint_loads is not None:
        _symmetry.refuse_split(model, "solve(adjoint_loads=...)", "a follow-up")
    if model.ports:
        raise NotImplementedError(
            "ports on a model with a split symmetry plane are not supported yet: "
            "the full device's S from the sectors comes in a later gfem version. "
            "Declare the plane's wall, PEC or PMC, to solve one sector, or solve "
            "without the plane."
        )
    if problem.keep_fields is not False and problem.keep_fields != ():
        raise NotImplementedError(
            "keep_fields on a model with a split symmetry plane: the kept fields "
            "of a split model come with the split field type in a later gfem "
            "version. Use keep_fields=False, or declare the plane's wall to solve "
            "one sector."
        )
    check_sources(model, problem.sources)
    loads = [
        (chi, project_sources(model, problem.sources, chi)) for chi in sectors(model)
    ]
    solved = [(chi, sources) for chi, sources in loads if sources]
    if not solved:
        # nothing to load in any sector: the first one raises what a solve does
        solved = [(sectors(model)[0], ())]
    children: list[SolveCache] = []
    results = []
    for chi, sources in solved:
        sector = _sector(model, chi)
        child = None if cache is None else cache.sector(model, chi)
        part = dataclasses.replace(problem, sources=sources)
        results.append(_solve(sector, part, options=options, comm=comm, cache=child)[0])
        if child is not None:
            children.append(child)
    if cache is not None:
        cache.absorb(children, model, problem, options)
    return _added(results, problem), None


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
    )
