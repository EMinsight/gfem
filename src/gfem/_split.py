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
from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING, Any

import jax
import jax.numpy as jnp
import numpy as np

from gfem import _symmetry
from gfem._boundaries import LumpedPort, WavePort
from gfem._checks import is_traced
from gfem._field import SplitField
from gfem._symmetry import is_split
from gfem.errors import LinearSolverConvergenceError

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


def character(field: Any, model: Model) -> Chi:
    """The character of the sector ``field`` was solved in on ``model``.

    The walls of the part's planes (``Field._symmetry_planes``) on the model's
    split planes: PMC gives +1, PEC -1, in the order of `split_planes`.

    Raises:
        ValueError: The part's planes differ from the model's in axis or
            position, or a fixed plane's wall differs: the field was not solved
            on this model.
    """
    carried = {
        (plane.axis, plane.position): plane.wall
        for plane, _ in field._symmetry_planes  # noqa: SLF001
    }
    where = {(p.axis, p.position): p for p in model.symmetry_planes}
    if carried.keys() != where.keys():
        raise ValueError(
            "This field was not solved on this model: its symmetry planes "
            f"{sorted(carried)} are not the model's {sorted(where)}."
        )
    chi = []
    for key, plane in where.items():
        if is_split(plane):
            chi.append(-1 if carried[key] == "PEC" else 1)
        elif carried[key] != plane.wall:
            raise ValueError(
                "This field was not solved on this model: its "
                f"{carried[key]} wall on the {key[0]} = {key[1]:.6g} m plane is "
                f"the model's {plane.wall} one."
            )
    return tuple(chi)


def image_fields(field: Any, model: Model) -> tuple[tuple[tuple[int, ...], Any], ...]:
    r"""The images of a split result a quadratic reader sums over.

    A reader whose density is quadratic in the field and covariant under the
    reflections (the force and torque on a body) reads the full device as the
    sum over the images :math:`h`, the subsets of the split planes, of the
    meshed side's reading of the image field

    .. math::

        \tilde e_h = \sum_s \chi_s(h)\, e_s ,\qquad
        \chi_s(h) = \prod_{i \in h} \chi_{s,i},

    each weighted by the sign of the reflection. No sector reads alone: a part
    pair whose characters differ on a plane contributes to a quantity odd in
    that plane. The weights are static :math:`\pm 1`, so the image is
    differentiable in each part's coefficients.

    Args:
        field: A `SplitField`, or a plain `Field` on a model with split planes
            (one part, the others omitted: they contribute 0).
        model: The split model the field was solved on.

    Returns:
        ``(h, image)`` for every :math:`h` in binary order over the split planes
        (the first most significant, ``h`` the indices of the reflected planes in
        `split_planes` order). The image is the first part with the combined
        coefficients and the union of the parts' point sources, to be read on
        the all-PMC sector (`_sector`). A model without a split plane gives
        ``(((), field),)``.

    Raises:
        ValueError: A part was not solved on this model (`character`).
    """
    count = len(split_planes(model))
    if count == 0 and not isinstance(field, SplitField):
        return (((), field),)
    parts = field.parts if isinstance(field, SplitField) else (field,)
    characters = [character(part, model) for part in parts]
    sources: dict[str, tuple[float, ...]] = {}
    for part in parts:
        for name, position in part._point_sources:  # noqa: SLF001
            sources.setdefault(name, position)
    out = []
    for flags in itertools.product((False, True), repeat=count):
        h = tuple(i for i, flag in enumerate(flags) if flag)
        total = None
        for part, chi in zip(parts, characters, strict=True):
            sign = 1.0
            for i in h:
                sign *= chi[i]
            term = sign * part.coefficients
            total = term if total is None else total + term
        out.append(
            (
                h,
                dataclasses.replace(
                    parts[0],
                    coefficients=total,
                    _point_sources=tuple(sources.items()),
                ),
            )
        )
    return tuple(out)


def summed_form(field: Any, model: Any) -> bool:
    """Whether a reader of ``field`` on ``model`` goes through `summed`.

    A `SplitField`, or a plain field read on a model with a split plane (one
    part).
    """
    from gfem._field import Field
    from gfem.model import Model

    return isinstance(field, SplitField) or (
        isinstance(field, Field) and isinstance(model, Model) and is_split_model(model)
    )


def summed(
    reader: Callable[..., Any],
    field: Any,
    model: Model | None,
    *args: Any,
    **kwargs: Any,
) -> Any:
    """``reader`` of a split result: the sum of its readings of the parts.

    A reading of the device's field that is quadratic in it (a power, an energy)
    is the sum of the readings of its parity parts, the cross terms between
    parities vanishing on a device the planes leave symmetric; a linear one
    (a mean) is the sum too. Each part is read on its sector's model
    (`character`, `_sector`), in the parts' fixed order so that every rank takes
    the same path. Dict outputs add key by key and tuples leaf by leaf. A plain
    field on a model without a split plane is read as ``reader(field, ...)``;
    ``model=None`` is the form of the readers that take no model, where no
    character check is possible.
    """
    from gfem.model import Model

    split = isinstance(field, SplitField)
    if not summed_form(field, model):
        if model is None:
            return reader(field, *args, **kwargs)
        return reader(field, *args, model=model, **kwargs)
    parts = field.parts if split else (field,)
    if model is None:
        readings = [reader(part, *args, **kwargs) for part in parts]
    else:
        if not isinstance(model, Model):
            raise TypeError(
                f"{reader.__name__} needs model= a gfem.Model, got "
                f"{type(model).__name__}."
            )
        readings = [
            reader(part, *args, model=_sector(model, character(part, model)), **kwargs)
            for part in parts
        ]
    total = readings[0]
    for reading in readings[1:]:
        total = jax.tree.map(jnp.add, total, reading)
    return total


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
class Copy:
    """A port of the full device: a meshed port or an image of one.

    Attributes:
        name: The name in S, ``excite`` and ``port_modes``: the meshed port's,
            or ``f"{port}~{axes}"`` for an image (`gfem._symmetry.port_images`).
        port: The meshed port the copy is of.
        planes: The reflections that make the copy, as indices among the split
            planes: empty for the meshed port.
    """

    name: str
    port: str
    planes: tuple[int, ...]


def copies(model: Model) -> tuple[Copy, ...]:
    """The ports of the full device, each meshed port followed by its images."""
    out: list[Copy] = []
    for port in model.ports:
        out.append(Copy(port.name, port.name, ()))
        if isinstance(port, WavePort | LumpedPort):  # others are refused earlier
            out += [
                Copy(name, port.name, g)
                for name, g in _symmetry.port_images(model, port)
            ]
    return tuple(out)


def parity(chi: Chi, planes: Sequence[int]) -> int:
    r"""The character :math:`\chi(g)` of reflections ``planes`` in sector ``chi``."""
    return int(np.prod([chi[i] for i in planes], dtype=int))


@dataclasses.dataclass(frozen=True)
class PortPlan:
    """Where each port of a split model lives, and what its sectors hold.

    A port a split plane cuts lives in the sectors whose wall on that plane is
    the parity of its mode. A port the plane does not cut lives in both: its
    image is a separate port, and the two sectors differ only in how the wall
    ties the port to its image. ``home`` names one of those sectors, the one
    with PMC walls on the planes that do not cut the port.

    Attributes:
        home: Per meshed port name, ``(character, rank)``: a sector that
            carries the port's mode (PMC on the planes that do not cut it) and
            the mode's rank among that sector's modes (0 for a lumped port).
        cut: Per meshed port name, whether each split plane cuts it
            (`gfem._symmetry.port_cuts`).
        ports: Per character, the sector's ports (the split model's, in its
            order): the wave ports that live in the sector with the sector's
            ranks, and every lumped port (a sheet that stays passive where its
            voltage has the other parity).
        leads: Per character, the Robin leads the sector borrows from other
            sectors (`Model._robin_leads`).
        copies: The ports of the full device (`copies`).
    """

    home: dict[str, tuple[Chi, int]]
    cut: dict[str, tuple[bool, ...]]
    ports: dict[Chi, tuple[Any, ...]]
    leads: dict[Chi, tuple]
    copies: tuple[Copy, ...] = ()

    def compatible(self, name: str, chi: Chi) -> bool:
        """Whether meshed port ``name`` lives in sector ``chi``.

        It does when the sector's wall agrees with the port's mode on every
        split plane that cuts the port.
        """
        home = self.home[name][0]
        return all(
            c == h for c, h, cut in zip(chi, home, self.cut[name], strict=True) if cut
        )

    def orbit(self, name: str) -> int:
        r"""The number of copies of meshed port ``name``: :math:`|G/H|`."""
        return 2 ** sum(not c for c in self.cut[name])


def _host_copies(model: Model, problem: Any) -> tuple[Model, Any]:
    """``model`` and ``problem`` with every traced leaf read at its value.

    A leaf computed inside `jax.grad` or `jax.jvp` (eagerly) has a value, read
    through `jax.lax.stop_gradient`; the port mode problems that rank the
    modes need values. A leaf of `jax.jit` or `jax.vmap` has none and stays
    traced, which is an error only when the port sections read it.

    Raises:
        NotImplementedError: The frequency, the node coordinates or an input a
            wave port section reads has no value.
    """
    import jax
    from jax.core import Tracer

    from gfem._adjoint.solve_vjp import input_kind
    from gfem._engine.driven import PortDesign
    from gfem._engine.sensitivity import FREQUENCY_KIND

    missing: list[tuple] = []

    def host(tree: Any, owner: str) -> Any:
        paths, treedef = jax.tree_util.tree_flatten_with_path(tree)
        if not any(isinstance(leaf, Tracer) for _, leaf in paths):
            return tree
        leaves = []
        for path, leaf in paths:
            value = leaf
            if isinstance(leaf, Tracer):
                try:
                    value = np.asarray(jax.lax.stop_gradient(leaf))
                except jax.errors.TracerArrayConversionError:
                    missing.append(
                        input_kind(path, owner, tree if owner == "model" else None)
                    )
            leaves.append(value)
        return jax.tree_util.tree_unflatten(treedef, leaves)

    hosted = host(model, "model"), host(problem, "problem")
    if missing:
        reading = PortDesign.of(model).reading
        needed = [k for k in missing if k in (FREQUENCY_KIND, ("nodes",)) or reading(k)]
        if needed:
            raise NotImplementedError(
                "wave ports on a model with a split symmetry plane under "
                "jax.jit or jax.vmap with the frequency, the node coordinates "
                "or an input a wave port's section reads staged (the "
                "materials of the regions on a port face, a sheet or "
                "impedance beside it): the ranks of the ports' modes are read "
                "from a port mode solve at the lowest frequency, which needs "
                "their values. Close over the value, wrap it in "
                "jax.lax.stop_gradient, or declare the plane's wall to solve "
                "one sector."
            )
    return hosted


def plan_ports(
    model: Model, problem: Any, *, options: SolverOptions, comm: Any = None
) -> PortPlan:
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
        comm: The solve's communicator. On several ranks rank 0 merges the
            candidates and broadcasts the ranks (or its error), so that a
            near tie cannot be broken two ways by two ranks' round-off.

    Raises:
        NotImplementedError: A wave port surface under `jax.jit` or `jax.vmap`
            with the frequency or an input a port section reads staged.
        PortModeError: As `merge_modes`.
    """
    from gfem import _pml
    from gfem._boundaries import lead_port, wave_port_surfaces
    from gfem._engine.line_mode import mode_space
    from gfem._port_section import port_section, refuse_mu_laws
    from gfem._sweep.port_mode import lowest_modes

    wave = wave_port_surfaces(model.ports)
    # the ranks are discrete: the port sections are read from the values of the
    # traced leaves (a constant of the derivative), while the plan's ports and
    # leads stay the traced model's objects
    host_model, host_problem = (
        _host_copies(model, problem) if wave else (model, problem)
    )
    grid = (
        tuple(float(f) for f in np.asarray(host_problem.frequency, float).ravel())
        if wave
        else ()
    )
    order = sectors(model)
    models = {chi: _sector(host_model, chi) for chi in order}
    cut = {
        p.name: _symmetry.port_cuts(model, p)
        for p in model.ports
        if isinstance(p, WavePort | LumpedPort)
    }
    home: dict[str, tuple[Chi, int]] = {}
    lead_of: dict[str, tuple[Chi, Any]] = {}
    host_wave = wave_port_surfaces(host_model.ports)
    for surface, group in wave.items():
        wanted = max(p.mode for p in group)
        mask = cut[group[0].name]
        # sectors that differ only on planes that do not cut the surface see
        # the same port section: the one with PMC there stands for them all
        reps = [
            chi
            for chi in order
            if all(c or sign == 1 for c, sign in zip(mask, chi, strict=True))
        ]

        def lowest(group=host_wave[surface], reps=reps, wanted=wanted):
            lists = []
            shifts = []
            for chi in reps:
                sector = models[chi]
                section = port_section(
                    sector, lead_port(group), _pml.stretch(sector, grid)
                )
                refuse_mu_laws(section)
                space = mode_space(section, options.order, problem.polarization)
                lam, n_propagating, shift = lowest_modes(
                    space, min(grid), wanted, ports=list(group)
                )
                lists.append((lam, n_propagating))
                shifts.append(shift)
            return lists, shifts[0]

        merged = _merged_on_root(lowest, wanted, surface, comm)
        for port in group:
            sector, rank = merged[port.mode - 1]
            home[port.name] = (reps[sector], rank)
        lead = lead_port(group)
        chi, rank = home[lead.name]
        lead_of[surface] = (chi, dataclasses.replace(lead, mode=rank))
    # a cut lumped port is excited in the one sector whose parity keeps its
    # voltage on the planes that cut it; the other sectors keep its sheet,
    # passive
    for port in model.ports:
        if isinstance(port, LumpedPort):
            home[port.name] = (_symmetry.lumped_character(model, port), 0)
    plan = PortPlan(home, cut, {}, {}, copies(model))
    ports: dict[Chi, tuple[Any, ...]] = {
        chi: tuple(
            p
            if isinstance(p, LumpedPort)
            else dataclasses.replace(p, mode=home[p.name][1])
            for p in model.ports
            if isinstance(p, LumpedPort) or plan.compatible(p.name, chi)
        )
        for chi in order
    }
    surface_lead = {
        surface: lead_port(group).name
        for surface, group in wave_port_surfaces(model.ports).items()
    }
    leads = {
        chi: tuple(
            (surface, lead, lead_chi)
            for surface, (lead_chi, lead) in lead_of.items()
            if not plan.compatible(surface_lead[surface], chi)
        )
        for chi in order
    }
    return dataclasses.replace(plan, ports=ports, leads=leads)


# --- the solve -----------------------------------------------------------------


def _merged_on_root(
    lowest: Callable[[], tuple[Sequence[tuple[Any, int]], float]],
    count: int,
    surface: str,
    comm: Any,
) -> tuple[tuple[int, int], ...]:
    """`merge_modes` of ``lowest()``'s lists on rank 0, its answer or error everywhere.

    The port eigenproblems (``lowest``) run on rank 0 only, inside the same
    guard as the merge, so an error there reaches every rank instead of
    leaving the others waiting in the broadcast.
    """

    def merged():
        lists, shift = lowest()
        return merge_modes(lists, count, shift=shift, surface=surface)

    if comm is None or comm.size == 1:
        return merged()
    answer: Any = None
    if comm.rank == 0:
        try:
            answer = merged()
        except Exception as error:  # noqa: BLE001 - re-raised on every rank
            answer = error
    answer = comm.bcast(answer, root=0)
    if isinstance(answer, Exception):
        raise answer
    return answer


def _planned(
    model: Model, problem: Any, options: SolverOptions, comm: Any
) -> tuple[PortPlan | None, tuple[str, ...]]:
    """The port plan and the full excited list; ``(None, ())`` without ports.

    Validates ``excite`` against the full port list (the meshed ports and
    their images) and warns the skipped modes once, on the full ranks (the
    sectors have ranks of their own).
    """
    if not model.ports:
        return None, ()
    _symmetry.check_split_ports(model)
    names = tuple(c.name for c in copies(model))
    excited = names if problem.excite is None else tuple(problem.excite)
    for name in excited:
        if name not in names:
            raise ValueError(
                f"Driven.excite names port {name!r}, but the model's ports are "
                f"{', '.join(map(repr, names))}."
            )
    plan = plan_ports(model, problem, options=options, comm=comm)
    from gfem._engine.driven import _check_skipped_port_modes

    _check_skipped_port_modes(model, stacklevel=5, comm=comm)
    return plan, excited


def _loads(
    model: Model, problem: Any, plan: PortPlan | None, excited: tuple[str, ...]
) -> list[tuple[Chi, tuple[Any, ...], tuple[str, ...] | None]]:
    """The sectors to solve: ``(character, sources, excited ports)``.

    A sector excites the meshed ports of the excited orbits that live in it
    (`PortPlan.compatible`). A sector with nothing to excite, no source and no
    port is left out. One
    that holds ports and has nothing to excite is solved with its first port
    fed, only to read its ports' reference impedance and mode: that column
    is not in S. If none is left, the first sector stands in, so that the
    solve raises what it raises for a problem with nothing to solve.
    """
    solved: list[tuple[Chi, tuple[Any, ...], tuple[str, ...] | None]] = []
    # one sector column serves every copy of its orbit
    wanted = (
        ()
        if plan is None
        else tuple(
            dict.fromkeys({c.name: c.port for c in plan.copies}[n] for n in excited)
        )
    )
    for chi in sectors(model):
        sources = project_sources(model, problem.sources, chi)
        if plan is None:
            if sources:
                solved.append((chi, sources, None))
            continue
        mine = tuple(n for n in wanted if plan.compatible(n, chi))
        if sources or mine:
            solved.append((chi, sources, mine))
        else:
            own = [p for p in plan.ports[chi] if plan.compatible(p.name, chi)]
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

    With ports, each port is the mode (or the voltage) of the sectors whose
    walls agree with its parity on the split planes that cut it
    (`PortPlan.compatible`), and a port a split plane does not cut is imaged
    by it: its copies are ports of the full device of their own
    (`gfem._symmetry.port_images`). The scattering matrix of the full device
    is rebuilt from the sectors' (`_combined`):

    .. math::

        S[(k,g),(l,h)] = \frac{1}{|G/H_l|}
        \sum_{s \in C_k \cap C_l} \chi_s(g)\,\chi_s(h)\,S^{(s)}[k,l],

    :math:`G` the group of the split planes, :math:`H_l` those that cut port
    :math:`l`, :math:`C_k` the sectors port :math:`k` lives in and
    :math:`\chi_s(g)` the sector's character on the reflections :math:`g`; the
    wave at port :math:`(k,g)` for a source is
    :math:`\sum_{s \in C_k} \chi_s(g)\, b^{(s)}_k`.

    Raises:
        NotImplementedError: A problem other than `Driven`, ``adjoint_loads``,
            an image of a ``WavePort.kept_modes`` port, an incident field or a
            surface current in a split plane.
        ValueError: A source lies beyond a split plane, or ``excite`` names a
            port the model lacks.
        PortModeError: As `plan_ports`.
        NonDifferentiableError: A gradient with respect to an input a borrowed
            port coefficient reads (raised in the borrowing sector's backward).
    """
    from gfem.problems import _check_symmetry_planes
    from gfem.solve import _solve

    _check_symmetry_planes(problem, model)
    if adjoint_loads is not None:
        _symmetry.refuse_split(model, "solve(adjoint_loads=...)", "a follow-up")
    check_sources(model, problem.sources)
    plan, excited = _planned(model, problem, options, comm)
    solved = _loads(model, problem, plan, excited)
    children: list[SolveCache] = []
    results = {}
    wanted = (
        set() if plan is None else {c.port for c in plan.copies if c.name in excited}
    )
    for chi, sources, mine in solved:
        if plan is None:
            sector = _sector(model, chi)
            part = dataclasses.replace(problem, sources=sources)
        else:
            sector = _sector(
                model, chi, robin_leads=plan.leads[chi], ports=plan.ports[chi]
            )
            # a sector solved only for its ports' reference impedance feeds no
            # column of the device: its field would be kept for nothing
            stand_in = not sources and not wanted.intersection(mine or ())
            part = dataclasses.replace(
                problem,
                sources=sources,
                excite=mine,
                **({"keep_fields": False} if stand_in else {}),
            )
        child = None if cache is None else cache.sector(model, chi)
        try:
            results[chi] = _solve(
                sector, part, options=options, comm=comm, cache=child
            )[0]
        except LinearSolverConvergenceError as err:
            # the error's result is the sector's, not the device's: a job would
            # save it as the device's partial result
            err.result = None
            err.add_note(f"The sector of parity character {chi} did not converge.")
            raise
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


def _column_weight(
    plan: PortPlan | None, chi: Chi, result: Any, copy_: Copy | None, name: str
) -> float | None:
    r"""The weight of sector ``chi``'s field in a device column, or ``None``.

    A port copy takes :math:`\chi_s(h)/|G/H_l|` from each sector that holds
    its port; a source takes 1 from each sector that carries it.
    """
    if copy_ is None:
        return 1.0 if name in result.sources else None
    if plan is None or not plan.compatible(copy_.port, chi):
        return None
    return parity(chi, copy_.planes) / plan.orbit(copy_.port)


def _kept_fields(
    problem: Any,
    plan: PortPlan | None,
    results: dict[Chi, Any],
    excited: tuple[str, ...],
) -> tuple[tuple[Any, ...], tuple[Any, ...], Any]:
    r"""The kept fields of the full device: one `SplitField` per kept column.

    The columns follow the full device's order: each kept frequency, then the
    excited ports (the meshed ports and their images), then the sources. A
    sector's field is found by the sector result's static ``(row, label)``
    (never by frequency value, which may be traced). Port copy :math:`(l,h)`
    is the sum over the sectors :math:`s` that hold port :math:`l` of

    .. math::

        \frac{\chi_s(h)}{|G/H_l|}\, E^{(s)}_l ,

    the weight of the scattering matrix's column (`_combined`); a source column
    is the sum over the sectors that carry the source, with weight 1. The parts
    are in sector order. An adaptive sweep's fields are indexed eagerly, so the
    weights multiply the formed coefficients.

    Returns:
        ``(e_fields, h_fields, kept)`` for `DrivenResult`; the fields are in
        ``h_fields`` for the Hz polarization of a 2D model.

    Raises:
        RuntimeError: A kept column has no part in any sector (a bug).
    """
    from gfem.results import KeptRows

    hz = next(iter(results.values())).polarization == "Hz"
    held = {
        chi: {row: k for k, row in enumerate(result._kept)}  # noqa: SLF001
        for chi, result in results.items()
    }
    rows: list[int] = []
    for result in results.values():
        for row, _ in result._kept:  # noqa: SLF001
            if row not in rows:
                rows.append(row)
    if not rows:
        return (), (), KeptRows.of([])
    copies_ = () if plan is None else tuple(c for c in plan.copies if c.name in excited)
    # a column kept by no sector is a source solved without its field
    labelled = {label for index in held.values() for _, label in index}
    sources = tuple(s.name for s in problem.sources if s.name in labelled)
    fields: list[Any] = []
    labels: list[tuple[int, str]] = []
    columns = [(c.name, c.port, c) for c in copies_] + [
        (name, name, None) for name in sources
    ]
    for row in rows:
        for name, label, copy_ in columns:
            parts = []
            for chi, result in results.items():
                k = held[chi].get((row, label))
                weight = _column_weight(plan, chi, result, copy_, name)
                if k is None or weight is None:
                    continue
                field = (result.h_fields if hz else result.e_fields)[k]
                if weight != 1.0:
                    field = dataclasses.replace(
                        field,
                        coefficients=jnp.asarray(weight, field.coefficients.dtype)
                        * field.coefficients,
                    )
                parts.append(field)
            if not parts:
                raise RuntimeError(
                    f"Column {name!r} has no kept field in any sector of the split "
                    "model; this is a bug in gfem."
                )
            fields.append(SplitField(tuple(parts)))
            labels.append((row, name))
    kept = KeptRows.of(labels)
    return (() if hz else tuple(fields)), (tuple(fields) if hz else ()), kept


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
    walls of their sector) and the offsets are rebuilt for every port of the
    full device, the meshed ports and their images (`recombined`): static
    indexing and linear combinations of the sectors' arrays, so they
    differentiate.
    """
    out = _added(list(results.values()), problem)
    e_fields, h_fields, kept = _kept_fields(problem, plan, results, excited)
    out = dataclasses.replace(out, e_fields=e_fields, h_fields=h_fields, kept=kept)
    if plan is None:
        return out
    names = tuple(c.name for c in plan.copies)
    first = next(iter(results.values()))
    nf = len(first.s.frequency)

    def where(name: str) -> tuple[Any, int]:
        """The solved sector result of a meshed port and the port's row there."""
        result = results[plan.home[name][0]]
        return result, result.s.ports.index(name)

    values = first.s.values
    by_name = {c.name: c for c in plan.copies}
    zero = jnp.zeros((nf,), values.dtype)
    rows = []
    for k in names:
        row = by_name[k]
        cells = []
        for column in excited:
            col = by_name[column]
            total = None
            # the orbit of the column drives every copy of it: the sectors
            # that hold both ports add, each weighted by the two copies'
            # characters and shared among the |G/H_l| copies
            for chi, result in results.items():
                if not (
                    plan.compatible(row.port, chi) and plan.compatible(col.port, chi)
                ):
                    continue
                weight = (
                    parity(chi, row.planes)
                    * parity(chi, col.planes)
                    / plan.orbit(col.port)
                )
                term = (
                    weight
                    * result.s.values[
                        :,
                        result.s.ports.index(row.port),
                        result.s.excited.index(col.port),
                    ]
                )
                total = term if total is None else total + term
            cells.append(zero if total is None else total)
        rows.append(
            jnp.stack(cells, axis=-1) if cells else jnp.zeros((nf, 0), values.dtype)
        )
    z_ref = jnp.stack(
        [
            where(by_name[k].port)[0].s.z_ref[:, where(by_name[k].port)[1]]
            for k in names
        ],
        axis=1,
    )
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
        port_waves=_port_waves(problem, plan, results, nf),
        port_modes=modes,
        offsets=offsets,
    )


def _port_waves(problem: Any, plan: PortPlan, results: dict[Chi, Any], nf: int) -> Any:
    r"""The port waves ``(n_freq, n_ports, n_sources)`` of the sectors, or ``None``.

    :math:`b[(k,g),j] = \sum_{s \in C_k} \chi_s(g)\, b^{(s)}[k,j]`: the sectors
    that hold the port add, each with the character of the copy's reflections;
    a source has no part (zero) in a sector that does not carry it.
    """
    held = [r.port_waves for r in results.values() if r.port_waves is not None]
    if not problem.sources or not held:
        return None
    zero = jnp.zeros((nf,), held[0].dtype)
    columns = []
    for copy_ in plan.copies:
        cells = []
        for source in problem.sources:
            total = None
            for chi, result in results.items():
                if (
                    not plan.compatible(copy_.port, chi)
                    or result.port_waves is None
                    or source.name not in result.sources
                ):
                    continue
                wave = result.port_waves[
                    :,
                    result.s.ports.index(copy_.port),
                    list(result.sources).index(source.name),
                ]
                term = parity(chi, copy_.planes) * wave
                total = term if total is None else total + term
            cells.append(zero if total is None else total)
        columns.append(jnp.stack(cells, axis=-1))
    return jnp.stack(columns, axis=1)


def _port_records(
    model: Model, plan: PortPlan, where: Any
) -> tuple[dict[str, Any], tuple[tuple[str, Any], ...]]:
    """The wave ports' ``port_modes`` (full rank, walls) and ``offsets``.

    A meshed port's walls are those of its mode on the split planes that cut
    it. Each image repeats the meshed port's record under its own name, with
    the polarity reflected (`image_wave_port`): the mode, its propagation
    constant and its offset are the reflection's. Its mode fields are ``None``
    (a driven result holds none).
    """
    axes = [p.axis for p in split_planes(model)]
    declared = split_planes(model)
    plan_mode = {p.name: getattr(p, "mode", 0) for p in model.ports}
    ports = {p.name: p for p in model.ports}
    modes = {}
    offsets = []
    for copy_ in plan.copies:
        port = ports[copy_.port]
        if not isinstance(port, WavePort):  # a lumped port has no mode or offset
            continue
        result = where(port.name)[0]
        record = result.port_modes[port.name]
        if not copy_.planes:
            walls = {
                axis: "PMC" if sign > 0 else "PEC"
                for axis, sign, cut in zip(
                    axes, plan.home[port.name][0], plan.cut[port.name], strict=True
                )
                if cut
            }
            record = dataclasses.replace(record, mode=plan_mode[port.name], walls=walls)
        else:
            image = image_wave_port(
                port, copy_.name, [declared[i] for i in copy_.planes]
            )
            record = dataclasses.replace(
                modes[port.name],
                port=copy_.name,
                polarity=image.polarity,
                e_field=None,
                h_field=None,
            )
        modes[copy_.name] = record
        offsets.append((copy_.name, dict(result.offsets)[port.name]))
    return modes, tuple(offsets)


def _reflected(
    values: Sequence[float], planes: Sequence[_symmetry.SymmetryPlane], *, point: bool
) -> tuple[float, ...]:
    """``values`` (a point, or a direction) reflected through ``planes``."""
    out = [float(v) for v in values]
    for plane in planes:
        k = _AXES.index(plane.axis)
        if k < len(out):
            out[k] = 2 * plane.position - out[k] if point else -out[k]
    return tuple(out)


def image_wave_port(
    port: WavePort,
    name: str,
    planes: Sequence[_symmetry.SymmetryPlane],
) -> WavePort:
    r"""The wave port that is the image of ``port`` through the reflections ``planes``.

    The image of a mode read along an arrow reads along the reflected arrow:
    the ``polarity`` point is :math:`Rp` and its direction :math:`R\,d`, and
    the ``voltage_path`` is :math:`R\,\mathrm{path}` with its point order
    kept. The arrow of a 2D line port (normal to the plane, ``'+z'`` or
    ``'-z'``) is not turned by :math:`R`, for :math:`E_z` and :math:`H_z`
    alike: the recombined S of the sectors is that of the full device with
    the same ``'+z'`` on the image (measured on a slab, both polarizations).
    The voltage of the image is then the port's own, which makes S invariant
    under the device's symmetry. Surface, ``mode``, ``offset``,
    ``pec_edges`` and ``allow_evanescent`` are the meshed port's.

    Args:
        port: The meshed port.
        name: The image's name (`gfem._symmetry.port_images`).
        planes: The split planes the image is reflected through.
    """
    polarity = port.polarity
    if polarity is not None:
        point, direction = polarity
        polarity = (
            _reflected(point, planes, point=True),
            _reflected(direction, planes, point=False),
        )
    path = port.voltage_path
    if path is not None:
        path = tuple(_reflected(q, planes, point=True) for q in path)
    return dataclasses.replace(port, name=name, polarity=polarity, voltage_path=path)
