"""The cross-section of a line port: a straight line of a 2D mesh with materials.

Pure NumPy on the `Model` arrays, the 2D mesh's counterpart of
`gfem._port_section.PortSection`; the engine turns it into a 1D NGSolve mesh.
The port mode problem reads the material of the area element behind each
segment of the line and, at each of its two ends, the boundary condition of
the lines that meet it there.
"""

from __future__ import annotations

import dataclasses
import functools
import hashlib
import math
from typing import TYPE_CHECKING

import numpy as np

from gfem import _symmetry
from gfem._boundaries import WavePort, offset_free
from gfem._checks import is_traced
from gfem._domain import physics_of
from gfem._materials import Blend, Material, MaterialField, PermittivityLaw
from gfem._temperature_law import refuse_temperature_law
from gfem.errors import PortGeometryError
from gfem.mesh import LENGTH_UNITS
from gfem.model import Model

if TYPE_CHECKING:
    from gfem._port_section import SectionBend
    from gfem.problems import Bend

#: The conditions a line port's end takes, by precedence: the first that a
#: line meeting the end carries wins, and an end that meets none is PMC.
END_KINDS = ("pec", "absorbing", "pmc")


@dataclasses.dataclass(frozen=True, eq=False)
class LineSection:
    r"""A line port's straight cross-section, ready for the port mode problem.

    Coordinates are local to the line, in the mesh file's length unit
    (``scale`` metres). The in-plane frame ``(t, n)`` has
    :math:`\hat t \times \hat n = \hat z`, and ``n`` points into the solve
    domain, the direction of propagation of an incident wave.

    Attributes:
        port: The wave port.
        scale: Metres per local coordinate unit.
        origin: A point of the line, ``(2,)`` in local units of the global frame.
        frame: Rows ``t`` and ``n`` (unit vectors, global frame), ``(2, 2)``.
        points: The coordinate along ``t`` of each node, ``(n_nodes,)``. Nodes
            are in increasing gfem node number.
        segments: ``(n_seg, 2)`` node indices of each segment.
        eps: Complex relative permittivity of the area element behind each
            segment, ``(n_seg,)``, without conductivity; a law segment's
            eps_inf, and a law blend segment's high-frequency limit
            (`gfem._engine.dispersion.blend_mass`).
        mu: Complex relative permeability, ``(n_seg,)``.
        sigma: Electrical conductivity, S/m, ``(n_seg,)``.
        faces: The mesh segment (a row of `gfem.Mesh.surface_elements`) of
            each of ``segments``.
        ends: The two end nodes, ``(2,)``.
        end_kinds: Each end's condition, one of `END_KINDS`.
        end_segments: The segment at each end, ``(2,)``.
        laws: ``(region, law)`` per region of the section whose eps_r is a
            `gfem.PermittivityLaw`; empty without one.
        law_index: ``(n_seg,)`` each segment's index in ``laws``, -1 off
            them; ``None`` without laws.
        blends: ``(region, ends)`` per region of the section that is a
            density blend with a permittivity-law end
            (`gfem.MaterialField.interpolate`), in region-tag order; empty
            without one. The segments of such a region hold the blend's
            high-frequency limit in ``eps``, and the line mode problem adds
            one pencil slot per susceptibility part of the blend
            (`blend_parts`).
        blend_index: ``(n_seg,)`` each segment's index in ``blends``, -1 off
            them; ``None`` without blends.
        blend_rho: ``(n_seg,)`` the density of each blend segment (0 off
            them); ``None`` without blends.
        grids: ``(region, field)`` per region of the section that is a layer
            grid (`gfem.design.LayerDensity`), in region-tag order; empty
            without one. The line mode problem samples the pixels at its own
            quadrature points, so the segments of such a region hold in
            ``eps``, ``mu`` and ``sigma`` the envelope of their values at the
            ``grid_rho`` samples: the largest real part, for the shift and the
            window.
        grid_index: ``(n_seg,)`` each segment's index in ``grids``, -1 off
            them; ``None`` without grids.
        grid_rho: ``(n_seg, n_samples)`` the density of each grid segment at
            samples along it, at least twice as dense as the pixels (0 off the
            grids); ``None`` without grids.
        cells: ``(n_seg,)`` the area element (a row of
            `gfem.Mesh.volume_elements`) behind each segment, the owner of its
            material values.
        symmetry_planes: The model's symmetry planes that cut the line (they
            meet it at an end of a segment), each with the side the mesh
            keeps; ``()`` without. The line is the meshed part of the full
            line, whose images number ``images``.
        bend: The `gfem.Bend` the section serves, in the line's frame (its
            ``outward`` is ``(+-1, 0)`` along ``t`` and its ``offset`` the
            reference arc's coordinate along ``outward``, its ``t`` times the
            sign of ``outward``), or ``None``.
    """

    port: WavePort
    scale: float
    origin: np.ndarray
    frame: np.ndarray
    points: np.ndarray
    segments: np.ndarray
    eps: np.ndarray
    mu: np.ndarray
    sigma: np.ndarray
    faces: np.ndarray
    ends: np.ndarray
    end_kinds: tuple[str, str]
    end_segments: np.ndarray
    laws: tuple[tuple[str, PermittivityLaw], ...] = ()
    law_index: np.ndarray | None = None
    cells: np.ndarray | None = None
    symmetry_planes: tuple = ()
    blends: tuple[tuple[str, Blend], ...] = ()
    blend_index: np.ndarray | None = None
    blend_rho: np.ndarray | None = None
    grids: tuple[tuple[str, MaterialField], ...] = ()
    grid_index: np.ndarray | None = None
    grid_rho: np.ndarray | None = None
    bend: SectionBend | None = None

    #: A line port has no impedance edges (the sweep's slow-wave bound).
    impedance_terms = ()
    #: Nor a perfectly matched layer: a 2D model refuses one.
    layer = None
    stretch = None

    @property
    def images(self) -> int:
        """The copies that make the full line: ``2**n`` for ``n`` planes."""
        return 2 ** len(self.symmetry_planes)

    @property
    def normal(self) -> np.ndarray:
        """Unit inward normal, global frame, ``(2,)``."""
        return self.frame[1]

    @property
    def diameter(self) -> float:
        """The line's length, local units."""
        return float(np.ptp(self.points))

    def bend_distance(self, points: np.ndarray | None = None) -> np.ndarray:
        r"""The distance :math:`\xi` of ``points`` (default the nodes) from the arc, m.

        Along the bend's ``outward``, which lies along the line:
        :math:`\xi = s\,(\pm t - \mathrm{offset})` with ``offset`` the arc's
        coordinate along ``outward`` (`SectionBend`); requires a bend.
        """
        bend = self.bend
        assert bend is not None  # noqa: S101 - callers check
        pts = self.points if points is None else points
        return (np.asarray(pts) * bend.outward[0] - bend.offset) * self.scale

    def bend_h_range(self, *, physical: bool = False) -> tuple[float, float]:
        r"""The extremes of :math:`h = 1 + \xi/R` over the line.

        ``physical`` is accepted for the planar section's signature: a line
        has no layer, so every node counts.
        """
        del physical
        bend = self.bend
        assert bend is not None  # noqa: S101 - callers check
        xi = self.bend_distance()
        return 1.0 + float(xi.min()) / bend.radius, 1.0 + float(xi.max()) / bend.radius

    @property
    def max_conductivity(self) -> float:
        """The largest conductivity over the section, S/m."""
        return float(self.sigma.max())

    def index_squared(
        self, sigma_term: float = 0.0, frequency: float | None = None
    ) -> tuple[float, float]:
        """Bounds on the squared bulk index over the section.

        Args:
            sigma_term: ``max_conductivity / (omega eps0)`` to add to ``|eps|``.
            frequency: Hz, where the laws are read (`eps_at`); without it, a
                law segment counts its eps_inf.

        Returns:
            ``max Re(eps) max Re(mu)`` (the shift) and ``(max |eps| +
            sigma_term) max |mu|`` (an upper bound on the ``|n|^2`` of any
            propagating mode).
        """
        eps = self.eps if frequency is None else self.eps_at(frequency)
        return (
            float(eps.real.max() * self.mu.real.max()),
            float((np.abs(eps).max() + sigma_term) * np.abs(self.mu).max()),
        )

    def eps_at(self, frequency: float) -> np.ndarray:
        r"""``eps`` with each law's permittivity at ``frequency`` (Hz).

        A blend segment reads its high-frequency limit plus the susceptibility
        parts of its density, :math:`\sum_p c_p\,X_p(\omega)`.
        """
        if not (self.laws or self.blends or self.law_grids):
            return self.eps
        eps = self.eps.copy()
        if self.laws:
            index = np.asarray(self.law_index)
            for g, chi in enumerate(self.susceptibilities(frequency)):
                eps[index == g] += chi
        omega = 2 * math.pi * frequency
        for parts in self.blend_parts:
            for part in parts:
                eps += part.c * part.chi(omega)
        for g in self.law_grids:
            rows = np.flatnonzero(np.asarray(self.grid_index) == g)
            eps[rows] = _envelope(self.grid_eps_at(g, rows, omega))
        return eps

    def grid_ends(self, g: int) -> Blend:
        """The blend of layer grid ``g`` (its ends, and where its pixels lie)."""
        ends = self.grids[g][1].blend_ends
        assert ends is not None  # noqa: S101 - `_grids` takes blends only
        return ends

    @functools.cached_property
    def law_grids(self) -> tuple[int, ...]:
        """The indices in ``grids`` of the layer grids with a permittivity-law end."""
        return tuple(g for g in range(len(self.grids)) if _has_law(self.grid_ends(g)))

    def grid_eps_at(self, g: int, rows: np.ndarray, omega: float) -> np.ndarray:
        r"""``(len(rows), n_samples)`` the permittivity of grid ``g`` at ``omega``.

        The blend's high-frequency limit plus its susceptibility parts, at the
        densities ``grid_rho`` of the segments ``rows``.
        """
        from gfem._engine.dispersion import (  # lazy: no engine at import
            BlendRegion,
            blend_mass,
            blend_parts,
        )

        region = self.grids[g][0]
        rho = np.asarray(self.grid_rho, float)[rows]
        ends = self.grid_ends(g)
        br = BlendRegion(region, ends, np.ones(rho.size, bool), rho.ravel())
        eps, _ = blend_mass(br)
        eps = eps.astype(complex)
        for part in blend_parts(br):
            eps += part.c * part.chi(omega)
        return eps.reshape(rho.shape)

    @functools.cached_property
    def blend_parts(self) -> tuple[list, ...]:
        """The susceptibility parts of each of ``blends`` (`gfem._engine.dispersion`).

        One list per entry, each part with its coefficient per segment (0 off
        the region). Read once: every frequency of a sweep asks.
        """
        from gfem._engine.dispersion import (  # lazy: no engine at import
            BlendRegion,
            blend_parts,
        )

        index = np.asarray(self.blend_index)
        return tuple(
            blend_parts(
                BlendRegion(region, ends, index == b, np.asarray(self.blend_rho, float))
            )
            for b, (region, ends) in enumerate(self.blends)
        )

    def susceptibilities(self, frequency: float) -> list[complex]:
        """The susceptibility chi of each of ``laws`` at ``frequency`` (Hz)."""
        from gfem._engine.dispersion import susceptibility  # lazy: no engine at import

        omega = 2 * math.pi * frequency
        return [susceptibility(law, omega) for _, law in self.laws]

    def check_frequencies(self, frequencies) -> None:
        """Raise where a law of the section cannot be solved (see `PortSection`).

        Raises:
            ValueError: A frequency lies on a lossless pole of a law or of an
                end of a blend, or a law or blend region has Re eps <= 0 there.
        """
        from gfem._port_section import check_blend_frequencies, check_law_frequencies

        check_law_frequencies(self.port, self.laws, self.susceptibilities, frequencies)
        check_blend_frequencies(
            self.port,
            self.blends,
            self.blend_index,
            lambda f: self.eps_at(f).real,
            frequencies,
        )
        if self.law_grids:
            self._check_grid_frequencies(frequencies)

    def _check_grid_frequencies(self, frequencies) -> None:
        """Poles of the law-end grids' ends, and Re eps <= 0 at their samples."""
        from gfem._port_section import check_blend_frequencies

        grids = tuple((self.grids[g][0], self.grid_ends(g)) for g in self.law_grids)
        index = np.full(len(self.eps), -1, np.int64)
        for k, g in enumerate(self.law_grids):
            index[np.asarray(self.grid_index) == g] = k

        def lowest(f: float) -> np.ndarray:
            out = np.zeros(len(self.eps))
            for g in self.law_grids:
                rows = np.flatnonzero(np.asarray(self.grid_index) == g)
                out[rows] = self.grid_eps_at(g, rows, 2 * math.pi * f).real.min(axis=1)
            return out

        check_blend_frequencies(self.port, grids, index, lowest, frequencies)

    def to_local(self, points_m: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Coordinates along ``t`` ``(n,)`` and distances along ``n`` of points (m)."""
        rel = np.asarray(points_m, float) / self.scale - self.origin
        return rel @ self.frame[0], rel @ self.frame[1]

    def to_global(self, local: np.ndarray) -> np.ndarray:
        """Global points (m) ``(n, 2)`` of coordinates along ``t``."""
        t = np.asarray(local, float)
        return (self.origin + t[:, None] * self.frame[0]) * self.scale


def _has_law(ends: Blend) -> bool:
    """Whether an end of the blend is a permittivity law."""
    return any(isinstance(e, PermittivityLaw) for e in (ends.void, ends.solid))


def _envelope(values: np.ndarray) -> np.ndarray:
    """Per row of ``(rows, n_samples)``, the sample with the largest real part."""
    values = np.asarray(values)
    return values[np.arange(len(values)), values.real.argmax(axis=1)]


def line_elements(model: Model, port: WavePort) -> tuple[np.ndarray, np.ndarray]:
    """The mesh segments of the line port, and the area element behind each.

    Rows of `gfem.Mesh.surface_elements` and of `gfem.Mesh.volume_elements`,
    from the topology alone (no material values).
    """
    mesh = model.mesh
    topology = mesh._topology  # noqa: SLF001 - the role arrays of a 2D mesh
    active = model._domain.active  # noqa: SLF001
    tag = mesh.region(port.surface).tag
    nb = topology.surface_neighbours
    sel = np.flatnonzero(topology.surface_tags == tag)
    side_ok = (nb[sel] >= 0) & active[np.maximum(nb[sel], 0)]
    one = side_ok.sum(axis=1) == 1
    sel, side_ok = sel[one], side_ok[one]
    cells = np.where(side_ok[:, 0], nb[sel, 0], nb[sel, 1])
    return sel, cells


def line_section(
    model: Model, port: WavePort, *, geometry: bool = False, bend: Bend | None = None
) -> LineSection:
    """Extract the cross-section of the line port ``port`` from a 2D ``model``.

    With ``geometry``, the materials are vacuum and no law: the line's mesh and
    ends alone, which need no material value. ``bend`` is the guide's
    `gfem.Bend`, kept in the line's frame once it passes `_line_bend`.

    Raises:
        PortGeometryError: The line is not straight, not one connected line,
            or has the solve domain on both sides.
        ValueError: With a ``bend``, as `_line_bend`.
        NotImplementedError: A ``bend`` beside an absorbing end or a symmetry
            plane that cuts the line.
    """
    mesh = model.mesh
    topology = mesh._topology  # noqa: SLF001 - the role arrays of a 2D mesh
    scale = LENGTH_UNITS[mesh.length_unit]
    nodes = np.asarray(mesh.nodes, float) / scale
    sel, cells = line_elements(model, port)
    segs = topology.surface_elements[sel]

    used, local = np.unique(segs, return_inverse=True)
    local = local.reshape(-1, 2)
    xy = nodes[used]
    origin = xy.mean(axis=0)
    *_, vt = np.linalg.svd(xy - origin, full_matrices=False)
    tangent = vt[0]
    normal = np.array([-tangent[1], tangent[0]])
    length = float(np.ptp((xy - origin) @ tangent))
    off = float(np.abs((xy - origin) @ normal).max())
    from gfem._port_section import PLANE_RTOL

    if off > PLANE_RTOL * length:
        raise PortGeometryError(
            f"WavePort {port.name!r}: line {port.surface!r} is not straight (its "
            f"nodes are up to {off * scale:.3g} m off their best-fit line). A line "
            "port must be one straight segment of the boundary; split the line "
            "in gmsh."
        )
    centroid = nodes[topology.volume_elements[cells]].mean(axis=1)
    inward = np.sign((centroid - nodes[segs].mean(axis=1)) @ normal)
    if not (inward == inward[0]).all():  # pragma: no cover - an exterior line
        raise PortGeometryError(
            f"WavePort {port.name!r}: the solve domain lies on both sides of "
            f"{port.surface!r}; a line port must face the domain from one side."
        )
    normal = normal * inward[0]
    tangent = np.array([normal[1], -normal[0]])  # t x n = +z
    frame = np.stack([tangent, normal])
    points = (xy - origin) @ tangent

    degree = np.bincount(local.ravel(), minlength=len(used))
    ends = np.flatnonzero(degree == 1)
    if len(ends) != 2 or (degree > 2).any():
        raise PortGeometryError(
            f"WavePort {port.name!r}: line {port.surface!r} is not one connected "
            "line (its segments have "
            f"{len(ends)} free ends). A line port must be one straight segment "
            "of the boundary; give each piece a port of its own."
        )
    ends = ends[np.argsort(points[ends])]
    end_segments = np.array([np.flatnonzero((local == e).any(axis=1))[0] for e in ends])
    grid_rho = None
    if geometry:
        eps, mu = np.ones(len(cells), complex), np.ones(len(cells), complex)
        sigma, laws, law_index = np.zeros(len(cells)), (), None
    else:
        grid_rho = _grid_samples(model, cells, (points[local], origin, frame[0], scale))
        eps, mu, sigma = _materials(model, port, cells, grid_rho)
        laws, law_index = _laws(model, cells)
    blends, blend_index, blend_rho = (
        ((), np.full(len(cells), -1, np.int64), np.zeros(len(cells)))
        if geometry
        else _blends(model, cells)
    )
    grids, grid_index = (
        ((), np.full(len(cells), -1, np.int64)) if geometry else _grids(model, cells)
    )
    end_kinds = _end_kinds(model, port, used[ends])
    _check_blend_ends(port, end_kinds, end_segments, blends, blend_index)
    _check_grid_ends(port, end_kinds, end_segments, grids, grid_index)
    planes = _symmetry.cutting(model, port.surface)
    section_bend = (
        None
        if bend is None
        else _line_bend(bend, port, (origin, frame, points, scale), end_kinds, planes)
    )
    return LineSection(
        port=port,
        scale=scale,
        origin=origin,
        frame=frame,
        points=points,
        segments=local,
        eps=eps,
        mu=mu,
        sigma=sigma,
        faces=sel,
        ends=ends,
        end_kinds=end_kinds,
        end_segments=end_segments,
        laws=laws,
        law_index=law_index if laws else None,
        cells=cells,
        symmetry_planes=planes,
        blends=blends,
        blend_index=blend_index if blends else None,
        blend_rho=blend_rho if blends else None,
        grids=grids,
        grid_index=grid_index if grids else None,
        grid_rho=grid_rho if grids else None,
        bend=section_bend,
    )


def _line_bend(
    bend: Bend,
    port: WavePort,
    line: tuple[np.ndarray, np.ndarray, np.ndarray, float],
    end_kinds: tuple[str, str],
    planes: tuple,
) -> SectionBend:
    r"""The bend in the line's frame, once the line can carry it.

    A 2D model bends in its own plane, so ``outward`` must lie along the line
    (:math:`\pm\hat t`) and the arc's point on the line (its ``z`` is
    ignored). The line is closed: an absorbing end is a normal-incidence
    condition, wrong for the glancing cylindrical wave, and a line has no
    perfectly matched layer.

    Args:
        bend: The bend.
        port: The line's wave port, for messages.
        line: The line's ``origin``, ``frame``, node coordinates ``points``
            along ``t`` and ``scale``.
        end_kinds: The condition of each end.
        planes: The symmetry planes that cut the line.

    Raises:
        ValueError: ``outward`` is not along the line, ``at`` is off the line,
            or :math:`h = 1 + \xi/R` is not positive over the line.
        NotImplementedError: An absorbing end, or a symmetry plane cutting the
            line.
    """
    from gfem._port_section import _BEND_PLANE_TOL, PLANE_RTOL, SectionBend

    origin, frame, points, scale = line
    outward = np.asarray(bend.outward, float)
    along = float(outward[:2] @ frame[0])
    across = float(outward[:2] @ frame[1])
    if abs(across) > _BEND_PLANE_TOL or abs(outward[2]) > _BEND_PLANE_TOL:
        raise ValueError(
            f"WavePort {port.name!r}: Bend.outward {bend.outward} does not lie "
            "along the line port: a 2D model bends in its own plane, so outward "
            "is the direction of the line (plus or minus), from the axis of the "
            f"bend through the guide. Its components along the line, the port "
            f"normal and z are {along:.3g}, {across:.3g} and {outward[2]:.3g}."
        )
    sign = 1.0 if along > 0 else -1.0
    rel = np.asarray(bend.at, float)[:2] / scale - origin
    length = float(np.ptp(points))
    if abs(rel @ frame[1]) > PLANE_RTOL * length:
        raise ValueError(
            f"WavePort {port.name!r}: Bend.at {tuple(float(v) for v in bend.at)} is "
            f"{abs(rel @ frame[1]) * scale:.3g} m off the line of the port; give "
            "a point of the reference arc on that line (its z is ignored)."
        )
    if "absorbing" in end_kinds:
        raise NotImplementedError(
            f"WavePort {port.name!r}: a bent line port has no Absorbing end in "
            "this version: the straight line's admittance end is a "
            "normal-incidence condition, wrong for the glancing wave of a "
            "bend. Close the line with PEC or PMC ends, or solve the 3D "
            "section with a gfem.PML for the radiation loss."
        )
    if planes:
        raise NotImplementedError(
            f"WavePort {port.name!r}: a symmetry plane cuts the bent line port; "
            "a bend breaks the mirror symmetry about a plane normal to the "
            "line. Model the whole line."
        )
    # the offset is the arc's coordinate along outward, as on a planar
    # section: xi = s (sign t - offset) = s sign (t - t_arc)
    section_bend = SectionBend(
        radius=float(bend.radius),
        outward=(sign, 0.0),
        offset=sign * float(rel @ frame[0]),
    )
    xi = (points * sign - section_bend.offset) * scale
    h_min = 1.0 + float(xi.min()) / bend.radius
    if h_min <= 0:
        raise ValueError(
            f"WavePort {port.name!r}: the bend of radius {bend.radius:.6g} m "
            f"reaches its own axis: the section extends {float(xi.min()):.6g} m "
            f"from the reference arc along outward and the axis lies at "
            f"{-bend.radius:.6g} m, so the minimum of h = 1 + xi/R is "
            f"{h_min:.3g} <= 0. Use a radius larger than the section's extent "
            "on the inner side."
        )
    return section_bend


def _region_names(model: Model) -> dict[int, str]:
    mesh = model.mesh
    return mesh._region_names()  # noqa: SLF001


def _grid_fields(model: Model, cells: np.ndarray):
    """``(region, field, rows)`` of each layer-grid region beside the line."""
    mesh = model.mesh
    names = _region_names(model)
    region_of = mesh._topology.volume_tags[cells]  # noqa: SLF001
    out = []
    for rtag in np.unique(region_of):
        region = names[int(rtag)]
        material = model.materials[region]
        if (
            isinstance(material, MaterialField)
            and material.blend_ends is not None
            and material.blend_ends.pixels is not None
        ):
            out.append((region, material, np.flatnonzero(region_of == rtag)))
    return out


def _grids(model: Model, cells: np.ndarray):
    """The section's layer grids, ``((region, field), ...)``, each segment's index."""
    index = np.full(len(cells), -1, np.int64)
    grids = []
    for region, field, rows in _grid_fields(model, cells):
        index[rows] = len(grids)
        grids.append((region, field))
    return tuple(grids), index


def _grid_samples(model: Model, cells: np.ndarray, line) -> np.ndarray | None:
    """The density of each grid segment at samples along it, ``(n_seg, n)``.

    ``line`` is ``(t, origin, tangent, scale)``: each segment's end
    coordinates ``(n_seg, 2)`` along the line and the line's frame. The
    samples are at least twice as dense as the pixels, so every pixel stencil
    a point of the segment reads is visited (the density is the bilinear map
    of the pixels, `gfem.design._bilinear`). ``None`` without a grid.
    """
    from gfem.design import _bilinear  # lazy: no design at import

    t, origin, tangent, scale = line
    fields = _grid_fields(model, cells)
    if not fields:
        return None
    length = np.abs(t[:, 1] - t[:, 0]) * scale
    n = max(
        9,
        *(
            2 * int(np.ceil(length[rows].max() / field.blend_ends.pixels.pitch)) + 3
            for _, field, rows in fields
        ),
    )
    frac = np.linspace(0.0, 1.0, n)
    out = np.zeros((len(cells), n))
    for _, field, rows in fields:
        geometry = field.blend_ends.pixels
        along = t[rows, :1] + (t[rows, 1:] - t[rows, :1]) * frac
        xy = (origin + along[..., None] * tangent) * scale
        index, weight = _bilinear(
            xy.reshape(-1, 2),
            np.asarray(geometry.origin),
            geometry.pitch,
            geometry.shape,
            geometry.periodic,
        )
        pixels = np.asarray(field.blend, dtype=float).ravel()
        out[rows] = (pixels[index] * weight).sum(axis=1).reshape(len(rows), n)
    return out


def _materials(
    model: Model, port: WavePort, cells: np.ndarray, grid_rho: np.ndarray | None = None
):
    """Per-segment ``(eps, mu, sigma)`` from the area elements behind them.

    A layer grid's segments hold the envelope of their values at the
    ``grid_rho`` samples (the largest real part of each).
    """
    from gfem._engine.coefficients import refuse_mu_law
    from gfem._port_section import _field, _permittivity

    mesh = model.mesh
    names = _region_names(model)
    region_of = mesh._topology.volume_tags[cells]  # noqa: SLF001
    n = len(cells)
    eps = np.zeros(n, complex)
    mu = np.zeros(n, complex)
    sigma = np.zeros(n)
    for rtag in np.unique(region_of):
        region = names[int(rtag)]
        rows = np.flatnonzero(region_of == rtag)
        material = model.materials[region]
        refuse_mu_law(material, f"WavePort {port.name!r}'s line section", region)
        if isinstance(material, Material):
            refuse_temperature_law(
                material, "conductivity", region, "The line section of a port mode"
            )
            eps[rows] = _permittivity(material)[0][0, 0]
            mu[rows] = complex(np.asarray(material.mu_r, complex))
            sigma[rows] = float(np.asarray(material.conductivity, float))
            continue
        if not isinstance(material, MaterialField):  # pragma: no cover
            raise TypeError(f"Unknown material type {type(material).__name__}.")
        if material.blend_ends is not None and material.blend_ends.pixels is not None:
            eps[rows], mu[rows], sigma[rows] = _grid_envelope(
                region, material.blend_ends, np.asarray(grid_rho)[rows]
            )
            continue
        pos = np.searchsorted(mesh.elements(region), cells[rows])
        tan = _field(material, "tan_delta", 0.0, pos).real
        limit = (
            _field(material, "eps_r", 1.0, pos)
            if material.blend_ends is None
            else _blend_limit(material, region, pos)
        )
        eps[rows] = limit * (1 - 1j * tan)
        mu[rows] = _field(material, "mu_r", 1.0, pos)
        sigma[rows] = _field(material, "conductivity", 0.0, pos).real
    return eps, mu, sigma


def _grid_envelope(region: str, ends: Blend, rho: np.ndarray):
    """``(eps, mu, sigma)`` of a grid's segments from their ``(rows, n)`` densities.

    Each is the sample with the largest real part (the shift and the window
    read maxima); a law end's permittivity is its high-frequency limit.
    """
    from gfem._engine import points  # lazy: no engine at import
    from gfem._engine.dispersion import BlendRegion, blend_mass

    flat = rho.ravel()
    if _has_law(ends):
        limit, _ = blend_mass(BlendRegion(region, ends, np.ones(flat.size, bool), flat))
    else:
        limit, _ = points.constant_permittivity(ends, flat)
    eps = np.asarray(limit, complex).reshape(rho.shape)
    mu = np.asarray(points.other(ends, "mu_r", flat, 1.0)[0], complex)
    sigma = np.asarray(points.other(ends, "conductivity", flat, 0.0)[0], float)
    return (
        _envelope(eps),
        _envelope(mu.reshape(rho.shape)),
        sigma.reshape(rho.shape).max(axis=1),
    )


def _laws(model: Model, cells: np.ndarray):
    """The section's laws, ``((region, law), ...)``, and each segment's index."""
    names = _region_names(model)
    laws: list[tuple[str, PermittivityLaw]] = []
    index = np.full(len(cells), -1, np.int64)
    region_of = model.mesh._topology.volume_tags[cells]  # noqa: SLF001
    for rtag in np.unique(region_of):
        region = names[int(rtag)]
        material = model.materials[region]
        if isinstance(material, Material) and isinstance(
            material.eps_r, PermittivityLaw
        ):
            index[region_of == rtag] = len(laws)
            laws.append((region, material.eps_r))
    return tuple(laws), index


def _blends(model: Model, cells: np.ndarray):
    """The section's law blends, ``((region, ends), ...)``, index and densities.

    ``cells`` are the area elements behind the segments. Per segment: the
    index of its region's entry (-1 off the blend regions) and its element's
    density (0 off them), in region-tag order. A layer grid is not a blend of
    a density per element: `_grids` holds it.
    """
    mesh = model.mesh
    names = _region_names(model)
    blends: list[tuple[str, Blend]] = []
    index = np.full(len(cells), -1, np.int64)
    rho = np.zeros(len(cells))
    region_of = mesh._topology.volume_tags[cells]  # noqa: SLF001
    for rtag in np.unique(region_of):
        region = names[int(rtag)]
        material = model.materials[region]
        if (
            not (
                isinstance(material, MaterialField) and material.blend_ends is not None
            )
            or material.blend_ends.pixels is not None
        ):
            continue
        rows = region_of == rtag
        pos = np.searchsorted(mesh.elements(region), cells[rows])
        index[rows] = len(blends)
        rho[rows] = np.asarray(material.blend, dtype=float)[pos]
        blends.append((region, material.blend_ends))
    return tuple(blends), index, rho


def _blend_limit(material: MaterialField, region: str, pos: np.ndarray) -> np.ndarray:
    """The high-frequency limit of a law blend at its elements ``pos``, complex."""
    from gfem._engine.dispersion import BlendRegion, blend_mass  # lazy: no engine

    ends = material.blend_ends
    assert ends is not None  # noqa: S101 - callers check
    rho = np.asarray(material.blend, dtype=float)[pos]
    everywhere = np.ones(len(rho), bool)
    limit, _ = blend_mass(BlendRegion(region, ends, everywhere, rho))
    return limit.astype(complex)


def _check_blend_ends(port, end_kinds, end_segments, blends, blend_index) -> None:
    """Refuse an absorbing end on a segment of a law blend.

    Raises:
        NotImplementedError: An end is absorbing and its segment is a blend's:
            its admittance would follow the density at every frequency.
    """
    for kind, seg in zip(end_kinds, end_segments, strict=True):
        if kind == "absorbing" and blend_index[seg] >= 0:
            raise NotImplementedError(
                f"WavePort {port.name!r}: an absorbing end of the line "
                f"{port.surface!r} lies on region {blends[blend_index[seg]][0]!r}, "
                "a density blend with a permittivity-law end: an absorbing "
                "boundary on a blend is not supported. Put a constant layer "
                "between the design region and the boundary."
            )


def _check_grid_ends(port, end_kinds, end_segments, grids, grid_index) -> None:
    """Refuse an absorbing end on a segment of a layer grid.

    Raises:
        NotImplementedError: An end is absorbing and its segment is a grid's:
            its admittance would follow the density sampled at the end.
    """
    for kind, seg in zip(end_kinds, end_segments, strict=True):
        if kind == "absorbing" and grid_index[seg] >= 0:
            raise NotImplementedError(
                f"WavePort {port.name!r}: an absorbing end of the line "
                f"{port.surface!r} lies on region {grids[grid_index[seg]][0]!r}, "
                "a layer-grid design: an absorbing boundary on a design is not "
                "supported. Put a constant layer between the design region and "
                "the boundary."
            )


def _end_kinds(model: Model, port: WavePort, nodes: np.ndarray) -> tuple[str, str]:
    """The condition of the lines that meet each of the end ``nodes`` (gfem).

    Another line meets an end when one of its segments holds the end node and
    borders the solve domain. Its kind follows the 3D port section's rule
    (another wave port and ``pec_edges`` are PEC), with the precedence of
    `END_KINDS`.
    """
    from gfem._port_section import _edge_kinds

    mesh = model.mesh
    topology = mesh._topology  # noqa: SLF001
    nb = topology.surface_neighbours
    active = model._domain.active  # noqa: SLF001
    touches = ((nb >= 0) & active[np.maximum(nb, 0)]).any(axis=1)
    other = (topology.surface_tags != mesh.region(port.surface).tag) & touches
    names = mesh._region_names(surfaces=True)  # noqa: SLF001
    kinds = _edge_kinds(model, port)
    out = []
    for node in nodes:
        meeting = other & (topology.surface_elements == node).any(axis=1)
        found = {
            "absorbing" if kind == "absorbing2" else kind
            for kind in (
                kinds.get(names[int(t)])
                for t in np.unique(topology.surface_tags[meeting])
            )
        }
        out.append(next((k for k in END_KINDS if k in found), "pmc"))
    return out[0], out[1]


#: The material properties the port mode problem reads.
_PORT_PROPERTIES = ("eps_r", "mu_r", "tan_delta", "conductivity")


def _exact(value: object) -> str:
    """A string that holds ``value`` bit for bit.

    Floats and complex numbers through ``float.hex`` (the repr of a float is
    shortest-round-trip, but that of an array rounds), arrays through their
    dtype, shape and bytes, dataclasses and containers through their parts.
    """
    if isinstance(value, (bool, int, str, type(None))):
        return repr(value)
    if isinstance(value, (float, np.floating)):
        return float(value).hex()
    if isinstance(value, (complex, np.complexfloating)):
        z = complex(value)  # type: ignore[arg-type]
        return f"{float(z.real).hex()}{float(z.imag).hex()}j"
    if isinstance(value, (tuple, list)):
        return "(" + ",".join(map(_exact, value)) + ")"
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        parts = (
            f"{f.name}={_exact(getattr(value, f.name))}"
            for f in dataclasses.fields(value)
        )
        return f"{type(value).__name__}({','.join(parts)})"
    array = np.asarray(value)
    if array.dtype == object:  # pragma: no cover - a type the ends do not hold
        raise TypeError(f"_exact: no exact key for a {type(value).__name__}.")
    data = np.ascontiguousarray(array).tobytes().hex()
    return f"{array.dtype.str}{array.shape}{data}"


def blend_key_parts(material: MaterialField, pos: np.ndarray) -> tuple[str, ...]:
    """What a blend adds to a section key: its ends and the density it reads.

    The ends (both permittivities, the scheme, the penalty, the other
    properties and a layer grid's geometry) bit for bit, then the density: its
    values at the section's elements ``pos`` (positions in the region) for a
    density per element, the whole pixel array for a layer grid (its pixels
    are sampled at the quadrature points of every element it covers). A
    density that differs on those elements gives another key; one that differs
    elsewhere does not. Empty for a field that is not a blend.

    Raises:
        TypeError: The density is traced: it has no value to key on.
    """
    ends = material.blend_ends
    if ends is None:
        return ()
    if is_traced(material.blend):
        raise TypeError(
            "port section key: a traced blend density has no key; build the "
            "section uncached."
        )
    rho = np.asarray(material.blend, float)
    if ends.pixels is None and rho.ndim == 1:
        rho = rho[pos]
    return ("blend", _exact(ends), _exact(rho))


def line_section_key(model: Model, port: WavePort, bend: Bend | None = None) -> str:
    """A digest of what `line_section` reads of ``model`` beyond its mesh.

    As `gfem._port_section.port_section_key`: the length unit, the solve
    domain, the port, every electromagnetic boundary condition and port (at
    zero offset), and the material values of the solve-domain area elements
    beside the line; of a blend, its ends and its density there (a layer
    grid's whole pixel array); and a ``bend``'s radius, direction and point,
    so a bent line and a straight one never share a cache entry.

    Raises:
        TypeError: The ``bend``'s radius or point is traced.
    """
    mesh = model.mesh
    topology = mesh._topology  # noqa: SLF001
    domain = model._domain  # noqa: SLF001
    digest = hashlib.blake2b(digest_size=16)

    def add(*parts: object) -> None:
        digest.update(repr(parts).encode())

    # the offsets enter only the de-embedding, never the section
    add(
        mesh.length_unit,
        domain.excluded,
        offset_free(port),
        tuple(map(offset_free, model.ports)),
    )
    add(tuple(b for b in model.boundaries if physics_of(b) == "em"))
    # what the section carries of the planes; nothing, for a model without
    if model.symmetry_planes:
        add("symmetry", _symmetry.sided(model))
    if bend is not None:
        # exact: the repr rounds the radius to 6 digits and hides a traced one
        if is_traced(bend.radius) or is_traced(bend.at):
            raise TypeError(
                "line_section_key: a traced bend radius or point has no key; "
                "build the section uncached."
            )
        add(
            "bend",
            float(bend.radius).hex(),
            bend.outward,
            tuple(float(v) for v in bend.at),
        )
    nb = topology.surface_neighbours[mesh.elements(port.surface)]
    cells = np.unique(nb[(nb >= 0) & domain.active[np.maximum(nb, 0)]])
    names = _region_names(model)
    region_of = topology.volume_tags[cells]
    for rtag in np.unique(region_of):
        region = names[int(rtag)]
        material = model.materials[region]
        add(region, type(material).__name__)
        if isinstance(material, Material):
            add(*(getattr(material, n) for n in _PORT_PROPERTIES))
            continue
        pos = np.searchsorted(mesh.elements(region), cells[region_of == rtag])
        add(*blend_key_parts(material, pos))
        for name in _PORT_PROPERTIES:
            value = getattr(material, name)
            if value is None:
                add(name, None)
                continue
            values = np.asarray(value)
            if values.ndim == 1:
                values = values[pos]
            add(name, values.dtype.str, values.shape)
            digest.update(np.ascontiguousarray(values).tobytes())
    return digest.hexdigest()
