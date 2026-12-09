"""Line integrals of a port mode along a path: voltage, current and their rows.

A voltage path or a current path across a wave port's section is a fixed set of
Gauss-Legendre points on the section (`path_rule`) that the mode's field is
read at. This module holds that rule and its refusals (a path off the section,
or through a perfectly matched layer), the functionals of a basis of modes along
it (`voltage_functional`, `current_functionals`), the voltage and current of
fields given by coordinates on that basis (`path_voltage`, `path_current`), and
the same integrals as rows over the degrees of freedom (`voltage_row`,
`path_rows`), which a traced mode contracts with its own vector.
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Callable, Sequence
from typing import Any

import numpy as np
import scipy.constants

from gfem import _symmetry
from gfem._engine.line_mode import ModeSpace
from gfem._engine.port_mode import PortModeSpace
from gfem._port_section import PLANE_RTOL, PortSection

__all__ = [
    "current_functionals",
    "impedance",
    "layer_regions",
    "path_current",
    "path_rows",
    "path_rule",
    "path_voltage",
    "planar",
    "refuse_layer_path",
    "refuse_outside_path",
    "voltage_functional",
    "voltage_row",
]

# Gauss-Legendre rule for path line integrals: points per piece, pieces.
_GAUSS = np.polynomial.legendre.leggauss(4)
_PIECES = 32


def planar(space: ModeSpace) -> PortModeSpace:
    """``space`` as a planar port's: a voltage or current path needs one.

    Raises:
        TypeError: ``space`` is a line port's (a 2D model refuses its paths).
    """
    if not isinstance(space, PortModeSpace):
        raise TypeError(
            f"WavePort {space.section.port.name!r} is a line port: its mode has no "
            "voltage or current path."
        )
    return space


def voltage_functional(
    space: PortModeSpace, basis: np.ndarray, rule: tuple[np.ndarray, np.ndarray]
) -> np.ndarray:
    r""":math:`V = \int E \cdot dl` along the voltage path for each basis column."""
    pts, wts = rule
    e = space.evaluate(basis.T, pts)
    return np.einsum("kpc,pc->k", e, wts)


def voltage_row(
    space: PortModeSpace, rule: tuple[np.ndarray, np.ndarray]
) -> np.ndarray:
    r""":math:`V = \int E \cdot dl` as a vector on the free DOFs.

    The row of `voltage_functional`.
    """
    pts, wts = rule
    dofs, weights = space.point_columns(pts)
    row = np.zeros(space.space.ndof, complex)
    np.add.at(row, dofs, np.einsum("pc,pcl->pl", wts, weights))
    return row[space.free]


def path_rule(
    section: PortSection,
    path: np.ndarray,
    name: str,
    what: str = "voltage_path",
    subject: str = "WavePort",
) -> tuple[np.ndarray, np.ndarray]:
    r"""Plane points and weights (local direction x length, m) of a path.

    ``name`` is the wave port the path belongs to, ``what`` the path's name
    and ``subject`` what reads it, for messages.

    A path is a path of the full device. On a section cut by symmetry planes
    its parts in the images are read where the meshed part has them: the path
    is split where it crosses a plane, each piece is reflected onto the meshed
    side, and its weights carry the parity of the field it reads,
    :math:`\int_\text{image} E\cdot dl = \sigma_g \int_{g\,\text{seg}} E\cdot dl`
    for a voltage path and :math:`\sigma_g \det R_g` instead of :math:`\sigma_g`
    for a current path (``what == "current_path"``).

    Raises:
        ValueError: The path leaves the port plane, has points outside the
            port section or passes through a perfectly matched layer, an
            end of it lies on a symmetry plane that does not contain all of
            it, or it lies in a plane whose wall makes it read zero.
    """
    path = np.asarray(path, float)
    _local, dist = section.to_local(path)
    if (np.abs(dist) > 1e-5 * section.diameter).any():
        raise ValueError(
            f"WavePort {name!r}: {what} leaves the port plane; "
            "give points (m) on the port surface."
        )
    quantity = "B" if what == "current_path" else "E"
    x, w = _GAUSS
    pts, wts = [], []
    for p, q, sign in _pieces(
        section, path, name=name, what=what, subject=subject, quantity=quantity
    ):
        d_local = section.frame @ (q - p)
        for k in range(_PIECES):
            s = (k + (x + 1) / 2) / _PIECES
            pts.append(section.to_local(p + np.outer(s, q - p))[0])
            wts.append(sign * np.outer(w / (2 * _PIECES), d_local))
    pts = np.concatenate(pts)
    refuse_outside_path(section, pts, name, what, subject)
    refuse_layer_path(section, pts, name, what, subject)
    return pts, np.concatenate(wts)


def _pieces(
    section: PortSection,
    path: np.ndarray,
    *,
    name: str,
    what: str,
    subject: str,
    quantity: str,
) -> list[tuple[np.ndarray, np.ndarray, float]]:
    """The pieces ``(start, end, sign)`` of a path folded onto the meshed side.

    Without symmetry planes the segments of ``path``, signed 1. With planes,
    each segment is cut where it crosses a plane and every piece is reflected
    through the planes it lies beyond (`gfem._symmetry.fold`); the sign is the
    parity of ``quantity`` in that image.
    """
    segments = list(itertools.pairwise(path))
    carried = section.symmetry_planes
    if not carried:
        return [(p, q, 1.0) for p, q in segments]
    planes = tuple(plane for plane, _ in carried)
    sides = tuple(side for _, side in carried)
    axes = ["xyz".index(plane.axis) for plane in planes]
    # the tolerance of the section's own plane test (a node error of the mesh
    # over the section's size, in m)
    tol = PLANE_RTOL * section.diameter * section.scale
    _refuse_plane_ends(
        planes, axes, path, tol=tol, name=name, what=what, subject=subject
    )
    pieces = []
    for p, q in segments:
        cuts = {0.0, 1.0}
        for plane, k in zip(planes, axes, strict=True):
            if abs(q[k] - p[k]) > tol:
                t = (plane.position - p[k]) / (q[k] - p[k])
                if 0.0 < t < 1.0:
                    cuts.add(t)
        for t0, t1 in itertools.pairwise(sorted(cuts)):
            a, b = p + t0 * (q - p), p + t1 * (q - p)
            mid = (a + b) / 2
            for plane, k in zip(planes, axes, strict=True):
                if abs(mid[k] - plane.position) <= tol:
                    mid[k] = plane.position  # on the plane: in no image
            _, image = _symmetry.fold(planes, sides, mid)
            image = np.asarray(image)
            for flag, k, plane in zip(image, axes, planes, strict=True):
                if flag:
                    a[k] = 2 * plane.position - a[k]
                    b[k] = 2 * plane.position - b[k]
            sign = float(_symmetry.image_signs(planes, image, quantity, vector=False))
            pieces.append((a, b, sign))
    return pieces


def _refuse_plane_ends(planes, axes, path, *, tol, name, what, subject) -> None:
    """Refuse a path that is half of a full-device path, or reads zero."""
    for plane, k in zip(planes, axes, strict=True):
        where = f"the {plane.wall} symmetry plane {plane.axis} = {plane.position:.6g} m"
        on = np.abs(path[:, k] - plane.position) <= tol
        if on.all():
            if (plane.wall, what) in (("PEC", "voltage_path"), ("PMC", "current_path")):
                field = "electric" if what == "voltage_path" else "magnetic"
                raise ValueError(
                    f"{subject}: {what} on port {name!r} lies in {where}, "
                    f"where the tangential {field} field is zero: its "
                    "integral reads nothing. Move the path off the plane."
                )
        elif on[0] or on[-1]:
            raise ValueError(
                f"{subject}: {what} on port {name!r} ends on {where}: it is half "
                "of a path of the full device, and its impedance would be off by "
                "the number of images. Start the path on the conductor's edge off "
                "the plane, or extend it across the plane."
            )


#: Barycentric slack of a path point at the rim of the port section.
_RIM_TOL = 1e-6


def refuse_outside_path(
    section: PortSection, local: np.ndarray, name: str, what: str, subject: str
) -> None:
    """Raise if a path has points outside the port section's triangles.

    The path is a fixed set of points that the field is read at: off the
    section the mode has no field, and a design that moves the face under a
    path would integrate a segment that is no longer there.
    """
    pts = section.points
    tri = section.triangles
    a = pts[tri[:, 0]]
    e1, e2 = pts[tri[:, 1]] - a, pts[tri[:, 2]] - a
    det = e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0]
    step = max(1, 2_000_000 // max(len(tri), 1))
    outside = []
    for start in range(0, len(local), step):
        d = local[start : start + step, None, :] - a[None]
        l1 = (d[..., 0] * e2[:, 1] - d[..., 1] * e2[:, 0]) / det
        l2 = (e1[:, 0] * d[..., 1] - e1[:, 1] * d[..., 0]) / det
        inside = (l1 >= -_RIM_TOL) & (l2 >= -_RIM_TOL) & (1 - l1 - l2 >= -_RIM_TOL)
        outside.extend(start + np.flatnonzero(~inside.any(axis=1)))
    if not outside:
        return
    first = section.to_global(local[outside[:1]])[0]
    raise ValueError(
        f"{subject}: {what} on port {name!r} has {len(outside)} of its sample "
        f"points outside the port section, the first at ({first[0]:.6g}, "
        f"{first[1]:.6g}, {first[2]:.6g}) m. The mode has no field there: keep the "
        "path on the port face, between the conductors it joins."
    )


def refuse_layer_path(
    section: PortSection, local: np.ndarray, name: str, what: str, subject: str
) -> None:
    """Raise if a path's points lie beyond a face of the layer's interior box.

    The field there is the stretched one, so a line integral along real
    coordinates is not a voltage or a current.
    """
    names = layer_regions(section, local)
    if names:
        raise ValueError(
            f"{subject}: {what} on port {name!r} passes through the perfectly "
            f"matched layer ({names}), where the field is not physical. Keep the "
            "path in the physical part of the port face."
        )


def layer_regions(section: PortSection, local: np.ndarray) -> str:
    """The layer regions beyond whose interior faces plane points lie, or ``""``."""
    stretch = section.stretch
    if stretch is None:
        return ""
    points = section.to_global(local)
    tol = PLANE_RTOL * section.diameter * section.scale
    regions = [
        r
        for side in stretch.layers.sides
        if (side.sign * (points[:, side.axis] - side.face) > tol).any()
        for r in side.regions
    ]
    return ", ".join(map(repr, dict.fromkeys(regions)))


def path_voltage(
    space: PortModeSpace,
    basis: np.ndarray,
    coords: np.ndarray,
    path: np.ndarray,
    name: str,
    *,
    subject: str = "WavePort",
) -> np.ndarray:
    r""":math:`V = \int E \cdot dl` along ``path`` (m) of each field.

    The field of row ``i`` is ``basis @ coords[i]``.

    ``name`` is the wave port the field belongs to and ``subject`` what
    reads it, for messages.
    """
    rule = path_rule(space.section, path, name, subject=subject)
    return coords @ voltage_functional(space, basis, rule)


def path_current(
    space: PortModeSpace,
    basis: np.ndarray,
    coords: np.ndarray,
    *,
    gamma: np.ndarray,
    frequency: np.ndarray,
    path: np.ndarray,
    name: str,
    subject: str = "WavePort",
) -> np.ndarray:
    r""":math:`I = \int H \cdot dl` along ``path`` (m) of each field.

    The field of row ``i`` is ``basis @ coords[i]``, with
    :math:`H_t = \frac{i}{\omega \mu_0} \nu (\nabla E_n + \gamma E_t)
    \times n` (`PortModeSpace.magnetic_parts`), at the propagation constant
    ``gamma[i]`` (1/m) and ``frequency[i]`` (Hz). ``name`` is the wave port
    the field belongs to and ``subject`` what reads it, for messages.
    """
    ln, lt = current_functionals(space, basis, path, name, subject)
    s = space.section.scale
    omega = 2 * math.pi * np.asarray(frequency, float)
    g = np.asarray(gamma) * s  # per local unit
    return 1j / (omega * scipy.constants.mu_0 * s) * (coords @ ln + g * (coords @ lt))


def path_rows(
    space: PortModeSpace,
    rule: tuple[np.ndarray, np.ndarray],
    parts: Callable[[np.ndarray, np.ndarray], Sequence[np.ndarray]],
    weights: Sequence[np.ndarray],
) -> list[np.ndarray]:
    r"""Line integrals along a path as rows over the full DOF vector.

    ``parts(coefficients, local)`` gives arrays ``(m, n, c)`` of the field
    parts at plane points for ``m`` coefficient vectors (`PortModeSpace.evaluate`,
    `PortModeSpace.magnetic_parts`); row ``i`` sums ``parts[i]`` against
    ``weights[i]`` (``(n, c)``) over the path's points. A point reads only
    the DOFs of the element that holds it, so each point is evaluated on the
    unit vectors of those DOFs instead of on all of them.
    """
    pts, _ = rule
    n_dof = space.space.ndof
    dofs, _ = space.point_columns(pts)
    rows = [np.zeros(n_dof, complex) for _ in weights]
    for p in range(len(pts)):
        owned = np.unique(dofs[p])
        units = np.zeros((len(owned), n_dof))
        units[np.arange(len(owned)), owned] = 1.0
        for row, part, weight in zip(
            rows, parts(units, pts[p : p + 1]), weights, strict=True
        ):
            row[owned] += part[:, 0, :] @ weight[p]
    return rows


def current_functionals(
    space: PortModeSpace,
    basis: np.ndarray,
    path: np.ndarray,
    name: str,
    subject: str = "WavePort",
) -> tuple[np.ndarray, np.ndarray]:
    r"""The two parts of :math:`I = \int H \cdot dl` for each basis column.

    :math:`I = \frac{i}{\omega \mu_0 s}(c \cdot l_n + \gamma s\, c \cdot l_t)`
    for a field of coordinates :math:`c` (`path_current`); :math:`l_n` and
    :math:`l_t` are the line integrals of :math:`h_n` and :math:`h_t` of
    `PortModeSpace.magnetic_parts`.
    """
    pts, wts = path_rule(space.section, path, name, "current_path", subject)
    hn, ht = space.magnetic_parts(basis.T, pts)
    ln = np.einsum("kpc,pc->k", hn, wts[:, :2])
    lt = np.einsum("kpc,pc->k", ht, wts[:, :2])
    return ln, lt


def impedance(xp: Any, volts: Any, amps: Any, power: Any) -> Any:
    r"""The characteristic impedance of a mode from what its paths and its power give.

    ``xp`` is the array module, `numpy` for a concrete mode or `jax.numpy` for
    a traced one; ``volts`` and ``amps`` are the path voltage and current, or
    ``None`` for a path not given, and ``power`` is the mode's complex power
    (read only when one of the paths is missing).

    With both paths, :math:`Z_{VI} = V / I`, folded by :math:`Z \to -Z` where
    :math:`\operatorname{Re} Z < 0` (the sign of the path's orientation);
    with the voltage path only, :math:`Z_{PV} = |V|^2 / (2 P^*)`; with the
    current path only, :math:`Z_{PI} = 2 P / |I|^2`.

    Raises:
        ValueError: Neither ``volts`` nor ``amps`` is given.
    """
    if volts is not None and amps is not None:
        z = volts / amps
        return xp.where(z.real < 0, -z, z)
    if volts is not None:
        return xp.abs(volts) ** 2 / (2.0 * xp.conj(power))
    if amps is None:
        raise ValueError("The impedance needs a path voltage, a path current or both.")
    return 2.0 * power / xp.abs(amps) ** 2
