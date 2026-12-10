r"""Line dipoles of a 2D model as load columns of the scalar driven solve.

A dipole of a 2D model is z-uniform, its moment per unit length: :math:`p'`
(C) or :math:`m'` (A m), at a position :math:`r_0 = (x, y)`. The scalar
operator :math:`\int w\nabla u\cdot\nabla v - k_0^2\int m\,u\,v` has the same
value in file units and in SI (a 2D area scales out), so a load carries no
length factor but the metres per file unit in a gradient. With
:math:`\varphi_j` the H1 basis, :math:`\nabla` its gradient per metre,
:math:`c` the speed of light and the material values of the element holding
:math:`r_0`, the loads of the four moments are

.. math::

    \begin{array}{lll}
    E_z,\ p'_z: & \omega^2\mu_0\,p'_z\,\varphi_j(r_0) & \text{V/m},\\
    E_z,\ m'_\parallel: &
    -\dfrac{i\omega\mu_0}{\mu_r}\,m'\cdot(\nabla\varphi_j\times\hat z)(r_0)
    & \text{V/m},\\
    H_z,\ m'_z: & (\omega/c)^2\,m'_z\,\varphi_j(r_0) & \text{A/m},\\
    H_z,\ p'_\parallel: &
    +\dfrac{i\omega}{\varepsilon_r}\,p'\cdot(\nabla\varphi_j\times\hat z)(r_0)
    & \text{A/m},
    \end{array}

each a fixed vector times a power of :math:`\omega` (affine, or quadratic, in
:math:`\omega` as the adaptive sweep and the frequency gradient need). The
emitted power per unit length is the pairing
:math:`P' = -\operatorname{Im}(b^H x)/(2\omega\mu_0)` for :math:`E_z` and
:math:`-\operatorname{Im}(b^H x)/(2\omega\varepsilon_0)` for :math:`H_z`
(no length factor): by :math:`\operatorname{Im}(b^H x) =
-\operatorname{Im}(x^H A x)` it is the power the absorbing lines and the ports
carry away, finite though the field is singular at :math:`r_0`.

`locate` settles a point on an edge or a vertex in one element
deterministically; the load sits on that element's DOFs, and an in-plane
moment reads that element's gradient.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Sequence
from typing import Any

import ngsolve as ngs
import numpy as np
import scipy.constants as const
import scipy.sparse

from gfem._boundaries import WavePort, surfaces_of
from gfem._engine.dipoles import (
    PointLoads,
    _check_material,
    _first_failing,
    _holders,
    _key,
    _kind,
    _label,
)
from gfem._engine.probe import (
    ON_FACE,
    GradientProbe,
    Layout,
    Located,
    Probe,
    _barycentric,
    locate,
)
from gfem._linalg.base import free_mask
from gfem._linalg.layout import ONE_PROCESS, DofLayout
from gfem._materials import PermittivityLaw
from gfem._sources import ElectricDipole, MagneticDipole

__all__ = ["LineLoads", "check_positions", "line_loads"]

#: The three edges of a triangle, by the vertex each one leaves out.
_EDGES = np.array([[1, 2], [0, 2], [0, 1]])

_Dipole = ElectricDipole | MagneticDipole


@dataclasses.dataclass(frozen=True, eq=False)
class LineLoads(PointLoads):
    r"""The line dipoles' load columns on one 2D operator's H1 space.

    The `PointLoads` of the 2D model: column :math:`k`'s load at
    :math:`\omega` is :math:`a_k\,\omega^{n_k}\,v_k`, with ``vectors`` the
    fixed :math:`v_k`.

    Attributes:
        factor: ``(n,)`` complex, :math:`a_k`: :math:`\mu_0` (:math:`E_z`
            :math:`p'_z`), :math:`-i\mu_0` (:math:`E_z` in-plane :math:`m'`),
            :math:`1/c^2` (:math:`H_z` :math:`m'_z`) or :math:`i`
            (:math:`H_z` in-plane :math:`p'`).
        exponent: ``(n,)`` integer, :math:`n_k`: 2 for a z moment, 1 for an
            in-plane one.
        reference: :math:`\mu_0` (:math:`E_z`) or :math:`\varepsilon_0`
            (:math:`H_z`) of the emitted power's scale.
    """

    factor: np.ndarray | None = None
    exponent: np.ndarray | None = None
    reference: float = const.mu_0

    def coefficients(self, omega: float) -> np.ndarray:
        r"""``(n,)``: :math:`a_k\omega^{n_k}`."""
        return np.asarray(self.factor) * omega ** np.asarray(self.exponent)

    def d_coefficients(self, omega: float) -> np.ndarray:
        r"""``(n,)``: the slopes :math:`n_k a_k\omega^{n_k - 1}`."""
        n = np.asarray(self.exponent)
        return np.asarray(self.factor) * n * omega ** (n - 1)

    def power_scale(self, omega: float) -> float:
        r"""Emitted power per length per :math:`-\operatorname{Im}(b^H x)`.

        :math:`1/(2\omega\mu_0)` (:math:`E_z`) or :math:`1/(2\omega
        \varepsilon_0)` (:math:`H_z`).
        """
        return 1.0 / (2 * omega * self.reference)


def check_positions(
    model: Any,
    sources: Sequence[_Dipole],
    layout: Layout,
    frequency: Sequence[float],
    comm: Any = None,
) -> Located:
    """Locate the line dipoles and raise where their power is undefined.

    Returns:
        Each dipole's element and barycentric coordinates.

    Raises:
        NotImplementedError: The model has symmetry planes.
        ValueError: A dipole lies outside the mesh or the solve domain (an
            excluded or conductor area), on a material interface, on an
            exterior, port, PEC, PMC or absorbing line, or in a lossy,
            anisotropic or `MaterialField` material (a permittivity law is
            accepted where its value is real and positive); or an Hz
            in-plane electric dipole lies in a permittivity law.
    """
    if model.symmetry_planes:
        raise NotImplementedError(
            f"The {_label(sources[0])} on a 2D model with symmetry planes is not "
            "available in this version. Solve the whole model "
            "(model.replace(symmetry_planes=()))."
        )
    mesh = model.mesh
    points = np.array([s.position for s in sources], float)
    try:
        located = locate(mesh, layout, points, comm)
    except ValueError as err:
        name = _first_failing(mesh, layout, points)
        raise ValueError(
            f"{_label(sources[name])} cannot be placed: {err} A line dipole needs "
            "a position inside the solve domain (not in an excluded or conductor "
            "area)."
        ) from None
    names = mesh._region_names()  # noqa: SLF001
    tags = mesh._topology.volume_tags  # noqa: SLF001
    lines = _boundary_lines(model, layout)
    for k, source in enumerate(sources):
        holders = _holders(mesh, located.tetrahedra[k], points[k])
        regions = sorted({names[int(tags[t])] for t in holders})
        line = _on_line(mesh, holders, points[k], lines)
        if line is not None:
            raise ValueError(
                f"{_label(source)} lies on the {line}; a line dipole needs a "
                "position inside an area (its bulk power is undefined on a "
                "boundary line). Move it off the line."
            )
        materials = {r: model.materials.get(r) for r in regions}
        if (
            len({id(m) for m in materials.values()}) > 1
            and len({_key(m) for m in materials.values()}) > 1
        ):
            raise ValueError(
                f"{_label(source)} lies on the interface between regions "
                f"{', '.join(map(repr, regions))}, of different materials: the "
                "field and the bulk power are ambiguous there. Move the dipole "
                "off the interface line."
            )
        material = materials[regions[0]]
        _check_material(source, regions[0], material, frequency, noun="line dipole")
        if (
            isinstance(source, ElectricDipole)
            and _hz(source)
            and isinstance(getattr(material, "eps_r", None), PermittivityLaw)
        ):
            raise ValueError(
                f"{_label(source)} is an in-plane electric line dipole (Hz) in "
                f"region {regions[0]!r}, whose permittivity is a law of the "
                "frequency: its load reads 1/eps_r, which this version takes "
                "constant. Put it in a region with a constant permittivity."
            )
    return located


def _hz(source: _Dipole) -> bool:
    """Whether an electric dipole's moment is in plane (it drives Hz)."""
    mx, my, _ = source.moment
    return mx != 0 or my != 0


def _boundary_lines(model: Any, layout: Layout) -> dict[tuple[int, ...], str]:
    """The edges a line dipole may not lie on, by sorted node pair, described.

    Every edge of a boundary condition or a port (interior lines included),
    and every edge of the solve domain's boundary.
    """
    from gfem._engine.probe import in_support

    mesh = model.mesh
    out: dict[tuple[int, ...], str] = {}
    triangles = np.asarray(mesh._topology.volume_elements)  # noqa: SLF001
    support = in_support(mesh, layout)
    edges = np.sort(triangles[support][:, _EDGES], axis=2).reshape(-1, 2)
    unique, counts = np.unique(edges, axis=0, return_counts=True)
    for e in unique[counts == 1]:
        out[tuple(int(v) for v in e)] = "boundary of the solve domain"
    segments = np.sort(np.asarray(mesh.surface_elements), axis=1)
    for item in (*model.boundaries, *model.ports):
        kind = _kind(item)
        if kind is None:
            continue
        for line in surfaces_of(item):
            what = f"{kind} line {line!r}"
            if isinstance(item, WavePort):
                what = f"{kind} line {item.name!r} (line {line!r})"
            for e in segments[mesh.elements(line)]:
                out[tuple(int(v) for v in e)] = what
    return out


def _on_line(
    mesh: Any,
    holders: np.ndarray,
    point: np.ndarray,
    lines: dict[tuple[int, ...], str],
) -> str | None:
    """The description of a refused edge holding ``point``, or ``None``."""
    nodes = np.asarray(mesh.nodes, float)
    tris = np.asarray(mesh._topology.volume_elements)  # noqa: SLF001
    bary = _barycentric(nodes, tris[holders], np.repeat(point[None], len(holders), 0))
    for t, b in zip(holders, bary, strict=True):
        for i in np.flatnonzero(b < ON_FACE):
            key = tuple(sorted(int(v) for v in tris[t][_EDGES[i]]))
            if key in lines:
                return lines[key]
    return None


def line_loads(  # noqa: PLR0917  (the six inputs of the load, called positionally)
    model: Any,
    sources: Sequence[_Dipole],
    layout: Layout,
    space: ngs.FESpace,
    frequency: Sequence[float],
    polarization: str,
    *,
    dof_layout: DofLayout | None = None,
    comm: Any = None,
) -> LineLoads:
    """The line dipoles' `LineLoads` on ``space`` (H1 of ``layout``).

    Raises:
        ValueError: See `check_positions`.
    """
    located = check_positions(model, sources, layout, frequency, comm)
    mesh = model.mesh
    names = mesh._region_names()  # noqa: SLF001
    tags = mesh._topology.volume_tags  # noqa: SLF001
    n = len(sources)
    moments = np.array([s.moment for s in sources], complex)
    value_weights = np.zeros((n, 1), complex)
    slope_weights = np.zeros((n, 2), complex)
    factor = np.zeros(n, complex)
    exponent = np.zeros(n, int)
    for k, s in enumerate(sources):
        material = model.materials[names[int(tags[located.tetrahedra[k]])]]
        eps_r = (
            float(np.real(np.asarray(material.eps_r)))
            if not isinstance(material.eps_r, PermittivityLaw)
            else 1.0
        )
        mu_r = float(np.real(np.asarray(material.mu_r)))
        mx, my, mz = moments[k]
        electric = isinstance(s, ElectricDipole)
        if polarization == "Ez" and electric:
            value_weights[k, 0], factor[k], exponent[k] = mz, const.mu_0, 2
        elif polarization == "Hz" and not electric:
            value_weights[k, 0], factor[k], exponent[k] = mz, 1 / const.c**2, 2
        else:
            # m . (grad phi x z) = m_x d_y phi - m_y d_x phi
            share = 1.0 / mu_r if polarization == "Ez" else 1.0 / eps_r
            slope_weights[k] = share * np.array([-my, mx])
            factor[k] = -1j * const.mu_0 if polarization == "Ez" else 1j
            exponent[k] = 1
    values = Probe(mesh, layout, located, comm).columns(
        value_weights, np.zeros(n, bool)
    )
    slopes = GradientProbe(mesh, layout, located, comm).columns(
        slope_weights, np.zeros(n, bool)
    )
    # column p of each is point p's load; one point per dipole
    vectors = (values + slopes).astype(complex).tocsc()
    free = free_mask(space.FreeDofs(), space.ndof)
    vectors = (scipy.sparse.diags(free.astype(float)) @ vectors[: space.ndof]).tocsc()
    zeros = np.zeros(n)
    return LineLoads(
        names=tuple(s.name for s in sources),
        moments=moments,
        magnetic=np.array([isinstance(s, MagneticDipole) for s in sources]),
        current=np.zeros(n, bool),
        vectors=vectors,
        located=located,
        first_point=np.arange(n),
        scale=1.0,
        share=np.ones(n),
        rim=Located(np.zeros(0, np.int64), np.zeros((0, 3))),
        rim_weight=np.zeros(0, complex),
        rim_owner=np.zeros(0, np.int64),
        param=zeros,
        rim_param=np.zeros(0),
        line=np.zeros(n, bool),
        unit=np.zeros((n, 3)),
        layout=dof_layout or ONE_PROCESS,
        images=1,
        factor=factor,
        exponent=exponent,
        reference=const.mu_0 if polarization == "Ez" else const.epsilon_0,
    )
