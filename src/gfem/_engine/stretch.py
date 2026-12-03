r"""The PML tensor of a perfectly matched layer as NGSolve coefficient functions.

Under gfem's :math:`e^{+i\omega t}` the stretch factor along a stretch axis
is :math:`s = 1 - i\sigma(\xi)`, with :math:`\sigma = \sigma_\max(\xi/d)^2`
at the depth :math:`\xi` beyond the interior box's face (`gfem._pml`); the
PML tensor is
:math:`\Lambda = \operatorname{diag}(s_y s_z / s_x,\ s_x s_z / s_y,\ s_x s_y / s_z)`.

A background :math:`\varepsilon` (or :math:`\sigma`, or :math:`\nu = \mu_r^{-1}`)
under the stretch :math:`J = \operatorname{diag}(s_x, s_y, s_z)` becomes the
congruence

.. math::

    C' = w\,J^{-1} C J^{-1}\ (w = \det J,\ \text{value kinds}),\qquad
    \nu' = (\det J)^{-1} J\,\nu\,J\ (\text{curl kind}),

which `StretchMetric.compose` applies. For a diagonal :math:`C` it is
:math:`\Lambda C` (:math:`\Lambda^{-1}\nu`); for a tilted tensor the
product :math:`\Lambda C` is wrong and not complex symmetric.
"""

from __future__ import annotations

import dataclasses
from typing import Any, Literal

from ngsolve import CF, IfPos, x, y, z

from gfem._pml import Stretch

__all__ = ["StretchMetric", "pml_tensor", "stretch_factors", "stretch_metric"]


def stretch_factors(
    stretch: Stretch,
    scale: float = 1.0,
    coords: tuple[Any, Any, Any] | None = None,
) -> tuple[Any, Any, Any]:
    r"""The stretch factors :math:`(s_x, s_y, s_z)` as coefficient functions.

    :math:`s_i = 1 - i\sigma_i`, :math:`\sigma_i = \sigma_\max(\xi/d)^2` at
    the depth :math:`\xi` beyond a covered face along axis :math:`i`, zero
    elsewhere, with each side's stretch maximum :math:`\sigma_\max`
    (`gfem._pml.Stretch.stretch_maximum`).

    Args:
        stretch: The layer's stretch for the solve.
        scale: Metres per unit of the coefficient functions' coordinates
            (the mesh file unit for gfem's discretizations).
        coords: The global coordinates as coefficient functions, in units
            of ``scale``; ``(x, y, z)`` by default (a 3D mesh). A port
            section passes its plane's map to global coordinates.
    """
    coord = (x, y, z) if coords is None else coords
    sigma = [CF(0.0), CF(0.0), CF(0.0)]
    for side in stretch.layers.sides:
        smax = stretch.stretch_maximum(side)
        d = side.thickness / scale
        xi = side.sign * (coord[side.axis] - side.face / scale)
        sigma[side.axis] = sigma[side.axis] + IfPos(xi, smax * (xi / d) ** 2, 0.0)
    sx, sy, sz = (1 - 1j * s for s in sigma)
    return sx, sy, sz


def pml_tensor(stretch: Stretch, scale: float = 1.0) -> tuple[Any, Any]:
    r"""The PML tensor :math:`\Lambda` and its inverse, 3x3 coefficient functions.

    :math:`\Lambda = \operatorname{diag}(s_y s_z/s_x,\ s_x s_z/s_y,\ s_x s_y/s_z)`
    multiplies the background permittivity and conductivity,
    :math:`\Lambda^{-1}` the inverse permeability. Arguments as
    `stretch_factors`.
    """
    sx, sy, sz = stretch_factors(stretch, scale)
    lam = (sy * sz / sx, sx * sz / sy, sx * sy / sz)
    inv = (sx / (sy * sz), sy / (sx * sz), sz / (sx * sy))

    def diag(v):
        return CF((v[0], 0, 0, 0, v[1], 0, 0, 0, v[2]), dims=(3, 3))

    return diag(lam), diag(inv)


@dataclasses.dataclass(frozen=True, eq=False)
class StretchMetric:
    r"""The stretch's metric on a coefficient: :math:`C' = w\,T\,C\,T`.

    ``kind="value"`` (permittivity, conductivity, susceptibility, the
    projector's weight) has :math:`w = \det J`, :math:`T = J^{-1}`;
    ``kind="curl"`` (the inverse permeability) :math:`w = (\det J)^{-1}`,
    :math:`T = J`, with :math:`J = \operatorname{diag}(s_x, s_y, s_z)`.
    The forward `compose` and the sensitivity kernels read the same pair.

    Attributes:
        w: The scalar weight, a coefficient function of position.
        T: The diagonal 3x3 factor, a coefficient function of position.
        kind: ``"value"`` or ``"curl"``.
        diagonal: :math:`\Lambda` (value) or :math:`\Lambda^{-1}` (curl),
            the factor of an isotropic coefficient.
        entrywise: The 3x3 coefficient with :math:`M_{ij} = w T_{ii} T_{jj}`
            (:math:`M_{ii} = \Lambda_{ii}^{\pm1}`, :math:`M_{ij} = s_k^{\pm1}`
            off the diagonal, :math:`k` the third axis).
    """

    w: Any
    T: Any
    kind: Literal["value", "curl"]
    diagonal: Any
    entrywise: Any

    def compose(self, coefficient: Any) -> Any:
        r"""The stretched coefficient :math:`w\,T C T` of ``coefficient``.

        A 3x3 coefficient is multiplied entrywise by :math:`M` (the
        diagonal :math:`T` makes the congruence a Hadamard product, with
        no zero terms); a scalar keeps :math:`C\Lambda^{\pm1}`, a diagonal
        3x3 result, bitwise $C\Lambda^{\pm1}$.
        """
        if len(tuple(coefficient.dims)) != 2:
            return coefficient * self.diagonal
        return _cf3(
            tuple(
                coefficient[i, j] * self.entrywise[i, j]
                for i in range(3)
                for j in range(3)
            )
        )


def _cf3(entries: tuple[Any, ...]) -> Any:
    return CF(entries, dims=(3, 3))


def stretch_metric(
    stretch: Stretch,
    kind: Literal["value", "curl"],
    scale: float = 1.0,
) -> StretchMetric:
    r"""The `StretchMetric` of a layer's ``stretch``; ``scale`` as `stretch_factors`."""
    sx, sy, sz = stretch_factors(stretch, scale)
    s = (sx, sy, sz)
    lam, inv = pml_tensor(stretch, scale)
    if kind == "value":
        w, t, diagonal = sx * sy * sz, tuple(1 / v for v in s), lam
        off = lambda k: s[k]  # noqa: E731
        diag = (sy * sz / sx, sx * sz / sy, sx * sy / sz)
    else:
        w, t, diagonal = 1 / (sx * sy * sz), s, inv
        off = lambda k: 1 / s[k]  # noqa: E731
        diag = (sx / (sy * sz), sy / (sx * sz), sz / (sx * sy))
    third = {(0, 1): 2, (1, 0): 2, (0, 2): 1, (2, 0): 1, (1, 2): 0, (2, 1): 0}
    entries = tuple(
        diag[i] if i == j else off(third[i, j]) for i in range(3) for j in range(3)
    )
    tdiag = CF((t[0], 0, 0, 0, t[1], 0, 0, 0, t[2]), dims=(3, 3))
    return StretchMetric(w, tdiag, kind, diagonal, _cf3(entries))
