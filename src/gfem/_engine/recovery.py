r"""Per-region smoothing of a solved field: the engine kernel behind `Field.recovered`.

Every volume region of the field's support (minus the excluded entities) gets
its own scalar $H^1$ space of order $q = \max(p, 1)$, defined on that region
alone, and each Cartesian component of the field (its engine value times
``scale ** LENGTH_POWER``, the SI value) is projected into it by a global $L^2$
projection. Nothing couples two regions, so a jump across a region interface
stays, and the jump between two elements of one region averages out. The mass
matrix of a region is factorized once and serves every component and both the
real and the imaginary part. The continuous result is copied, element by
element and exactly (the same polynomial space), into $L^2$ of order $q$ on the
field's support, in the numbering of `gfem._engine.fields.fe_space`.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import ngsolve as ngs
import numpy as np

from gfem._engine import quadrature
from gfem._engine.fields import LENGTH_POWER, _check_size, fe_space, support_region
from gfem._engine.runtime import serial_spaces

if TYPE_CHECKING:
    from gfem._field import Field

__all__ = ["recover"]


def _real_view(fes: ngs.FESpace, values: np.ndarray) -> ngs.GridFunction:
    gf = ngs.GridFunction(fes)
    gf.vec.FV().NumPy()[:] = values
    return gf


def _components(gf: ngs.GridFunction, count: int) -> list[ngs.CoefficientFunction]:
    """The Cartesian components of a grid function, in engine units."""
    if count == 1:
        return [gf]
    cf = ngs.CoefficientFunction(gf)
    return [cf[i] for i in range(count)]


def recover(field: Field) -> tuple[np.ndarray, int, float]:
    r"""The per-region recovered components of ``field`` and their indicator.

    Args:
        field: A concrete field on one process.

    Returns:
        ``(coefficients, order, indicator)``: the $L^2$ coefficients of order
        ``order`` $= \max(p, 1)$ of each Cartesian component, ``(components,
        ndof)`` with one component for a scalar space and the mesh's dimension
        for a vector one (real, or complex for a complex field); and
        $\|F^\ast - F_h\|_{L^2} / \|F_h\|_{L^2}$ over the support (0 for a zero
        field).
    """
    mesh, excluded = field.mesh, field._excluded  # noqa: SLF001
    built, fes, whole = fe_space(
        mesh, field.support, excluded, field.space, field.order
    )
    _check_size(field, fes)
    q = max(field.order, 1)
    _, target, _ = fe_space(mesh, field.support, excluded, "l2", q)
    count = built.mesh.dim if field.space in ("hcurl", "hdiv") else 1
    factor = built.scale ** LENGTH_POWER[field.space]
    values = np.asarray(field.coefficients)
    complex_ = np.iscomplexobj(values)
    parts = [values.real] + ([values.imag] if complex_ else [])
    sources = [
        [factor * c for c in _components(_real_view(fes, part), count)]
        for part in parts
    ]
    out = [
        [_real_view(target, np.zeros(target.ndof)) for _ in range(count)] for _ in parts
    ]
    copy = ngs.GridFunction(target)
    names = mesh._region_names()  # noqa: SLF001
    alive = {
        names[tag] for tag, entity in built.domains if (tag, entity) not in excluded
    }
    for name in (n for n in dict.fromkeys(field.support) if n in alive):
        region = support_region(built, mesh, (name,), excluded)
        # the product of two polynomials of degree q: exact on straight elements
        dx = quadrature.dx(q, definedon=region)
        with serial_spaces():
            smooth = ngs.Compress(ngs.H1(built.mesh, order=q, definedon=region))
        u, v = smooth.TnT()
        mass = ngs.BilinearForm(smooth, symmetric=True)
        mass += u * v * dx
        mass.Assemble()
        inverse = mass.mat.Inverse(smooth.FreeDofs(), inverse="sparsecholesky")
        for part, comps in enumerate(sources):
            for k, cf in enumerate(comps):
                load = ngs.LinearForm(smooth)
                load += cf * v * dx
                load.Assemble()
                solved = ngs.GridFunction(smooth)
                solved.vec.data = inverse * load.vec
                # the elements, so the L2 DOFs, of two regions are disjoint: copy
                # this region alone into a cleared vector and add it. The default
                # integration rule keeps the copy exact on a curved element, where
                # a higher-order right-hand side against the element mass matrix
                # would not
                copy.vec[:] = 0.0
                copy.Set(solved, definedon=region)
                out[part][k].vec.data += copy.vec
    error = norm = 0.0
    order = 2 * max(field.order, q)
    for part, comps in enumerate(sources):
        for k, cf in enumerate(comps):
            error += ngs.Integrate(
                (out[part][k] - cf) ** 2, built.mesh, definedon=whole, order=order
            )
            norm += ngs.Integrate(cf**2, built.mesh, definedon=whole, order=order)
    indicator = float(np.sqrt(error / norm)) if norm > 0 else 0.0
    arrays = np.stack(
        [
            (out[0][k].vec.FV().NumPy() + 1j * out[1][k].vec.FV().NumPy())
            if complex_
            else out[0][k].vec.FV().NumPy()
            for k in range(count)
        ]
    )
    return arrays.copy(), q, indicator
