"""Flux recovery: the field estimator's error indicators.

A solved field's flux (eps grad V in electrostatics; eps E, and curl E, for
driven and eigenmode fields) is projected into a continuous recovery space of
degree p - 1 by a global L2 projection, and the element-wise distance between
the recovered and the discrete flux is the field's error indicator:

    eta_K^2 = || R(eps grad V) - eps grad V ||^2_{eps^-1, K}

    eta_K^2 = || R(mu^-1 curl E) - mu^-1 curl E ||^2_{mu, K}
              + k^2 || R(eps E) - eps E ||^2_{eps^-1, K}

with k = Re(omega) / c in the mesh's length unit. eps E goes into NGSolve's
``HDiv(order=p-1)`` (all of P_{p-1}, normal components continuous, so a jump
of eps across a material interface is not smeared); mu^-1 curl E into
``HCurl(order=p-1, type1=False)`` (all of P_{p-1}; gfem's own ``type1``
kind is not, and its recovery error does not converge). Both are
``definedon`` the solve domain and compressed, and cut along interior PEC
sheets (and, for a potential, the interior terminal and ground sheets),
across which the solved flux jumps. Both are constrained on the solve
domain's natural surfaces, n . R(eps E) = 0 and n x R(mu^-1 curl E) = 0
(zero trace DOFs on their exterior faces; on a cut space every copy of
one): for a potential every exterior surface not held at a potential, for a
wave field the PMC and default PMC surfaces. Unconstrained, the recovery
there is free to miss the solved field's natural condition, and a tensor eps
then hides the error. Each mass matrix is factorized
once per mesh (`FluxRecovery`) and the factor reused for every field, real
and imaginary part. On a periodic model the recovery spaces are periodic and
carry the field's Bloch phase, so a seam is an interior face. NGSolve's
local ``GridFunction.Set`` is never used: it does not converge at a corner
singularity.

Each field's indicators are divided by its energy norm squared; `combine`
merges the normalized indicators of several fields. Element arrays are in
gfem tetrahedron order.

Every kernel takes an optional `RecoveryCache`: the recoveries and recovered
errors of one mesh's solves, shared by every estimate on that mesh (one
`FluxRecovery` per mesh, one projection per field). The quantity kernels
return their identity's complex `Terms`, from which an estimate kind builds
its value and its weights. On a driven model with `Absorbing` or `Impedance`
surfaces the identity's form holds their boundary term too, paired from the
tangential traces of the two fields' recovered errors of E
(`_surface_pair`).
"""

from __future__ import annotations

import dataclasses
import functools
import math
import operator
from collections.abc import Callable, Hashable, Mapping, Sequence
from typing import TYPE_CHECKING, Any, cast

import ngsolve as ngs
import numpy as np
import scipy.constants
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from gfem._engine import quadrature
from gfem._engine.cache import discretization
from gfem._engine.coefficients import coefficient, element_tensors, p0
from gfem._engine.dispersion import (
    eps_at,
    high_frequency_eps,
    law_regions,
    static_eps,
)
from gfem._engine.domain import em_region, pec_surfaces
from gfem._engine.fields import _build, fe_space, support_region
from gfem._engine.mesh import EngineMesh, cell_domains
from gfem._engine.port_mode_estimate import PortRecovery, port_mode_error
from gfem._engine.runtime import serial_spaces, task_manager
from gfem._engine.stretch import StretchMetric, stretch_factors, stretch_metric
from gfem._field import Field, unsplit
from gfem._periodic import bloch_phases
from gfem._pml import Stretch, field_stretch, layer_tetrahedra
from gfem._sources import INCIDENT
from gfem.model import PEC, PMC, Conductor, Model
from gfem.results import DrivenResult, EigenmodeResult, ElectrostaticResult

if TYPE_CHECKING:
    from gfem._eigen.rule import ParticipationDual
    from gfem._port_section import PortSection
    from gfem.mesh import Mesh
    from gfem.results import PortModeField

__all__ = [
    "FluxRecovery",
    "RecoveryCache",
    "Terms",
    "ball_shells",
    "capacitance",
    "check_source_balls",
    "combine",
    "driven",
    "eigenmode",
    "electrostatic",
    "objective_of_fields",
    "objective_of_potentials",
    "objective_of_s",
    "omega",
    "s_entry",
    "source_balls",
    "source_radius",
]


class _Projection:
    """Global L2 projection into one recovery space of a model's solve domain.

    The space is ``make(**flags)`` compressed. Its mass matrix is factorized
    once (sparse Cholesky) and the factor reused for every projection. With
    ``cracks`` (NGSolve face numbers of interior PEC sheets) the space is cut
    along them: each side of a sheet face, and each group of the elements
    around a sheet edge that no face off the sheet joins, gets its own copy
    of the face's or edge's DOFs, so the recovered field may jump across the
    sheet as the solved one does. That space is reached through the broken
    (element-wise) space, and solved with SciPy. The DOFs of the
    ``constrained`` boundary elements (their trace: normal for HDiv,
    tangential for HCurl) are held at zero, and on the cut path every copy of
    one too.

    On a periodic mesh (``periodic``) the space identifies the paired
    surfaces' DOFs, so the seams are interior. With a Bloch ``phase`` per pair
    the space is complex and the identification carries the phase: the
    projected field is Bloch-periodic like the solved one. Its mass matrix is
    Hermitian, not symmetric, and NGSolve's sparse Cholesky reads a complex
    matrix as symmetric, so it is factorized with SciPy's general LU, and a
    complex flux is projected whole (the phase couples its real and imaginary
    parts). A cut space is not built on a periodic mesh: the cut's DOF map
    would drop the phase.
    """

    def __init__(
        self,
        make: Callable[..., ngs.FESpace],
        dx: ngs.comp.DifferentialSymbol,
        cracks: frozenset[int],
        region: ngs.Region,
        constrained: Sequence[ngs.ElementId] = (),
        *,
        periodic: bool = False,
        phase: Sequence[complex] | None = None,
    ) -> None:
        self._dx = dx
        if periodic and cracks:
            raise ValueError(
                "A recovery cut along PEC sheets does not support a periodic "
                "mesh: the cut's DOF map drops the Bloch phase."
            )
        with serial_spaces():
            base = make(complex=True) if phase is not None else make()
            if periodic:
                base = ngs.Periodic(base, phase=None if phase is None else list(phase))
            conforming = ngs.Compress(base)
        free = ngs.BitArray(conforming.FreeDofs())
        for el in constrained:
            for d in conforming.GetDofNrs(el):
                if d >= 0:
                    free.Clear(d)
        if phase is not None:
            self.space = conforming
            u, v = conforming.TnT()
            mass = ngs.BilinearForm(conforming)
            mass += u * v * dx
            mass.Assemble()
            rows, cols, values = mass.mat.COO()
            full = sp.csc_matrix(
                (np.asarray(values), (np.asarray(rows), np.asarray(cols))),
                shape=(conforming.ndof, conforming.ndof),
            )
            self._kept = np.array([free[d] for d in range(len(free))], dtype=bool)
            kept = np.flatnonzero(self._kept)
            self._solve = spla.factorized(full[kept][:, kept].tocsc())
            self._cut = None
            self._phased = True
            return
        self._phased = False
        if not cracks:
            self.space = conforming
            u, v = conforming.TnT()
            mass = ngs.BilinearForm(conforming, symmetric=True)
            mass += u * v * dx
            mass.Assemble()
            self._mass = mass
            self._inverse = mass.mat.Inverse(free, inverse="sparsecholesky")
            self._cut = None
            return
        self.space = ngs.Compress(make(discontinuous=True))
        cut, origin = _cut_space(conforming, self.space, cracks, region)
        kept = np.array([free[d] for d in range(len(free))], dtype=bool)[origin]
        self._cut = cut[:, np.flatnonzero(kept)]
        u, v = self.space.TnT()
        mass = ngs.BilinearForm(self.space, symmetric=True)
        mass += u * v * dx
        mass.Assemble()
        rows, cols, values = mass.mat.COO()
        broken = sp.csr_matrix(
            (np.asarray(values), (np.asarray(rows), np.asarray(cols))),
            shape=(self.space.ndof, self.space.ndof),
        )
        self._solve = spla.factorized((self._cut.T @ broken @ self._cut).tocsc())

    def project(self, flux: ngs.CoefficientFunction) -> ngs.GridFunction:
        """The L2 projection of ``flux``."""
        rhs = ngs.LinearForm(self.space)
        rhs += flux * self.space.TestFunction() * self._dx
        rhs.Assemble()
        recovered = ngs.GridFunction(self.space)
        if self._phased:
            kept = self._kept
            solved = np.zeros(self.space.ndof, complex)
            solved[kept] = self._solve(np.asarray(rhs.vec.FV().NumPy())[kept])
            recovered.vec.FV().NumPy()[:] = solved
        elif self._cut is None:
            recovered.vec.data = self._inverse * rhs.vec
        else:
            b = self._cut.T @ rhs.vec.FV().NumPy()
            recovered.vec.FV().NumPy()[:] = self._cut @ self._solve(b)
        return recovered


def _cut_space(
    conforming: ngs.FESpace,
    broken: ngs.FESpace,
    cracks: frozenset[int],
    region: ngs.Region,
) -> tuple[sp.csr_matrix, np.ndarray]:
    """``broken`` DOFs from the DOFs of ``conforming`` cut along ``cracks``.

    Both spaces are the same element on the same domain, one continuous and
    one element-wise, so an element's local DOFs correspond one to one.
    Returns the matrix and, per column, the ``conforming`` DOF it copies.
    """
    mesh = conforming.mesh
    inside = region.Mask()

    def elements(node: ngs.NodeId) -> list[int]:
        return [e.nr for e in mesh[node].elements if inside[mesh[e].index]]

    side: dict[tuple[int, int], int] = {}  # (conforming DOF, element) -> copy
    origin = list(range(conforming.ndof))
    nodes: list[tuple[ngs.NodeId, list[list[int]]]] = []
    edges = set()
    for f in cracks:
        face = ngs.NodeId(ngs.FACE, f)
        nodes.append((face, [[e] for e in elements(face)]))
        edges.update(v.nr for v in mesh[face].edges)
    for nr in sorted(edges):
        edge = ngs.NodeId(ngs.EDGE, nr)
        joins = [
            pair
            for face in mesh[edge].faces
            if face.nr not in cracks and len(pair := elements(face)) == 2
        ]
        nodes.append((edge, _connected(elements(edge), joins)))
    for node, parts in nodes:
        dofs = [d for d in conforming.GetDofNrs(node) if d >= 0]
        for part in parts[1:]:
            for k, d in enumerate(dofs):
                for e in part:
                    side[d, e] = len(origin) + k
            origin.extend(dofs)
    rows, cols = [], []
    for el in mesh.Elements(ngs.VOL):
        for c, b in zip(conforming.GetDofNrs(el), broken.GetDofNrs(el), strict=True):
            if b >= 0:
                rows.append(b)
                cols.append(side.get((c, el.nr), c))
    cut = sp.csr_matrix(
        (np.ones(len(rows)), (rows, cols)), shape=(broken.ndof, len(origin))
    )
    return cut, np.asarray(origin)


def _connected(items: list[int], joins: list[list[int]]) -> list[list[int]]:
    """``items`` grouped into the connected parts of the pairs ``joins``."""
    group = {e: e for e in items}

    def root(e: int) -> int:
        while group[e] != e:
            e = group[e]
        return e

    for a, b in joins:
        group[root(a)] = root(b)
    parts: dict[int, list[int]] = {}
    for e in items:
        parts.setdefault(root(e), []).append(e)
    return list(parts.values())


class FluxRecovery:
    """Recovery of a model's solved fields on its solve domain.

    eps E (or eps grad V) goes into ``HDiv(order - 1)``; mu^-1 curl E into
    ``HCurl(order - 1, type1=False)``, built on first use. Each space is
    built and its mass matrix factorized once; `flux_error` and
    `curl_error` then cost one right-hand side, one back substitution and
    two element passes per field. With ``cracks`` the spaces are cut along
    the model's interior PEC sheets. Both are constrained on the
    ``natural`` surfaces' exterior faces.

    On a periodic model the spaces are built on the paired mesh, so the
    periodic seams are interior faces, and carry the Bloch ``phases`` of the
    solved field (`_Projection`): the recovery is phased. Fluxes are then
    recovered whole, real and imaginary parts together (`flux_residuals`,
    `curl_residuals`).

    Attributes:
        natural: The natural surfaces: with ``cracks`` the model's `PMC` and
            default PMC surfaces, otherwise every exterior surface not in
            ``sheets``.
    """

    def __init__(
        self,
        model: Model,
        order: int,
        *,
        cracks: bool = False,
        sheets: Sequence[str] = (),
        static: bool = False,
        stretch: Stretch | None = None,
        layer_cut: bool = False,
        phases: Sequence[complex] | None = None,
    ) -> None:
        """Build the recovery of an order-``order`` solution on ``model``.

        ``cracks`` cuts the spaces along the model's interior PEC sheets,
        ``sheets`` along these surfaces too (where they are interior).
        ``stretch`` is the perfectly matched layer's stretch of the solve:
        the fluxes recovered in the layer are the stretched ones the
        solve's weak form keeps continuous (`_stretched_parts`), and the
        norm weights the moduli of the stretched tensors
        (`layer_weights`). ``layer_cut`` cuts the spaces along the layer's
        inner face too, where an incident field makes the field read in the
        layer (the scattered one) differ from the one read outside it.
        ``static`` marks an electrostatic solve, whose ``eps`` is the static
        permittivity; a wave solve's real ``eps`` takes a law region's
        eps_inf, read only where no law is present (`_lossy_eps_eff`).
        ``phases`` are the Bloch phases of the periodic pairs
        (`gfem._periodic.bloch_phases`), ``None`` for a real recovery.
        """
        self.model = model
        self.order = order
        self.periodic = bool(model._periodic)  # noqa: SLF001
        self.phases = None if phases is None else tuple(phases)
        self.built = discretization(
            model.mesh,
            model._periodic,  # noqa: SLF001
        ).built
        self.region = em_region(model, self.built)
        self.dx = quadrature.dx(order, definedon=self.region)
        names = set(pec_surfaces(model)) if cracks else set()
        self._cracks = _sheet_faces(model, self.built, names | set(sheets))
        self.stretch = stretch
        self.layer: ngs.CoefficientFunction | None = None
        if stretch is not None:
            # a stretch only exists with a layer, so the mask is not None
            in_layer = np.asarray(layer_tetrahedra(model.mesh, model.pml), bool)
            self.layer = coefficient(self.built, in_layer.astype(float))
            if layer_cut:
                self._cracks |= _layer_faces(
                    model.mesh, self.built, self.region, in_layer
                )
        self.natural = _natural_surfaces(model, cracks=cracks, sheets=sheets)
        self._constrained = _exterior_elements(
            self.built, self.region, set(self.natural)
        )
        self._hdiv = self._projection(ngs.HDiv)
        self._hcurl: _Projection | None = None
        self.eps, self.eps_inverse = self._eps_weights(static)
        self.mu, self.mu_inverse, self.mu_parts, self.mu_inverse_parts = (
            self._mu_weights()
        )
        self.value_metric: StretchMetric | None = None
        self.curl_metric: StretchMetric | None = None
        self._half: ngs.CoefficientFunction | None = None
        self._half_inverse: ngs.CoefficientFunction | None = None
        if stretch is not None:
            self._stretch_mu(stretch)
        self._p0 = ngs.L2(self.built.mesh, order=0)
        self._facets: np.ndarray | None = None

    def _projection(
        self, kind: Callable[..., ngs.FESpace], **flags: Any
    ) -> _Projection:
        mesh, order, region = self.built.mesh, max(self.order - 1, 0), self.region

        def make(**more: Any) -> ngs.FESpace:
            return kind(mesh, order=order, definedon=region, **flags, **more)

        return _Projection(
            make,
            self.dx,
            self._cracks,
            region,
            self._constrained,
            periodic=self.periodic,
            phase=self.phases,
        )

    def _eps_weights(
        self, static: bool
    ) -> tuple[ngs.CoefficientFunction, ngs.CoefficientFunction]:
        """The real eps_r and its inverse, per element.

        On a law region: the static permittivity on an electrostatic solve
        (`static_eps`, the solve's own coefficient), eps_inf on a wave solve.
        """
        regions = law_regions(self.model)
        if not regions:
            return self._weights("eps_r")
        values = high_frequency_eps(self.model).real
        if static:
            eps0 = static_eps(self.model)
            for lr in regions:
                if values.ndim == 1:
                    values[lr.mask] = eps0[lr.mask]
                else:
                    values[lr.mask] = eps0[lr.mask, None, None] * np.eye(3)
        return self._real_weights(values)

    def _weights(
        self, name: str
    ) -> tuple[ngs.CoefficientFunction, ngs.CoefficientFunction]:
        """A real material property and its inverse, scalar or tensor, per element."""
        return self._real_weights(element_tensors(self.model, name).real)

    def _mu_weights(
        self,
    ) -> tuple[
        ngs.CoefficientFunction,
        ngs.CoefficientFunction,
        list[ngs.CoefficientFunction],
        list[ngs.CoefficientFunction],
    ]:
        """mu_r's norm weights and its complex parts, and those of its inverse.

        Returns (the weight of the recovered H error, the weight of the curl
        energy, mu as parts, mu^-1 as parts). For a real mu the weights are mu
        and mu^-1 and each is its own one part. For a complex mu
        the weights are the moduli (mu^H mu)^{1/2} and (mu mu^H)^{-1/2}
        (`_modulus_weights`), and mu^-1 curl E and the curl term c_K use the
        complex mu, as real and imaginary parts.
        """
        mu = np.asarray(element_tensors(self.model, "mu_r"))
        if not np.any(mu.imag):
            weight, inverse = self._real_weights(mu.real)
            return weight, inverse, [weight], [inverse]
        mu = mu.astype(complex)
        inverse = 1.0 / mu if mu.ndim == 1 else np.linalg.inv(mu)
        curl_weight, h_weight = _modulus_weights(mu)
        return (
            coefficient(self.built, h_weight),
            coefficient(self.built, curl_weight),
            _split(self.built, mu),
            _split(self.built, inverse),
        )

    def _real_weights(
        self, values: np.ndarray
    ) -> tuple[ngs.CoefficientFunction, ngs.CoefficientFunction]:
        """Real per-element values and their inverse as coefficients."""
        inverse = 1.0 / values if values.ndim == 1 else np.linalg.inv(values)
        return coefficient(self.built, values), coefficient(self.built, inverse)

    def _stretch_mu(self, stretch: Stretch) -> None:
        r"""Put the layer's stretch into the curl terms' coefficients and weights.

        The recovered flux is $\nu' \nabla\times E$ with $\nu'$ the
        stretched inverse permeability (the curl metric the solve's weak form
        uses, so the flux whose tangential trace it keeps continuous). Its
        weights are those of the modulus $|\nu'|$: for a background diagonal
        in the layer's axes $|\nu'| = |\Lambda|^{-1}|\nu|$ entrywise,
        and for a tilted one the congruence
        $|\Lambda|^{-1/2}|\nu||\Lambda|^{-1/2}$ (an equivalent norm).

        The quantity identities pair two recovered errors through the
        bilinear form itself, so ``mu_parts`` becomes $\mu' = (\nu')^{-1}$,
        complex: the value metric of $\mu$, since
        $(w J^{-1} C J^{-1})^{-1} = w^{-1} J C^{-1} J$.
        """
        scale = self.built.scale
        self.curl_metric = curl_metric = stretch_metric(stretch, "curl", scale)
        self.value_metric = value_metric = stretch_metric(stretch, "value", scale)
        self._half, self._half_inverse = _modulus_halves(stretch, scale)
        parts = self.mu_inverse_parts
        nu = parts[0] if len(parts) == 1 else parts[0] + 1j * parts[1]
        stretched = curl_metric.compose(nu)
        self.mu_inverse_parts = [stretched.real, stretched.imag]
        mu = value_metric.compose(self._whole(self.mu_parts))
        self.mu_parts = [mu.real, mu.imag]
        self.mu = _congruence(self._half, self.mu)
        self.mu_inverse = _congruence(self._half_inverse, self.mu_inverse)

    def layer_weights(
        self,
        flux_weight: ngs.CoefficientFunction,
        mass_weight: ngs.CoefficientFunction,
    ) -> tuple[ngs.CoefficientFunction, ngs.CoefficientFunction]:
        r"""The norm weights of eps_eff's flux and energy, in the layer's norm.

        ``flux_weight`` is $|\varepsilon_\mathrm{eff}|^{-1}$ and
        ``mass_weight`` $|\varepsilon_\mathrm{eff}|$ of the background
        (`_modulus_weights`). The stretched moduli are
        $|\varepsilon'| = |\Lambda|^{1/2}|\varepsilon_\mathrm{eff}|
        |\Lambda|^{1/2}$, equal to $|\Lambda||\varepsilon_\mathrm{eff}|$
        entrywise for a background diagonal in the layer's axes (a scalar
        included) and an equivalent norm for a tilted tensor; the flux weight
        is its inverse. Unchanged without a layer.
        """
        if self._half is None or self._half_inverse is None:
            return flux_weight, mass_weight
        return (
            _congruence(self._half_inverse, flux_weight),
            _congruence(self._half, mass_weight),
        )

    def recover(self, flux: ngs.CoefficientFunction) -> ngs.GridFunction:
        """The global L2 projection of ``flux`` into ``HDiv(order - 1)``."""
        return self._hdiv.project(flux)

    def element_integrals(self, density: ngs.CoefficientFunction) -> np.ndarray:
        """``density`` integrated over each tetrahedron of the solve domain."""
        form = ngs.LinearForm(self._p0)
        form += density * self._p0.TestFunction() * self.dx
        form.Assemble()
        out = np.zeros(len(self.model.mesh.tetrahedra))
        out[self.built.cell_order] = form.vec.FV().NumPy()
        return out

    def flux_residual(self, flux: ngs.CoefficientFunction) -> ngs.CoefficientFunction:
        """The recovered error of a flux, ``R(flux) - flux`` (eps E, eps grad V)."""
        return self.recover(flux) - flux

    def _whole(
        self, parts: Sequence[ngs.CoefficientFunction]
    ) -> ngs.CoefficientFunction:
        """A complex coefficient from its real part and imaginary part, if any."""
        return parts[0] if len(parts) == 1 else parts[0] + 1j * parts[1]

    def flux_residuals(
        self, fluxes: Sequence[ngs.CoefficientFunction]
    ) -> list[ngs.CoefficientFunction]:
        """`flux_residual` of a flux given as its real (and imaginary) part.

        A phased recovery projects the complex flux whole (its phase couples
        the two parts) and returns the parts of the residual.
        """
        if self.phases is None:
            return [self.flux_residual(f) for f in fluxes]
        if len(fluxes) != 2:
            raise AssertionError(
                "a phased recovery needs the flux as real and imaginary parts, "
                f"got {len(fluxes)} part(s): the imaginary part of its residual "
                "would be dropped"
            )
        whole = self._whole(fluxes)
        diff = self.recover(whole) - whole
        return [diff.real, diff.imag]

    def curl_residuals(
        self, curls: Sequence[ngs.CoefficientFunction]
    ) -> list[ngs.CoefficientFunction]:
        """The recovered error of mu^-1 curl E, ``R(mu^-1 curl) - mu^-1 curl``.

        ``curls`` is curl E as its real (and imaginary) part; so is the
        result, which has two parts when mu or the field is complex.
        """
        if self._hcurl is None:
            self._hcurl = self._projection(ngs.HCurl, type1=False)
        hcurl = self._hcurl
        fields = _times(self.mu_inverse_parts, curls)
        if self.phases is not None:
            if len(fields) != 2:
                raise AssertionError(
                    "a phased recovery needs the curl as real and imaginary "
                    f"parts, got {len(fields)} part(s): the imaginary part of "
                    "its residual would be dropped"
                )
            whole = self._whole(fields)
            diff = hcurl.project(whole) - whole
            return [diff.real, diff.imag]
        return [hcurl.project(field) - field for field in fields]

    def flux_error(self, flux: ngs.CoefficientFunction) -> np.ndarray:
        """``|| R(flux) - flux ||^2_{eps^-1, K}`` per tetrahedron."""
        diff = self.flux_residual(flux)
        return self.element_integrals(diff * (self.eps_inverse * diff))

    def curl_error(self, curl: ngs.CoefficientFunction) -> np.ndarray:
        """``|| R(mu^-1 curl) - mu^-1 curl ||^2_{|mu|, K}`` per tetrahedron."""
        return sum(
            (
                self.element_integrals(diff * (self.mu * diff))
                for diff in self.curl_residuals([curl])
            ),
            np.zeros(len(self.model.mesh.tetrahedra)),
        )

    def _facet_numbers(self) -> np.ndarray:
        """The NGSolve face number of each gfem triangle, -1 off the mesh's surfaces."""
        if self._facets is None:
            out = np.full(len(self.model.mesh.triangles), -1, dtype=np.int64)
            for i, el in enumerate(self.built.mesh.Elements(ngs.BND)):
                out[self.built.facet_order[i]] = el.faces[0].nr
            self._facets = out
        return self._facets

    def surface_integrals(
        self,
        beta: np.ndarray,
        x: Sequence[ngs.CoefficientFunction],
        y: Sequence[ngs.CoefficientFunction],
    ) -> np.ndarray:
        r"""$\sum_{F \subset \partial K} \beta_F \int_F x_t \cdot y_t$ per tetrahedron.

        ``beta`` is one complex coefficient per gfem triangle (0 off the
        surfaces wanted), already shared out between the faces' solve-domain
        sides; ``x`` and ``y`` are vector fields as their real (and
        imaginary) parts, read from inside each tetrahedron, and
        $x_t = x - (x \cdot n) n$. Complex bilinear, as `_bilinear`. Each
        face is integrated from every tetrahedron it bounds, with the
        face-wise constant ``beta`` on a facet space, so a tetrahedron's
        value is its own faces' share.
        """
        n_tet = len(self.model.mesh.tetrahedra)
        on = np.flatnonzero(beta != 0)
        if not len(on):
            return np.zeros(n_tet, complex)
        space = ngs.FacetFESpace(self.built.mesh, order=0)
        weights = []
        for values in (beta.real, beta.imag):
            gf = ngs.GridFunction(space)
            gf.vec.FV().NumPy()[self._facet_numbers()[on]] = values[on]
            weights.append(gf)
        sides = np.asarray(
            self.model.mesh._topology.surface_neighbours  # noqa: SLF001
        )[on].ravel()
        sides = sides[sides >= 0]
        owners = np.zeros(n_tet, bool)
        owners[sides[self.model._domain.active[sides]]] = True  # noqa: SLF001
        bits = ngs.BitArray(owners[self.built.cell_order].tolist())
        # a P0 test function leaves NGSolve's rule at degree 0: the bonus
        # brings it to the volume rule's degree, 2 order, exact for the
        # products of two recovered errors on a straight face
        boundary = ngs.dx(
            element_boundary=True,
            definedonelements=bits,
            bonus_intorder=quadrature.degree(self.order),
        )
        normal = ngs.specialcf.normal(3)

        def integrals(weight: ngs.GridFunction, u: Any, v: Any) -> np.ndarray:
            density = u * v - (u * normal) * (v * normal)
            form = ngs.LinearForm(self._p0)
            form += weight * density * self._p0.TestFunction() * boundary
            form.Assemble()
            out = np.zeros(n_tet)
            out[self.built.cell_order] = form.vec.FV().NumPy()
            return out

        real, imag = (
            _complex([[integrals(w, u, v) for v in y] for u in x]) for w in weights
        )
        return real + 1j * imag


def _natural_surfaces(
    model: Model, *, cracks: bool, sheets: Sequence[str]
) -> tuple[str, ...]:
    """The solve domain's natural surfaces, where the recovery is constrained.

    For a wave field (``cracks``) the model's `PMC` and default PMC surfaces;
    for a potential every exterior surface not held at a potential (not in
    ``sheets``). Sorted names; some may be interior in part.
    """
    domain = model._domain  # noqa: SLF001
    if cracks:
        names = set(model.default_pmc) | {
            b.surface for b in model.boundaries if isinstance(b, PMC)
        }
    else:
        fixed = set(sheets)
        names = {s for s in model.mesh.surfaces if domain.exterior(s)} - fixed
    return tuple(sorted(names))


def _exterior_elements(
    built: EngineMesh, region: ngs.Region, names: set[str]
) -> list[ngs.ElementId]:
    """Boundary elements of the surfaces ``names`` on the exterior of ``region``."""
    if not names:
        return []
    mesh = built.mesh
    inside = region.Mask()
    out = []
    for el in mesh.Elements(ngs.BND):
        if el.mat not in names:
            continue
        face = mesh[el.faces[0]]
        if sum(bool(inside[mesh[e].index]) for e in face.elements) == 1:
            out.append(ngs.ElementId(el))
    return out


def _sheet_faces(model: Model, built: EngineMesh, names: set[str]) -> frozenset[int]:
    """NGSolve face numbers of the surfaces ``names`` inside the solve domain."""
    domain = model._domain  # noqa: SLF001
    names = {name for name in names if domain.interior(name)}
    if not names:
        return frozenset()
    return frozenset(
        el.faces[0].nr for el in built.mesh.Elements(ngs.BND) if el.mat in names
    )


def _modulus_halves(
    stretch: Stretch, scale: float
) -> tuple[ngs.CoefficientFunction, ngs.CoefficientFunction]:
    r"""$|\Lambda|^{1/2}$ and $|\Lambda|^{-1/2}$ as diagonal 3x3 coefficients.

    $|\Lambda_x| = |s_y||s_z|/|s_x|$ and so on, with
    $|s| = \sqrt{1 + \sigma^2}$ real.
    """
    # Norm is the real modulus; .imag would fail on an axis with no layer, whose
    # factor NGSolve folds to a real constant
    mods = [ngs.Norm(s) for s in stretch_factors(stretch, scale)]
    sx, sy, sz = mods
    half = [ngs.sqrt(v) for v in (sy * sz / sx, sx * sz / sy, sx * sy / sz)]

    def diag(v: Sequence[Any]) -> ngs.CoefficientFunction:
        return ngs.CF((v[0], 0, 0, 0, v[1], 0, 0, 0, v[2]), dims=(3, 3))

    return diag(half), diag([1 / v for v in half])


def _congruence(
    half: ngs.CoefficientFunction, weight: ngs.CoefficientFunction
) -> ngs.CoefficientFunction:
    """``half weight half``: a scalar weight becomes a diagonal tensor."""
    if len(tuple(weight.dims)) == 2:
        return half * weight * half
    return weight * (half * half)


def _layer_faces(
    mesh: Mesh, built: EngineMesh, region: ngs.Region, in_layer: np.ndarray
) -> frozenset[int]:
    """NGSolve face numbers between a layer tetrahedron and a physical one.

    Found in array form from the tetrahedra's face triples; only the faces of
    the cut (the layer's inner surface) are then looked up in NGSolve, among
    the faces of one of their tetrahedra.
    """
    tets = np.sort(np.asarray(mesh.tetrahedra), axis=1)
    _, domain = cell_domains(mesh)
    inside = np.asarray(region.Mask(), bool)[domain - 1]
    layer = np.asarray(in_layer, bool)
    # the four faces of every tetrahedron as sorted node triples; a face of two
    # tetrahedra is two equal rows, adjacent once the rows are sorted
    triples = tets[:, [[1, 2, 3], [0, 2, 3], [0, 1, 3], [0, 1, 2]]].reshape(-1, 3)
    owner = np.repeat(np.arange(len(tets)), 4)
    order = np.lexsort(triples.T[::-1])
    triples, owner = triples[order], owner[order]
    shared = (triples[1:] == triples[:-1]).all(axis=1)
    first, second = owner[:-1][shared], owner[1:][shared]
    cut = inside[first] & inside[second] & (layer[first] != layer[second])
    cells = np.empty(len(built.cell_order), dtype=np.int64)
    cells[built.cell_order] = np.arange(len(built.cell_order))  # gfem cell -> NGSolve
    triangles = triples[:-1][shared][cut]
    faces = set()
    for tet, triangle in zip(first[cut], triangles, strict=True):
        for face in built.mesh[ngs.ElementId(ngs.VOL, int(cells[tet]))].faces:
            nodes = sorted(built.node_order[v.nr] for v in built.mesh[face].vertices)
            if nodes == triangle.tolist():
                faces.add(face.nr)
                break
    return frozenset(faces)


class RecoveryCache:
    """The recoveries and recovered errors of one mesh's solves.

    Every estimate made on one mesh (one `refine_mesh` cycle, or one
    `error_estimate` call) shares one cache, so that several quantities
    reading the same solved fields pay for each recovery once:

    - one `FluxRecovery` per (model, order, recovery flavour: ``cracks``,
      ``sheets``, ``static``);
    - one `PortRecovery` per wave port section mesh;
    - one NGSolve view of each field (`_parts`);
    - one eps_eff per (recovery, k) (`_effective_eps`);
    - one projection of each field's mu^-1 curl E and eps_eff E per
      (recovery, field, k) (`wave_residuals`), or of its eps grad V
      (`potential_residual`).

    Keys hold object identities, and the cache holds the keyed objects, so
    an id is never reused while it lives. Make one per mesh and drop it with
    the mesh: it keeps every recovered error alive.
    """

    def __init__(self, source_balls: Mapping[str, np.ndarray] | None = None) -> None:
        #: Source-ball tetrahedra (masks over the mesh's) by dipole name, fixed
        #: beforehand (refinement carries its input mesh's to their children);
        #: a dipole not named gets `source_balls` of the mesh estimated.
        self.source_balls: dict[str, np.ndarray] = {
            name: np.asarray(ball, bool) for name, ball in (source_balls or {}).items()
        }
        self._recoveries: dict[tuple, FluxRecovery] = {}
        self._entries: dict[tuple, Any] = {}
        self._held: list[Any] = []

    def recovery(
        self,
        model: Model,
        order: int,
        *,
        cracks: bool = False,
        sheets: Sequence[str] = (),
        static: bool = False,
        stretch: Stretch | None = None,
        layer_cut: bool = False,
        phases: Sequence[complex] | None = None,
    ) -> FluxRecovery:
        """The `FluxRecovery` of ``model`` at ``order``, built on first use.

        The layer's ``stretch`` enters the key by what the stretched
        operator depends on (`Stretch.key`: the layer geometry, the
        reference frequency and the target reflection), and ``layer_cut``
        as given. So do the Bloch ``phases``: a fixed-angle sweep's wave
        vector changes with frequency, and each phased mass is factorized
        once.
        """
        key = (
            id(model),
            order,
            cracks,
            tuple(sorted(sheets)),
            static,
            None if stretch is None else stretch.key,
            layer_cut,
            None if phases is None else tuple(phases),
        )
        if key not in self._recoveries:
            self._held.append(model)
            self._recoveries[key] = FluxRecovery(
                model,
                order,
                cracks=cracks,
                sheets=sheets,
                static=static,
                stretch=stretch,
                layer_cut=layer_cut,
                phases=phases,
            )
        return self._recoveries[key]

    def port_recovery(self, space: Any) -> PortRecovery:
        """The recovery factors of a wave port section's 2D mesh.

        One per `PortModeSpace` (the H1 and H(div) mass factorizations do not
        depend on frequency or on the mode), shared by every mode row.
        """
        return self._memo(("port", id(space)), (space,), lambda: PortRecovery(space))

    def port_error(
        self, model: Model, result: DrivenResult, name: str, n: int
    ) -> tuple[float, np.ndarray, np.ndarray]:
        r"""Wave port ``name``'s mode error at frequency ``n`` of ``result``.

        The estimate :math:`\eta_\gamma` (1/m), the per-triangle weights
        (1/m) and the tetrahedron behind each triangle, memoized: every entry
        of the port, at every frequency read, shares one kernel call.
        """

        def make() -> tuple[float, np.ndarray, np.ndarray]:
            from gfem._engine.port_mode_sensitivity import owner_tetrahedra

            mode = result.port_modes[name]
            # a planar wave port of a 3D model always carries its mode field
            field = cast("PortModeField", mode.e_field)
            space, basis, coords = field._data()  # noqa: SLF001
            error = port_mode_error(
                self,
                space,
                basis,
                coords[n : n + 1],
                gamma=np.asarray(mode.gamma)[n : n + 1],
                frequency=np.asarray(result.s.frequency)[n : n + 1],
            )
            return (
                float(error.eta[0]),
                error.weights[0],
                owner_tetrahedra(model, cast("PortSection", space.section)),
            )

        return self._memo(("port-error", id(result), name, n), (result,), make)

    def _memo(self, key: tuple, held: Sequence[Any], make: Callable[[], Any]) -> Any:
        if key not in self._entries:
            self._held.extend(held)
            self._entries[key] = make()
        return self._entries[key]

    def parts(
        self, field: Field, built: EngineMesh | None = None
    ) -> list[ngs.GridFunction]:
        """`_parts` of ``field``: its real part, and its imaginary part if any.

        On the mesh ``built`` when given (a periodic recovery's paired mesh).
        """
        return self._memo(
            ("parts", id(field), id(built)),
            (field, built),
            lambda: _parts(field, built),
        )

    def dual_field(self, field: Field, coefficients: np.ndarray) -> Field:
        """A dual solution as a field on ``field``'s space, one per solution.

        Every estimate of the mesh reading that dual shares it, and so its
        recovered errors (`wave_residuals`).
        """
        return self._memo(
            ("dual", id(field), id(coefficients)),
            (field, coefficients),
            lambda: dataclasses.replace(field, coefficients=coefficients),
        )

    def effective_eps(
        self, recovery: FluxRecovery, k: complex
    ) -> tuple[list[ngs.CoefficientFunction], list[ngs.CoefficientFunction]]:
        """`_effective_eps` of ``recovery`` at ``k``."""
        return self._memo(
            ("eps", id(recovery), complex(k)),
            (),
            lambda: _effective_eps(recovery, k),
        )

    def wave_residuals(
        self,
        recovery: FluxRecovery,
        field: Field,
        k: complex,
        scattered: Field | None = None,
    ) -> tuple[list[ngs.CoefficientFunction], list[ngs.CoefficientFunction]]:
        """The recovered errors of a wave field at ``k`` (`_residuals`).

        mu^-1 curl E and eps_eff E, each as its real (and imaginary) part;
        eps_eff at ``k`` in the mesh's length unit. With a ``scattered``
        field (an incident field's, with a layer) the layer's tetrahedra
        read it and the others ``field`` (`mixed_view`).
        """

        def make() -> Any:
            eps, _ = self.effective_eps(recovery, k)
            values, curls = self.view(recovery, field, scattered)
            return _residuals(recovery, values, eps, curls)

        return self._memo(
            ("wave", id(recovery), id(field), id(scattered), complex(k)),
            (field, scattered),
            make,
        )

    def view(
        self, recovery: FluxRecovery, field: Field, scattered: Field | None = None
    ) -> tuple[list[ngs.CoefficientFunction], list[ngs.CoefficientFunction]]:
        """The field read by the estimate and its curl, as real parts.

        Of ``field``, or with a ``scattered`` field of the layer's
        tetrahedra's own: ``scattered`` there, ``field`` elsewhere.
        """

        def make() -> Any:
            built = recovery.built if recovery.periodic else None
            return _mixed_view(
                recovery,
                self.parts(field, built),
                None if scattered is None else self.parts(scattered, built),
            )

        return self._memo(
            ("view", id(recovery), id(field), id(scattered)), (field, scattered), make
        )

    def potential_residual(
        self, recovery: FluxRecovery, field: Field
    ) -> tuple[ngs.GridFunction, ngs.CoefficientFunction, ngs.CoefficientFunction]:
        """A potential's view, its flux eps grad V, and ``R(flux) - flux``."""

        def make() -> Any:
            (gf,) = self.parts(field)
            flux = recovery.eps * ngs.grad(gf)
            return gf, flux, recovery.flux_residual(flux)

        return self._memo(("potential", id(recovery), id(field)), (field,), make)


@dataclasses.dataclass(frozen=True)
class Terms:
    r"""One quantity's error identity on one solve, tetrahedron by tetrahedron.

    The identity's volume part is sum_K a_K, with
    a_K = c_K - lam m_K of the recovered errors of the quantity's field and
    of its dual, complex bilinear (not Hermitian):

        c_K = int_K (R(mu^-1 curl E_i) - mu^-1 curl E_i) . mu (...)_j
        m_K = int_K (R(eps E_i) - eps E_i) . eps^-1 (...)_j

    An estimate kind builds its value from these: an entry keeps the curl
    and mass sums apart (`value`); a later kind may combine several entries'
    complex sums (``curl_sum``, ``mass_sum``) or per-tetrahedron terms before
    taking magnitudes.

    Attributes:
        curl: c_K per tetrahedron, complex, gfem tetrahedron order; zero for
            a potential.
        mass: m_K per tetrahedron, complex.
        lam: The factor of m_K in a_K: k0^2 for an S entry, k^2 (complex on
            a lossy mode) for omega, -1 for a capacitance (a_K = m_K).
        scale: The positive factor carrying a_K into the quantity's units.
        elementwise: Whether `value` sums |a_K| over the tetrahedra (a
            capacitance entry, whose off-diagonal terms have no sign)
            instead of keeping the curl and mass sums whole.
        port: The wave ports' own term, in the quantity's units, added to
            `value` (0 without one; see `_port_term`).
        port_weights: Its weight on each tetrahedron (the ones behind the
            port faces), added to `weights`; ``None`` without a port term.
        surface: $s_K$, the `Absorbing` and `Impedance` surfaces' boundary
            term of $a_K = c_K - \lambda m_K + s_K$ per tetrahedron (on the
            ones owning their faces, `_surface_pair`), complex; ``None``
            without one. `value` adds ``scale`` $|\sum_K s_K|$ and `weights`
            ``scale`` $|s_K|$: never let cancel against the volume terms.
    """

    curl: np.ndarray
    mass: np.ndarray
    lam: complex
    scale: float
    elementwise: bool = False
    port: float = 0.0
    port_weights: np.ndarray | None = None
    surface: np.ndarray | None = None

    @property
    def curl_sum(self) -> complex:
        """sum_K c_K."""
        return complex(self.curl.sum())

    @property
    def mass_sum(self) -> complex:
        """sum_K m_K."""
        return complex(self.mass.sum())

    @property
    def weights(self) -> np.ndarray:
        """Each tetrahedron's |a_K| in the quantity's units (the marking indicator).

        With a port term, its weights are added.
        """
        weights = self.scale * (
            np.abs(self.curl - self.lam * self.mass)
            + _surface_weights(self.surface, len(self.curl))
        )
        return _with_port(weights, self.port_weights)

    @property
    def value(self) -> float:
        r"""The entry's estimate: :math:`s(|\sum_K c_K| + |\lambda||\sum_K m_K|)`.

        The two sums are never let cancel over the mesh. With
        ``elementwise``, ``sum_K |a_K| scale`` (the sum of `weights`).
        """
        if self.elementwise:
            return float(self.weights.sum())
        return (
            float(
                self.scale
                * (
                    abs(self.curl_sum)
                    + abs(self.lam) * abs(self.mass_sum)
                    + _surface_sum(self.surface)
                )
            )
            + self.port
        )


def _grid_function(
    field: Field, real_part: bool = True, built: EngineMesh | None = None
) -> ngs.GridFunction:
    """A real NGSolve view of a field (its real or imaginary part).

    On ``built`` when given, the paired mesh of a periodic model: CFs of two
    NGSolve meshes do not mix, and the paired mesh numbers the field's DOFs
    as the unpaired one does.
    """
    excluded = field._excluded  # noqa: SLF001
    if built is None:
        _, space, _ = fe_space(
            field.mesh, field.support, excluded, field.space, field.order
        )
    else:
        region = support_region(built, field.mesh, field.support, excluded)
        space = _build(region, field.space, field.order)
    values = np.asarray(field.coefficients)
    gf = ngs.GridFunction(space)
    gf.vec.FV().NumPy()[:] = values.real if real_part else values.imag
    return gf


def electrostatic(
    model: Model,
    result: ElectrostaticResult,
    threads: int | None = None,
    *,
    cache: RecoveryCache | None = None,
) -> list[list[np.ndarray]]:
    """Normalized squared indicators of each terminal's potential.

    One solve (the whole capacitance matrix), holding one field per
    terminal: eta_K^2 / || grad V ||^2_eps per tetrahedron. ``cache`` shares
    the recovery and the recovered errors with the mesh's other estimates.
    """
    cache = cache or RecoveryCache()
    with task_manager(threads):
        recovery = _potential_recovery(model, result, cache)
        group = []
        for field in result.potential.values():
            gf, flux, diff = cache.potential_residual(recovery, field)
            energy = recovery.element_integrals(ngs.grad(gf) * flux).sum()
            error = recovery.element_integrals(diff * (recovery.eps_inverse * diff))
            group.append(error / energy)
    return [group]


def _potential_recovery(
    model: Model, result: ElectrostaticResult, cache: RecoveryCache
) -> FluxRecovery:
    """The flux recovery of an electrostatic solve's potentials.

    Cut along the interior surfaces the problem holds at a fixed potential
    (its terminals and ground, and the model's PEC and conductor surfaces),
    across which the solved flux jumps.
    """
    sheets = set(result._fixed) | {  # noqa: SLF001
        b.surface for b in model.boundaries if isinstance(b, (PEC, Conductor))
    }
    order = next(iter(result.potential.values())).order
    return cache.recovery(model, order, sheets=sorted(sheets), static=True)


def driven(
    model: Model,
    result: DrivenResult,
    threads: int | None = None,
    *,
    cache: RecoveryCache | None = None,
) -> list[list[np.ndarray]]:
    """Normalized squared indicators of each kept field, grouped by frequency.

    One group per frequency, holding one field per excited port, estimated
    one at a time. A point dipole's field is estimated outside its source
    ball (``cache.source_balls``, else `source_balls`); every other field
    over the whole solve domain.

    Raises:
        ValueError: A dipole's source ball covers the solve domain
            (`check_source_balls`).
    """
    cache = cache or RecoveryCache()
    groups: dict[float, list[np.ndarray]] = {}
    unfixed = {n: s for n, s in result.sources.items() if n not in cache.source_balls}
    balls = {**source_balls(model.mesh, unfixed), **cache.source_balls}
    check_source_balls(model, balls)
    with task_manager(threads):
        for (frequency, label), field in zip(
            result.kept, map(unsplit, result.e_fields), strict=True
        ):
            stretch = _stretch_of(model, field)
            scattered = _scattered_of(model, result, frequency, label)
            recovery = cache.recovery(
                model,
                field.order,
                cracks=True,
                stretch=stretch,
                layer_cut=scattered is not None,
                phases=_field_phases(model, field),
            )
            # a dipole's column is measured outside its own ball only: the
            # other columns' fields are regular there
            groups.setdefault(frequency, []).append(
                _wave(recovery, field, cache, scattered, balls.get(label))
            )
    return list(groups.values())


def _stretch_of(model: Model, field: Field) -> Stretch | None:
    """The layer's stretch ``field`` was solved with, ``None`` without a layer."""
    return field_stretch(model, field) if model.pml is not None else None


def _scattered_of(
    model: Model, result: DrivenResult, frequency: float, label: str
) -> Field | None:
    """An incident column's scattered field where a layer reads it, else ``None``.

    With a layer, the layer's equations hold the scattered field and the
    others the total one; the two differ across the layer's inner face.
    """
    if model.pml is None or not isinstance(result.sources.get(label), INCIDENT):
        return None
    return unsplit(result.e_field(frequency, label, part="scattered"))


def _field_phases(model: Model, field: Field) -> tuple[complex, ...] | None:
    """The Bloch phases of a periodic model's pairs under a field's wave vector.

    ``None`` without periodic pairs, without a wave vector, or for a zero one:
    the phases are then all 1, and the real recovery (real spaces, sparse
    Cholesky) is the same recovery.
    """
    wave_vector = field._wave_vector  # noqa: SLF001
    if not model._periodic or wave_vector is None:  # noqa: SLF001
        return None
    if not np.any(np.asarray(wave_vector, float)):
        return None
    built = discretization(model.mesh, model._periodic).built  # noqa: SLF001
    return bloch_phases(model, wave_vector, pairs=built.pairs)


def eigenmode(
    model: Model,
    result: EigenmodeResult,
    threads: int | None = None,
    *,
    cache: RecoveryCache | None = None,
) -> list[list[np.ndarray]]:
    """Normalized squared indicators of each mode, one group per mode."""
    cache = cache or RecoveryCache()
    fields = list(result.e_fields)
    with task_manager(threads):
        recovery = cache.recovery(model, fields[0].order, cracks=True)
        return [[_wave(recovery, field, cache)] for field in fields]


def _wave(
    recovery: FluxRecovery,
    field: Field,
    cache: RecoveryCache,
    scattered: Field | None = None,
    balls: np.ndarray | None = None,
) -> np.ndarray:
    """eta_K^2 / energy of one time-harmonic electric field.

    eta_K^2 = || R(mu^-1 curl E) - mu^-1 curl E ||^2_{|mu|,K}
    + |k|^2 || R(eps_eff E) - eps_eff E ||^2_{|eps_eff|^-1,K}, with k =
    omega / c in the mesh's length unit (complex for a lossy mode) and
    eps_eff = eps_r (1 - i tan_delta) - i eta0 sigma scale / k, the total
    current whose normal component is continuous; |.|^2 of a complex
    residual sums its real and imaginary parts. The energy is
    || curl E ||^2_{|mu|^-1} + |k|^2 int |eps_eff| |E|^2 over the solve
    domain. A complex mu_r enters mu^-1 curl E whole and the norms through
    its modulus (`FluxRecovery`). Without loss eps_eff = eps_r,
    |mu| = mu, and this is the lossless estimate.

    With a layer (``recovery.stretch``) eps_eff and mu^-1 are the stretched
    tensors of the solve in the layer, and the weights their moduli
    (`FluxRecovery.layer_weights`). With ``scattered`` (an incident field
    and a layer) the layer's tetrahedra read that field and the others
    ``field``.

    ``balls`` flags the tetrahedra of the source ball of the point dipole
    whose field this is (`source_balls`): their indicators are zero and they
    are left out of the energy. The recovery itself is global.
    """
    built = recovery.built
    k = complex(np.asarray(field.omega)) / scipy.constants.c * built.scale
    k2 = abs(k) ** 2
    values = _lossy_eps_eff(recovery, k)
    if values is None:
        flux_weight, mass_weight = recovery.eps_inverse, recovery.eps
    else:
        flux_weight, mass_weight = (
            coefficient(built, w) for w in _modulus_weights(values)
        )
    flux_weight, mass_weight = recovery.layer_weights(flux_weight, mass_weight)
    parts, view_curls = cache.view(recovery, field, scattered)
    curls, fluxes = cache.wave_residuals(recovery, field, k, scattered)
    eta2 = np.zeros(len(recovery.model.mesh.tetrahedra))
    energy = 0.0
    for gf, curl, rc, rf in zip(parts, view_curls, curls, fluxes, strict=True):
        eta2 += recovery.element_integrals(
            rc * (recovery.mu * rc)
        ) + k2 * recovery.element_integrals(rf * (flux_weight * rf))
        density = recovery.element_integrals(
            curl * (recovery.mu_inverse * curl) + k2 * (gf * (mass_weight * gf))
        )
        energy += (density if balls is None else density[~balls]).sum()
    if balls is not None:
        eta2[balls] = 0.0
    return eta2 / energy


#: A tetrahedron with a vertex within this relative slack of a source ball's
#: radius is in the ball: the vertices' coordinates carry round-off of order
#: 1e-16 relative to the mesh extent, far under it, and a vertex that is on the
#: sphere by construction (the radius is itself a vertex distance) must count.
_BALL_SLACK = 1e-9


def source_radius(mesh: Mesh, position: Sequence[float]) -> float:
    """The source-ball radius (m) of a point on ``mesh``.

    The largest distance from ``position`` to a vertex of the tetrahedra
    holding it (to `probe.ON_FACE`, barycentric): a point on a face, an edge
    or a vertex lies in several, and all count.
    """
    from gfem._engine.probe import ON_FACE, _barycentric

    nodes = np.asarray(mesh.nodes, float)
    tets = np.asarray(mesh.tetrahedra)
    point = np.asarray(position, float)
    bary = _barycentric(nodes, tets, np.broadcast_to(point, (len(tets), 3)))
    held = tets[bary.min(axis=1) >= -ON_FACE]
    if not len(held):
        raise ValueError(f"Point {tuple(point)} m is outside the mesh.")
    return float(np.linalg.norm(nodes[held] - point, axis=-1).max())


def source_balls(
    mesh: Mesh,
    sources: Mapping[str, Any],
    radii: Mapping[str, float] | None = None,
) -> dict[str, np.ndarray]:
    """Each point dipole's source-ball tetrahedra, by name, in source order.

    A tetrahedron is in the ball of radius ``radii[name]`` (`source_radius`
    when the name is not in ``radii``) around a dipole when one of its
    vertices lies within that radius, to `_BALL_SLACK`. Sources that are not
    point dipoles have none.
    """
    from gfem._sources import DIPOLES

    nodes = np.asarray(mesh.nodes, float)
    tets = np.asarray(mesh.tetrahedra)
    balls = {}
    for name, source in sources.items():
        if not isinstance(source, DIPOLES):
            continue
        rho = (radii or {}).get(name)
        if rho is None:
            rho = source_radius(mesh, source.position)
        distance = np.linalg.norm(nodes - np.asarray(source.position, float), axis=1)
        balls[name] = (distance[tets] <= rho * (1 + _BALL_SLACK)).any(axis=1)
    return balls


def ball_shells(mesh: Mesh, balls: Mapping[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Each source ball's shell, as a tetrahedron mask, by dipole name.

    The shell of a ball (a mask of `source_balls`) is the tetrahedra outside
    every ball sharing a vertex with it. Refinement marks a ball by its own
    and its shell's indicators: its dipole's are zero in it, yet the dipole's
    load on cells of the ball's size limits the field outside it.
    """
    if not balls:
        return {}
    tets = np.asarray(mesh.tetrahedra)
    outside = ~np.logical_or.reduce(list(balls.values()))
    shells = {}
    for name, ball in balls.items():
        touched = np.zeros(len(mesh.nodes), bool)
        touched[tets[ball]] = True
        shells[name] = outside & touched[tets].any(axis=1)
    return shells


def check_source_balls(model: Model, balls: Mapping[str, np.ndarray]) -> None:
    """Raise when a dipole's source ball leaves no tetrahedron to measure on.

    Its field is estimated outside the ball, relative to its energy there:
    a ball holding every tetrahedron of the solve domain leaves both zero.

    Raises:
        ValueError: A ball covers the solve domain; the message names the
            dipole.
    """
    active = np.asarray(model._domain.active, bool)  # noqa: SLF001
    for name, ball in balls.items():
        if not (active & ~ball).any():
            raise ValueError(
                f"The source ball of the point dipole {name!r} covers the "
                "whole solve domain: no tetrahedron is left outside it to "
                "estimate its field on. Start from a mesh finer near the dipole."
            )


def _modulus_weights(eps: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The flux and energy weights of a complex eps_eff (or mu_r) per tetrahedron.

    |eps|^-1 and |eps| for a scalar; for a tensor A, (A A^H)^{-1/2} and
    (A^H A)^{1/2}, A^-1 and A for a real symmetric A. Real for every tensor
    gfem represents: A = R D R^T with real orthonormal axes R shared by
    eps_r, tan_delta and conductivity (and by mu_r), so A A^H = R |D|^2 R^T
    is real and ``.real`` drops only rounding.
    """
    if eps.ndim == 1:
        return 1.0 / np.abs(eps), np.abs(eps)

    def power(h: np.ndarray, p: float) -> np.ndarray:
        values, vectors = np.linalg.eigh(h)
        return np.einsum("tij,tj,tkj->tik", vectors, values**p, vectors.conj()).real

    adjoint = eps.conj().transpose(0, 2, 1)
    return power(eps @ adjoint, -0.5), power(adjoint @ eps, 0.5)


def combine(
    solves: Sequence[Sequence[np.ndarray]],
) -> tuple[tuple[float, ...], np.ndarray]:
    """Per-solve estimates and per-tetrahedron indicators from normalized eta^2.

    ``solves`` holds, per solve (a frequency, a mode, or the one electrostatic
    solve), the normalized squared indicators of each of its fields. A
    solve's estimate is sqrt(sum over its tetrahedra and fields / its field
    count); a tetrahedron's indicator is the root mean square over the solves
    of its indicator in each (itself the root mean square over the solve's
    fields).
    """
    per_solve = [np.mean(np.asarray(fields), axis=0) for fields in solves]
    values = tuple(float(np.sqrt(eta2.sum())) for eta2 in per_solve)
    indicators = np.sqrt(np.mean(per_solve, axis=0))
    return values, indicators


# --- the quantity estimator -------------------------------------------------
#
# Each quantity has an exact quadratic error identity in the error e = u_h - u
# of its field and of its free dual (the potential itself, the other port's
# forward field, the eigenvector). The quantity estimator puts the recovered
# errors (R(flux) - flux, as for the field estimator) in place of e, element
# by element, volume terms only:
#
#   c_K(e_i, e_j) = int_K (R(mu^-1 curl E_i) - mu^-1 curl E_i) . mu (...)_j
#   m_K(e_i, e_j) = int_K (R(eps E_i) - eps E_i) . eps^-1 (...)_j
#
# complex bilinear (not Hermitian). Each kernel returns these terms whole
# (`Terms`): the complex c_K and m_K, their sums, lam and the scale. An entry's
# reported estimate is the magnitude |sum c_K| + |lam| |sum m_K| (the two terms
# are never let cancel over the mesh), scaled to the quantity's units. A
# tetrahedron's weight is the magnitude of its term of the identity,
# |a_K| = |c_K - lam m_K| with the same scale (the marking indicator): marking
# is unchanged by the reported sum, and the weights add up to neither that sum
# nor |sum a_K| in general.


def capacitance(
    model: Model,
    result: ElectrostaticResult,
    i: str,
    j: str,
    threads: int | None = None,
    *,
    cache: RecoveryCache | None = None,
) -> Terms:
    """The terms of ``capacitance[i, j]``'s relative error identity.

    C_ij,h - C_ij = a(e_i, e_j) for the potentials of terminals i and j at
    1 V, each the other's free dual. A tetrahedron's term is m_K(i, j), the
    recovered flux errors of the two potentials in the eps^-1 product (real;
    `Terms.curl` is zero and ``lam`` -1). The scale is 1 / |a_h(u_i, u_j)|
    and the terms are ``elementwise``: the estimate is sum_K |m_K(i, j)|
    over |a_h(u_i, u_j)|, never letting the terms of an off-diagonal entry
    (which have no sign) cancel. At i = j it is the square of the field
    estimate of that terminal's potential, the weights `electrostatic` gives
    it.
    """
    cache = cache or RecoveryCache()
    with task_manager(threads):
        recovery = _potential_recovery(model, result, cache)
        gi, _, ri = cache.potential_residual(recovery, result.potential[i])
        _, flux_j, rj = cache.potential_residual(recovery, result.potential[j])
        energy = recovery.element_integrals(ngs.grad(gi) * flux_j).sum()
        mass = recovery.element_integrals(ri * (recovery.eps_inverse * rj))
    return Terms(
        curl=np.zeros(len(mass), complex),
        mass=mass.astype(complex),
        lam=-1.0,
        scale=1.0 / abs(energy),
        elementwise=True,
    )


def s_entry(
    model: Model,
    result: DrivenResult,
    to: str,
    source: str,
    threads: int | None = None,
    *,
    adjoints: Mapping[tuple[float, Hashable], Field] | None = None,
    cache: RecoveryCache | None = None,
) -> list[Terms]:
    r"""The terms of ``s[to, source]``'s absolute error identity, per frequency.

    With port i = ``to``, j = ``source``, e = u_h - u, and z_i the adjoint
    of port i's S functional f_i (A z_i = f_i, A complex symmetric):
    O_ij,h - O_ij = f_i(e_j) = -a(e_j, z_i,h - z_i) for the raw outgoing
    wave O, and $S_{ij} = (O_{ij} - \delta_{ij}) d_i d_j$ with the
    de-embedding d (``exp(gamma offset)``, 1 for a lumped port).
    $a = c - k_0^2 m + s$ with $k_0$ in the mesh's length unit (``lam``); m
    recovers $\varepsilon_\mathrm{eff} E$ (`_effective_eps`) and s is the
    `Absorbing` and `Impedance` surfaces' boundary term (`_surface_pair`,
    absent without one). The terms are those of the recovered errors of
    $x_j$ and $z_i$, scaled by $|d_i d_j|$ (and the free dual's $|c_i|$): the
    estimate is $|d_i d_j| (|\sum c_K| + k_0^2 |\sum m_K| + |\sum s_K|)$, a
    tetrahedron's $|d_i d_j| (|c_K - k_0^2 m_K| + |s_K|)$.

    ``adjoints`` holds z_i per (frequency, port) where port i is not
    excited or its functional is not parallel to its excitation (a guard:
    every wave port measured is parallel).
    Elsewhere z_i = c_i x_i with c_i = -i / (4 k0 eta0) for fields of 1 W
    incident, times kappa^2 / N for a wave port with a voltage
    path (`_free_dual_ratio`): the free dual, x_i on that scale.
    """
    cache = cache or RecoveryCache()
    adjoints = adjoints or {}
    out = []
    with task_manager(threads):
        for frequency in result.s.frequency:
            pair = _s_pair(
                model,
                result,
                float(frequency),
                (to, source),
                adjoints=adjoints,
                cache=cache,
            )
            out.append(
                Terms(
                    curl=pair.curl,
                    mass=pair.mass,
                    lam=pair.lam,
                    scale=float(abs(pair.factor)),
                    port=pair.port,
                    port_weights=pair.port_weights,
                    surface=pair.surface,
                )
            )
    return out


# exp overflows a double near 709.8: a term this large is already beyond any
# tolerance, and the cap keeps it (and 0 times it) finite
_EXPONENT_CAP = 700.0


def _expm1(x: float) -> float:
    """``expm1(x)`` with ``x`` capped so that it never overflows."""
    return float(np.expm1(min(x, _EXPONENT_CAP)))


def _with_port(weights: np.ndarray, port_weights: np.ndarray | None) -> np.ndarray:
    """``weights`` plus the port term's, when there is one."""
    return weights if port_weights is None else weights + port_weights


@dataclasses.dataclass
class _PortSum:
    r"""One port's part of an objective at one frequency.

    ``total`` is :math:`\sum_e c_e S_e m_e` over the entries read, ``eta`` the
    port's :math:`|o|\eta_\gamma` (dimensionless) and ``weights`` its
    :math:`|o| w_K` on the tetrahedra.
    """

    total: complex
    eta: float
    weights: np.ndarray


@dataclasses.dataclass(frozen=True)
class _PortShare:
    """One wave port's part of an S entry's port term, before any magnitude.

    ``s`` is the entry's de-embedded S, ``multiplicity`` the port's count in
    the entry (2 on a diagonal entry), ``offset`` its |o| (m), ``eta`` its
    mode estimate (1/m) and ``weights`` the per-triangle weights (1/m) on the
    tetrahedra behind its faces.
    """

    port: str
    s: complex
    multiplicity: int
    offset: float
    eta: float
    weights: np.ndarray


@dataclasses.dataclass(frozen=True)
class _SPair:
    r"""One S entry's identity terms at one frequency, with its complex factor.

    $S_{ij,h} - S_{ij} \approx -\mathrm{factor} \sum_K (\mathrm{curl}_K -
    \lambda\,\mathrm{mass}_K + \mathrm{surface}_K)$, factor =
    $d_i d_j$ times the free dual's scale ``-i / (4 k0 eta0)`` (the S
    functional of every excited port, lumped or wave, parallel to its
    excitation), or 1 for a solved adjoint. ``port`` and ``port_weights``
    are the wave ports' own term (`_port_term`), 0 and ``None`` without one;
    ``shares`` keeps it per port, for the objectives that combine it.
    ``surface`` is the boundary term $s_K$ (`_surface_pair`), ``None`` without
    an `Absorbing` or `Impedance` surface.
    """

    curl: np.ndarray
    mass: np.ndarray
    lam: complex
    factor: complex
    port: float = 0.0
    port_weights: np.ndarray | None = None
    shares: tuple[_PortShare, ...] = ()
    surface: np.ndarray | None = None

    @property
    def value(self) -> float:
        r"""The entry's estimate with the port term added.

        :math:`|F|(|\sum_K c_K| + |\lambda||\sum_K m_K| + |\sum_K s_K|)`.
        """
        return (
            float(
                abs(self.factor)
                * (
                    abs(self.curl.sum())
                    + abs(self.lam) * abs(self.mass.sum())
                    + _surface_sum(self.surface)
                )
            )
            + self.port
        )

    @property
    def magnitudes(self) -> np.ndarray:
        r"""Each tetrahedron's weight :math:`|w_K| + |F s_K|`, plus the port's."""
        weights = np.abs(self.weights) + abs(self.factor) * _surface_weights(
            self.surface, len(self.curl)
        )
        return _with_port(weights, self.port_weights)

    @property
    def excess(self) -> float:
        r"""The fraction of the port term beyond its first order in :math:`x`.

        :math:`(\operatorname{expm1}(x) - x) / \operatorname{expm1}(x)`, 0
        without a port term.
        """
        x = sum(share.multiplicity * share.offset * share.eta for share in self.shares)
        if x <= 0:
            return 0.0
        return float(np.clip(1 - x / _expm1(x), 0.0, 1.0))

    @property
    def weights(self) -> np.ndarray:
        """The complex terms ``factor (c_K - lam m_K)`` per tetrahedron."""
        return self.factor * (self.curl - self.lam * self.mass)


def _s_pair(
    model: Model,
    result: DrivenResult,
    f: float,
    entry: tuple[str, str],
    *,
    adjoints: Mapping[tuple[float, Hashable], Field],
    cache: RecoveryCache,
) -> _SPair:
    """`_SPair` of ``s[to, source]`` at frequency ``f`` (see `s_entry`)."""
    to, source = entry
    fields = dict(zip(result.kept, map(unsplit, result.e_fields), strict=True))
    n = list(result.s.frequency).index(f)
    d = _deembedding(result)
    eta0 = scipy.constants.mu_0 * scipy.constants.c
    f_source = fields[f, source]
    recovery = cache.recovery(
        model, f_source.order, cracks=True, stretch=_stretch_of(model, f_source)
    )
    k = 2 * np.pi * f / scipy.constants.c * recovery.built.scale
    _, eps_inverse = cache.effective_eps(recovery, k)
    ri = cache.wave_residuals(recovery, f_source, k)
    adjoint = adjoints.get((f, to))
    if adjoint is not None:
        rj, scale = cache.wave_residuals(recovery, adjoint, k), 1.0 + 0j
    else:
        rj = cache.wave_residuals(recovery, fields[f, to], k)
        scale = -1j / (4 * k * eta0) * _free_dual_ratio(model, result, to)[n]
    curl, mass = _pair(recovery, ri, rj, eps_inverse)
    surface = _surface_pair(recovery, k, ri, rj, eps_inverse)
    port, port_weights, shares = _port_term(model, result, n, entry, cache)
    return _SPair(
        curl=curl,
        mass=mass,
        lam=k**2,
        factor=complex(scale * d[to][n] * d[source][n]),
        port=port,
        port_weights=port_weights,
        shares=shares,
        surface=surface,
    )


def _port_term(
    model: Model,
    result: DrivenResult,
    n: int,
    entry: tuple[str, str],
    cache: RecoveryCache,
) -> tuple[float, np.ndarray | None, tuple[_PortShare, ...]]:
    r"""The wave ports' own term of ``s[entry]`` at frequency ``n``, with weights.

    A wave port's offset :math:`o` multiplies S by :math:`e^{\gamma o}` and
    :math:`\gamma` is solved on the port's 2D mesh, so its error
    :math:`\eta_\gamma` (`port_mode_error`) moves S by at most
    :math:`|S_{ij}|(e^{x_{ij}} - 1)`, :math:`x_{ij} = \sum_k m_k |o_k|
    \eta_{\gamma,k}` over the entry's ports (:math:`m_k = 2` for the port
    of a diagonal entry); :math:`x` is capped before the exponential so the
    term stays finite. The weights are :math:`|S_{ij}|
    \frac{\operatorname{expm1}(x)}{x}\sum_k m_k |o_k| w_{K,k}` on the
    tetrahedra behind each port's faces: scaled by :math:`\operatorname{expm1}(x)/x`
    so that their sum follows the value's form. A lumped port and a
    zero offset add nothing, and the kernel is not called when no port of the
    entry has an offset: ``(0.0, None, ())``. The per-port shares are
    returned for the objectives, which combine them across entries.
    """
    offsets = dict(result.offsets)
    ports = [
        name
        for name in entry
        if name in result.port_modes and offsets.get(name, 0.0) != 0.0
    ]
    if not ports:
        return 0.0, None, ()
    x = 0.0
    on_owners = np.zeros(len(model.mesh.tetrahedra))
    s_complex = complex(result.s[entry][n])
    shares = []
    for name in dict.fromkeys(ports):
        eta, weights, owners = cache.port_error(model, result, name, n)
        m = ports.count(name)
        x += m * abs(offsets[name]) * eta
        on = owners >= 0
        np.add.at(on_owners, owners[on], m * abs(offsets[name]) * weights[on])
        per_tet = np.zeros(len(model.mesh.tetrahedra))
        np.add.at(per_tet, owners[on], weights[on])
        shares.append(_PortShare(name, s_complex, m, abs(offsets[name]), eta, per_tet))
    s_de = abs(s_complex)
    grow = _expm1(x) / x if x > 0 else 1.0
    return float(s_de * _expm1(x)), s_de * grow * on_owners, tuple(shares)


@dataclasses.dataclass(frozen=True)
class ObjectiveTerms:
    """An objective's estimate on one result: its value and tetrahedron weights.

    Attributes:
        linear: The combined-dual term, summed over frequencies as magnitudes.
        remainder: The Hessian remainder 1/2 sum_ab ||H_ab|| eta_a eta_b.
        weights: Each tetrahedron's term in the objective's units (its
            ``indicators**2``).
    """

    linear: float
    remainder: float
    weights: np.ndarray

    @property
    def value(self) -> float:
        """The estimate: ``linear + remainder``."""
        return self.linear + self.remainder


def objective_of_s(
    model: Model,
    result: DrivenResult,
    reads: Sequence[tuple[float, str, str, complex]],
    curvature: np.ndarray,
    threads: int | None = None,
    *,
    adjoints: Mapping[tuple[float, Hashable], Field] | None = None,
    cache: RecoveryCache | None = None,
) -> ObjectiveTerms:
    r"""An objective of S's estimate, in its C form.

    $\eta_J = \sum_f (|\sum_K X_{c,K}| + k_f^2 |\sum_K X_{m,K}| +
    |\sum_K X_{s,K}|) + \tfrac12 \sum_{ab} \|H_{ab}\| \eta_a \eta_b$,
    with $X_{\cdot,K} = \sum_e ct_e\,\mathrm{factor}_e\,(\cdot)_{K,e}$
    over the entries $e = (f, \mathrm{to}, \mathrm{from})$ read at f: the
    combined dual of the entries' identities (`_SPair`), whose pair sums are
    combined before taking magnitudes. $\eta_a$ is entry a's own S estimate.

    A tetrahedron's weight is $\sum_f (|\sum_e ct_e\,\mathrm{factor}_e
    (c_K - k^2 m_K)| + |X_{s,K}|)$, plus its share of the remainder,
    $\tfrac12 \sum_{ab} \|H_{ab}\| \eta_b |a_{K,a}|$. $X_s$ is the
    surfaces' boundary term (`_surface_pair`), absent without an `Absorbing`
    or `Impedance` surface.

    Args:
        reads: Per read entry, (frequency, to, from, cotangent), in the
            order of ``curvature``'s rows.
        curvature: ``||H_ab||_2`` over the read entries.
        adjoints: The solved S-functional adjoints per (frequency, port),
            for a read row whose port is not excited or not parallel.
    """
    cache = cache or RecoveryCache()
    rows = [(f, to, source) for f, to, source, _ in reads]
    pairs = _s_pairs(
        model, result, rows, adjoints=adjoints or {}, cache=cache, threads=threads
    )
    cotangents = np.array([ct for *_, ct in reads], complex)
    return _combined(pairs, cotangents, curvature, len(model.mesh.tetrahedra))


def _s_pairs(
    model: Model,
    result: DrivenResult,
    rows: Sequence[tuple[float, str, str]],
    *,
    adjoints: Mapping[tuple[float, Hashable], Field],
    cache: RecoveryCache,
    threads: int | None,
) -> list[tuple[float, _SPair]]:
    """Each row (frequency, to, from)'s `_SPair`, with its frequency."""
    with task_manager(threads):
        return [
            (f, _s_pair(model, result, f, (to, source), adjoints=adjoints, cache=cache))
            for f, to, source in rows
        ]


def _combined(
    pairs: Sequence[tuple[float, _SPair]],
    cotangents: np.ndarray,
    curvature: np.ndarray,
    n_tet: int,
) -> ObjectiveTerms:
    """The C form's terms of ``cotangents`` over the entries ``pairs``."""
    curl: dict[float, np.ndarray] = {}
    mass: dict[float, np.ndarray] = {}
    surface: dict[float, np.ndarray] = {}
    lam: dict[float, complex] = {}
    etas, entry_weights = [], []
    ported: dict[tuple[float, str], _PortSum] = {}
    beyond = 0.0
    beyond_weights = np.zeros(n_tet)
    for (f, pair), ct in zip(pairs, cotangents, strict=True):
        for share in pair.shares:
            held = ported.setdefault(
                (f, share.port),
                _PortSum(0j, share.offset * share.eta, share.offset * share.weights),
            )
            held.total += ct * share.s * share.multiplicity
        if pair.port_weights is not None:
            # what the entry's own term holds beyond its first order in x
            # (the de-embedding's exponential), which the per-port first-order
            # combination below does not carry
            beyond += abs(ct) * pair.port * pair.excess
            beyond_weights += abs(ct) * pair.port_weights * pair.excess
        curl[f] = curl.get(f, np.zeros(n_tet, complex)) + ct * pair.factor * pair.curl
        mass[f] = mass.get(f, np.zeros(n_tet, complex)) + ct * pair.factor * pair.mass
        if pair.surface is not None:
            surface[f] = (
                surface.get(f, np.zeros(n_tet, complex))
                + ct * pair.factor * pair.surface
            )
        lam[f] = pair.lam
        etas.append(pair.value)
        entry_weights.append(pair.magnitudes)
    linear = sum(abs(curl[f].sum()) + abs(lam[f]) * abs(mass[f].sum()) for f in curl)
    weights = sum((np.abs(curl[f] - lam[f] * mass[f]) for f in curl), np.zeros(n_tet))
    for s_f in surface.values():
        linear += abs(s_f.sum())
        weights = weights + np.abs(s_f)
    # a port's error moves every entry through the same delta-gamma, so its
    # term is combined across the entries before the magnitude
    for held in ported.values():
        linear += abs(held.total) * held.eta
        weights = weights + abs(held.total) * held.weights
    linear += beyond
    weights = weights + beyond_weights
    eta = np.asarray(etas, float)
    remainder = float(0.5 * eta @ curvature @ eta) if len(eta) else 0.0
    share = 0.5 * curvature @ eta
    for a, w in enumerate(entry_weights):
        weights = weights + share[a] * w
    return ObjectiveTerms(linear=float(linear), remainder=remainder, weights=weights)


def objective_of_omega(
    model: Model,
    result: EigenmodeResult,
    reads: Sequence[tuple[int, complex]],
    curvature: np.ndarray,
    threads: int | None = None,
    *,
    cache: RecoveryCache | None = None,
) -> ObjectiveTerms:
    """An objective of the modes' omega, free duals.

    Per mode read, omega's identity (`omega`) gives k_h - k ~= -(A1 - A2),
    A1 = sum c_K / s, A2 = k^2 sum m_K / s, s = x_h^T T'(k_h) x_h. A real J
    of omega changes by Re(g delta omega), g its cotangent (``dJ/dRe - i
    dJ/dIm``). The estimate keeps the two terms from cancelling:

        sum_m (|Re(g_m A1_m)| + |Re(g_m A2_m)|) c / scale
            + 1/2 sum_mn ||H_mn|| eta_m eta_n,

    eta_m = (|A1_m| + |A2_m|) c / scale, mode m's omega estimate in rad/s.
    A tetrahedron's weight is |Re(g_m (c_K - k^2 m_K) / s)| c / scale per
    mode, plus its share of the remainder, 1/2 sum_mn ||H_mn|| eta_n times
    mode m's |c_K - k^2 m_K| c / (scale |s|).

    Args:
        reads: Per mode read, (its index in ``result``, J's cotangent on its
            omega), in the order of ``curvature``'s rows.
        curvature: ``||H_mn||_2`` over the omega read, in (rad/s)^-2.
    """
    cache = cache or RecoveryCache()
    parts = [
        _omega_read(model, result, mode, ct, threads=threads, cache=cache)
        for mode, ct in reads
    ]
    return _combined_reads(parts, curvature, len(model.mesh.tetrahedra))


@dataclasses.dataclass(frozen=True)
class _Read:
    """One read scalar's part of an objective's estimate.

    Attributes:
        linear: Its linear term, cotangent included.
        weights: Its per-tetrahedron linear (and own remainder) term.
        remainder: Its own remainder term, cotangent included (R2 of a
            participation; 0 for omega).
        eta: Its own estimate at a unit cotangent, in its units.
        own: Its per-tetrahedron estimate at a unit cotangent.
    """

    linear: float
    weights: np.ndarray
    remainder: float
    eta: float
    own: np.ndarray


def _combined_reads(
    parts: Sequence[_Read], curvature: np.ndarray, n_tet: int
) -> ObjectiveTerms:
    """The reads' parts and the Hessian remainder 1/2 sum_ab ||H_ab|| eta_a eta_b."""
    eta = np.array([p.eta for p in parts], float)
    hessian = float(0.5 * eta @ curvature @ eta) if len(eta) else 0.0
    share = 0.5 * curvature @ eta if len(eta) else eta
    weights = np.zeros(n_tet)
    for a, part in enumerate(parts):
        weights = weights + part.weights + share[a] * part.own
    return ObjectiveTerms(
        linear=float(sum(p.linear for p in parts)),
        remainder=hessian + float(sum(p.remainder for p in parts)),
        weights=weights,
    )


def objective_of_fields(
    model: Model,
    result: DrivenResult,
    reads: Sequence[tuple[tuple[Any, ...], complex]],
    curvature: np.ndarray,
    threads: int | None = None,
    *,
    duals: Mapping[Hashable, np.ndarray],
    cache: RecoveryCache | None = None,
) -> ObjectiveTerms:
    r"""An objective of driven fields' estimate.

    Each read ``a`` is a measurement output (`gfem._engine.field_duals`
    key), with the objective's cotangent $ct_a$ and its solved dual $z_a$
    (``duals``, per (frequency, key), on the fields' space). At each
    frequency, the outputs' duals of one excitation combine into $z =
    \sum_a ct_a z_a$, whose flux is recovered equilibrated with its load:
    $\varepsilon_\mathrm{eff} z + g / k^2$, $g = \sum_a ct_a g_a$
    (`field_duals.load_parts`). The pairs of the excitations' fields with
    their combined duals sum per frequency into $c_K$, $m_K$ (`_pair`) and
    the boundary term $s_K$ of `Absorbing` and
    `Impedance` surfaces (`_surface_pair`), and the linear term is $\sum_f
    |\sum_K c_K| + k^2 |\sum_K m_K| + |\sum_K s_K|$, as for an objective of S.

    Remainders, never signed:

    - an absorbed power's own, $\rho_K = w_K \int_K |\tilde e|^2$
      (`field_duals.absorbed_weights`), $\tilde e =
      \varepsilon_\mathrm{eff}^{-1} r$ the recovered error of E, weighed by
      $|ct_a|$;
    - the objective's, $\tfrac12 \sum_{ab} \|H_{ab}\| \eta_a \eta_b$,
      with $\eta_a$ an absorbed power's own estimate (its dual's terms plus
      $\rho$), or a mean component's Cauchy-Schwarz bound
      $(|R|^{-1} \int_R |\tilde e_c|^2)^{1/2}$.

    A tetrahedron's weight is its $|c_K - k^2 m_K| + |s_K|$ summed over
    frequencies, plus $|ct_a| \rho_{K,a}$, plus its share of the objective's
    remainder.
    """
    cache = cache or RecoveryCache()
    n_tet = len(model.mesh.tetrahedra)
    fields = dict(zip(result.kept, map(unsplit, result.e_fields), strict=True))
    groups: dict[tuple[float, str], list[int]] = {}
    for a, (key, _) in enumerate(reads):
        groups.setdefault((key[1], key[2]), []).append(a)
    linear: dict[float, tuple[np.ndarray, np.ndarray, np.ndarray, float]] = {}
    owned = np.zeros(n_tet)
    etas = np.zeros(len(reads))
    eta_terms: list[np.ndarray] = [np.zeros(n_tet) for _ in reads]
    with task_manager(threads):
        for (f, excitation), members in groups.items():
            group = _FieldGroup(
                model,
                fields[f, excitation],
                f,
                duals,
                cache,
                scattered=_scattered_of(model, result, f, excitation),
            )
            needed = np.any(curvature[members] != 0, axis=1)
            if all(
                needs and reads[a][0][0] == "power"
                for a, needs in zip(members, needed, strict=True)
            ):
                # every read needs its own pair: the combined one is their
                # sum (bilinear), not one more recovery
                c = m = s = np.zeros(n_tet, complex)
                for a in members:
                    key, ct = reads[a]
                    ca, ma, sa = group.unit_pair(key)
                    c, m, s = c + ct * ca, m + ct * ma, s + ct * sa
            else:
                c, m, s = group.pair([reads[a] for a in members])
            curl, mass, surface, _ = linear.get(
                f, (np.zeros(n_tet, complex),) * 3 + (0.0,)
            )
            linear[f] = (curl + c, mass + m, surface + s, group.k**2)
            for a, needs in zip(members, needed, strict=True):
                key, ct = reads[a]
                if key[0] == "power":
                    rho = group.absorbed_remainder(key[3])
                    owned += abs(ct) * rho
                    if needs:
                        ca, ma, sa = group.unit_pair(key)
                        t = np.abs(ca - group.k**2 * ma) + np.abs(sa)
                        etas[a] = (
                            abs(ca.sum())
                            + group.k**2 * abs(ma.sum())
                            + abs(sa.sum())
                            + rho.sum()
                        )
                        eta_terms[a] = t + rho
                elif needs:
                    etas[a], eta_terms[a] = group.mean_bound(key[3], key[4])
    total = sum(
        abs(c.sum()) + lam * abs(m.sum()) + abs(s.sum())
        for c, m, s, lam in linear.values()
    )
    weights = owned + sum(
        (np.abs(c - lam * m) + np.abs(s) for c, m, s, lam in linear.values()),
        np.zeros(n_tet),
    )
    remainder = float(0.5 * etas @ curvature @ etas)
    share = 0.5 * curvature @ etas
    for a, t in enumerate(eta_terms):
        weights = weights + share[a] * t
    return ObjectiveTerms(
        linear=float(total + owned.sum()), remainder=remainder, weights=weights
    )


class _FieldGroup:
    """One excitation's field at one frequency and its recovered errors.

    With a layer the recoveries and the pairs read the stretched tensors.
    With ``scattered`` (an incident column's, with a layer) the field is read
    as the scattered one in the layer and the total one elsewhere, on
    recovery spaces cut along the layer's inner face; the duals carry no
    incident part and are read whole, on uncut spaces.
    """

    def __init__(
        self,
        model: Model,
        field: Field,
        f: float,
        duals: Mapping[Hashable, np.ndarray],
        cache: RecoveryCache,
        *,
        scattered: Field | None = None,
    ) -> None:
        self.model, self.field, self.f, self.duals = model, field, f, duals
        stretch = _stretch_of(model, field)
        self.recovery = recovery = cache.recovery(
            model,
            field.order,
            cracks=True,
            stretch=stretch,
            layer_cut=scattered is not None,
        )
        self.dual_recovery = recovery
        if scattered is not None:
            self.dual_recovery = cache.recovery(
                model, field.order, cracks=True, stretch=stretch
            )
        self.built = recovery.built
        self.k = 2 * np.pi * f / scipy.constants.c * self.built.scale
        self.eps, self.eps_inverse = cache.effective_eps(recovery, self.k)
        self.residuals = cache.wave_residuals(recovery, field, self.k, scattered)
        self.primal = cache.parts(field)
        # e~ = eps_eff^-1 r, the recovered error of E
        self.error = _times(self.eps_inverse, self.residuals[1])
        self._density: np.ndarray | None = None
        self._weights: dict[tuple[str, ...], np.ndarray] = {}
        self._units: dict[
            tuple[Any, ...], tuple[np.ndarray, np.ndarray, np.ndarray]
        ] = {}

    def absorbed_weights(self, side: Sequence[str]) -> np.ndarray:
        """`field_duals.absorbed_weights` of ``side`` at this group's frequency."""
        from gfem._engine import field_duals

        key = tuple(side)
        if key not in self._weights:
            self._weights[key] = field_duals.absorbed_weights(
                self.model, self.built, key, self.f
            )
        return self._weights[key]

    def unit_pair(
        self, key: tuple[Any, ...]
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """`pair` of the read ``key`` alone, at a unit cotangent; made once."""
        if key not in self._units:
            self._units[key] = self.pair([(key, 1.0 + 0j)])
        return self._units[key]

    def pair(
        self, reads: Sequence[tuple[tuple[Any, ...], complex]]
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        r"""$c_K$, $m_K$, $s_K$ of the field and the reads' combined dual, equilibrated.

        $s_K$ is the boundary form's term (`_surface_pair`), zeros without one.
        """
        from gfem._engine import field_duals

        recovery = self.recovery
        z = sum(
            (ct * np.asarray(self.duals[self.f, key]) for key, ct in reads),
            np.zeros(len(self.field.coefficients), complex),
        )
        loads = [
            field_duals.load_parts(
                self.model,
                self.built,
                key,
                ct,
                self.primal,
                support=self.field.support,
                weights=self.absorbed_weights(key[3]) if key[0] == "power" else None,
            )
            for key, ct in reads
        ]
        g = [functools.reduce(operator.add, [p[i] for p in loads]) for i in (0, 1)]
        parts = _parts(dataclasses.replace(self.field, coefficients=z))
        own = self.dual_recovery
        curls = own.curl_residuals([ngs.curl(gf) for gf in parts])
        flux = _times(self.eps, parts)
        flux = [v + gi / self.k**2 for v, gi in zip(flux, g, strict=True)]
        dual = (curls, [own.flux_residual(v) for v in flux])
        curl, mass = _pair(recovery, self.residuals, dual, self.eps_inverse)
        surface = _surface_pair(
            recovery, self.k, self.residuals, dual, self.eps_inverse
        )
        if surface is None:
            surface = np.zeros(len(curl), complex)
        return curl, mass, surface

    def absorbed_remainder(self, side: Sequence[str]) -> np.ndarray:
        """rho_K = w_K int_K |e~|^2 of the power absorbed in ``side``."""
        if self._density is None:
            self._density = sum(
                (self.recovery.element_integrals(e * e) for e in self.error),
                np.zeros(len(self.model.mesh.tetrahedra)),
            )
        return self.absorbed_weights(side) * self._density

    def mean_bound(
        self, regions: Sequence[str], component: int
    ) -> tuple[float, np.ndarray]:
        """(|R|^-1 int_R |e~_c|^2)^(1/2) in V/m, and its terms per tetrahedron.

        The terms sum to the bound: each tetrahedron's share of the squared
        bound, over the bound.
        """
        from gfem._engine.field_duals import mean_mask
        from gfem._engine.fields import LENGTH_POWER

        recovery = self.recovery
        mask = mean_mask(self.model, self.field.support, regions)
        volume = recovery.element_integrals(ngs.CF(1.0)) @ mask
        q = mask * sum(
            (
                recovery.element_integrals(e[component] * e[component])
                for e in self.error
            ),
            np.zeros(len(mask)),
        )
        q = q * self.built.scale ** (2 * LENGTH_POWER["hcurl"]) / volume
        bound = float(np.sqrt(q.sum()))
        return bound, q / max(bound, 1e-300)


@dataclasses.dataclass(frozen=True)
class RewriteTerms(ObjectiveTerms):
    """An objective's lossless rewrite on one result.

    ``linear``, ``remainder`` and ``weights`` are the C form's of J_lam
    (`objective_of_s`); the global defect term is not in ``weights``.

    Attributes:
        lam: The multiplier per read column, in the order of ``columns``.
        defect: D_c = 1 - sum_i |S_ic,h|^2 per read column.
        columns: The read columns, (frequency, source port).
    """

    lam: np.ndarray = dataclasses.field(default_factory=lambda: np.zeros(0))
    defect: np.ndarray = dataclasses.field(default_factory=lambda: np.zeros(0))
    columns: tuple[tuple[float, str], ...] = ()

    @property
    def inner(self) -> float:
        """C(J_lam): the estimate of the rewritten objective's own error."""
        return self.linear + self.remainder

    @property
    def value(self) -> float:
        """The estimate: ``C(J_lam) + |lam . D|``."""
        return self.inner + abs(float(self.lam @ self.defect))


def lossless_rewrite(
    model: Model,
    result: DrivenResult,
    reads: Sequence[tuple[float, str, str, complex]],
    curvature: np.ndarray,
    diagonal: Sequence[np.ndarray],
    *,
    threads: int | None = None,
    adjoints: Mapping[tuple[float, Hashable], Field] | None = None,
    cache: RecoveryCache | None = None,
    lam: np.ndarray | None = None,
) -> RewriteTerms:
    """An objective of S's estimate through its lossless rewrite.

    On a network that conserves power, sum_i |S_ic|^2 = 1 for every column
    c = (frequency, source), so J_lam = J + sum_c lam_c (sum_i |S_ic|^2 - 1)
    equals J at the true S and err(J) = err(J_lam) + lam . D exactly, D_c =
    1 - sum_i |S_ic,h|^2 computed from S_h. The estimate is C(J_lam) +
    |lam . D|, C the form of `objective_of_s` over every row of the read
    columns: J_lam's cotangent is ct + 2 lam_c conj(S_h), and its Hessian
    adds 2 lam_c to each (Re, Im) diagonal block of the column. lam minimizes
    the estimate (convex in lam, one real variable per column), started at
    lam = 0, which gives back C; never above it.

    Args:
        reads: Per read entry, (frequency, to, from, cotangent), in the
            order of ``curvature``'s rows.
        curvature: ``||H_ab||_2`` over the read entries.
        diagonal: Each read entry's (Re, Im) Hessian block ``H_aa``, 2 x 2.
        adjoints: The solved S-functional adjoints per (frequency, port),
            for a row whose port is not excited.
        lam: Evaluate at this multiplier instead of minimizing.
    """
    import scipy.optimize

    cache = cache or RecoveryCache()
    s = result.s
    values = np.asarray(s.values)
    frequencies = [float(f) for f in s.frequency]
    columns = tuple(dict.fromkeys((f, source) for f, _, source, _ in reads))
    rows = [(f, to, source) for f, to, source, _ in reads]
    rows += [
        (f, to, source)
        for f, source in columns
        for to in s.ports
        if (f, to, source) not in rows
    ]
    n_read, n = len(reads), len(rows)
    column = np.array([columns.index((f, source)) for f, _, source in rows])
    s_h = np.array(
        [
            values[frequencies.index(f), s.ports.index(to), s.excited.index(source)]
            for f, to, source in rows
        ]
    )
    defect = np.array(
        [
            1.0
            - float(
                np.sum(np.abs(values[frequencies.index(f), :, s.excited.index(c)]) ** 2)
            )
            for f, c in columns
        ]
    )
    pairs = _s_pairs(
        model, result, rows, adjoints=adjoints or {}, cache=cache, threads=threads
    )
    cotangents = np.zeros(n, complex)
    cotangents[:n_read] = [ct for *_, ct in reads]
    base = np.zeros((n, n))
    base[:n_read, :n_read] = curvature
    blocks = np.zeros((n, 2, 2))
    blocks[:n_read] = np.asarray(diagonal, float).reshape(n_read, 2, 2)
    # the scalar sums the minimization moves: per entry, per frequency
    curl_sums = np.array([p.factor * p.curl.sum() for _, p in pairs])
    mass_sums = np.array([p.factor * p.mass.sum() for _, p in pairs])
    eta = np.array([p.value for _, p in pairs])
    groups = list(dict.fromkeys(f for f, _ in pairs))
    group = np.zeros((len(groups), n))
    for e, (f, _) in enumerate(pairs):
        group[groups.index(f), e] = 1.0
    k2 = np.array([abs(next(p.lam for g, p in pairs if g == f)) for f in groups])

    def shifted(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        lam_e = x[column]
        cts = cotangents + 2 * lam_e * np.conj(s_h)
        norms = base.copy()
        norms[np.diag_indices(n)] = np.linalg.norm(
            blocks + 2 * lam_e[:, None, None] * np.eye(2), 2, axis=(1, 2)
        )
        return cts, norms

    def estimate(x: np.ndarray) -> float:
        cts, norms = shifted(x)
        linear = np.abs(group @ (cts * curl_sums)) + k2 * np.abs(
            group @ (cts * mass_sums)
        )
        return float(linear.sum() + 0.5 * eta @ norms @ eta + abs(x @ defect))

    if lam is None:
        zero = np.zeros(len(columns))
        found = scipy.optimize.minimize(
            estimate,
            zero,
            method="Nelder-Mead",
            options={"xatol": 1e-10, "fatol": 1e-16, "maxiter": 4000},
        )
        lam = found.x if found.fun < estimate(zero) else zero
    lam = np.asarray(lam, float)
    cts, norms = shifted(lam)
    terms = _combined(pairs, cts, norms, len(model.mesh.tetrahedra))
    return RewriteTerms(
        linear=terms.linear,
        remainder=terms.remainder,
        weights=terms.weights,
        lam=lam,
        defect=defect,
        columns=columns,
    )


#: A read of an electrostatic objective (`objective_of_potentials`): a
#: capacitance entry ``("capacitance", i, j)``, an energy ``("energy",
#: region, terminal)`` or a potential mean ``("mean", regions, terminal)``.
PotentialRead = tuple[str, Any, str]


def objective_of_potentials(
    model: Model,
    result: ElectrostaticResult,
    reads: Sequence[tuple[PotentialRead, float]],
    curvature: np.ndarray,
    threads: int | None = None,
    *,
    duals: Mapping[Hashable, np.ndarray] | None = None,
    cache: RecoveryCache | None = None,
) -> ObjectiveTerms:
    """An electrostatic objective's estimate.

    Each read ``a`` has per-tetrahedron terms t_K,a of its error identity, in
    the read's units, and an own remainder rho_K,a:

    - ``capacitance[i, j]``: F m_K(i, j), the potentials' free duals (no
      solve), rho = 0;
    - ``energy[r][i]``: F int_K r_i . eps^-1 r_z, with z the dual of
      K z = K_r phi_i and r_z the recovered error of its flux equilibrated
      with the load, eps grad z - chi_r eps grad phi_i; rho_K = 1/2 F
      int_K eps^-1 |r_i|^2 on the region's tetrahedra;
    - a potential mean of phi_i over R: int_K r_i . eps^-1 r_z, z the dual
      of the averaging load |R|^-1 int_R v; rho = 0.

    F = eps0 x the mesh scale, r_i the recovered error of eps grad phi_i.
    The estimate is sum_K |sum_a ct_a t_K,a| + sum_a |ct_a| sum_K rho_K,a +
    1/2 sum_ab ||H_ab|| eta_a eta_b, with eta_a = sum_K |t_K,a| + rho_K,a,
    read a's own estimate. A tetrahedron's weight is its terms of the first
    two sums plus its share of the third, 1/2 sum_ab ||H_ab|| eta_b
    (|t_K,a| + rho_K,a).

    Args:
        reads: Per read, its key and the objective's (real) cotangent, in
            the order of ``curvature``'s rows.
        curvature: ``||H_ab||_2`` over the reads.
        duals: The dual solutions by `gfem._engine.electrostatic` load key
            (``("energy", region, terminal)``, ``("mean", regions)``), on
            the potentials' space.
    """
    cache = cache or RecoveryCache()
    duals = duals or {}
    n_tet = len(model.mesh.tetrahedra)
    linear = np.zeros(n_tet)
    owned = np.zeros(n_tet)
    terms, rhos, cts = [], [], []
    with task_manager(threads):
        recovery = _potential_recovery(model, result, cache)
        scale = scipy.constants.epsilon_0 * recovery.built.scale
        for read, ct in reads:
            t, rho = _potential_read_terms(
                model, result, recovery, read, duals=duals, scale=scale, cache=cache
            )
            linear += ct * t
            owned += abs(ct) * rho
            terms.append(t)
            rhos.append(rho)
            cts.append(ct)
    eta = np.array(
        [np.abs(t).sum() + rho.sum() for t, rho in zip(terms, rhos, strict=True)]
    )
    remainder = float(0.5 * eta @ curvature @ eta) if len(eta) else 0.0
    weights = np.abs(linear) + owned
    share = 0.5 * curvature @ eta
    for a, (t, rho) in enumerate(zip(terms, rhos, strict=True)):
        weights = weights + share[a] * (np.abs(t) + rho)
    return ObjectiveTerms(
        linear=float(np.abs(linear).sum() + owned.sum()),
        remainder=remainder,
        weights=weights,
    )


def _omega_read(
    model: Model,
    result: EigenmodeResult,
    mode: int,
    ct: complex,
    *,
    threads: int | None,
    cache: RecoveryCache,
) -> _Read:
    """An omega read's part (`objective_of_omega`), eta in rad/s."""
    curl, mass, k, slope = _mode_terms(model, result, mode, threads, cache)
    order = result.e_fields[mode].order
    per_k = scipy.constants.c / cache.recovery(model, order, cracks=True).built.scale
    g = ct * per_k
    a1, a2 = complex(curl.sum()) / slope, k * k * complex(mass.sum()) / slope
    terms = curl - k * k * mass
    return _Read(
        linear=abs((g * a1).real) + abs((g * a2).real),
        weights=np.abs((g * terms / slope).real),
        remainder=0.0,
        eta=per_k * (abs(a1) + abs(a2)),
        own=per_k * np.abs(terms) / abs(slope),
    )


def objective_of_participation(
    model: Model,
    result: EigenmodeResult,
    reads: Sequence[tuple],
    curvature: np.ndarray,
    threads: int | None = None,
    *,
    duals: Mapping[tuple[int, str], ParticipationDual],
    cache: RecoveryCache | None = None,
) -> ObjectiveTerms:
    """An objective of bulk participations (and omega).

    A mode's participation p = N_r / D has the mode-field dual lam of the
    gradient (`gfem._eigen.rule.EigenmodeRule.participation_duals`), and
    G_h - G ~= -2 Re R(lam - lam_h), recovered as 2 (c(e_u, e_lam) - k^2
    m(e_u, e_lam)) from the recovered errors of the mode u and of lam. The
    dual solves T(k) lam0 = b with the volume load b = -w, so its continuous
    flux is eps_eff lam + b / k^2, not eps_eff lam: lam's flux is recovered
    equilibrated with the whole load (the plain one reads b's
    jumps as error). Per mode, the reads' cotangents combine the c_K, m_K
    of their duals before magnitudes are taken: 2 (|sum C| + |k^2| |sum
    M|), a tetrahedron's 2 |C_K - k^2 M_K|.

    Each participation adds its remainder R2 times |ct|: ((1 - p) N_r(e) +
    p (D(e) - N_r(e))) / D + 2 eta_lin sqrt(D(e) / D), with D(e) = int
    eps^-1 |e_D|^2 of the mode's recovered flux error, N_r(e) its part in
    the region, D = int eps |u|^2 and eta_lin the participation's own
    linear term. An omega read is `objective_of_omega`'s; the Hessian
    remainder spans every read.

    Args:
        reads: In the order of ``curvature``'s rows: ``("omega", mode,
            ct)`` or ``("bulk", mode, region, ct)``, mode an index of
            ``result``.
        duals: Per (mode, region) read, its dual.
    """
    cache = cache or RecoveryCache()
    n_tet = len(model.mesh.tetrahedra)
    parts: list[_Read] = []
    # per mode: its reads' cotangent-combined c_K, m_K, and its k
    pairs: dict[int, list] = {}
    for read in reads:
        if read[0] == "omega":
            parts.append(
                _omega_read(
                    model, result, read[1], read[2], threads=threads, cache=cache
                )
            )
            continue
        _, mode, region, ct = read
        part, curl, mass, k = _participation_read(
            model,
            result,
            mode,
            region,
            dual=duals[mode, region],
            size=abs(ct),
            threads=threads,
            cache=cache,
        )
        parts.append(part)
        combined = pairs.setdefault(mode, [0j, 0j, k])
        combined[0] = combined[0] + ct * curl
        combined[1] = combined[1] + ct * mass
    terms = _combined_reads(parts, curvature, n_tet)
    linear, weights = terms.linear, terms.weights
    for curl, mass, k in pairs.values():
        linear += 2 * (abs(curl.sum()) + abs(k * k) * abs(mass.sum()))
        weights = weights + 2 * np.abs(curl - k * k * mass)
    return ObjectiveTerms(linear=linear, remainder=terms.remainder, weights=weights)


def _participation_read(
    model: Model,
    result: EigenmodeResult,
    mode: int,
    region: str,
    *,
    dual: ParticipationDual,
    size: float,
    threads: int | None,
    cache: RecoveryCache,
) -> tuple[_Read, np.ndarray, np.ndarray, complex]:
    """A participation read's part and its unit dual's c_K, m_K and k.

    The part holds the remainder R2 times ``size`` (|ct|); its linear term
    is left to the mode's combined pair (`objective_of_participation`).
    """
    field = result.e_fields[mode]
    with task_manager(threads):
        recovery = cache.recovery(model, field.order, cracks=True)
        built = recovery.built
        k = complex(np.asarray(field.omega)) / scipy.constants.c * built.scale
        eps, eps_inverse = cache.effective_eps(recovery, k)
        errors = cache.wave_residuals(recovery, field, k)
        u = cache.parts(field)
        lam = _parts(dataclasses.replace(field, coefficients=dual.lam))
        curl, mass = _pair(
            recovery,
            errors,
            _dual_residuals(recovery, u, lam, dual, eps=eps, k=k),
            eps_inverse,
        )
        # R2: the denominator, and the mode's recovered flux error inside
        # and outside the region (Hermitian)
        denominator = sum(
            float(recovery.element_integrals(g * (recovery.eps * g)).sum()) for g in u
        )
        flux_error = sum(
            (recovery.element_integrals(r * (eps_inverse[0] * r)) for r in errors[1]),
            np.zeros(len(model.mesh.tetrahedra)),
        )
    inside = np.zeros(len(model.mesh.tetrahedra))
    inside[model.mesh.elements(region)] = 1.0
    p = float(np.asarray(result.bulk_participation[region])[mode])
    own_linear = 2 * np.abs(curl - k * k * mass)
    eta_linear = 2 * (abs(complex(curl.sum())) + abs(k * k) * abs(complex(mass.sum())))
    total = float(flux_error.sum())
    cross = 2 * eta_linear * math.sqrt(max(total, 0.0) / denominator)
    r2 = (
        (1 - p) * inside * flux_error + p * (1 - inside) * flux_error
    ) / denominator + (cross * flux_error / total if total > 0 else 0.0)
    part = _Read(
        linear=0.0,
        weights=size * r2,
        remainder=size * float(r2.sum()),
        eta=eta_linear + float(r2.sum()),
        own=own_linear + r2,
    )
    return part, curl, mass, k


def _dual_residuals(
    recovery: FluxRecovery,
    u: Sequence[ngs.GridFunction],
    lam: Sequence[ngs.GridFunction],
    dual: ParticipationDual,
    *,
    eps: Sequence[ngs.CoefficientFunction],
    k: complex,
) -> tuple[list[ngs.CoefficientFunction], list[ngs.CoefficientFunction]]:
    """The recovered errors of the dual's mu^-1 curl and equilibrated flux.

    The dual solves T(k) lam0 = b, b = -w = -sum_r weights_r conj(A_r u),
    A_r the region's Re eps_r mass form, so div(k^2 eps_eff lam + b) = 0:
    the flux recovered is eps_eff lam + b / k^2.
    """
    model, built = recovery.model, recovery.built
    n_tet = len(model.mesh.tetrahedra)
    weight = np.zeros(n_tet)
    for region, w in dual.weights.items():
        weight[model.mesh.elements(region)] = -w
    conj_u = [u[0]] if len(u) == 1 else [u[0], -u[1]]
    load = [coefficient(built, weight) * (recovery.eps * part) for part in conj_u]
    inverse = 1 / (k * k)
    shift = _times(
        [ngs.CoefficientFunction(inverse.real), ngs.CoefficientFunction(inverse.imag)],
        load,
    )
    flux = _plus(_times(eps, lam), shift)
    curl = recovery.curl_residuals([ngs.curl(g) for g in lam])
    return curl, [recovery.flux_residual(f) for f in flux]


def _plus(
    a: Sequence[ngs.CoefficientFunction], b: Sequence[ngs.CoefficientFunction]
) -> list[ngs.CoefficientFunction]:
    """The sum of two complex coefficients given as real (and imaginary) parts."""
    if len(a) < len(b):
        a, b = b, a
    return [x + y for x, y in zip(a, b, strict=False)] + list(a[len(b) :])


def _potential_read_terms(
    model: Model,
    result: ElectrostaticResult,
    recovery: FluxRecovery,
    read: PotentialRead,
    *,
    duals: Mapping[Hashable, np.ndarray],
    scale: float,
    cache: RecoveryCache,
) -> tuple[np.ndarray, np.ndarray]:
    """``(t_K, rho_K)`` of one read (`objective_of_potentials`)."""
    what, where, terminal = read
    field = result.potential[terminal]
    gf, flux, residual = cache.potential_residual(recovery, field)
    zero = np.zeros(len(model.mesh.tetrahedra))
    if what == "capacitance":
        _, _, other = cache.potential_residual(recovery, result.potential[where])
        m = recovery.element_integrals(residual * (recovery.eps_inverse * other))
        return scale * m, zero
    if what == "energy":
        z = _potential_view(field, duals[what, where, terminal])
        mask = np.zeros(len(model.mesh.tetrahedra))
        mask[model.mesh.elements(where)] = 1.0
        chi = p0(recovery.built, mask)
        dual = recovery.flux_residual(recovery.eps * ngs.grad(z) - chi * flux)
        t = recovery.element_integrals(residual * (recovery.eps_inverse * dual))
        own = recovery.element_integrals(residual * (recovery.eps_inverse * residual))
        return scale * t, 0.5 * scale * own * mask
    z = _potential_view(field, duals[what, where])
    dual = recovery.flux_residual(recovery.eps * ngs.grad(z))
    t = recovery.element_integrals(residual * (recovery.eps_inverse * dual))
    del gf
    return t, zero


def _potential_view(field: Field, values: np.ndarray) -> ngs.GridFunction:
    """``values`` on ``field``'s space (a dual of its potential)."""
    _, space, _ = fe_space(
        field.mesh,
        field.support,
        field._excluded,  # noqa: SLF001
        field.space,
        field.order,
    )
    gf = ngs.GridFunction(space)
    gf.vec.FV().NumPy()[:] = values
    return gf


def _free_dual_ratio(model: Model, result: DrivenResult, name: str) -> np.ndarray:
    """A port's free dual scale over ``-i / (4 k0 eta0)``, per frequency.

    1 for a lumped port; a wave port's ``kappa^2 / N``
    (`gfem._engine.wave_ports.free_dual_ratio`): 1 unless it has a voltage
    path on a lossy line.
    """
    from gfem._boundaries import WavePort
    from gfem._engine.wave_ports import free_dual_ratio

    port = next(p for p in model.ports if p.name == name)
    if not isinstance(port, WavePort) or name not in result.port_modes:
        return np.ones(len(result.s.frequency), complex)
    return free_dual_ratio(result.port_modes[name], port)


def _deembedding(result: DrivenResult) -> dict[str, np.ndarray]:
    """Each port's de-embedding per frequency: ``exp(gamma offset)``, 1 if lumped."""
    from gfem._engine.wave_ports import deembedding

    offsets = dict(result.offsets)
    ones = np.ones(len(result.s.frequency), complex)
    modes = result.port_modes
    return {
        name: deembedding(np.asarray(modes[name].gamma), offsets.get(name, 0.0))
        if name in modes
        else ones
        for name in result.s.ports
    }


def omega(
    model: Model,
    result: EigenmodeResult,
    mode: int,
    threads: int | None = None,
    *,
    cache: RecoveryCache | None = None,
) -> Terms:
    """The terms of ``omega[mode]``'s relative error identity.

    A mode of the complex-symmetric T(k) is its own dual, and k_h - k ~=
    -e^T T(k) e / (x_h^T T'(k_h) x_h), k = omega scale / c complex. The
    numerator's volume terms are c_K - k^2 m_K: c_K of the recovered error
    of mu^-1 curl E, m_K = int e_D . eps_eff^-1 e_D of the recovered error
    e_D of eps_eff E, eps_eff = eps_r (1 - i tan_delta) - i eta0 sigma scale
    / k (the total current, whose normal component is continuous); the
    products are complex bilinear. T'(k_h) is the eigen operator's own
    (`gfem._eigen.operator.EigenOperator.derivative`), so it holds the
    damping of lumped resistors, impedance, absorbing and conductor surfaces.
    ``lam`` is k^2 (complex on a lossy mode) and the scale
    1 / (|k| |x_h^T T' x_h|): the estimate is (|sum c_K| + |k^2| |sum m_K|)
    / (|k| |x_h^T T' x_h|), a tetrahedron's |c_K - k^2 m_K| on the same
    scale. On a lossless mode T' = -2k M and this is (|sum c_K| + k^2
    |sum m_K|) / (2 k^2 |b(E, E)|).
    """
    curl, mass, k, slope = _mode_terms(model, result, mode, threads, cache)
    scale = 1.0 / (abs(k) * abs(slope))
    return Terms(curl=curl, mass=mass, lam=k * k, scale=scale)


def omega_cluster(
    model: Model,
    result: EigenmodeResult,
    modes: Sequence[int],
    threads: int | None = None,
    *,
    cache: RecoveryCache | None = None,
) -> Terms:
    """The terms of the relative error of the mean ``omega`` of ``modes``.

    The cluster's members X = [x_1 .. x_m] span what the single-mode identity
    (`omega`) reads off one mode: the mean k's error is ~= -tr(G^-1 E^T T E)
    / m, G = X^T T'(k) X, at the members' mean k. Its volume terms are the
    trace tr(G^-1 C_K) and tr(G^-1 M_K) of the members' pair integrals C_K =
    [c_K(e_i, e_j)] and M_K = [m_K(e_i, e_j)] of their recovered errors at
    the mean k (`_pair`), so ``curl`` and ``mass`` hold these traces, ``lam``
    is the mean k squared and the scale 1 / (m |k|): the estimate is
    (|tr(G^-1 C)| + |k^2| |tr(G^-1 M)|) / (m |k|), a tetrahedron's |tr(G^-1
    (C_K - k^2 M_K))| / (m |k|). Value and weights are unchanged under any
    basis of the members' span, so a degenerate cluster's arbitrary basis
    does not enter. One member is `omega`'s identity.
    """
    cache = cache or RecoveryCache()
    fields = [result.e_fields[mode] for mode in modes]
    count = len(fields)
    with task_manager(threads):
        recovery = cache.recovery(model, fields[0].order, cracks=True)
        omegas = [complex(np.asarray(field.omega)) for field in fields]
        k = sum(omegas) / count / scipy.constants.c * recovery.built.scale
        _, eps_inverse = cache.effective_eps(recovery, k)
        errors = [cache.wave_residuals(recovery, field, k) for field in fields]
        inverse = np.linalg.inv(_slopes(model, fields, k))
        curl: Any = 0j
        mass: Any = 0j
        for i in range(count):
            for j in range(i, count):
                c_ij, m_ij = _pair(recovery, errors[i], errors[j], eps_inverse)
                # C and M are symmetric: tr(G^-1 C) = sum_ij (G^-1)_ji C_ij
                weight = inverse[j, i] + (inverse[i, j] if i != j else 0)
                curl = curl + weight * c_ij
                mass = mass + weight * m_ij
    return Terms(curl=curl, mass=mass, lam=k * k, scale=1.0 / (count * abs(k)))


def _mode_terms(
    model: Model,
    result: EigenmodeResult,
    mode: int,
    threads: int | None,
    cache: RecoveryCache | None,
) -> tuple[np.ndarray, np.ndarray, complex, complex]:
    """c_K, m_K, k and x_h^T T'(k_h) x_h of ``omega[mode]``'s identity (`omega`)."""
    cache = cache or RecoveryCache()
    field = result.e_fields[mode]
    with task_manager(threads):
        recovery = cache.recovery(model, field.order, cracks=True)
        k = complex(np.asarray(field.omega)) / scipy.constants.c * recovery.built.scale
        _, eps_inverse = cache.effective_eps(recovery, k)
        errors = cache.wave_residuals(recovery, field, k)
        curl, mass = _pair(recovery, errors, errors, eps_inverse)
        slope = _slope(model, field, k)
    return curl, mass, k, slope


@dataclasses.dataclass(frozen=True)
class QTerms(Terms):
    """The terms of a mode's Q relative error, from omega's identity.

    Q = |k| / (2 Im k) = 1 / (2 sin phi), phi = arg k_h, so dQ/Q = -cot phi
    Im(delta k / k): the real part of omega's relative error drops out. With
    omega's identity delta k / k ~= -(P1 - P2), P1 = sum c_K / (s k), P2 =
    lam sum m_K / (s k), the value is cot phi (|Im P1| + |Im P2|), the two
    terms never let cancel, and a tetrahedron's weight cot phi |Im((c_K - lam
    m_K) / (s k))|.

    Attributes:
        phase: 1 / (s k), s = x_h^T T'(k_h) x_h.
        scale: cot phi (positive: a decaying mode has 0 < phi < pi / 2).
    """

    phase: complex = 0j

    @property
    def weights(self) -> np.ndarray:
        """Each tetrahedron's weight, cot phi |Im((c_K - lam m_K) / (s k))|."""
        return self.scale * np.abs(
            (self.phase * (self.curl - self.lam * self.mass)).imag
        )

    @property
    def value(self) -> float:
        """Q's estimate, cot phi (|Im P1| + |Im P2|), relative to Q."""
        p1 = self.phase * self.curl_sum
        p2 = self.phase * self.lam * self.mass_sum
        return float(self.scale * (abs(p1.imag) + abs(p2.imag)))


def q(
    model: Model,
    result: EigenmodeResult,
    mode: int,
    threads: int | None = None,
    *,
    cache: RecoveryCache | None = None,
) -> QTerms:
    """The terms of ``q[mode]``'s relative error; see `QTerms`.

    The mode must be lossy (Im omega > 0): Q is infinite otherwise.
    """
    curl, mass, k, slope = _mode_terms(model, result, mode, threads, cache)
    cot = k.real / k.imag
    return QTerms(
        curl=curl,
        mass=mass,
        lam=k * k,
        scale=abs(cot),
        phase=1.0 / (slope * k),
    )


def _effective_eps(
    recovery: FluxRecovery, k: complex
) -> tuple[list[ngs.CoefficientFunction], list[ngs.CoefficientFunction]]:
    r"""eps_eff and its inverse at ``k``, each as its real (and imaginary) part.

    eps_eff = eps_r (1 - i tan_delta) - i eta0 sigma scale / k per
    tetrahedron, a scalar or a 3x3 tensor; real (``recovery.eps``) on a
    lossless model. With a layer, eps_eff is the stretched
    $\varepsilon' = w J^{-1} \varepsilon_\mathrm{eff} J^{-1}$ and its
    inverse $(\varepsilon')^{-1} = w^{-1} J \varepsilon_\mathrm{eff}^{-1} J$
    (the curl metric of $\varepsilon_\mathrm{eff}^{-1}$), both complex
    symmetric and always as two parts.
    """
    eps = _lossy_eps_eff(recovery, k)
    if recovery.value_metric is not None:
        return _stretched_eps(recovery, eps), _stretched_eps_inverse(recovery, eps)
    if eps is None:
        return [recovery.eps], [recovery.eps_inverse]
    inverse = 1.0 / eps if eps.ndim == 1 else np.linalg.inv(eps)
    return _split(recovery.built, eps), _split(recovery.built, inverse)


def _stretched_eps(
    recovery: FluxRecovery, eps: np.ndarray | None
) -> list[ngs.CoefficientFunction]:
    """The layer's stretched eps_eff (``None``: real ``recovery.eps``), two parts."""
    metric = cast("StretchMetric", recovery.value_metric)
    if eps is None:
        background = recovery.eps
    else:
        re, im = _split(recovery.built, eps)
        background = re + 1j * im
    stretched = metric.compose(background)
    return [stretched.real, stretched.imag]


def _stretched_eps_inverse(
    recovery: FluxRecovery, eps: np.ndarray | None
) -> list[ngs.CoefficientFunction]:
    """The inverse of the layer's stretched eps_eff (`_stretched_eps`), two parts."""
    metric = cast("StretchMetric", recovery.curl_metric)
    if eps is None:
        background = recovery.eps_inverse
    else:
        inverse = 1.0 / eps if eps.ndim == 1 else np.linalg.inv(eps)
        re, im = _split(recovery.built, inverse)
        background = re + 1j * im
    stretched = metric.compose(background)
    return [stretched.real, stretched.imag]


def _mixed_view(
    recovery: FluxRecovery,
    total: Sequence[ngs.GridFunction],
    scattered: Sequence[ngs.GridFunction] | None,
) -> tuple[list[ngs.CoefficientFunction], list[ngs.CoefficientFunction]]:
    """The parts of a field and their curls; with ``scattered``, the layer reads it.

    An incident field makes the field the layer's equations hold the
    scattered one, and the total one outside it, so the layer's
    tetrahedra take ``scattered`` and the others ``total``. The two differ
    by the incident field across the layer's inner face, where the recovery
    spaces are cut.
    """
    if scattered is None or recovery.layer is None:
        return list(total), [ngs.curl(gf) for gf in total]
    inside = recovery.layer
    values = [
        inside * s + (1 - inside) * t for s, t in zip(scattered, total, strict=True)
    ]
    curls = [
        inside * ngs.curl(s) + (1 - inside) * ngs.curl(t)
        for s, t in zip(scattered, total, strict=True)
    ]
    return values, curls


def _lossy_eps_eff(recovery: FluxRecovery, k: complex) -> np.ndarray | None:
    """`_eps_eff_values` at ``k``, or ``None`` where it is real (no loss).

    Without loss the recovery's own real ``eps`` coefficients stand. With a
    law region the values stand even when real: a lossless law depends on
    frequency, and ``recovery.eps`` holds its eps_inf.
    """
    eps = _eps_eff_values(recovery.model, recovery.built, k)
    return eps if np.any(eps.imag) or law_regions(recovery.model) else None


def _split(built: EngineMesh, values: np.ndarray) -> list[ngs.CoefficientFunction]:
    """Complex per-tetrahedron values as their real and imaginary coefficients."""
    return [coefficient(built, values.real), coefficient(built, values.imag)]


def _eps_eff_values(model: Model, built: EngineMesh, k: complex) -> np.ndarray:
    """eps_r (1 - i tan_delta) - i eta0 sigma scale / k per tetrahedron.

    ``(n,)``, or ``(n, 3, 3)`` when any material is a tensor. A law region
    gives its eps(omega) at omega = k c / scale (`dispersion.eps_at`,
    analytic, so a mode's complex k is fine).
    """
    from gfem._engine.coefficients import lossy_eps
    from gfem._engine.terms import ETA0

    sigma = element_tensors(
        model,
        "conductivity",
        active=model._domain.active,  # noqa: SLF001
    ).real
    if law_regions(model):
        eps = eps_at(model, k * scipy.constants.c / built.scale)
    else:
        eps = lossy_eps(model)
    if eps.ndim != sigma.ndim:
        eye = np.eye(3)
        eps, sigma = (
            v if v.ndim == 3 else v[:, None, None] * eye for v in (eps, sigma)
        )
    return eps - 1j * ETA0 * built.scale * sigma / k


def _times(
    w: Sequence[ngs.CoefficientFunction], x: Sequence[ngs.CoefficientFunction]
) -> list[ngs.CoefficientFunction]:
    """``w x`` of a complex coefficient and a complex field, as real parts.

    Each is its real part, then its imaginary part if it has one.
    """
    if len(w) == 1:
        return [w[0] * v for v in x]
    if len(x) == 1:
        return [w[0] * x[0], w[1] * x[0]]
    return [w[0] * x[0] - w[1] * x[1], w[1] * x[0] + w[0] * x[1]]


def _bilinear(
    recovery: FluxRecovery,
    x: list[ngs.CoefficientFunction],
    y: list[ngs.CoefficientFunction],
) -> np.ndarray:
    """``int_K x . y`` per tetrahedron, complex bilinear, of real-part lists."""
    return _complex([[recovery.element_integrals(u * v) for v in y] for u in x])


def _slope(model: Model, field: Field, k: complex) -> complex:
    """``x^T T'(k) x``, T the eigen operator of the field's model (``x``: its DOFs)."""
    return complex(_slopes(model, [field], k)[0, 0])


def _slopes(model: Model, fields: Sequence[Field], k: complex) -> np.ndarray:
    """``G = X^T T'(k) X``, X the fields' DOFs as columns, T the eigen operator."""
    from gfem._engine.driven import driven_operator
    from gfem._engine.eigen import eigen_operator
    from gfem._linalg import ResolvedLinearSolver
    from gfem.options import SolverOptions

    op = driven_operator(model, fields[0].order)
    # T'(k) x only multiplies assembled matrices: nothing is factorized, so
    # the linear solver and its tolerance are placeholders the constructor
    # requires. The shift k.real is only where the polynomial pieces' theta
    # is fitted, exact for any shift.
    linear = ResolvedLinearSolver.resolve(
        SolverOptions(linear_solver="direct"), default="direct", problem="eigenmode"
    )
    t = eigen_operator(op, k.real, linear=linear, tolerance=1e-10)
    xs = [np.asarray(field.coefficients, complex) for field in fields]
    slopes = [t.derivative(k, x) for x in xs]
    return np.array([[x @ slope for slope in slopes] for x in xs], complex)


def _parts(field: Field, built: EngineMesh | None = None) -> list[ngs.GridFunction]:
    """The real part of a field, and its imaginary part if it has one."""
    if not field.is_complex:
        return [_grid_function(field, True, built)]
    return [_grid_function(field, True, built), _grid_function(field, False, built)]


def _residuals(
    recovery: FluxRecovery,
    parts: Sequence[ngs.CoefficientFunction],
    eps: Sequence[ngs.CoefficientFunction],
    curls: Sequence[ngs.CoefficientFunction] | None = None,
) -> tuple[list[ngs.CoefficientFunction], list[ngs.CoefficientFunction]]:
    """The recovered errors of mu^-1 curl E and of eps E, as real parts.

    ``parts`` is the field's view (`_parts`) and ``curls`` its curl (by
    default of ``parts``, which are then grid functions). ``eps`` is real, or
    complex as its real and imaginary parts (`_effective_eps`).
    """
    if curls is None:
        curls = [ngs.curl(gf) for gf in parts]
    curl = recovery.curl_residuals(list(curls))
    flux = recovery.flux_residuals(_times(eps, parts))
    return curl, flux


def _pair(
    recovery: FluxRecovery,
    ri: tuple[list[ngs.CoefficientFunction], list[ngs.CoefficientFunction]],
    rj: tuple[list[ngs.CoefficientFunction], list[ngs.CoefficientFunction]],
    eps_inverse: Sequence[ngs.CoefficientFunction],
) -> tuple[np.ndarray, np.ndarray]:
    """c_K and m_K of two fields' recovered errors (`_residuals`), bilinear."""
    curl = _bilinear(recovery, ri[0], _times(recovery.mu_parts, rj[0]))
    mass = _bilinear(recovery, ri[1], _times(eps_inverse, rj[1]))
    return curl, mass


def _surface_pair(
    recovery: FluxRecovery,
    k: complex,
    ri: tuple[list[ngs.CoefficientFunction], list[ngs.CoefficientFunction]],
    rj: tuple[list[ngs.CoefficientFunction], list[ngs.CoefficientFunction]],
    eps_inverse: Sequence[ngs.CoefficientFunction],
) -> np.ndarray | None:
    r"""$s_K$ of two fields' recovered errors on the boundary form's faces.

    $s_K = \sum_{F \subset \partial K} \beta_F \int_F \tilde e_{t,i}
    \cdot \tilde e_{t,j}$ (`_surface_admittance`), with $\tilde e =
    \varepsilon_\mathrm{eff}^{-1}(R(\varepsilon_\mathrm{eff} E) -
    \varepsilon_\mathrm{eff} E)$ the recovered error of E. ``None``
    without an `Absorbing` or `Impedance` surface.
    """
    beta = _surface_admittance(recovery.model, recovery.built.scale, k)
    if beta is None:
        return None
    return recovery.surface_integrals(
        beta, _times(eps_inverse, ri[1]), _times(eps_inverse, rj[1])
    )


def _surface_sum(surface: np.ndarray | None) -> float:
    r"""$|\sum_K s_K|$, 0 without a surface term."""
    return 0.0 if surface is None else float(abs(surface.sum()))


def _surface_weights(surface: np.ndarray | None, n_tet: int) -> np.ndarray:
    """``|s_K|`` per tetrahedron, zeros without a surface term."""
    return np.zeros(n_tet) if surface is None else np.abs(surface)


def _surface_admittance(model: Model, scale: float, k: complex) -> np.ndarray | None:
    r"""The boundary form's coefficient on each gfem triangle at ``k``.

    The driven form (in the equation's units, lengths in the mesh's unit of
    ``scale`` metres, ``k`` per that unit) holds
    $\sum_F \beta_F \int_F E_t \cdot v_t$ over the faces of the `Absorbing`
    and `Impedance` surfaces: $\beta = i k \sqrt{\varepsilon_r / \mu_r}$
    on a first-order absorbing face (real parts of the tetrahedron behind
    it), and $\beta = (i k \eta_0 / R_s + \mu_0 s / L_s - k^2 C_s /
    (\varepsilon_0 s))\,\phi$ on an impedance face, $s$ = ``scale`` and
    $\phi$ its fill (1 without one). Each value is divided by the number of
    solve-domain tetrahedra the face bounds, which each read it once.
    ``None`` without such a surface. The quantity estimates refuse the
    surfaces whose term this leaves out (`gfem._estimate_admission`): a
    second-order absorbing term, an absorbing face on an anisotropic or
    dispersive material, an impedance sheet inside the solve domain.
    """
    from gfem._engine.terms import (
        ETA0,
        absorbing_coefficients,
        absorbing_faces,
        sheet_fill,
    )
    from gfem.model import Absorbing, Impedance

    if not any(isinstance(b, (Absorbing, Impedance)) for b in model.boundaries):
        return None
    mesh = model.mesh
    tags = np.asarray(mesh.triangle_tags)
    beta = np.zeros(len(mesh.triangles), complex)
    surfaces, owner = absorbing_faces(model)
    if surfaces:
        y, _ = absorbing_coefficients(model, surfaces, owner)
        on = np.isin(tags, [mesh.region(name).tag for name in surfaces])
        beta[on] += 1j * k * y[on]
    for b in model.boundaries:
        if not isinstance(b, Impedance):
            continue
        value = 0j
        if b.resistance is not None:
            value += 1j * k * ETA0 / float(b.resistance)
        if b.inductance is not None:
            value += scipy.constants.mu_0 * scale / float(b.inductance)
        if b.capacitance is not None:
            value -= k**2 * float(b.capacitance) / (scipy.constants.epsilon_0 * scale)
        on = tags == mesh.region(b.surface).tag
        fill = sheet_fill(model, b)
        beta[on] += value * (1.0 if fill is None else fill[on])
    active = model._domain.active  # noqa: SLF001
    sides = np.asarray(mesh._topology.surface_neighbours)  # noqa: SLF001
    count = ((sides >= 0) & active[np.maximum(sides, 0)]).sum(axis=1)
    return np.where(count > 0, beta / np.maximum(count, 1), 0.0)


def _complex(table: list[list[Any]]) -> Any:
    """``(a + i b)(c + i d)`` from the parts' products: rows a, b; columns c, d."""
    out = table[0][0] + 0j
    if len(table) > 1:
        out = out + 1j * table[1][0]
    if len(table[0]) > 1:
        out = out + 1j * table[0][1]
    if len(table) > 1 and len(table[0]) > 1:
        out = out - table[1][1]
    return out
