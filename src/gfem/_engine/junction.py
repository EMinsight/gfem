r"""The junction coupling of two port modes of one section.

`gfem.junction_coupling` pairs two modes with the reciprocity pairing of the
port mode problem. The pairing is bilinear in the two DOF vectors for a fixed
:math:`\nu_{tt}` and :math:`\gamma`, so the host builds, per mode, two sparse
matrices on the section's free DOFs, with that mode's own :math:`\nu_{tt}` (the
bend and the layer are inside it):

.. math::

    \langle s, b\rangle = c\, x_s^T (G_b + \gamma_b T_b)\, x_b, \quad
    G = \int \mathbf{v}_t \cdot \nu_{tt} \nabla e_n, \quad
    T = \int \mathbf{v}_t \cdot \nu_{tt}\, \mathbf{e}_t,

with :math:`c = -\tfrac{i}{2}\,s/(\omega\mu_0)` and :math:`\gamma` per local
unit. The value and its derivative in the vectors, the propagation constants
and the radii are one host call each, under one ``custom_vjp``: the vectors and
the propagation constants carry the dependence on the materials (through the
solves that made them), the radii the explicit dependence of :math:`\nu_{tt}`
on :math:`R`, by the derivative forms of the bend (the coefficient's
derivative by :math:`u = 1/R`, as the mode's backward does).
"""

from __future__ import annotations

import dataclasses
import functools
from typing import TYPE_CHECKING, Any

import jax
import jax.numpy as jnp
import ngsolve as ngs
import numpy as np
import scipy.constants
import scipy.sparse as sp

from gfem import _pml
from gfem._boundaries import lead_port, wave_port_surfaces
from gfem._checks import host_values, is_traced
from gfem._engine.port_mode import PortModeSpace
from gfem._engine.runtime import task_manager
from gfem._port_section import PortSection, port_section
from gfem.errors import NonDifferentiableError
from gfem.problems import Bend

if TYPE_CHECKING:
    from collections.abc import Callable

    from gfem.model import Model
    from gfem.results import PortModeResult

__all__ = ["junction_tau2", "reciprocity_norm"]

_NODES = (
    "junction_coupling reads the modes on the section while gfem differentiates "
    "the node coordinates: the derivative of a coupling on a moving section is "
    "not available in this version. Differentiate with respect to the radius or "
    "the materials, or wrap the node coordinates in jax.lax.stop_gradient."
)
_AT = (
    "junction_coupling reads each mode's bend on the section while gfem "
    "differentiates the radius only: Bend.at is traced and its derivative is "
    "not available in this version. Differentiate with respect to the radius "
    "or the materials, or wrap Bend.at in jax.lax.stop_gradient."
)
_MU = (
    "junction_coupling reads the inverse permeability of each mode's section "
    "directly, and gfem does not differentiate it in this version: {path} is "
    "traced. Differentiate with respect to the permittivity, the radius or the "
    "other materials, or wrap it in jax.lax.stop_gradient."
)
#: Leaves of the model that enter :math:`\nu_{tt}`.
_NU_LEAVES = ("mu_r", "axes")


@dataclasses.dataclass(frozen=True, eq=False)
class _Mode:
    """What the host rebuilds a mode's space from (static)."""

    bend: Bend | None
    order: int


@dataclasses.dataclass(frozen=True, eq=False)
class _Spec:
    """The static description of a junction: port, frequencies and the two modes."""

    port: str
    frequency: np.ndarray
    modes: tuple[_Mode, _Mode]
    treedef: Any
    fixed: tuple[Any, ...]
    traced: tuple[int, ...]


def _vector(field: Any) -> jax.Array:
    """The full DOF vector of each frequency, ``(n_freq, n_dof)``."""
    if field._vector is not None:  # noqa: SLF001
        return jnp.asarray(field._vector)  # noqa: SLF001
    _, basis, coords = field._data()  # noqa: SLF001
    return jnp.asarray(np.asarray(coords) @ np.asarray(basis).T)


def _model(spec: _Spec, leaves: tuple[Any, ...]) -> Model:
    values = list(spec.fixed)
    for i, leaf in zip(spec.traced, leaves, strict=True):
        values[i] = np.asarray(leaf)
    return jax.tree.unflatten(spec.treedef, values)


@dataclasses.dataclass(eq=False)
class _Pairing:
    r"""The matrices of one mode's pairing on the free DOFs.

    ``g`` and ``t`` are the integrals of the test tangential field times
    :math:`\nu_{tt}` and the trial gradient of :math:`e_n`, respectively
    the trial tangential field; ``dg`` and ``dt`` their derivatives by the
    radius (metres), ``None`` for a straight mode.

    Each is a tuple over the pieces of :math:`\nu_{tt}`: the stored
    :math:`1/\mu_\infty` first, then one per permeability law, combined at a
    frequency with :math:`\theta_g(\omega)` (``thetas``; the pairing is not
    conjugated). One piece, used as is, without a permeability law.
    """

    g: tuple[sp.csr_matrix, ...]
    t: tuple[sp.csr_matrix, ...]
    dg: tuple[sp.csr_matrix, ...] | None
    dt: tuple[sp.csr_matrix, ...] | None
    scale: float
    free: np.ndarray
    ndof: int
    thetas: Callable[[float], np.ndarray] = lambda _omega: np.zeros(0, complex)

    def _mix(self, pieces: tuple[sp.csr_matrix, ...], omega: float):
        """``pieces[0] + sum_g theta_g(omega) pieces[1 + g]``."""
        if len(pieces) == 1:
            return pieces[0]
        out = pieces[0]
        for theta, piece in zip(self.thetas(omega), pieces[1:], strict=True):
            out = out + complex(theta) * piece
        return out

    def at(self, gamma: complex, omega: float) -> sp.csr_matrix:
        r""":math:`P = c\,(G + \gamma T)`, for ``gamma`` in 1/m."""
        c = complex(-0.5j * self.scale / (omega * scipy.constants.mu_0))
        g, t = self._mix(self.g, omega), self._mix(self.t, omega)
        return c * (g + complex(gamma) * self.scale * t)

    def d_gamma(self, omega: float) -> sp.csr_matrix:
        r""":math:`\partial P/\partial\gamma` with ``gamma`` in 1/m."""
        c = complex(-0.5j * self.scale / (omega * scipy.constants.mu_0))
        return c * self.scale * self._mix(self.t, omega)

    def d_radius(self, gamma: complex, omega: float) -> sp.csr_matrix | None:
        r""":math:`\partial P/\partial R` at fixed ``gamma``, ``None`` straight."""
        if self.dg is None or self.dt is None:
            return None
        c = complex(-0.5j * self.scale / (omega * scipy.constants.mu_0))
        dg, dt = self._mix(self.dg, omega), self._mix(self.dt, omega)
        return c * (dg + complex(gamma) * self.scale * dt)


def _pairing(model: Model, spec: _Spec, mode: _Mode, radius: float) -> _Pairing:
    """The pairing matrices of ``mode`` solved at ``radius`` (if bent)."""
    named = next(p for p in model.ports if p.name == spec.port)
    surface = wave_port_surfaces(model.ports)[str(named.surface)]
    port = lead_port(surface)
    stretch = _pml.stretch(model, spec.frequency)
    bend = (
        None
        if mode.bend is None
        else Bend(radius, outward=mode.bend.outward, at=mode.bend.at)
    )
    section = port_section(model, port, stretch, bend)
    assert isinstance(section, PortSection)  # noqa: S101 - a planar port
    with task_manager(1, None):
        space = PortModeSpace(section, mode.order)
        (et, en), (vt, _) = space.space.TnT()
        dx = space._dx()  # noqa: SLF001
        # a permeability law's region is its own piece of nu_tt, combined with
        # theta(omega) at each row's frequency
        pieces = space.nu_tt_pieces
        g = tuple(space._matrix([vt * (nu * ngs.grad(en)) * dx]) for nu in pieces)  # noqa: SLF001
        t = tuple(space._matrix([vt * (nu * et) * dx]) for nu in pieces)  # noqa: SLF001
        dg = dt = None
        if bend is not None:
            u = space.bend_u
            assert u is not None  # noqa: S101
            assert section.bend is not None  # noqa: S101
            # u = scale / R in m: d u / d R = -u^2 / scale
            chain = -(section.bend.inverse_radius**2) * section.scale
            dnus = [nu.Diff(u) for nu in pieces]
            dg = tuple(
                chain * space._matrix([vt * (dnu * ngs.grad(en)) * dx])  # noqa: SLF001
                for dnu in dnus
            )
            dt = tuple(chain * space._matrix([vt * (dnu * et) * dx]) for dnu in dnus)  # noqa: SLF001
    return _Pairing(
        g,
        t,
        dg,
        dt,
        float(section.scale),
        space.free,
        space.space.ndof,
        space.mu_thetas,
    )


def _matrices(spec: _Spec, leaves: tuple[Any, ...], radii: np.ndarray):
    model = _model(spec, leaves)
    a = _pairing(model, spec, spec.modes[0], float(radii[0]))
    b = _pairing(model, spec, spec.modes[1], float(radii[1]))
    if not np.array_equal(a.free, b.free):
        msg = "junction_coupling: the two modes' spaces have different free DOFs."
        raise ValueError(msg)
    return a, b


def _forward(spec: _Spec, leaves, freq, radii, xa, xb, ga, gb) -> np.ndarray:  # noqa: PLR0917
    spec = dataclasses.replace(spec, frequency=np.atleast_1d(np.asarray(freq, float)))
    a, b = _matrices(spec, tuple(leaves), np.asarray(radii))
    omega = 2 * np.pi * spec.frequency
    out = np.empty(len(omega), complex)
    for i, w in enumerate(omega):
        pa, pb = a.at(ga[i], w), b.at(gb[i], w)
        sa, sb = xa[i][a.free], xb[i][a.free]
        cross = 0.5 * (sa @ (pb @ sb) + sb @ (pa @ sa))
        out[i] = cross**2 / ((sa @ (pa @ sa)) * (sb @ (pb @ sb)))
    return out


def _shift(d, left, right, *, tau, cross, norm):
    r"""The derivative of :math:`\tau^2` for a change ``d`` of one mode's matrix.

    :math:`\mathrm{d}\tau^2/\tau^2 = 2\,\mathrm{d}N/N - \mathrm{d}(xx)/xx`, with
    :math:`N = \tfrac12(\ell^T B r + r^T A \ell)` where only the matrix of
    the mode ``right`` changes: :math:`\mathrm{d}N = \tfrac12\,\ell^T\mathrm{d}
    P\,r` and :math:`\mathrm{d}(xx) = r^T \mathrm{d}P\,r` (``norm`` is its
    :math:`xx`, ``cross`` is :math:`N`).
    """
    return tau * ((left @ (d @ right)) / cross - (right @ (d @ right)) / norm)


def _backward(spec: _Spec, leaves, freq, radii, xa, xb, ga, gb, ct):  # noqa: PLR0917
    spec = dataclasses.replace(spec, frequency=np.atleast_1d(np.asarray(freq, float)))
    a, b = _matrices(spec, tuple(leaves), np.asarray(radii))
    omega = 2 * np.pi * spec.frequency
    n = len(omega)
    d_xa, d_xb = np.zeros_like(xa), np.zeros_like(xb)
    d_ga, d_gb = np.zeros(n, complex), np.zeros(n, complex)
    d_r = np.zeros(2)
    for i, w in enumerate(omega):
        pa, pb = a.at(ga[i], w), b.at(gb[i], w)
        sa, sb = xa[i][a.free], xb[i][a.free]
        bxb, axa = pb @ sb, pa @ sa
        cross = 0.5 * (sa @ bxb + sb @ axa)
        ss, bb = sa @ axa, sb @ bxb
        tau = cross**2 / (ss * bb)
        d_xa[i][a.free] = (
            ct[i] * tau * ((bxb + pa.T @ sb) / cross - (axa + pa.T @ sa) / ss)
        )
        d_xb[i][a.free] = (
            ct[i] * tau * ((pb.T @ sa + axa) / cross - (bxb + pb.T @ sb) / bb)
        )

        d_ga[i] = ct[i] * _shift(a.d_gamma(w), sb, sa, tau=tau, cross=cross, norm=ss)
        d_gb[i] = ct[i] * _shift(b.d_gamma(w), sa, sb, tau=tau, cross=cross, norm=bb)
        if (da := a.d_radius(ga[i], w)) is not None:
            d_r[0] += (ct[i] * _shift(da, sb, sa, tau=tau, cross=cross, norm=ss)).real
        if (db := b.d_radius(gb[i], w)) is not None:
            d_r[1] += (ct[i] * _shift(db, sa, sb, tau=tau, cross=cross, norm=bb)).real
    return d_r, d_xa, d_xb, d_ga, d_gb


@functools.partial(jax.custom_vjp, nondiff_argnums=(0,))
def _tau2(spec: _Spec, leaves, freq, radii, xa, xb, ga, gb):  # noqa: PLR0917
    shape = jax.ShapeDtypeStruct(np.shape(freq), jnp.complex128)
    return jax.pure_callback(
        lambda *args: _forward(spec, *args),
        shape,
        leaves,
        freq,
        radii,
        xa,
        xb,
        ga,
        gb,
        vmap_method="sequential",
    )


def _tau2_fwd(spec, leaves, freq, radii, xa, xb, ga, gb):  # noqa: PLR0917
    return _tau2(spec, leaves, freq, radii, xa, xb, ga, gb), (
        leaves,
        freq,
        radii,
        xa,
        xb,
        ga,
        gb,
    )


def _tau2_bwd(spec, residual, ct):
    leaves, freq, radii, xa, xb, ga, gb = residual
    shapes = (
        jax.ShapeDtypeStruct(np.shape(radii), jnp.float64),
        jax.ShapeDtypeStruct(np.shape(xa), xa.dtype),
        jax.ShapeDtypeStruct(np.shape(xb), xb.dtype),
        jax.ShapeDtypeStruct(np.shape(ga), ga.dtype),
        jax.ShapeDtypeStruct(np.shape(gb), gb.dtype),
    )
    d_r, d_xa, d_xb, d_ga, d_gb = jax.pure_callback(
        lambda *args: _backward(spec, *args),
        shapes,
        leaves,
        freq,
        radii,
        xa,
        xb,
        ga,
        gb,
        ct,
        vmap_method="sequential",
    )
    return (
        jax.tree.map(jnp.zeros_like, leaves),
        jnp.zeros_like(freq),
        d_r,
        d_xa,
        d_xb,
        d_ga,
        d_gb,
    )


_tau2.defvjp(_tau2_fwd, _tau2_bwd)


def _check_modes(a: PortModeResult, b: PortModeResult) -> tuple[Any, Any]:
    """The two modes' spaces; raise ``ValueError`` naming what differs."""
    from gfem._mode_overlap import _field_of
    from gfem.results import PortModeResult

    for name, r in (("a", a), ("b", b)):
        if not isinstance(r, PortModeResult):
            raise TypeError(
                f"junction_coupling needs gfem.PortModeResult modes, got "
                f"{type(r).__name__} for {name}: solve them with "
                "gfem.solve(model, gfem.PortMode(...))."
            )
        if r.e_field is None and r.h_field is None:
            raise TypeError(
                f"junction_coupling: the result of wave port {r.port!r} carries "
                "no electric field: solve gfem.solve(model, gfem.PortMode(...)) "
                "and pass that result."
            )
    spaces = []
    for r in (a, b):
        try:
            spaces.append(_field_of(r)._space)  # noqa: SLF001
        except NonDifferentiableError as err:
            raise NonDifferentiableError(_NODES) from err
    sa, sb = spaces
    if len(sa.section.normal) != len(sb.section.normal):
        raise ValueError(
            "junction_coupling: the modes' sections differ (a planar port and "
            "a line port); solve them on the same model."
        )
    if len(sa.section.normal) == 2 and (a.e_field is None) != (b.e_field is None):
        raise ValueError(
            "junction_coupling: one mode is an Ez line port and the other an Hz "
            "one: the two are orthogonal by symmetry (tau^2 = 0), which is "
            "likely a mistake. Solve both with one polarization."
        )
    if a.port != b.port:
        raise ValueError(
            f"junction_coupling: the modes must be of one port; got {a.port!r} "
            f"and {b.port!r}."
        )
    if sa.order != sb.order:
        raise ValueError(
            "junction_coupling: the modes must share one element order; got "
            f"{sa.order} and {sb.order}. Solve them with the same SolverOptions."
        )
    names = (
        ("points", "triangles")
        if len(sa.section.normal) == 3
        else ("points", "segments")
    )
    if not all(
        np.array_equal(getattr(sa.section, n), getattr(sb.section, n)) for n in names
    ):
        raise ValueError(
            "junction_coupling: the modes' sections differ (points or triangles); "
            "solve them on the same model."
        )
    fa, fb = (jnp.atleast_1d(jnp.asarray(r.frequency)) for r in (a, b))
    # a frequency staged by `jax.jit` is a constant of the call: compared
    # when concrete, else the counts decide
    if fa.shape != fb.shape or (
        not (is_traced(fa) or is_traced(fb)) and not np.array_equal(fa, fb)
    ):
        raise ValueError(
            "junction_coupling: the modes must share one frequency grid; got "
            f"{fa.shape[0]} and {fb.shape[0]} frequencies "
            f"({'different values' if fa.shape == fb.shape else 'different counts'})."
        )
    return sa, sb


def junction_tau2(model: Model, a: PortModeResult, b: PortModeResult) -> jax.Array:
    r""":math:`\tau^2` of two modes of one section; see `gfem.junction_coupling`."""
    from gfem._mode_overlap import _check_model
    from gfem.model import Model

    if not isinstance(model, Model):
        raise TypeError(
            f"junction_coupling needs a gfem.Model, got {type(model).__name__}."
        )
    sa, sb = _check_modes(a, b)
    if is_traced(model.mesh.nodes):
        raise NonDifferentiableError(_NODES)
    if any(r.bend is not None and is_traced(r.bend.at) for r in (a, b)):
        raise NonDifferentiableError(_AT)
    _check_model(model, sa.section, a.port, "junction_coupling")
    if len(sa.section.normal) == 2:
        return _line_tau2(model, a, b, sa, sb)
    paths, treedef = jax.tree.flatten_with_path(model)
    leaves = [leaf for _, leaf in paths]
    traced = tuple(i for i, leaf in enumerate(leaves) if is_traced(leaf))
    for i in traced:
        name = jax.tree_util.keystr(paths[i][0])
        if any(key in name for key in _NU_LEAVES):
            raise NonDifferentiableError(_MU.format(path=name))
    spec = _Spec(
        a.port,
        np.zeros(0),
        (_Mode(_static(a.bend), sa.order), _Mode(_static(b.bend), sb.order)),
        treedef,
        tuple(None if i in traced else leaves[i] for i in range(len(leaves))),
        traced,
    )
    radii = jnp.stack(
        [
            jnp.asarray(1.0 if r.bend is None else r.bend.radius, jnp.float64)
            for r in (a, b)
        ]
    )
    return _tau2(
        spec,
        tuple(leaves[i] for i in traced),
        jnp.atleast_1d(jnp.asarray(a.frequency, jnp.float64)),
        radii,
        _vector(a.e_field),
        _vector(b.e_field),
        jnp.atleast_1d(jnp.asarray(a.gamma)),
        jnp.atleast_1d(jnp.asarray(b.gamma)),
    )


def _line_weight(model: Model, section: Any, columns: Any, hz: bool, frequency):
    r"""The weight :math:`w` of the line's pairing at the points, ``(n_f?, n_el, n_q)``.

    :math:`1/\varepsilon_r(\omega)` of an Hz line (complex, per frequency, as the
    line mode read it), :math:`1/\mu_r` of an Ez one (per element, a law of
    :math:`\mu_r` is refused by the line section itself). Built in JAX from the
    model's leaves, so a traced value differentiates.
    """
    from gfem._materials import MaterialField
    from gfem._mode_overlap import _elements, _line_permittivity
    from gfem._optical_shift import _values
    from gfem.materials import Material

    owner = "junction_coupling"
    if hz:
        return 1 / _line_permittivity(model, section, frequency, columns, owner)
    cells, tags = _elements(model, section)
    names = model.mesh._region_names()  # noqa: SLF001
    out = jnp.zeros((len(cells), columns.measure.shape[1]), complex)
    for tag in np.unique(tags):
        region = names[int(tag)]
        material = model.materials[region]
        rows = np.flatnonzero(tags == tag)
        if isinstance(material, Material):
            mu = jnp.asarray(1.0 if material.mu_r is None else material.mu_r, complex)
            mu = jnp.broadcast_to(mu, (len(rows),))
        elif isinstance(material, MaterialField) and material.blend_ends is None:
            pos = np.searchsorted(model.mesh.elements(region), cells[rows])
            mu = 1.0 if material.mu_r is None else _values(material.mu_r, pos)
            mu = jnp.asarray(mu, complex)
        else:
            raise NotImplementedError(
                f"junction_coupling: region {region!r} beside the Ez line port is "
                "a density blend or a layer grid, whose permeability the "
                "coupling does not read in this version. Give the region a "
                "gfem.Material or a gfem.MaterialField with mu_r values."
            )
        out = out.at[rows].set(1 / mu[:, None])
    return out[None]


def _line_values(vector: jax.Array, columns: Any) -> jax.Array:
    """The scalar wave :math:`u` of a DOF vector at the points, ``(n_f, n_el, n_q)``."""
    return jnp.einsum("eqk,fek->feq", columns.weights[:, :, 0], vector[:, columns.dofs])


def _line_metric(result: Any, columns: Any) -> jax.Array:
    r""":math:`h = 1 + \xi/R` of the mode's bend at the line's points (1 straight)."""
    bend = result.bend
    shape = columns.measure.shape
    if bend is None:
        return jnp.ones(shape)
    points = jnp.asarray(columns.line_points)
    outward = jnp.asarray(bend.outward)[:2]
    xi = (points - jnp.asarray(bend.at)[:2]) @ outward
    return 1 + xi / bend.radius


def _line_tau2(model: Model, a: PortModeResult, b: PortModeResult, sa, sb) -> jax.Array:
    r""":math:`\tau^2` of two line port modes, one JAX quadrature for Ez and Hz.

    With :math:`W_X = w/h_X` the pairing weight of mode :math:`X` (:math:`w` is
    :math:`1/\mu_r` for :math:`E_z`, :math:`1/\varepsilon_r(\omega)` for
    :math:`H_z`, :math:`h_X` the bend metric),
    :math:`I_X = \int W_X u_a u_b\,\mathrm{d}t` and
    :math:`S_X = \int W_X u_X^2\,\mathrm{d}t`,

    .. math::

        \tau^2 = \frac{(\gamma_a I_a + \gamma_b I_b)^2}
        {4\gamma_a\gamma_b S_a S_b},

    the factor :math:`-i/(2\omega v)` of the pairing cancels. Everything is
    read on the line's quadrature columns, so JAX differentiates it in the
    vectors, the propagation constants, the radii and the model's materials.
    """
    from gfem._mode_overlap import _cached_columns, _check_permittivity, _field_of

    hz = a.e_field is None
    # only the Hz line reads the frequency, in the permittivity's law; read
    # before any jnp operation, which would stage a constant under jax.jit
    at = (
        np.atleast_1d(
            host_values(
                a.frequency,
                "junction_coupling: the permittivity of an Hz line port is read at "
                "the modes' frequencies, which are staged by jax.jit here; solve "
                "the modes with a concrete frequency.",
            )
        )
        if hz
        else np.zeros(1)
    )
    section = sa.section
    columns = _cached_columns(model, section, a.port, sa)
    cols_b = _cached_columns(model, sb.section, b.port, sb)
    assert columns.line_points is not None  # noqa: S101 - a line's columns
    w = _line_weight(model, section, columns, hz, at)
    if hz:
        for k, f in enumerate(at):
            for r in (a, b):
                _check_permittivity(
                    model,
                    r,
                    k,
                    w[k] ** -1,
                    frequency=float(f),
                    owner="junction_coupling",
                )
    ua = _line_values(_vector(_field_of(a)), columns)
    ub = _line_values(_vector(_field_of(b)), cols_b)
    ga, gb = (jnp.atleast_1d(jnp.asarray(r.gamma))[:, None] for r in (a, b))
    measure = jnp.asarray(columns.measure)[None]
    wa = w * measure / _line_metric(a, columns)[None]
    wb = w * measure / _line_metric(b, columns)[None]
    i_a = jnp.sum(wa * ua * ub, axis=(1, 2))
    i_b = jnp.sum(wb * ua * ub, axis=(1, 2))
    s_a = jnp.sum(wa * ua * ua, axis=(1, 2))
    s_b = jnp.sum(wb * ub * ub, axis=(1, 2))
    g_a, g_b = ga[:, 0], gb[:, 0]
    return (g_a * i_a + g_b * i_b) ** 2 / (4 * g_a * g_b * s_a * s_b)


def _static(bend: Bend | None) -> Bend | None:
    """The bend with a placeholder radius: the host sets the value."""
    if bend is None:
        return None
    return Bend(1.0, outward=bend.outward, at=bend.at)


_LOSSY_NODES = (
    "{owner}: on a lossy section the weights read the mode's reciprocity norm "
    "on the section, and its derivative with respect to {what} is not "
    "available in this version: {path} is traced. Differentiate with respect "
    "to the permittivity or the other materials, or wrap it in "
    "jax.lax.stop_gradient."
)


def _norm_forward(spec: _Spec, leaves, freq, x, g) -> np.ndarray:
    spec = dataclasses.replace(spec, frequency=np.atleast_1d(np.asarray(freq, float)))
    model = _model(spec, tuple(leaves))
    pair = _pairing(model, spec, spec.modes[0], 1.0)
    omega = 2 * np.pi * spec.frequency[0]
    s = np.asarray(x)[pair.free]
    return np.asarray(s @ (pair.at(complex(g), omega) @ s), complex)


def _norm_backward(spec: _Spec, leaves, freq, x, g, ct):  # noqa: PLR0917
    spec = dataclasses.replace(spec, frequency=np.atleast_1d(np.asarray(freq, float)))
    model = _model(spec, tuple(leaves))
    pair = _pairing(model, spec, spec.modes[0], 1.0)
    omega = 2 * np.pi * spec.frequency[0]
    x = np.asarray(x)
    s = x[pair.free]
    p = pair.at(complex(g), omega)
    d_x = np.zeros_like(x)
    d_x[pair.free] = complex(ct) * ((p + p.T) @ s)
    d_g = complex(ct) * (s @ (pair.d_gamma(omega) @ s))
    return d_x, np.asarray(d_g, complex)


@functools.partial(jax.custom_vjp, nondiff_argnums=(0,))
def _norm(spec: _Spec, leaves, freq, x, g):
    return jax.pure_callback(
        lambda *args: _norm_forward(spec, *args),
        jax.ShapeDtypeStruct((), jnp.complex128),
        leaves,
        freq,
        x,
        g,
        vmap_method="sequential",
    )


def _norm_fwd(spec, leaves, freq, x, g):
    return _norm(spec, leaves, freq, x, g), (leaves, freq, x, g)


def _norm_bwd(spec, residual, ct):
    leaves, freq, x, g = residual
    shapes = (
        jax.ShapeDtypeStruct(np.shape(x), x.dtype),
        jax.ShapeDtypeStruct((), jnp.complex128),
    )
    d_x, d_g = jax.pure_callback(
        lambda *args: _norm_backward(spec, *args),
        shapes,
        leaves,
        freq,
        x,
        g,
        ct,
        vmap_method="sequential",
    )
    return jax.tree.map(jnp.zeros_like, leaves), jnp.zeros_like(freq), d_x, d_g


_norm.defvjp(_norm_fwd, _norm_bwd)


def reciprocity_norm(
    model: Model, result: PortModeResult, x: jax.Array, owner: str
) -> jax.Array:
    r"""The unconjugated power norm :math:`N = \tfrac12\int (E\times H)\cdot n\,dA`.

    Of the one mode of ``result`` (a straight planar port mode at one
    frequency) with DOF vector ``x`` on the section, as the host pairing
    :math:`N = c\,x^T (G + \gamma T)\,x` with the propagation constant of
    ``result``. It differentiates in ``x`` and :math:`\gamma` (one custom VJP);
    the matrices are built on host from the model's concrete leaves, so the
    call also stages.

    Raises:
        NonDifferentiableError: The node coordinates, ``mu_r`` or ``axes`` of
            the model are traced.
    """
    assert result.e_field is not None  # noqa: S101 - checked by the caller
    sec = result.e_field._space  # noqa: SLF001
    if is_traced(model.mesh.nodes):
        raise NonDifferentiableError(
            _LOSSY_NODES.format(
                owner=owner, what="the node coordinates", path="mesh.nodes"
            )
        )
    paths, treedef = jax.tree.flatten_with_path(model)
    leaves = [leaf for _, leaf in paths]
    traced = tuple(i for i, leaf in enumerate(leaves) if is_traced(leaf))
    for i in traced:
        name = jax.tree_util.keystr(paths[i][0])
        if any(key in name for key in _NU_LEAVES):
            raise NonDifferentiableError(
                _LOSSY_NODES.format(
                    owner=owner, what="the permeability or axes", path=name
                )
            )
    spec = _Spec(
        result.port,
        np.zeros(0),
        (_Mode(None, sec.order), _Mode(None, sec.order)),
        treedef,
        tuple(None if i in traced else leaves[i] for i in range(len(leaves))),
        traced,
    )
    return _norm(
        spec,
        tuple(leaves[i] for i in traced),
        jnp.atleast_1d(jnp.asarray(result.frequency, jnp.float64))[:1],
        jnp.asarray(x, jnp.complex128),
        jnp.asarray(jnp.atleast_1d(result.gamma)[0], jnp.complex128),
    )
