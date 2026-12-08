r"""The linear electro-optic (Pockels) shift of a wave port's mode.

A material's ``electro_optic_tensor`` (:math:`r_{Ik}`, m/V) changes its
optical permittivity under the static field :math:`E_\mathrm{s} = -\nabla V`
of an electrostatic potential:

.. math::

    \Delta\varepsilon_r = -\varepsilon_r\,(r \cdot E_\mathrm{s})\,\varepsilon_r,
    \qquad (r \cdot E_\mathrm{s})_{ij} = \sum_k r_{ijk} E_{\mathrm{s},k}

`electro_optic_shift` gives the change of a wave port mode's effective index
to first order in that change, from one mode solve, per volt on one
terminal's potential.
"""

from __future__ import annotations

import dataclasses
from typing import TYPE_CHECKING, Any

import jax
import jax.numpy as jnp
import numpy as np
import scipy.constants

from gfem._checks import is_traced
from gfem._dim2 import refuse_entry
from gfem._field import Field, FieldMap
from gfem._materials import (
    _VOIGT_ROW,
    Material,
    electro_optic_in_frame,
    principal_tensor,
)
from gfem._optical_shift import (
    _check_model,
    _complex_principal,
    _coupling_lossy,
    _mode_weights,
    _refuse_blend_end,
    _region_rows,
    _request,
    _section,
    _section_lossy,
    _wave_port,
)
from gfem._pytree import register_fields
from gfem._symmetry import refuse_planes

if TYPE_CHECKING:
    from gfem.mesh import Mesh
    from gfem.model import Model
    from gfem.results import PortModeResult

__all__ = ["ElectroOpticShift", "electro_optic_shift"]

_OWNER = "electro_optic_shift"


@dataclasses.dataclass(frozen=True, eq=False)
class ElectroOpticShift:
    r"""The first-order electro-optic shift of a wave port's mode, per volt.

    The mode is solved once on the optical model: the
    shift is exactly linear in the potential and in the electro-optic
    tensor. Per volt means per volt on the terminal whose potential was
    given (1 V there, 0 V on the other terminals and the ground); a drive
    :math:`V` multiplies every per-volt value by :math:`V`.

    Attributes:
        port: The wave port's name.
        mode: Which mode (1 = the most propagating).
        frequency: The frequency, Hz.
        n_eff: The unperturbed effective index, differentiable with the mode;
            real on a lossless section, complex on a lossy one.
        delta_n_eff_per_volt: :math:`\partial n_\mathrm{eff}/\partial V`,
            1/V; complex on a lossy section (:math:`e^{+i\omega t}`: the
            field attenuation grows by :math:`-k_0\,\mathrm{Im}\,\delta
            n_\mathrm{eff}` Np/m).
        phase_per_length_per_volt: :math:`k_0\,\partial n_\mathrm{eff}/
            \partial V`, rad/(V m): the extra phase delay per unit length of
            guide and per volt. A transmission through length :math:`L`
            turns its argument by :math:`-\phi V L`, :math:`\phi` this value
            (`gfem.conventions`).
    """

    port: str
    mode: int
    frequency: float
    n_eff: jax.Array
    delta_n_eff_per_volt: jax.Array
    phase_per_length_per_volt: jax.Array

    @property
    def v_pi_l(self) -> jax.Array:
        r"""The voltage-length product of this arm, V m.

        :math:`V_\pi L = \lambda / (2\,|\mathrm{Re}\,\delta n_\mathrm{eff}|)`
        with :math:`\delta n_\mathrm{eff}` per volt and
        :math:`\lambda = c/f`: the drive times length that turns the phase by
        :math:`\pi`; infinite for a zero shift. :math:`V_\pi` of a length
        :math:`L` is ``v_pi_l / L``; ``v_pi_l * 100`` is in V cm.
        """
        wavelength = scipy.constants.c / self.frequency
        return wavelength / (2 * jnp.abs(jnp.real(self.delta_n_eff_per_volt)))

    def __repr__(self) -> str:
        try:
            n = np.asarray(self.n_eff).item()
            dn = np.asarray(self.delta_n_eff_per_volt).item()
            vl = float(np.asarray(self.v_pi_l))
        except (TypeError, ValueError, jax.errors.TracerArrayConversionError):
            return f"ElectroOpticShift(port {self.port!r}, mode {self.mode})"
        n_text = f"{n:.6f}" if np.isrealobj(n) else f"{n.real:.6f}{n.imag:+.3g}j"
        dn_text = f"{dn:.6g}" if np.isrealobj(dn) else f"({dn.real:.6g}{dn.imag:+.3g}j)"
        return (
            f"ElectroOpticShift(port {self.port!r}, mode {self.mode}, "
            f"{self.frequency:.6g} Hz, n_eff {n_text}, delta_n_eff_per_volt "
            f"{dn_text} /V, v_pi_l {vl:.6g} V m)"
        )


register_fields(
    ElectroOpticShift, ("n_eff", "delta_n_eff_per_volt", "phase_per_length_per_volt")
)


def _check_potential(potential: Any) -> None:
    """Raise unless ``potential`` is one terminal's potential in volts."""
    remedy = (
        "Pass one terminal's potential, e.g. es.potential['signal'] (pick one "
        "terminal; the shift of several terminals is the sum of each "
        "terminal's shift times its drive)."
    )
    if isinstance(potential, FieldMap):
        raise TypeError(
            f"{_OWNER} takes one terminal's potential, got the whole mapping of "
            f"terminals {list(potential)}. {remedy}"
        )
    if not isinstance(potential, Field):
        raise TypeError(
            f"{_OWNER} takes one terminal's potential (a gfem.Field), got "
            f"{type(potential).__name__}. {remedy}"
        )
    if potential.quantity != "V" or potential.space != "h1":
        raise TypeError(
            f"{_OWNER} takes a potential in volts (quantity 'V' on h1), got "
            f"a field of quantity {potential.quantity!r} on {potential.space}. "
            f"{remedy}"
        )


def _permittivity(material: Any, pos: np.ndarray, frequency: float) -> Any:
    r"""The optical permittivity of elements ``pos``, ``(n, 3, 3)``, global frame.

    Real for a lossless region. A lossy region gives the
    complex :math:`\tilde\varepsilon` its port mode solves with
    (:math:`\varepsilon_r(1 - i\tan\delta) - i\sigma/(\omega\varepsilon_0)`),
    :math:`\sum_k \tilde\varepsilon_k a_k a_k^{\mathsf T}` along the axes.
    """
    if _coupling_lossy(material, pos):
        principal = _complex_principal(material, pos, frequency)
        principal = jnp.broadcast_to(
            principal if principal.ndim == 2 else principal[:, None], (len(pos), 3)
        )
        a = jnp.eye(3) if material.axes is None else jnp.asarray(material.axes)
        return jnp.einsum("nk,ki,kj->nij", principal, a, a)
    if isinstance(material, Material):
        eps = principal_tensor(np.real(material.eps_r), material.axes)
        return jnp.broadcast_to(jnp.asarray(eps), (len(pos), 3, 3))
    eps = jnp.real(jnp.asarray(1.0 if material.eps_r is None else material.eps_r))
    if material.axes is None:
        eps = eps if eps.ndim == 0 else eps[pos]
        return jnp.broadcast_to(eps, (len(pos),))[:, None, None] * jnp.eye(3)
    eps = jnp.broadcast_to(eps if eps.ndim == 1 else eps[pos], (len(pos), 3))
    a = jnp.asarray(material.axes, dtype=jnp.float64)
    return jnp.einsum("nk,ki,kj->nij", eps, a, a)


def _tensor(material: Any, pos: np.ndarray) -> Any:
    """The contracted electro-optic tensor of elements ``pos``, global frame."""
    r = material.electro_optic_tensor
    r = np.asarray(r) if isinstance(material, Material) else jnp.asarray(r)
    if r.ndim == 3:
        r = r[pos]
    r = jnp.asarray(electro_optic_in_frame(r, material.axes))
    return jnp.broadcast_to(r, (len(pos), 6, 3))


def _crystal(
    model: Model, port: str, tets: np.ndarray, frequency: float
) -> tuple[np.ndarray, jax.Array, jax.Array]:
    """The section's elements with a tensor: rows into ``tets``, eps and r.

    A lossy region gives its complex permittivity at ``frequency``.

    Raises:
        ValueError: No element behind the section has a tensor.
        NotImplementedError: A region with a tensor is a density blend with a
            permittivity-law end.
    """
    mesh = model.mesh
    rows, eps, r = [], [], []
    regions = _region_rows(mesh, tets)
    for region, at in regions.items():
        material = model.materials[region]
        pos = np.searchsorted(mesh.elements(region), tets[at])
        if material.electro_optic_tensor is None:
            continue
        _refuse_blend_end(material, _OWNER, port, region)
        rows.append(at)
        eps.append(_permittivity(material, pos, frequency))
        r.append(_tensor(material, pos))
    if not rows:
        names = ", ".join(repr(name) for name in regions)
        raise ValueError(
            f"{_OWNER}: no element of wave port {port!r}'s section has an "
            f"electro_optic_tensor (its regions are {names}), so the shift is "
            "zero. Set electro_optic_tensor on the crystal's material."
        )
    return np.concatenate(rows), jnp.concatenate(eps), jnp.concatenate(r)


def _static_field(potential: Field, mesh: Mesh, tets: np.ndarray, owner: str) -> Any:
    r"""The mean of :math:`-\nabla V` over each of ``tets`` of ``mesh``, ``(n, 3)``.

    The quadrature mean at points of each tetrahedron (a rule exact for the
    gradient of the potential's order), located in the potential's mesh: on
    the potential's own mesh, at its nodes, the exact element mean. Linear
    in the potential's coefficients.

    Raises:
        ValueError: A point is outside the potential's mesh or support.
    """
    from gfem import _mpi, _probe
    from gfem._adjoint.measure import measure
    from gfem._engine.electro_optic import StaticFieldKernel

    engine = _probe.engine()
    layout = _probe.layout(potential)
    comm = potential._communicator  # noqa: SLF001
    bary, weights = engine.tetrahedron_rule(max(potential.order - 1, 0))
    moving = is_traced(mesh.nodes)
    corner_index = np.asarray(mesh.tetrahedra)[tets]
    static = potential.mesh
    located = nodes = None
    inputs = {"coefficients": potential.coefficients, "nodes": static.nodes}
    if moving:
        # built in JAX so that the points differentiate with the optical nodes
        corners = jnp.asarray(mesh.nodes, float)[corner_index]
        placed = jnp.einsum("qk,nkd->nqd", jnp.asarray(bary), corners)
        inputs["points"] = placed.reshape(-1, 3)
        points = np.zeros((len(tets) * len(bary), 3))
        if not is_traced(static.nodes):
            # locate the points at the imported nodes first, so that a point
            # outside the mesh raises as on a concrete model
            primal = np.asarray(mesh.imported_nodes, float)[corner_index]
            at = np.einsum("qk,nkd->nqd", bary, primal).reshape(-1, 3)
            try:
                with _mpi.section(comm):
                    _mpi.check_call(comm, _OWNER, {"the points": at})
                    engine.locate(static, layout, at, comm)
            except ValueError as err:
                raise ValueError(f"{owner}: {err}") from err
    else:
        corners = np.asarray(mesh.nodes, float)[corner_index]
        points = np.einsum("qk,nkd->nqd", bary, corners).reshape(-1, 3)
        if not is_traced(static.nodes):
            nodes = np.asarray(static.nodes)
            same = static._topology is mesh._topology and np.array_equal(  # noqa: SLF001
                nodes, np.asarray(mesh.nodes)
            )
            try:
                if same:
                    located = _same_mesh(static, layout, tets, bary, points)
                else:
                    with _mpi.section(comm):
                        _mpi.check_call(comm, _OWNER, {"the points": points})
                        located = engine.locate(static, layout, points, comm)
            except ValueError as err:
                raise ValueError(f"{owner}: {err}") from err
    kernel = StaticFieldKernel(
        static._topology,  # noqa: SLF001
        layout,
        points,
        weights,
        located=located,
        nodes=nodes,
        comm=comm,
    )
    return measure(kernel, inputs)["field"]


def _same_mesh(
    mesh: Mesh, layout: Any, tets: np.ndarray, bary: np.ndarray, points: np.ndarray
) -> Any:
    """Points of ``tets`` located in the mesh they were placed in.

    Raises:
        ValueError: A tetrahedron is outside the potential's support.
    """
    from gfem import _probe

    engine = _probe.engine()
    q = len(bary)
    held = engine.in_support(mesh, layout)[tets]
    if not held.all():
        k = int(np.flatnonzero(~held)[0])
        raise engine.outside_support(mesh, layout, int(tets[k]), points[k * q])
    return engine.Located(np.repeat(tets, q), np.tile(bary, (len(tets), 1)))


def electro_optic_shift(
    model: Model,
    potential: Field,
    *,
    port: str | None = None,
    frequency: float | None = None,
    mode: int | PortModeResult | None = None,
) -> ElectroOpticShift:
    r"""The first-order electro-optic shift of a wave port's mode, per volt.

    Solves the port's mode on ``model`` (a `gfem.PortMode` at one frequency)
    and gives the change of its effective index caused by the static field
    of ``potential`` through each element's ``electro_optic_tensor``, to
    first order:

    .. math::

        \delta n_\mathrm{eff} = \sum_t W_t : \Delta\varepsilon_t, \qquad
        W_t = \frac{c\varepsilon_0}{4}\,\mathrm{Re}\int_t E_0 E_0^H\,dA,
        \qquad
        \Delta\varepsilon_t = -\varepsilon_t\,(r_t \cdot E_{\mathrm{s},t})\,
            \varepsilon_t

    :math:`E_0` is the mode at 1 W, :math:`t` runs over the triangles of
    the port's section, :math:`\varepsilon_t` and :math:`r_t` are the
    optical permittivity and the electro-optic tensor of the tetrahedron
    behind it (in the global frame, rotated from the material's ``axes``),
    and :math:`E_{\mathrm{s},t}` is the mean of :math:`-\nabla V` over that
    tetrahedron. Elements without a tensor contribute nothing. The full
    tensor counts, off-diagonal entries included.

    A lossy section (a region with a complex ``eps_r``, a ``tan_delta`` or
    ``conductivity``, a metal strip or a lossy cladding) takes the
    unconjugated weight

    .. math::

        W_t = \frac{c\varepsilon_0}{4}\,
        \frac{\mathrm{sym}\int_t \tilde E_0 E_0^{\mathsf T}\,dA}{N},
        \quad \tilde E = E - 2(E\cdot n)\,n, \quad
        N = \tfrac12\int (E\times H)\cdot n\,dA

    with :math:`N` over the whole section (the reciprocity pairing of the
    mode with its backward mode). The values are then complex; a lossless
    section keeps the real weight above.

    ``model`` is the optical model: ``eps_r`` at the optical frequency and
    the tensor, with the electrodes excluded from electromagnetic solves
    (``excluded={"em": [...]}``), or a separate window model around one
    core in the same coordinates. Take an optical window out to the
    electrodes' inner edges: the shift weighs the mode's lateral tail,
    where the static field is strongest. ``potential`` is one terminal's
    potential of a separate electrostatic model (``eps_r`` the static
    permittivity) on any mesh that holds the section's crystal elements (a
    DC-conduction potential serves too: any potential in volts on H1); give
    the static and the optical crystal the same ``axes``, which the
    shift cannot check. The mode is the port's (``mode=None``) or the one
    given, as `gfem.PortMode` picks it; exclusions or a window make the
    core's mode the first. ``mode`` may also be the `gfem.PortModeResult` of
    that mode on ``model`` (one frequency, not bent), so that several shifts
    of one section solve it once; ``port`` and ``frequency`` may then be left
    out and must equal the result's when given.

    `jax.grad` reaches the optical model's ``eps_r`` and ``mu_r`` (through
    the mode and the permittivity factors of :math:`\Delta\varepsilon_t`),
    as well as the tensor and the potential, and on a lossy section the
    losses of its regions (``tan_delta``, ``conductivity``, a complex
    ``eps_r``). On a lossy section the node coordinates and ``mu_r`` have no
    derivative in this version. With a ``mode`` result,
    differentiate the optical model by solving the mode with `gfem.solve` on
    the model passed here, inside the differentiated function.

    `jax.grad` reaches the node coordinates of both meshes. The electrostatic
    mesh's (an electrode gap through a `gfem.shape.boundary_morph` of the
    electrostatic model) change the potential and the mesh moving under the
    points the static field is read at. The optical model's change the mode,
    its weights and those points, which are built from its nodes: a ridge
    width moves the optical window and the electrostatic mesh together (name
    the ridge outline in both). In a gap morph, name the crystal's
    interfaces in the electrostatic mesh so they slide, and hold the
    waveguide with ``fixed=``; an unnamed interface deforms with the
    electrode. With the optical model on another mesh (or on traced nodes),
    the shift jumps slightly when a point crosses a face of the static mesh:
    the gradient is that of the smooth piece the design is on.

    The shift is linear in the potential: several terminals' shifts add,
    each times its drive. A push-pull modulator's two arms, ``a`` and ``b``
    (two ports on one potential), give
    :math:`V_\pi L = \lambda / (2\,|s_a - s_b|)` with :math:`s` the
    ``delta_n_eff_per_volt`` of each arm.

    Example:
        V_pi L of each arm and of the push-pull pair::

            problem = gfem.Electrostatic(terminals=["signal"], ground="ground")
            es = gfem.solve(static, problem)
            f = scipy.constants.c / 1.55e-6
            a = gfem.electro_optic_shift(
                optical, es.potential["signal"], port="a", frequency=f
            )
            b = gfem.electro_optic_shift(
                optical, es.potential["signal"], port="b", frequency=f
            )
            print(a.v_pi_l * 100, "V cm")
            push_pull = (
                scipy.constants.c
                / f
                / (2 * abs(a.delta_n_eff_per_volt - b.delta_n_eff_per_volt))
            )

    On a potential of a distributed solve it is a collective call; its
    gradients by node coordinates raise there.

    Args:
        model: The optical model.
        potential: One terminal's potential, a scalar `gfem.Field`
            (``ElectrostaticResult.potential["name"]``), at 1 V on that
            terminal.
        port: The wave port's name; optional with a ``mode`` result.
        frequency: One frequency, Hz; optional with a ``mode`` result.
        mode: Which mode (1 = the most propagating), ``None`` for the
            wave port's own, or the `gfem.PortModeResult` of that mode on
            ``model``.

    Returns:
        The shift: ``n_eff``, ``delta_n_eff_per_volt``,
        ``phase_per_length_per_volt`` (complex on a lossy section) and
        ``v_pi_l``.

    Raises:
        TypeError: ``model`` is not a `gfem.Model`; ``potential`` is not one
            terminal's potential (a mapping of terminals, a result, or a
            field other than a potential); ``port`` or ``frequency`` is
            missing with an int or ``None`` ``mode``.
        ValueError: ``port`` is not a wave port of the model, ``port`` or
            ``frequency`` differs from the ``mode`` result's, the result has not one
            frequency, a sequence of frequencies is given, no element of the section
            has an ``electro_optic_tensor``, or a crystal element lies outside the
            potential's mesh or support (the message names the point).
        NotImplementedError: The model or the potential is on a 2D mesh, a
            region with an ``electro_optic_tensor`` is a density blend with a
            permittivity-law end, or ``mode`` is a bent result.
            A model with symmetry planes is refused.
        NonDifferentiableError: Under `jax.grad`, an ``eps_r`` or ``mu_r``
            with a ``mode`` result solved outside the differentiated
            function; on a lossy section, traced node coordinates or ``mu_r``.
    """
    refuse_planes(
        (model, potential, mode),
        "gfem.electro_optic_shift",
        "electro-optics with symmetry planes",
    )
    refuse_entry(getattr(model, "mesh", None), _OWNER)
    refuse_entry(getattr(potential, "mesh", None), _OWNER)
    _check_model(model, _OWNER)
    _check_potential(potential)
    request = _request(_OWNER, port, frequency, mode)
    port, f = request.port, request.frequency
    faces, tets = _section(model, _wave_port(model, port))
    rows, eps, r = _crystal(model, port, tets, f)
    owner = f"{_OWNER} (wave port {port!r})"
    field = _static_field(potential, model.mesh, tets[rows], owner)
    found, n_eff, weights, k0 = _mode_weights(
        model,
        port,
        f,
        request.mode,
        faces,
        tensor=True,
        owner=_OWNER,
        lossy=_section_lossy(model, tets),
        comm=potential._communicator,  # noqa: SLF001
    )
    eta = jnp.einsum("nIk,nk->nI", r, field)[:, _VOIGT_ROW]
    delta_eps = -eps @ eta @ eps
    delta = jnp.sum(weights[rows] * delta_eps)
    return ElectroOpticShift(
        port=port,
        mode=found,
        frequency=f,
        n_eff=n_eff,
        delta_n_eff_per_volt=delta,
        phase_per_length_per_volt=k0 * delta,
    )
