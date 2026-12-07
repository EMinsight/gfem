r"""Cell outputs of a periodic cell: ports, efficiencies and the power balance.

The public functions are re-exported by `gfem.diffraction`. The private
helpers (`cell_of`, `incidence_of`, `check_complete`, `stack`, ...) are shared
with the other cell outputs: they read only the static labels of a result and
`jax.numpy` of ``result.s.values``, so every output differentiates through S.
"""

from __future__ import annotations

import dataclasses
import math
from collections.abc import Sequence
from typing import TYPE_CHECKING, Any, Literal

import jax
import jax.numpy as jnp
import numpy as np

from gfem._checks import check_fixed, host_zero, is_traced
from gfem._diffraction._polarization import JONES_ORDER, POLARIZATIONS
from gfem._floquet import check_medium_fixed, propagating_orders
from gfem._pytree import register_fields
from gfem._text import hertz, hertz_band
from gfem.errors import NonDifferentiableError

if TYPE_CHECKING:
    from numpy.typing import ArrayLike

    from gfem._boundaries import FloquetPort
    from gfem.model import Model
    from gfem.options import SolverOptions
    from gfem.results import DrivenResult

__all__ = [
    "Efficiencies",
    "Jones",
    "PowerBalance",
    "efficiencies",
    "floquet_ports",
    "jones",
    "power_balance",
]

_SQRT_HALF = math.sqrt(0.5)
#: Stokes analyser $A$, applied to $b \otimes b^*$ of the $(b_\theta, b_\phi)$ pair.
_STOKES = np.asarray([[1, 0, 0, 1], [1, 0, 0, -1], [0, 1, 1, 0], [0, -1j, 1j, 0]])
_STOKES_INV = np.linalg.inv(_STOKES)


# --- floquet_ports ---------------------------------------------------------------


def floquet_ports(
    model: Model,
    surface: str,
    frequency: ArrayLike,
    *,
    wave_vector: ArrayLike | None = None,
    wave_vector_frequency: float | None = None,
    offset: float = 0.0,
    options: SolverOptions | None = None,
    allow_evanescent: bool = False,
    section: str | None = None,
    facing: tuple[Model, str] | None = None,
) -> list[FloquetPort]:
    r"""A `gfem.FloquetPort` for every order that propagates behind a face.

    One port per diffraction order that propagates in the medium behind
    ``surface`` at some of the frequencies (`gfem.Model.propagating_orders`),
    in TE then TM, sorted as `gfem.Model.propagating_orders` sorts the orders,
    all at ``offset``. Declaring every propagating order is what
    `power_balance` needs: the power of an order without a port is missing
    from S. The names read ``"top (0, 0) TE"``. The model needs the periodic
    pairs only, not Floquet ports yet.

    With ``wave_vector_frequency`` the wave vector is scaled with the
    frequency, :math:`k_t(f) = k_t f / f_0`, as `gfem.Driven` does (a
    fixed-angle sweep); an order that opens inside the band is declared. A
    sequence of wave vectors (shape ``(n, 3)``, e.g. one per angle of an angle
    sweep) declares the union of the orders over all of them.

    Behind an absorbing half-space medium an evanescent order also carries
    power across the face, so the power balance needs a port for every order
    the solve models, not only the propagating ones. There the ports declare
    the modelled set, which depends on ``options`` (the element ``order`` and
    ``floquet_order_tolerance`` of the solve): pass the options the problem
    is solved with.

    With ``allow_evanescent=True`` the ports declare the solve's modelled set
    on any face, a lossless one included, and every port keeps its order as a
    reciprocal pseudo-wave (`gfem.FloquetPort`): an evanescent order is read
    and excited too, so two cells can be joined through a spacer plane by plane
    wave. The set is every order that propagates plus every one whose round
    trip to the nearest scatterer, :math:`e^{-2\alpha d}`, exceeds
    ``floquet_order_tolerance`` (:math:`d` the face's distance to it), within
    the order cap. With :math:`A` the cell area, :math:`k` the wave number
    behind the face and :math:`\alpha_\mathrm{max}=\ln(1/\text{tol})/(2d)`,
    each face keeps

    .. math::

        n_o \approx \frac{A\,(\mathrm{Re}\,k^2+\alpha_\mathrm{max}^2)}{4\pi}

    orders, and there are :math:`2n_o` ports, each one an excited column. Two
    knobs set the count: the face's distance :math:`d` to the structure (a
    face twice as far keeps about four times fewer evanescent orders) and
    ``options.floquet_order_tolerance`` (the count grows as
    :math:`\ln(1/\text{tol})^2`). A face at :math:`d=0` keeps every order of
    the cap.

    With ``section="gap"`` the ports of a kept face are named
    ``"gap@1"`` ... ``"gap@N"`` instead, the ranks that `gfem.cascade` pairs
    across a spacer: rank :math:`k` runs over the orders (sorted as above) and,
    within an order, TE then TM. Pass the facing face as
    ``facing=(other_model, "z_min")`` and both ends rank the union of the two
    faces' sets, so ``gap@k`` is the same (order, polarization) on both. The
    facing face is read under the same ``frequency``, ``wave_vector``,
    ``wave_vector_frequency`` and ``options``. Without ``facing`` a face ranks
    its own set, and `gfem.cascade` then refuses a pair whose sets differ.

    Where no order propagates (a total reflection), the specular order is
    declared all the same: a face without ports would be a perfect magnetic
    conductor, while the evanescent specular order keeps the decaying field
    behind the face. Its S entries read zero, as of any order that carries
    no power.

    Args:
        model: A periodic cell (`gfem.Model`).
        surface: An open face of the cell.
        frequency: One frequency or several, Hz.
        wave_vector: One 3-vector or a sequence of them, shape ``(n, 3)``,
            rad/m (`gfem.Model.bloch_wave_vector`); ``None`` for normal
            incidence.
        wave_vector_frequency: The frequency in Hz that ``wave_vector`` is
            given at, to scale it with the frequency; ``None`` keeps it
            fixed.
        offset: The ports' de-embedding distance, m. It may be traced by JAX:
            every port holds the one value, so the polarization pairs of an
            order share it and a coherent output reads them at one plane.
        options: The `gfem.SolverOptions` of the solve, read only behind an
            absorbing medium or with ``allow_evanescent``, for the orders it
            models; ``None`` takes the defaults.
        allow_evanescent: Declare the solve's modelled set, every port kept
            as a pseudo-wave (see above). It takes no offset.
        section: The name of the spacer section these ports end, so that the
            ports read ``"{section}@{k}"``. Needs ``allow_evanescent=True``.
        facing: The model and the surface of the face across the spacer, whose
            declared orders join this face's. Needs ``section``.

    Returns:
        The ports, for ``model.replace(ports=[...])``.

    Raises:
        ValueError: ``wave_vector_frequency`` without ``wave_vector``, or not
            a positive frequency; a wave vector of another shape; a nonzero
            ``offset`` with ``allow_evanescent``; ``section`` without
            ``allow_evanescent``, or ``facing`` without ``section``; an order
            of the union past this face's order cap (the message names the
            longest face edge that resolves it); and what
            `gfem.Model.propagating_orders` raises.
        NonDifferentiableError: An argument but ``offset`` is traced by JAX.
    """
    from gfem._boundaries import FloquetPort
    from gfem._floquet import sort_orders

    who = "floquet_ports"
    if wave_vector is None and wave_vector_frequency is not None:
        raise ValueError(
            "floquet_ports: wave_vector_frequency scales wave_vector, but "
            "wave_vector is None."
        )
    if is_traced(wave_vector):
        raise NonDifferentiableError(
            f"{who}: the Floquet ports are part of the model, fixed while JAX "
            "differentiates; build them outside the transformed function at the "
            "nominal wave vector (away from a Rayleigh anomaly, a small change "
            "of angle keeps the same propagating orders)."
        )
    check_fixed(
        wave_vector_frequency, f"{who}: wave_vector_frequency must be a fixed number"
    )
    check_fixed(frequency, f"{who}: frequency must be fixed numbers")
    f = np.atleast_1d(np.asarray(frequency, float)).ravel()
    check_medium_fixed(
        model._face(surface, who),  # noqa: SLF001
        who,
        "the Floquet ports it returns are part of the model, fixed while JAX "
        "differentiates",
    )
    if section is not None and not allow_evanescent:
        raise ValueError(
            f"{who}: section={section!r} names the ports of a kept face, which "
            "needs allow_evanescent=True."
        )
    if facing is not None and section is None:
        raise ValueError(f"{who}: facing joins the ranks of a section; give section.")
    found = _declared_orders(
        model, surface, f, wave_vector, wave_vector_frequency, options, allow_evanescent
    )
    if facing is not None:
        other, other_surface = facing
        check_medium_fixed(
            other._face(other_surface, who),  # noqa: SLF001
            who,
            "the Floquet ports it returns are part of the model, fixed while JAX "
            "differentiates",
        )
        found |= _declared_orders(
            other,
            other_surface,
            f,
            wave_vector,
            wave_vector_frequency,
            options,
            allow_evanescent,
        )
        _check_union_within_cap(model._face(surface, who), surface, found, options)  # noqa: SLF001
    if not found:
        # a face with no port is PMC: the specular pair keeps it a Floquet face
        # carrying the evanescent field of a total reflection
        found = {(0, 0)}
    pols: tuple[Literal["TE", "TM"], ...] = ("TE", "TM")
    pairs = [(o, pol) for o in sort_orders(found) for pol in pols]
    return [
        FloquetPort(
            f"{surface} ({m}, {n}) {pol}" if section is None else f"{section}@{rank}",
            surface,
            order=(m, n),
            polarization=pol,
            offset=offset,
            allow_evanescent=allow_evanescent,
        )
        for rank, ((m, n), pol) in enumerate(pairs, 1)
    ]


def _declared_orders(  # noqa: PLR0917
    model: Model,
    surface: str,
    f: np.ndarray,
    wave_vector: ArrayLike | None,
    wave_vector_frequency: float | None,
    options: SolverOptions | None,
    allow_evanescent: bool,
) -> set[tuple[int, int]]:
    """The orders `floquet_ports` declares behind ``surface``, before the fallback."""
    who = "floquet_ports"
    found: set[tuple[int, int]] = set()
    face = model._face(surface, who)  # noqa: SLF001
    modelled = _modelled_finder(face, f, options, allow_evanescent)
    if wave_vector is None:
        found |= set(model.propagating_orders(surface, f))
        found |= modelled(None)
    else:
        k = _wave_vectors(wave_vector)
        if wave_vector_frequency is None:
            for w in k:
                found |= set(model.propagating_orders(surface, f, wave_vector=w))
                found |= modelled(w)
        else:
            f0 = wave_vector_frequency
            ok = isinstance(f0, (int, float, np.integer, np.floating)) and not (
                isinstance(f0, (bool, np.bool_))
            )
            if not ok or not math.isfinite(f0) or f0 <= 0:
                raise ValueError(
                    f"{who}: wave_vector_frequency must be a positive finite "
                    "frequency in Hz, or None for the same wave vector at every "
                    f"frequency; got {f0!r}."
                )
            for w in k:
                for fi in f:
                    found |= set(
                        model.propagating_orders(
                            surface, [fi], wave_vector=w * (fi / f0)
                        )
                    )
                found |= modelled(w[None] * (f[:, None] / f0))
    return found


def _check_union_within_cap(
    face: Any, surface: str, union: set[tuple[int, int]], options: Any
) -> None:
    """Refuse an order of ``union`` past the face's order cap, naming the edge."""
    from gfem._floquet import (
        Truncation,
        _past_cap,
        _resolving_edge,
        sort_orders,
    )
    from gfem.options import SolverOptions

    order = (SolverOptions() if options is None else options).order
    cap = face.cap(order)
    past = sorted(o for o in union if _past_cap(o, cap))
    if not past:
        return
    wide = Truncation(sort_orders(union), cap, (), math.nan)
    edge = _resolving_edge(face, wide, order)
    shown = ", ".join(str(o) for o in past[:4])
    raise ValueError(
        f"floquet_ports: the union with the facing face holds order(s) {shown}, "
        f"past the order cap |m| <= {cap[0]}, |n| <= {cap[1]} that the mesh of "
        f"{surface!r} resolves: refine it to triangles no longer than "
        f"{edge:.3g} m, or give the facing face a coarser set."
    )


def _modelled_finder(
    face: Any, f: np.ndarray, options: Any, allow_evanescent: bool = False
) -> Any:
    """``wave_vector -> orders`` the solve models behind ``face``; none if lossless.

    Behind a lossless medium only the propagating orders carry power, and
    `gfem.Model.propagating_orders` finds them; behind an absorbing medium or
    behind layers, where an order guided in a layer or frustrated across a gap
    carries power the half-space medium cannot, the modelled orders do, as
    `gfem._floquet.modelled_orders` truncates them, and so does a face whose
    ports keep their orders (``allow_evanescent``).
    """
    from gfem._floquet import modelled_orders
    from gfem.options import SolverOptions

    if not (allow_evanescent or face.exterior_may_absorb or face.stack is not None):
        return lambda _w: set()
    options = SolverOptions() if options is None else options

    def find(w: Any) -> set[tuple[int, int]]:
        found = modelled_orders(
            face,
            f,
            w,
            tolerance=options.floquet_order_tolerance,
            cap=face.cap(options.order),
        )
        return set(found.orders)

    return find


def _wave_vectors(wave_vector: ArrayLike) -> np.ndarray:
    """``wave_vector`` as an ``(n, 3)`` float array of wave vectors."""
    try:
        k = np.asarray(wave_vector, float)
    except (TypeError, ValueError):  # ragged: no float array, report its outer shape
        k = np.empty(np.shape(np.asarray(wave_vector, dtype=object)), dtype=object)
    shape = k.shape
    if shape == (3,):
        k = k[None]
    if k.dtype == object or k.ndim != 2 or k.shape[1] != 3 or not len(k):
        raise ValueError(
            "floquet_ports: wave_vector must be one 3-vector or a sequence of "
            f"them, shape (n, 3), in rad/m, got shape {shape}."
        )
    return k


# --- result types ----------------------------------------------------------------


@dataclasses.dataclass(frozen=True, eq=False)
class Efficiencies:
    r"""The efficiency of each diffraction order for one incidence.

    The efficiency of a row is :math:`|S|^2` of the incident column (or
    combination), the fraction of the incident power, per cell, that the
    order carries away. Non-propagating rows read 0.

    Attributes:
        frequency: ``(n_freq,)`` Hz.
        values: ``(..., n_freq, n_rows)`` real, differentiable like S; a
            leading axis for an angle sweep.
        rows: ``(surface, order, polarization)`` of each last-axis entry:
            ``"TE"``/``"TM"`` in the linear basis, ``"RCP"``/``"LCP"`` in the
            circular one.
        incidence: ``(surface, order, polarization)`` of the incident wave,
            the polarization as given (a Jones pair as a normalized complex
            pair).

    ``eff[surface, order, pol]`` is one row, ``(..., n_freq)``;
    ``eff[surface, order]`` the sum of the order's two polarization rows.
    """

    frequency: np.ndarray
    values: jax.Array
    rows: tuple[tuple[str, tuple[int, int], str], ...]
    incidence: tuple[str, tuple[int, int], Any]

    def __getitem__(self, key: Any) -> jax.Array:
        """One efficiency row, or an order's total over its two polarizations.

        Raises:
            KeyError: No such row, or the order's other polarization has no
                row.
        """
        rows = self.rows
        if isinstance(key, tuple) and len(key) == 3:
            surface, order, pol = key
            try:
                order = tuple(order)
            except TypeError:
                order = key[1]
            if (surface, order, pol) in rows:
                return self.values[..., rows.index((surface, order, pol))]
        elif isinstance(key, tuple) and len(key) == 2:
            surface, order = key
            try:
                order = tuple(order)
            except TypeError:
                order = key[1]
            found = {r[2]: i for i, r in enumerate(rows) if r[:2] == (surface, order)}
            if found:
                pair = ("RCP", "LCP") if "RCP" in found else ("TE", "TM")
                for pol, other in (pair, pair[::-1]):
                    if pol not in found:
                        raise KeyError(
                            f"Order {order} on {surface!r} has no {pol} row, so its "
                            "total over both polarizations is not known; read "
                            f"eff[{surface!r}, {order}, {other!r}] or add the "
                            "missing Floquet port."
                        )
                return (
                    self.values[..., found[pair[0]]] + self.values[..., found[pair[1]]]
                )
        raise KeyError(
            f"No efficiency row {key!r}; the rows are {', '.join(map(repr, rows))}."
        )

    def __repr__(self) -> str:
        return (
            f"Efficiencies(incidence {self.incidence}, {len(self.frequency)} "
            f"frequencies, {len(self.rows)} rows)"
        )


register_fields(Efficiencies, ("values",))


@dataclasses.dataclass(frozen=True, eq=False)
class PowerBalance:
    r"""The reflected, transmitted, coupled and absorbed power for one incidence.

    Fractions of the incident power. ``absorptance`` is
    :math:`1 - R - T - \text{coupled}` exactly. Behind an absorbing half-space
    medium it counts the power absorbed between the faces' reference planes.

    Attributes:
        frequency: ``(n_freq,)`` Hz.
        reflectance: ``(..., n_freq)``: the sum of every Floquet row on the
            incident surface.
        transmittance: ``(..., n_freq)``: the sum of every Floquet row on
            any other Floquet surface (0 on a one-face cell).
        coupled: ``(..., n_freq)``: the power into the lumped and wave ports.
        absorptance: ``(..., n_freq)``.
        incidence: ``(surface, order, polarization)`` of the incident wave.
    """

    frequency: np.ndarray
    reflectance: jax.Array
    transmittance: jax.Array
    coupled: jax.Array
    absorptance: jax.Array
    incidence: tuple[str, tuple[int, int], Any]

    def __repr__(self) -> str:
        return (
            f"PowerBalance(incidence {self.incidence}, {len(self.frequency)} "
            "frequencies)"
        )


register_fields(
    PowerBalance, ("reflectance", "transmittance", "coupled", "absorptance")
)


# --- shared pieces ---------------------------------------------------------------


@dataclasses.dataclass(frozen=True, eq=False)
class Cell:
    """What a cell output reads of its results and model (static labels)."""

    who: str
    results: tuple[Any, ...]
    sequence: bool
    model: Any
    #: The result's Floquet port names, in S's row order.
    floquet: tuple[str, ...]
    #: The result's other port names (lumped, wave), in S's row order.
    others: tuple[str, ...]
    info: dict[str, Any]
    offsets: dict[str, float]
    _directions: dict[str, int] = dataclasses.field(default_factory=dict)

    @property
    def s(self) -> Any:
        return self.results[0].s

    @property
    def frequency(self) -> np.ndarray:
        return np.asarray(self.s.frequency, float)

    @property
    def surfaces(self) -> tuple[str, ...]:
        return tuple(dict.fromkeys(self.info[n].surface for n in self.floquet))

    def face(self, surface: str) -> Any:
        return self.model._face(surface, self.who)  # noqa: SLF001

    def h_out(self, surface: str) -> int:
        """The direction sign of beams leaving through ``surface``, ±1 along ê3."""
        if surface not in self._directions:
            face = self.face(surface)
            self._directions[surface] = int(np.sign(-face.normal @ face.frame[2]))
        return self._directions[surface]

    def port(self, surface: str, order: tuple[int, int], pol: str) -> str | None:
        """The result's Floquet port reading (surface, order, pol), else ``None``."""
        for name in self.floquet:
            d = self.info[name]
            if (d.surface, d.order, d.polarization) == (surface, order, pol):
                return name
        return None


def unitary(h: int) -> np.ndarray:
    r""":math:`U_h = \tfrac1{\sqrt2}\begin{pmatrix}1&1\\-ih&ih\end{pmatrix}`.

    Columns RCP and LCP, rows TM and TE.
    """
    return np.asarray([[1.0, 1.0], [-1j * h, 1j * h]]) * _SQRT_HALF


def _member_key(r: Any) -> tuple[Any, ...]:
    return (
        r.s.ports,
        r.s.excited,
        tuple(r.s.frequency),
        tuple(
            (n, d.surface, d.order, d.polarization)
            for n, d in r.diffraction_orders.items()
        )
        + tuple(
            sorted(
                (n, id(v) if is_traced(v) else v) for n, v in dict(r.offsets).items()
            )
        ),
    )


def cell_of(result: Any, model: Any, who: str) -> Cell:
    """Validate ``result`` and ``model`` and read the Floquet labels.

    Raises:
        TypeError: ``result`` is not a `DrivenResult` or a sequence of them;
            ``model`` is not a `Model`.
        ValueError: The result has no Floquet port, the sequence is empty or
            its members differ, or ``model`` is not the solved model.
    """
    from gfem._boundaries import FloquetPort
    from gfem.model import Model
    from gfem.results import DrivenResult

    sequence = isinstance(result, Sequence) and not isinstance(result, str)
    members = tuple(result) if sequence else (result,)
    if sequence and not members:
        raise ValueError(f"{who}: the sequence of results is empty.")
    for r in members:
        if not isinstance(r, DrivenResult):
            raise TypeError(
                f"{who} needs a gfem.DrivenResult or a sequence of them (an angle "
                f"sweep), got {type(result if not sequence else r).__name__}."
            )
    if not isinstance(model, Model):
        raise TypeError(f"{who} needs model= a gfem.Model, got {type(model).__name__}.")
    first = members[0]
    if not first.diffraction_orders:
        raise ValueError(
            f"{who}: the result has no Floquet port; {who} reads the "
            "gfem.FloquetPort rows of S of a periodic cell."
        )
    base = _member_key(first)
    labels = ("ports", "excited ports", "frequencies", "Floquet ports")
    for i, r in enumerate(members[1:], start=1):
        key = _member_key(r)
        for what, a, b in zip(labels, base, key, strict=True):
            if a != b:
                raise ValueError(
                    f"{who}: the results of a sequence must share their ports, "
                    "excited ports, frequencies and Floquet ports (one angle "
                    f"sweep); result {i} differs from result 0 in its {what}."
                )
    info = dict(first.diffraction_orders)
    in_model = {p.name: p for p in model.ports if isinstance(p, FloquetPort)}
    for name in first.s.ports:
        if name not in info:
            continue
        d = info[name]
        p = in_model.get(name)
        if p is None or (p.surface, p.order, p.polarization) != (
            d.surface,
            d.order,
            d.polarization,
        ):
            where = (
                "the model has no such Floquet port"
                if p is None
                else f"order {p.order} in {p.polarization} on {p.surface!r} "
                "in the model"
            )
            raise ValueError(
                f"{who}: model= is not the model the result was solved with: "
                f"Floquet port {name!r} reads order {d.order} in {d.polarization} "
                f"on {d.surface!r} in the result, but {where}. Pass the model "
                "given to gfem.solve."
            )
    return Cell(
        who=who,
        results=members,
        sequence=sequence,
        model=model,
        floquet=tuple(n for n in first.s.ports if n in info),
        others=tuple(n for n in first.s.ports if n not in info),
        info=info,
        offsets=dict(first.offsets),
    )


def check_order(order: Any, who: str, arg: str = "order") -> tuple[int, int]:
    """``order`` as two ints."""
    ok = (
        isinstance(order, (list, tuple))
        and len(order) == 2
        and all(
            isinstance(i, (int, np.integer)) and not isinstance(i, (bool, np.bool_))
            for i in order
        )
    )
    if not ok:
        raise TypeError(f"{who}: {arg} must be two integers (m, n), got {order!r}.")
    return (int(order[0]), int(order[1]))


@dataclasses.dataclass(frozen=True)
class Incident:
    """An incidence: weighted coherent combinations of the TM and TE columns."""

    surface: str
    order: tuple[int, int]
    label: Any
    #: ``(weight, (a_TM, a_TE))`` of each coherent combination.
    combos: tuple[tuple[float, tuple[complex, complex]], ...]
    #: The S column index of each polarization of the incident order.
    columns: dict[str, int]

    @property
    def incidence(self) -> tuple[str, tuple[int, int], Any]:
        return (self.surface, self.order, self.label)

    def columns_of(self, s_values: jax.Array) -> list[tuple[float, jax.Array]]:
        """``(weight, column)`` of each combination, columns ``(n_freq, n_ports)``."""
        out = []
        for w, (a_tm, a_te) in self.combos:
            col: Any = 0.0
            if a_tm != 0:
                col = col + a_tm * s_values[:, :, self.columns["TM"]]
            if a_te != 0:
                col = col + a_te * s_values[:, :, self.columns["TE"]]
            out.append((w, col))
        return out


def _pair(polarization: Any, who: str) -> tuple[complex, complex]:
    bad = ValueError(
        f"{who}: polarization must be 'TE', 'TM', 'RCP', 'LCP', 'unpolarized' or "
        f"a Jones pair (a_TM, a_TE), got {polarization!r}."
    )
    if isinstance(polarization, str):
        raise bad
    try:
        arr = np.asarray(polarization, dtype=complex)
    except (TypeError, ValueError):
        raise bad from None
    if arr.shape != (2,):
        raise bad
    if not np.isfinite(arr).all() or not arr.any():
        raise ValueError(
            f"{who}: the Jones pair {polarization!r} must be two finite numbers, "
            "not both zero."
        )
    arr = arr / np.linalg.norm(arr)
    return complex(arr[0]), complex(arr[1])


def _combos(
    label: Any, h_in: int
) -> tuple[tuple[tuple[float, tuple[complex, complex]], ...], tuple[str, ...], bool]:
    """The weighted Jones pairs of an incidence, its polarizations, coherence."""
    one = 1 + 0j
    if label == "TE":
        return ((1.0, (0j, one)),), ("TE",), False
    if label == "TM":
        return ((1.0, (one, 0j)),), ("TM",), False
    if label == "unpolarized":
        return ((0.5, (0j, one)), (0.5, (one, 0j))), JONES_ORDER, False
    if label in ("RCP", "LCP"):
        u = unitary(h_in)
        c = 0 if label == "RCP" else 1
        return ((1.0, (complex(u[0, c]), complex(u[1, c]))),), JONES_ORDER, True
    return ((1.0, label),), JONES_ORDER, True


def kept_ports(cell: Cell) -> tuple[str, ...]:
    """The result's Floquet ports that keep their order (``allow_evanescent``)."""
    return tuple(n for n in cell.floquet if cell.info[n].allow_evanescent)


def refuse_kept(cell: Cell, why: str) -> None:
    """Raise if a Floquet port of the result keeps its order.

    Raises:
        ValueError: A port has ``allow_evanescent``; ``why`` says what the
            output needs instead.
    """
    kept = kept_ports(cell)
    if kept:
        raise ValueError(
            f"{cell.who}: Floquet port {kept[0]!r} keeps its order "
            f"(allow_evanescent), which reads a pseudo-wave where the order "
            f"does not propagate; {why}. Build the ports without "
            "allow_evanescent for this output."
        )


def refuse_kept_model(model: Any, who: str, why: str) -> None:
    """Raise if a Floquet port of ``model`` keeps its order (``allow_evanescent``).

    Raises:
        ValueError: A port has ``allow_evanescent``; ``why`` says what the
            function needs instead.
    """
    from gfem._boundaries import FloquetPort

    for port in model.ports:
        if isinstance(port, FloquetPort) and port.allow_evanescent:
            raise ValueError(
                f"{who}: Floquet port {port.name!r} keeps its order "
                f"(allow_evanescent), which reads a pseudo-wave where the order "
                f"does not propagate; {why}. Build the ports without "
                "allow_evanescent for this function."
            )


def _check_kept_power(cell: Cell) -> None:
    r"""Raise for a kept port on an absorbing face: :math:`|b|^2` is not its power."""
    for name in kept_ports(cell):
        surface = cell.info[name].surface
        if cell.face(surface).exterior_may_absorb:
            raise ValueError(
                f"{cell.who}: Floquet port {name!r} keeps its order "
                f"(allow_evanescent) on {surface!r}, behind a medium that "
                "absorbs: there the order's power is not the squared "
                "modulus of its pseudo-wave, so R, T and A would not be "
                "powers. Build the ports on this face without "
                "allow_evanescent, or read the S-parameters."
            )


def power_mask(cell: Cell, result: Any, names: Sequence[str]) -> jax.Array | None:
    """``(n_freq, len(names))`` bool: where each row carries power, else ``None``.

    A kept row counts only where its order propagates; the others count
    wherever they are read. ``None`` when no named port is kept.
    """
    kept = [n in cell.info and cell.info[n].allow_evanescent for n in names]
    if not any(kept):
        return None
    columns = [
        jnp.asarray(result.diffraction_orders[n].propagating)
        if k
        else jnp.ones(cell.frequency.shape, bool)
        for n, k in zip(names, kept, strict=True)
    ]
    return jnp.stack(columns, axis=-1)


def circular_power(b: jax.Array, keep: jax.Array | None, u: jax.Array) -> jax.Array:
    r"""Circular powers :math:`|b\overline{U}|^2` of the linear amplitudes ``b``.

    Each linear column is masked with its own propagating flag ``keep``
    (``(n_freq, 2)``, ``None`` for none) before the transform: the two
    polarizations of one order need not agree (a uniaxial face), and a circular
    amplitude mixes them, so masking after it would count a kept evanescent
    column through the other one.
    """
    if keep is not None:
        b = jnp.where(keep, b, 0.0)
    return jnp.abs(b @ jnp.conj(u)) ** 2


def incidence_of(
    cell: Cell,
    surface: str,
    polarization: Any,
    order: tuple[int, int],
) -> Incident:
    """Resolve the incident (surface, order, polarization).

    Raises:
        NonDifferentiableError: ``polarization`` is traced.
        ValueError: An invalid polarization, a surface or port the result
            lacks, a port that was not excited, a pair at two offsets.
    """
    who = cell.who
    if is_traced(polarization):
        raise NonDifferentiableError(
            f"{who}: polarization must be fixed numbers: the incident "
            "polarization is a constant of the measurement. Build the pair "
            "outside jax.grad, jax.jit or jax.vmap; to optimize the incident "
            "polarization, combine the columns of a Jones matrix "
            "(gfem.diffraction.jones(...).values) with your own JAX vector."
        )
    if isinstance(polarization, str):
        if polarization not in POLARIZATIONS:
            raise ValueError(
                f"{who}: polarization must be 'TE', 'TM', 'RCP', 'LCP', "
                f"'unpolarized' or a Jones pair (a_TM, a_TE), got {polarization!r}."
            )
        label: Any = polarization
    else:
        pair = _pair(polarization, who)
        label = pair
    check_surface(cell, surface)
    combos, need, coherent = _combos(label, -cell.h_out(surface))
    columns: dict[str, int] = {}
    for pol in need:
        name = cell.port(surface, order, pol)
        if name is None:
            why = (
                ""
                if len(need) == 1
                else f" (polarization={polarization!r} combines the order's TM "
                "and TE columns)"
            )
            raise ValueError(
                f"{who}: no Floquet port reads order {order} in {pol} on "
                f"{surface!r}{why}. Add gfem.FloquetPort(name, {surface!r}, "
                f"order={order}, polarization={pol!r}) to the model."
            )
        if name not in cell.s.excited:
            d = cell.info[name]
            raise ValueError(
                f"{who}: Floquet port {name!r} (order {d.order}, {d.polarization} "
                f"on {d.surface!r}) was not excited, so S has no column for it. "
                f"Solve with Driven(..., excite=None) or add {name!r} to "
                "Driven.excite."
            )
        columns[pol] = cell.s.excited.index(name)
        _check_incident_propagates(cell, name)
    if coherent:
        check_offsets(cell, surface, order)
    return Incident(surface, order, label, combos, columns)


def _check_incident_propagates(cell: Cell, name: str) -> None:
    """Raise unless a kept incident order propagates at every grid frequency."""
    d = cell.info[name]
    if not d.allow_evanescent:
        return
    for r in cell.results:
        propagating = r.diffraction_orders[name].propagating
        if is_traced(propagating):
            raise NonDifferentiableError(
                f"{cell.who}: Floquet port {name!r} keeps its order "
                "(allow_evanescent), and whether the incident order propagates "
                "at every frequency cannot be checked on a wave vector traced "
                "by JAX. Keep the wave vector fixed, or build the port without "
                "allow_evanescent."
            )
        bad = np.flatnonzero(~np.asarray(propagating, bool))
        if bad.size:
            freqs = _runs([int(i) for i in bad], cell.frequency)
            raise ValueError(
                f"{cell.who}: Floquet port {name!r} (order {d.order}, "
                f"{d.polarization} on {d.surface!r}) keeps its order "
                f"(allow_evanescent), and the order does not propagate at "
                f"{freqs}: a wave incident through an evanescent order carries "
                "no power, so the efficiencies and the balance are not defined "
                "there. Incide through an order that propagates at every "
                "frequency, or narrow the frequency grid."
            )


def check_surface(cell: Cell, surface: str) -> None:
    """Raise unless ``surface`` carries a Floquet port of the result."""
    surfaces = cell.surfaces
    if surface not in surfaces:
        raise ValueError(
            f"{cell.who}: {surface!r} carries no Floquet port of the result; its "
            f"Floquet surfaces are {', '.join(map(repr, surfaces))}."
        )


def check_offsets(cell: Cell, surface: str, order: tuple[int, int]) -> None:
    """Raise unless an order's TM and TE ports share one offset."""
    a, b = (cell.port(surface, order, p) for p in JONES_ORDER)
    if a is None or b is None:
        return
    da, db = cell.offsets.get(a, 0.0), cell.offsets.get(b, 0.0)
    if da is db:  # one design value on both ports (FloquetPort offset=gap)
        return
    if is_traced((da, db)):
        raise NonDifferentiableError(
            f"{cell.who}: Floquet ports {a!r} and {b!r} read order {order} on "
            f"{surface!r} at two different offsets, one at least computed "
            "inside jax.grad, jax.jit or jax.vmap: whether their relative phase "
            "mixes two reference planes cannot be checked. Give both ports the "
            "same offset object, e.g. floquet_ports(..., offset=gap)."
        )
    if da != db:
        raise ValueError(
            f"{cell.who}: Floquet ports {a!r} and {b!r} read order {order} on "
            f"{surface!r} at different offsets ({da:g} m and {db:g} m), so their "
            "relative phase mixes two reference planes. Give both the same "
            "FloquetPort(offset=...), or align them with result.with_offsets(...)."
        )


def stack(cell: Cell, per_result: list[Any]) -> Any:
    """The per-result outputs, stacked on a leading axis for a sequence."""
    if cell.sequence:
        return jnp.stack(per_result)
    return per_result[0]


# --- completeness ----------------------------------------------------------------


def _runs(idx: list[int], freqs: np.ndarray) -> str:
    out, run = [], [idx[0]]
    for i in idx[1:]:
        if i == run[-1] + 1:
            run.append(i)
        else:
            out.append(run)
            run = [i]
    out.append(run)
    return ", ".join(
        hertz(freqs[r[0]]) if len(r) == 1 else hertz_band(freqs[r[0]], freqs[r[-1]])
        for r in out
    )


def _listing(
    surfaces: tuple[str, ...],
    missing: dict[tuple[str, tuple[int, int], str], set[int]],
    freqs: np.ndarray,
) -> list[str]:
    """``order (m, n) TE and TM on 's' at 200 THz`` for each missing group."""
    from gfem._floquet import sort_orders

    entries = []
    for surface in surfaces:
        for o in sort_orders(o for s, o, _ in missing if s == surface):
            te = missing.get((surface, o, "TE"), set())
            tm = missing.get((surface, o, "TM"), set())
            if te and te == tm:
                groups = [("TE and TM", te)]
            else:
                groups = [(p, s) for p, s in (("TE", te), ("TM", tm)) if s]
            entries += [
                f"order {o} {pols} on {surface!r} at {_runs(sorted(idx), freqs)}"
                for pols, idx in groups
            ]
    return entries


#: The fields of a `gfem._floquet.FloquetFace` that hold the medium's values,
#: which JAX may trace.
_MEDIUM_FIELDS = (
    "eps_r",
    "mu_r",
    "tan_delta",
    "conductivity",
    "eps_n",
    "mu_n",
    "tan_delta_n",
    "conductivity_n",
)


def check_complete(cell: Cell) -> jax.Array | None:
    r"""Raise unless every propagating (order, polarization) has a port.

    Per frequency, at the Bloch wave vector recovered from the declared
    orders: :math:`k_t = \kappa_{(m,n)} - m b_1 - n b_2`. Behind an absorbing
    half-space medium, or behind layers, every order the solve modelled needs
    a port too (each result's own ``modelled_orders``), because an evanescent
    order carries power across the face there.

    With the declared orders or the half-space medium traced by JAX (a traced
    wave vector or medium, or a result that entered `jax.jit` as an argument)
    the orders that propagate are checked when the compiled function runs, on
    the host with the values JAX gives it, and the error arrives as a
    ``JaxRuntimeError`` with the same message.

    Returns:
        ``None`` for concrete orders and media; else a float64 zero without
        a derivative, to add to the returned values so that the check is not
        removed from the compiled function.

    Raises:
        ValueError: A propagating (order, polarization) has no port.
        NonDifferentiableError: A face needs the modelled orders, but the
            result does not hold them: they depend on values traced by JAX.
    """
    places = [
        (r, surface, [d for d in r.diffraction_orders.values() if d.surface == surface])
        for r in cell.results
        for surface in cell.surfaces
    ]
    for r, surface, _ in places:
        face = cell.face(surface)
        needs = face.exterior_may_absorb or face.stack is not None
        if needs and surface not in dict(r.modelled_orders):
            raise NonDifferentiableError(
                f"{cell.who}: the diffraction orders the solve modelled behind "
                f"{surface!r} are traced by JAX (they follow a traced wave vector, "
                "frequency, half-space medium or exterior plane), so the result "
                "does not hold them, and behind an absorbing medium or layers "
                "each needs a port for the balance to be complete. Keep those "
                "values fixed in the transformed function, or read the declared "
                "orders with gfem.diffraction.efficiencies."
            )
    kappas = [p[2][0].wave_vector for p in places]
    media = [
        (surface, name)
        for surface in cell.surfaces
        for name in _MEDIUM_FIELDS
        if is_traced(getattr(cell.face(surface), name))
    ]
    if not media and not any(is_traced(k) for k in kappas):
        _check_complete(cell, places, kappas)
        return None
    n = len(kappas)
    # read here, not on the host: a face built there would trace its medium
    # again, outside the transformation
    traced = {surface: cell.face(surface) for surface, _ in media}

    def host(values: Any) -> np.ndarray:
        held: dict[str, dict[str, Any]] = {}
        for (surface, name), value in zip(media, values[n:], strict=True):
            held.setdefault(surface, {})[name] = np.asarray(value)[()]
        faces = {
            surface: dataclasses.replace(traced[surface], **fields)
            for surface, fields in held.items()
        }
        _check_complete(cell, places, values[:n], faces)
        return np.zeros((), np.float64)

    leaves = [jnp.asarray(getattr(traced[s], name)) for s, name in media]
    return host_zero(host, [*(jnp.asarray(k) for k in kappas), *leaves])


def _check_complete(
    cell: Cell,
    places: Sequence[Any],
    kappas: Sequence[Any],
    faces: dict[str, Any] | None = None,
) -> None:
    """The check of `check_complete` on concrete ``kappas``, one per place.

    ``faces`` holds the faces whose medium JAX traced, with its values
    concrete; the others are the cell's.
    """
    faces = faces or {}
    freqs = cell.frequency
    missing: dict[tuple[str, tuple[int, int], str], set[int]] = {}
    for (r, surface, ports), kappa in zip(places, kappas, strict=True):
        d0 = ports[0]
        face = faces.get(surface) or cell.face(surface)
        b1, b2 = face.reciprocal
        kt = np.asarray(kappa, float) - d0.order[0] * b1 - d0.order[1] * b2
        declared = {(d.order, d.polarization) for d in ports}
        # behind an absorbing medium an evanescent order also carries power
        # across the face, and behind layers one guided in a layer does: the
        # orders this result's solve modelled all need a port
        modelled = (
            set(dict(r.modelled_orders)[surface])
            if face.exterior_may_absorb or face.stack is not None
            else set()
        )
        for i, f in enumerate(freqs):
            needed = {*propagating_orders(face, [f], kt[i]), *modelled}
            for o in sorted(needed):
                for pol in ("TE", "TM"):
                    if (o, pol) not in declared:
                        missing.setdefault((surface, o, pol), set()).add(i)
    if not missing:
        return
    entries = _listing(cell.surfaces, missing, freqs)
    one = len(missing) == 1
    raise ValueError(
        f"{cell.who}: Diffraction {'; '.join(entries)} "
        f"{'propagates' if one else 'propagate'} without a Floquet port: the "
        f"surface absorbs {'it' if one else 'them'}, so "
        f"{'its' if one else 'their'} power is missing from S and 1 - R - T would "
        "count it as absorbed. Add a gfem.FloquetPort for each "
        "(gfem.diffraction.floquet_ports declares every propagating order in TE "
        "and TM), or read the declared orders with gfem.diffraction.efficiencies."
    )


# --- efficiencies and power balance ----------------------------------------------


def efficiencies(
    result: DrivenResult | Sequence[DrivenResult],
    surface: str,
    *,
    polarization: str | tuple[complex, complex],
    model: Model,
    order: tuple[int, int] = (0, 0),
    basis: Literal["linear", "circular"] = "linear",
) -> Efficiencies:
    r"""The efficiency of every declared diffraction order for one incidence.

    Light of ``polarization`` enters the cell through ``surface`` in
    ``order`` (the specular order by default). Each row is :math:`|S|^2` of
    the incident column, or of the combination of the incident TM and TE
    columns with the Jones pair
    :math:`(a_\mathrm{TM}, a_\mathrm{TE})` (in the incident order's Floquet
    references; ``"RCP"`` and ``"LCP"`` resolve through
    :math:`U_{h_\mathrm{in}}`, so on the top face of a cell ``"RCP"`` is
    :math:`(1, +i)/\sqrt2`). ``"unpolarized"`` is the mean of the TE and TM
    columns' efficiencies. In the circular basis each declared order has an
    ``"RCP"`` and an ``"LCP"`` row,
    :math:`b = U_{h_\mathrm{out}}^\dagger (b_\mathrm{TM}, b_\mathrm{TE})`.

    No completeness is needed: a propagating order without a port is not a
    row. A port that keeps its order (``allow_evanescent``) is a row that
    counts only at the frequencies where its order propagates,
    :math:`\mathrm{Re}\,\gamma^2<0`, and reads 0 elsewhere, so a block of kept
    ports gives the efficiencies of the plain block. The incident order must
    propagate at every grid frequency, and a kept port on an absorbing face,
    where :math:`|b|^2` is not a power, is refused. A sequence of results (an
    angle sweep) is stacked on a leading axis. Differentiable through S; the
    polarization, orders and basis are constants, and a traced Jones pair
    raises.

    Args:
        result: A `gfem.DrivenResult` of a model with Floquet ports, or a
            sequence of them.
        surface: The Floquet surface the light enters through.
        polarization: ``"TE"``, ``"TM"``, ``"RCP"``, ``"LCP"``,
            ``"unpolarized"`` or a Jones pair :math:`(a_\mathrm{TM},
            a_\mathrm{TE})`.
        model: The model the result was solved with.
        order: The incident order.
        basis: ``"linear"`` or ``"circular"``.

    Returns:
        An `Efficiencies`.

    Raises:
        TypeError: ``result`` or ``model`` has the wrong type, ``order`` is
            not two integers.
        ValueError: An invalid ``polarization`` or ``basis``, a missing or
            unexcited Floquet port, ports at different offsets where they
            combine, a ``model`` that is not the solved one, an empty or
            inconsistent sequence; a kept port (``allow_evanescent``) on an
            absorbing face, or an incident kept order that does not propagate
            at every frequency.
        NonDifferentiableError: ``polarization`` is traced, or the incident
            order is a kept one (``allow_evanescent``) on a wave vector traced
            by JAX, so that whether it propagates cannot be checked.
    """
    who = "efficiencies"
    cell = cell_of(result, model, who)
    _check_kept_power(cell)
    order = check_order(order, who)
    if basis not in ("linear", "circular"):
        raise ValueError(f"{who}: basis must be 'linear' or 'circular', got {basis!r}.")
    inc = incidence_of(cell, surface, polarization, order)
    f_idx = [cell.s.ports.index(n) for n in cell.floquet]
    if basis == "linear":
        rows: list[tuple[str, tuple[int, int], str]] = [
            (cell.info[n].surface, cell.info[n].order, cell.info[n].polarization)
            for n in cell.floquet
        ]
    else:
        groups = dict.fromkeys(
            (cell.info[n].surface, cell.info[n].order) for n in cell.floquet
        )
        for s, o in groups:
            for pol in JONES_ORDER:
                if cell.port(s, o, pol) is None:
                    raise ValueError(
                        f"{who}: no Floquet port reads order {o} in {pol} on "
                        f"{s!r} (basis='circular' needs both polarizations of "
                        f"every order). Add gfem.FloquetPort(name, {s!r}, "
                        f"order={o}, polarization={pol!r}) to the model."
                    )
            check_offsets(cell, s, o)
        rows = [(s, o, p) for s, o in groups for p in ("RCP", "LCP")]
    per = []
    for r in cell.results:
        total = 0.0
        for w, col in inc.columns_of(r.s.values):
            if basis == "linear":
                part = jnp.abs(col[:, f_idx]) ** 2
                keep = power_mask(cell, r, cell.floquet)
                if keep is not None:
                    part = jnp.where(keep, part, 0.0)
            else:
                parts = []
                for s, o in groups:
                    names = [str(cell.port(s, o, p)) for p in ("TM", "TE")]
                    b = jnp.stack([col[:, cell.s.ports.index(n)] for n in names], -1)
                    keep = power_mask(cell, r, names)
                    power = circular_power(b, keep, unitary(cell.h_out(s)))
                    parts.append(power)
                part = jnp.concatenate(parts, axis=-1)
            total = total + w * part
        per.append(total)
    return Efficiencies(
        frequency=cell.frequency,
        values=stack(cell, per),
        rows=tuple(rows),
        incidence=inc.incidence,
    )


def power_balance(
    result: DrivenResult | Sequence[DrivenResult],
    surface: str,
    *,
    polarization: str | tuple[complex, complex],
    model: Model,
    order: tuple[int, int] = (0, 0),
) -> PowerBalance:
    r"""The reflectance, transmittance, coupled power and absorptance of a cell.

    For the incidence of `efficiencies`: ``reflectance`` is the sum of every
    Floquet row on the incident surface, ``transmittance`` the sum over every
    other Floquet surface (0 on a one-face cell), ``coupled``
    :math:`\sum |S|^2` over the lumped and wave port rows (a lumped port
    without resistance carries no power), and

    .. math:: A = 1 - R - T - \mathrm{coupled}

    exactly. ``"unpolarized"`` averages the totals of TE and TM.

    A Floquet port that keeps its order (``allow_evanescent``) contributes
    :math:`|S|^2` only at the frequencies where its order propagates
    (:math:`\mathrm{Re}\,\gamma^2<0`) and 0 elsewhere, so a block of kept ports
    gives the balance of the plain block. The incident order must propagate at
    every grid frequency, and a kept port on an absorbing face, where
    :math:`|b|^2` is not a power, is refused (both name ``allow_evanescent``).

    The balance is complete only if every propagating order has ports: the
    power of an order without a port is missing from S and would count as
    absorbed. So at every frequency, at the Bloch wave vector recovered from
    the declared orders, every propagating (order, polarization) of every
    Floquet surface of the result must have a port; grazing orders are not
    required. `gfem.diffraction.floquet_ports` declares them all. Behind an
    absorbing half-space medium the absorptance counts the power absorbed
    between the cell's faces, the reference planes being the faces: every
    order the solve modelled needs a port (an evanescent order carries power
    across the face there), `gfem.diffraction.floquet_ports` declares them
    with ``options=``, and a port offset other than 0 is refused.

    Args:
        result: A `gfem.DrivenResult` of a model with Floquet ports, or a
            sequence of them (an angle sweep, stacked on a leading axis).
        surface: The Floquet surface the light enters through.
        polarization: As for `efficiencies`.
        model: The model the result was solved with.
        order: The incident order.

    Returns:
        A `PowerBalance`.

    Raises:
        TypeError: As for `efficiencies`.
        ValueError: As for `efficiencies`, a propagating (order,
            polarization) without a Floquet port (behind an absorbing medium,
            a modelled one), a nonzero or traced port offset on a surface
            behind an absorbing medium, a kept port (``allow_evanescent``) on
            an absorbing face, and an incident kept order that does not
            propagate at every frequency.
        NonDifferentiableError: ``polarization`` is traced; behind an
            absorbing medium or layers, the modelled orders follow a value
            traced by JAX (the wave vector, the frequency, the half-space
            medium or an exterior plane), so the result does not hold them.
            An incident kept order (``allow_evanescent``) on a wave vector
            traced by JAX, so that whether it propagates cannot be checked.

    Under `jax.jit` with traced diffraction orders (a traced wave vector, or a
    result passed in as an argument) or a traced half-space medium, the
    completeness check runs when the compiled function does, and an
    incomplete port set raises ``jaxlib.xla_extension.XlaRuntimeError``
    (``JaxRuntimeError``) with the same message.
    """
    return balance_of(
        "power_balance",
        result,
        surface,
        polarization=polarization,
        model=model,
        order=order,
    )


def _check_lossy_offsets(cell: Cell) -> None:
    r"""Refuse a nonzero or traced offset on a surface behind an absorbing medium.

    The offset multiplies a port's wave by :math:`e^{\gamma\ell}` with
    :math:`\mathrm{Re}\,\gamma>0`, which scales the power of the wave
    while the medium absorbs part of it between the plane and the face: the
    sum of :math:`|S|^2` no longer counts the power of the cell.
    """
    for name in cell.floquet:
        surface = cell.info[name].surface
        offset = cell.offsets.get(name, 0.0)
        if cell.face(surface).reference_may_absorb and (
            is_traced(offset) or offset != 0
        ):
            raise ValueError(
                f"{cell.who}: Floquet port {name!r} on {surface!r} is referred to a "
                "plane away from the face, in a medium that absorbs: the factor that "
                "moves the plane changes the wave's power while the medium absorbs "
                "part of it, so R + T + A would not add to 1. Solve with offset=0 on "
                "this surface, or read the S-parameters."
            )


def balance_of(
    who: str,
    result: Any,
    surface: str,
    *,
    polarization: Any,
    model: Model,
    order: Any = (0, 0),
    kept_rows: bool = True,
) -> PowerBalance:
    """`power_balance` whose messages name the calling function ``who``.

    With ``kept_rows=False`` a result with kept Floquet ports is refused.
    """
    cell = cell_of(result, model, who)
    if not kept_rows:
        refuse_kept(
            cell, "its rows do not carry power where the order does not propagate"
        )
    _check_kept_power(cell)
    order = check_order(order, who)
    inc = incidence_of(cell, surface, polarization, order)
    _check_lossy_offsets(cell)
    zero = check_complete(cell)
    from gfem._boundaries import LumpedPort

    # a lumped port without resistance has an undefined (NaN) S row: no power
    no_power = {
        p.name for p in model.ports if isinstance(p, LumpedPort) and p.rlc[0] is None
    }
    ports = cell.s.ports
    on = [
        i
        for i, n in enumerate(ports)
        if n in cell.info and cell.info[n].surface == surface
    ]
    off = [
        i
        for i, n in enumerate(ports)
        if n in cell.info and cell.info[n].surface != surface
    ]
    coupled_idx = [
        i for i, n in enumerate(ports) if n not in cell.info and n not in no_power
    ]
    per = []
    for r in cell.results:
        keep = power_mask(cell, r, ports)
        refl = trans = coup = 0.0
        for w, col in inc.columns_of(r.s.values):
            p = jnp.abs(col) ** 2
            if keep is not None:
                p = jnp.where(keep, p, 0.0)
            refl = refl + w * p[:, on].sum(axis=1)
            trans = trans + w * p[:, off].sum(axis=1)
            coup = coup + w * p[:, coupled_idx].sum(axis=1)
        per.append((refl, trans, coup, 1 - refl - trans - coup))
    refl, trans, coup, absn = (stack(cell, [p[k] for p in per]) for k in range(4))
    if zero is not None:  # the run-time check of traced orders
        refl, trans, coup, absn = (x + zero for x in (refl, trans, coup, absn))
    return PowerBalance(
        frequency=cell.frequency,
        reflectance=refl,
        transmittance=trans,
        coupled=coup,
        absorptance=absn,
        incidence=inc.incidence,
    )


# --- Jones, circular and Mueller views -------------------------------------------


def jones_block(s: Any, outgoing: Sequence[str], incident: Sequence[str]) -> jax.Array:
    """The ``(n_freq, 2, 2)`` block of S between two orders, (TM, TE) both ways.

    Reads the labels of ``s`` (``ports`` for the rows, ``excited`` for the
    columns) and the ``jax.numpy`` array ``s.values``, so it serves a solve's
    S and a cell response's `gfem.NetworkParameters` alike. ``outgoing`` and
    ``incident`` are the port names of the TM then the TE wave of an order.
    """
    rows = [s.ports.index(n) for n in outgoing]
    cols = [s.excited.index(n) for n in incident]
    return jnp.asarray(s.values)[:, rows][:, :, cols]


@dataclasses.dataclass(frozen=True, eq=False)
class Jones:
    r"""The Jones matrix between two diffraction orders, for every frequency.

    :math:`J_{ij} = S_{(p,i)\leftarrow(q,j)}`, :math:`i, j \in (\mathrm{TM},
    \mathrm{TE})`: rows the outgoing polarization, columns the incident one,
    no flip on reflection, in each order's own Floquet references (power-wave
    entries; the field ratio is :math:`J_{ij}\sqrt{Z_{\text{out},i} /
    Z_{\text{in},j}}`). At normal incidence it is the Jones matrix in the
    lab :math:`(\hat e_1, \hat e_2)` frame.

    ``values`` is the one stored representation; `circular` and `mueller` are
    views computed from it, so they differentiate like S.

    Attributes:
        values: ``(..., n_freq, 2, 2)`` complex, a leading axis for an angle
            sweep.
        frequency: ``(n_freq,)`` Hz.
        outgoing: ``(surface, order)`` the beam leaves through.
        incident: ``(surface, order)`` the beam enters through.
        direction: ``(h_out, h_in)``, the direction sign :math:`\pm1` of the
            outgoing and of the incident beam along :math:`\hat e_3`.

    Raises:
        ValueError: ``values`` is not ``(..., n_freq, 2, 2)``, ``direction``
            is not two signs, or ``frequency`` does not hold one value per
            frequency of ``values``.
    """

    values: jax.Array
    frequency: np.ndarray
    outgoing: tuple[str, tuple[int, int]]
    incident: tuple[str, tuple[int, int]]
    direction: tuple[int, int]

    def __post_init__(self) -> None:
        shape = tuple(np.shape(self.values))
        if len(shape) < 3 or shape[-2:] != (2, 2):
            raise ValueError(
                f"Jones: values must have shape (..., n_freq, 2, 2), got {shape}."
            )
        bad = ValueError(
            "Jones: direction must be two signs (h_out, h_in), each +1 or -1, "
            f"got {self.direction!r}."
        )
        try:
            signs = tuple(self.direction)
        except TypeError:
            raise bad from None
        if len(signs) != 2 or not all(
            isinstance(h, (int, np.integer))
            and not isinstance(h, (bool, np.bool_))
            and h in (1, -1)
            for h in signs
        ):
            raise bad
        frequency = np.atleast_1d(np.asarray(self.frequency, float))
        if frequency.ndim != 1 or len(frequency) != shape[-3]:
            raise ValueError(
                f"Jones: frequency must hold {shape[-3]} frequencies, one per "
                "entry of values' frequency axis, got "
                f"{len(np.atleast_1d(self.frequency))}."
            )
        object.__setattr__(self, "direction", (int(signs[0]), int(signs[1])))
        object.__setattr__(self, "frequency", frequency)
        object.__setattr__(
            self, "outgoing", (self.outgoing[0], tuple(self.outgoing[1]))
        )
        object.__setattr__(
            self, "incident", (self.incident[0], tuple(self.incident[1]))
        )

    @property
    def circular(self) -> jax.Array:
        r""":math:`U_{h_\text{out}}^\dagger J\,U_{h_\text{in}}` in (RCP, LCP).

        ``(..., n_freq, 2, 2)``: rows the outgoing, columns the incident
        handedness, right-handed (RCP) first, as seen looking into the beam
        (IEEE). The columns of a top-face incidence are
        :math:`(S_{:,\mathrm{TM}} + i S_{:,\mathrm{TE}})/\sqrt2` and
        :math:`(S_{:,\mathrm{TM}} - i S_{:,\mathrm{TE}})/\sqrt2`, the bottom
        face's the other way round.
        """
        h_out, h_in = self.direction
        u_out = jnp.asarray(np.conj(unitary(h_out)).T)
        return u_out @ jnp.asarray(self.values) @ jnp.asarray(unitary(h_in))

    @property
    def mueller(self) -> jax.Array:
        r"""The real :math:`4\times4` Mueller matrix of the Jones matrix.

        :math:`M = A (J_w \otimes J_w^*) A^{-1}`, ``(..., n_freq, 4, 4)``. The
        Stokes vector
        :math:`(S_0, S_1, S_2, S_3)` of a beam is :math:`A (b \otimes b^*)`
        on the components :math:`(b_\theta, b_\phi) = (h\,b_\mathrm{TM},
        b_\mathrm{TE})` in the beam's own :math:`(\hat\theta, \hat\phi)`
        frame (:math:`e^{+i\omega t}`, :math:`S_3 = |b_\mathrm{R}|^2 -
        |b_\mathrm{L}|^2`), and
        :math:`J_w = \mathrm{diag}(h_\text{out}, 1)\, J\,
        \mathrm{diag}(h_\text{in}, 1)`. :math:`M_{00}` is the efficiency
        for unpolarized light.
        """
        h_out, h_in = self.direction
        jw = (
            jnp.asarray([h_out, 1.0])[:, None]
            * jnp.asarray(self.values)
            * jnp.asarray([h_in, 1.0])[None, :]
        )
        kron = jnp.einsum("...ij,...kl->...ikjl", jw, jnp.conj(jw))
        kron = kron.reshape(*kron.shape[:-4], 4, 4)
        return jnp.real(jnp.asarray(_STOKES) @ kron @ jnp.asarray(_STOKES_INV))

    def __repr__(self) -> str:
        return (
            f"Jones({self.outgoing} <- {self.incident}, {len(self.frequency)} "
            "frequencies)"
        )


register_fields(Jones, ("values",))


def jones(
    result: DrivenResult | Sequence[DrivenResult],
    outgoing: str,
    incident: str,
    *,
    model: Model,
    order: tuple[int, int] = (0, 0),
    incident_order: tuple[int, int] = (0, 0),
) -> Jones:
    r"""The Jones matrix of a cell between two diffraction orders.

    The :math:`2\times2` block of S, in (TM, TE), from the wave of
    ``incident_order`` entering through the face ``incident`` to the wave of
    ``order`` leaving through the face ``outgoing`` (reflection is the
    incident face named twice, ``jones(result, "top", "top", ...)``), for
    every frequency. `Jones.circular` and `Jones.mueller` give the circular
    and the Stokes views.

    Both polarizations of each order need a Floquet port, and both incident
    columns must be excited. The block of an outgoing order that is
    evanescent at a frequency reads 0 there. A port that keeps its order
    (``allow_evanescent``) reads the pseudo-wave amplitude of the order
    (:math:`\sqrt{AY/2}/A`, the reciprocal reading): where the order does not
    propagate the block is that amplitude, not a power, and :math:`|J|^2` is not
    an efficiency (use `efficiencies` for powers). A sequence of results (an angle
    sweep) is stacked on a leading axis. Differentiable through S.

    Args:
        result: A `gfem.DrivenResult` of a model with Floquet ports, or a
            sequence of them.
        outgoing: The Floquet surface the outgoing beam leaves through.
        incident: The Floquet surface the incident beam enters through.
        model: The model the result was solved with.
        order: The outgoing order.
        incident_order: The incident order.

    Returns:
        A `Jones`.

    Raises:
        TypeError: ``result`` or ``model`` has the wrong type, an order is not
            two integers.
        ValueError: A surface without Floquet ports, a missing or unexcited
            Floquet port, an order's two ports at different offsets, a
            ``model`` that is not the solved one, an empty or inconsistent
            sequence.
    """
    who = "jones"
    cell = cell_of(result, model, who)
    order = check_order(order, who)
    incident_order = check_order(incident_order, who, "incident_order")
    check_surface(cell, outgoing)
    check_surface(cell, incident)
    why = " (a Jones matrix needs both polarizations of each order)"
    names: dict[str, list[str]] = {}
    for side, surface, o in (
        ("out", outgoing, order),
        ("in", incident, incident_order),
    ):
        names[side] = []
        for pol in JONES_ORDER:
            name = cell.port(surface, o, pol)
            if name is None:
                raise ValueError(
                    f"{who}: no Floquet port reads order {o} in {pol} on "
                    f"{surface!r}{why}. Add gfem.FloquetPort(name, {surface!r}, "
                    f"order={o}, polarization={pol!r}) to the model."
                )
            names[side].append(name)
    for name in names["in"]:
        if name not in cell.s.excited:
            d = cell.info[name]
            raise ValueError(
                f"{who}: Floquet port {name!r} (order {d.order}, {d.polarization} "
                f"on {d.surface!r}) was not excited, so S has no column for it. "
                f"Solve with Driven(..., excite=None) or add {name!r} to "
                "Driven.excite."
            )
    check_offsets(cell, outgoing, order)
    check_offsets(cell, incident, incident_order)
    values = stack(
        cell,
        [jones_block(r.s, names["out"], names["in"]) for r in cell.results],
    )
    return Jones(
        values=values,
        frequency=cell.frequency,
        outgoing=(outgoing, order),
        incident=(incident, incident_order),
        direction=(cell.h_out(outgoing), -cell.h_out(incident)),
    )
