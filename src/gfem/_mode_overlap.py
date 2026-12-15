"""The effect-free part of the overlaps of a port's modes: fields and columns.

`gfem.kerr` and `gfem.three_wave` integrate products of the modes that
`gfem.solve` found with `gfem.PortMode` over the port's cross-section. What
they share lives here: the elements behind the section, the DOF vectors of
the results, the checks that a model is the one the modes were solved on, the
mode at the quadrature points of the section and the cache of those points.
Each effect reads its own material values through a reader it passes in.
"""

from __future__ import annotations

import dataclasses
import math
import weakref
from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING, Any

import jax
import jax.numpy as jnp
import numpy as np
import scipy.constants
from jax.interpreters import partial_eval

from gfem._checks import host_values, is_traced
from gfem.errors import NonDifferentiableError
from gfem.results import PortModeResult

if TYPE_CHECKING:
    from gfem._engine.kerr_columns import Columns as _Columns
    from gfem._materials import Blend, PixelGeometry
    from gfem.model import Model


_NODES = (
    "{owner} reads the mode at fixed quadrature points while gfem differentiates "
    "the node coordinates: the derivative of an overlap on a moving section is "
    "not available in this version. Differentiate with respect to the materials, "
    "or wrap the node coordinates in jax.lax.stop_gradient."
)
_SOLVED_CONSTANT = (
    "{owner} differentiates the model's node coordinates, but the mode was solved "
    "where they were constants (outside the differentiated function, or on another "
    "model): its field carries no node derivative and the gradient would miss it. "
    "Solve the mode with gfem.solve on the model passed here, inside the function."
)
_SOLVED_TRACED = (
    "{owner}: the mode was solved with node coordinates traced by jax.grad, but "
    "the model passed here has constant ones: the overlap would miss the motion of "
    "its section. Pass the model the mode was solved on."
)


def _columns(space: Any, raised: int = 0) -> _Columns:
    """The quadrature columns of ``space`` (`gfem._engine.kerr_columns.columns`)."""
    from gfem._engine.kerr_columns import columns

    return columns(space, raised)


def _elements(model: Model, section: Any) -> tuple[np.ndarray, np.ndarray]:
    """The solve-domain element behind each section element, and its region tag."""
    mesh = model.mesh
    if len(section.normal) == 3:
        from gfem._engine.port_mode_sensitivity import owner_tetrahedra

        cells = owner_tetrahedra(model, section)
        return cells, np.asarray(mesh.tetrahedron_tags)[cells]
    cells = np.asarray(section.cells)
    return cells, np.asarray(mesh._topology.volume_tags)[cells]  # noqa: SLF001


def _per_element(value: Any, pos: np.ndarray) -> jax.Array:
    arr = jnp.asarray(value, dtype=jnp.float64)
    return jnp.broadcast_to(arr, pos.shape) if arr.ndim == 0 else arr[pos]


@dataclasses.dataclass(frozen=True, eq=False)
class _Waves:
    r"""The waves of the results: DOF vectors, frequencies, columns, materials.

    ``materials`` is what the caller's reader returned; it has ``keep``
    ``(n_el,)``, False on a perfectly matched layer's triangles.

    A line port's wave is a scalar: :math:`E_z` (Ez) or :math:`H_z` (Hz). When
    any wave is an Hz one, ``hz`` ``(n_wave,)`` marks them, ``gamma``
    ``(n_wave,)`` holds the waves' propagation constants (1/m) and ``electric``
    ``(n_wave, n_el, n_q)`` the factor :math:`i/(\omega\varepsilon_0
    \varepsilon_r)` of the Hz waves' electric field at the points (0 on an Ez
    wave); every wave's field is then three-component (:math:`E_z` of an Ez
    wave is ``(0, 0, u)``). Without an Hz wave all three are ``None`` and a line
    port's field keeps its one component.
    """

    port: str
    modes: tuple[int, ...]
    frequency: np.ndarray
    vectors: jax.Array
    section: Any
    columns: _Columns
    materials: Any
    moved: tuple[jax.Array, jax.Array] | None = None
    bend: Any = None
    hz: np.ndarray | None = None
    gamma: jax.Array | None = None
    electric: jax.Array | None = None

    def metric(self) -> jax.Array | None:
        r"""``(n_el, n_q)`` the bend's :math:`h = 1 + \xi/R` at the points, or ``None``.

        :math:`R` is the results' (traced when the solve is), :math:`\xi` the
        distance of the real point from the reference arc.
        """
        if self.bend is None:
            return None
        bend, cols = self.bend, self.columns
        # the section of a traced result carries no bend: the real point is
        # read from the plane coordinates, the arc from the result's bend
        points = cols.points
        assert points is not None  # noqa: S101 - a planar section's columns
        shape = points.shape[:2]
        real = self.section.to_global(np.reshape(points, (-1, 2)))
        xi = (jnp.asarray(real) - jnp.asarray(bend.at)) @ jnp.asarray(bend.outward)
        xi = xi.reshape(shape)
        return 1 + xi / self.bend.radius

    @property
    def weights(self) -> jax.Array:
        r"""``(n_el, n_q)`` quadrature weights, m² (m), zero on a layer.

        A bent section's carry the physical volume element, the factor :math:`h`.
        """
        w = jnp.asarray(self.columns.measure * self.materials.keep[:, None])
        if self.moved is not None:
            w = w * self.moved[1][:, None]
        h = self.metric()
        return w if h is None else w * h

    def row(self, k: Any) -> jax.Array:
        r"""``(n_el, n_q, n_c)`` the mode of wave ``k``, in the global frame.

        ``k`` is the wave's index, concrete or traced. An Hz wave's electric
        field is :math:`E = \frac{i}{\omega\varepsilon_0\varepsilon_r}
        (\gamma u\,\hat t + u'\,\hat n)` from its :math:`H_z = u` and the
        slope :math:`u'` along the line (:math:`\hat t\times\hat n = \hat z`,
        :math:`\hat n` into the domain), in the global frame without a
        :math:`z` component. Under moving nodes :math:`u'` is per moved
        length and the frame turns with the line (`_moved_line`).
        """
        vector = self.vectors[k]
        cols = self.columns
        e = jnp.einsum("eqck,ek->eqc", cols.weights, vector[cols.dofs])
        if self.hz is not None:
            return self._line_row(k, vector, e[..., 0])
        if self.moved is not None and len(self.section.normal) == 3:
            # covariant (Nedelec) transport of the tangential components; a
            # line's Ez value is H1 and stays
            e = jnp.einsum("eij,eqj->eqi", self.moved[0], e)
        if cols.normal_weights is None:
            return e
        e_n = jnp.einsum("eqk,ek->eq", cols.normal_weights, vector[cols.normal_dofs])
        h = self.metric()
        if h is not None:
            e_n = e_n / h  # the physical field, not the transformed one
        full = jnp.concatenate([e, e_n[..., None]], axis=-1)
        return full @ jnp.asarray(self.section.frame)

    def _line_row(self, k: Any, vector: jax.Array, u: jax.Array) -> jax.Array:
        """The three-component field of a line port's wave, Ez or Hz, from ``u``."""
        cols = self.columns
        assert self.hz is not None  # noqa: S101 - the caller's branch
        assert self.gamma is not None  # noqa: S101
        assert self.electric is not None  # noqa: S101
        assert cols.slopes is not None  # noqa: S101 - a line's columns
        # slopes are per local unit of length; the section's scale gives metres
        du = jnp.einsum("eqk,ek->eq", cols.slopes, vector[cols.dofs]) / (
            self.section.scale
        )
        frame = jnp.asarray(self.section.frame)
        if self.moved is not None:
            # the 1D covariant transport: a slope over a stretched segment
            # falls as its length grows; E is composed in the turned frame
            frame, stretch = self.moved
            du = du / stretch[:, None]
        t, n = frame[0], frame[1]
        factor = self.electric[k]
        in_plane = (factor * self.gamma[k] * u)[..., None] * t + (factor * du)[
            ..., None
        ] * n
        zero = jnp.zeros_like(u)
        hz = jnp.concatenate([in_plane, zero[..., None]], axis=-1)
        ez = jnp.stack([zero, zero, u], axis=-1)
        return jnp.where(jnp.asarray(self.hz)[k], hz, ez)

    def field(self) -> jax.Array:
        """``(n_wave, n_el, n_q, n_c)`` the mode at 1 W in the global frame."""
        return jax.lax.map(self.row, jnp.arange(len(self.vectors)))


def _field_of(r: Any) -> Any:
    """The mode field of a result: its ``e_field``, or an Hz line port's ``h_field``."""
    return r.e_field if r.e_field is not None else r.h_field


def _vector(field: Any) -> jax.Array:
    """The full DOF vector of each frequency, ``(n_freq, n_dof)``."""
    if field._vector is not None:  # noqa: SLF001
        return jnp.asarray(field._vector)  # noqa: SLF001
    _, basis, coords = field._data()  # noqa: SLF001
    return jnp.asarray(np.asarray(coords) @ np.asarray(basis).T)


def _same_section(a: Any, b: Any) -> bool:
    if len(a.normal) != len(b.normal):
        return False
    names = ("points", "triangles") if len(a.normal) == 3 else ("points", "segments")
    return all(np.array_equal(getattr(a, n), getattr(b, n)) for n in names)


def refuse_bend(owner: str, *modes: Any) -> None:
    """Raise `NotImplementedError` if any of ``modes`` is a bent port mode.

    For the effects whose overlaps carry no bend metric.
    """
    flat = [
        m
        for entry in modes
        for m in (entry if isinstance(entry, Sequence) else (entry,))
    ]
    if any(getattr(m, "bend", None) is not None for m in flat):
        raise NotImplementedError(
            f"{owner}: a bent port mode (gfem.Bend) is not supported: the "
            "bend-weighted overlaps of this effect are not available in this "
            "version. gfem.kerr_nonlinearity and gfem.kerr_coupling take it."
        )


def _same_bend(a: Any, b: Any) -> bool:
    """Whether two results were solved on the same bend (or both on none).

    Concrete bends compare by value (the bend's own equality). A bend with a
    traced radius or point compares leaf by leaf: a concrete leaf by value, a
    traced one by identity, since two traced values are known equal only when
    they are the same value of the transformation.
    """
    if a is None or b is None:
        return a is b
    if a == b:
        return True
    if a.outward != b.outward:
        return False
    return all(_same_leaf(getattr(a, n), getattr(b, n)) for n in ("radius", "_at"))


def _same_leaf(x: Any, y: Any) -> bool:
    """Whether two leaves of a bend are one value: by identity when traced."""
    if is_traced(x) or is_traced(y):
        return x is y
    return bool(np.array_equal(np.asarray(x, dtype=float), np.asarray(y, dtype=float)))


def _check_bends(owner: str, results: Sequence[Any]) -> None:
    """Raise if the results are not all of one guide (one bend, or none)."""
    if not all(_same_bend(r.bend, results[0].bend) for r in results):
        raise ValueError(
            f"{owner}: the waves are of different guides: a straight mode "
            "and a bent one, or two different bends, share no section "
            "metric. Solve every wave with the same gfem.Bend."
        )


def _waves(  # noqa: PLR0912
    model: Model,
    modes: Any,
    owner: str,
    read_materials: Callable[..., Any],
    cached_columns: Callable[[Model, Any, str, Any], _Columns] | None = None,
    *,
    shape: bool = False,
    with_columns: bool = False,
) -> _Waves:
    """Gather the waves of ``modes`` on one section.

    ``read_materials(model, section, frequency, port, owner)`` reads the
    material values of the section's elements the effect needs (and raises the
    effect's own refusals); ``cached_columns`` defaults to `_cached_columns`.
    With ``with_columns`` it also gets the section's columns as the keyword
    ``columns``, for a reader that samples a design at the quadrature points.

    With ``shape`` the node coordinates may be traced by `jax.grad`: the
    section, the columns and the materials are read at their values and the
    waves carry the map of each section triangle from there to the moved one
    (`_moved`), so the overlaps differentiate the moving cross-section. The
    materials are read by owner element, so a `gfem.MaterialField`'s values
    move with their elements, as the mode's own node derivative holds them.

    Raises:
        TypeError: An entry is not a `gfem.PortModeResult`, or has neither an
            electric field nor an Hz line port's magnetic one.
        NotImplementedError: A mode of a bent line port (`gfem.Bend` on a 2D
            model), whose overlaps carry no bend metric; an Hz line port beside
            a region that is anisotropic,
            a per-element law blend, or a conductive layer grid (the line mode's
            own refusals: its electric field reads ``model``'s permittivity).
        ValueError: The results are of different ports or discretizations, or
            the model is not the one they were solved on; an Hz wave was solved
            on another permittivity than ``model``'s.
        NonDifferentiableError: The node coordinates are traced without
            ``shape``, here or in a mode's solve; or the model's are traced
            and a mode's solve's were not, or the reverse.
        TypeError: With ``shape``, the node coordinates are traced by
            `jax.jit`.
    """
    from gfem.model import Model

    if not isinstance(model, Model):
        raise TypeError(f"{owner} needs a gfem.Model, got {type(model).__name__}.")
    results = [modes] if isinstance(modes, PortModeResult) else modes
    if isinstance(results, str) or not isinstance(results, Sequence) or not results:
        raise TypeError(
            f"{owner} needs a gfem.PortModeResult (from gfem.solve(model, "
            f"gfem.PortMode(...))) or a sequence of them, got {type(modes).__name__}."
        )
    for r in results:
        if not isinstance(r, PortModeResult):
            raise TypeError(
                f"{owner} needs gfem.PortModeResult entries, got {type(r).__name__}: "
                "solve the mode with gfem.solve(model, gfem.PortMode(...))."
            )
        if r.e_field is None and r.h_field is None:
            raise TypeError(
                f"{owner}: the result of wave port {r.port!r} carries no electric "
                "field (a driven result's port modes do not): solve "
                "gfem.solve(model, gfem.PortMode(...)) and pass that result."
            )
    for r in results:
        if r.bend is not None and len(_field_of(r).normal) == 2:
            raise NotImplementedError(
                f"{owner}: the mode of wave port {r.port!r} is a bent line port "
                "(gfem.Bend on a 2D model): the overlaps of a bent line carry no "
                "bend metric in this version. Solve the guide straight, or the "
                "3D section."
            )
    if any(r.bend is not None for r in results) and (
        is_traced(model.mesh.nodes) or any(_field_of(r)._traced_nodes for r in results)  # noqa: SLF001
    ):
        raise NonDifferentiableError(
            f"{owner}: the derivative of an overlap of a bent port mode with "
            "respect to the node coordinates is not available in this version "
            "(its metric reads the points); differentiate with respect to the "
            "bend's radius or the materials, or wrap the node coordinates in "
            "jax.lax.stop_gradient."
        )
    traced, refusal = _node_state(model, results, owner, shape=shape)
    host = _at_host_nodes(model, owner) if traced else model
    spaces = []
    for r in results:
        try:
            spaces.append(_field_of(r)._space)  # noqa: SLF001
        except NonDifferentiableError as err:
            raise NonDifferentiableError(_NODES.format(owner=owner)) from err
    first = spaces[0]
    for r, space in zip(results, spaces, strict=True):
        if (
            r.port != results[0].port
            or space.order != first.order
            or not _same_section(space.section, first.section)
        ):
            raise ValueError(
                f"{owner}: the waves must share one port, element order and "
                f"section geometry; got port {results[0].port!r} (order "
                f"{first.order}) and port {r.port!r} (order {space.order}). Solve "
                "them with the same SolverOptions on the same model."
            )
    _check_bends(owner, results)
    section = first.section
    frequency = np.concatenate(
        [np.atleast_1d(np.asarray(r.frequency, float)) for r in results]
    )
    counts = [len(np.atleast_1d(np.asarray(r.frequency))) for r in results]
    modes_of = tuple(
        int(r.mode) for r, n in zip(results, counts, strict=True) for _ in range(n)
    )
    vectors = jnp.concatenate([_vector(_field_of(r)) for r in results], axis=0)
    _check_model(host, section, results[0].port, owner)
    columns = (cached_columns or _cached_columns)(host, section, results[0].port, first)
    extra = {"columns": columns} if with_columns else {}
    materials = read_materials(
        host, section, frequency, results[0].port, owner, **extra
    )
    moved = None if host is model else _moved(model, section)
    if refusal is not None:  # after the line port's own refusal
        raise NonDifferentiableError(refusal)
    hz, gamma, electric = _hz_state(
        host, section, results, frequency, columns=columns, owner=owner
    )
    return _Waves(
        results[0].port,
        modes_of,
        frequency,
        vectors,
        section,
        columns,
        materials,
        moved,
        results[0].bend,
        hz,
        gamma,
        electric,
    )


def _layer_grid(
    material: Any,
) -> tuple[Blend, PixelGeometry, jax.Array] | None:
    """The blend, pixel geometry and pixels of a layer-grid design, or ``None``."""
    ends = getattr(material, "blend_ends", None)
    if ends is None or ends.pixels is None:
        return None
    return ends, ends.pixels, jnp.asarray(getattr(material, "blend"))  # noqa: B009


def _grid_density(
    grid: tuple[Blend, PixelGeometry, jax.Array], points: np.ndarray
) -> jax.Array:
    r"""The density :math:`\rho_q` of a layer-grid design at ``points`` ``(n, 2)``, m.

    The pixels are interpolated bilinearly with the index and weight pair the
    design's own sampling fixes, so :math:`\rho_q` is a gather of the pixels and
    differentiable in them.
    """
    from gfem.design import _bilinear  # lazy: gfem.design imports the materials

    _, geometry, pixels = grid
    index, weight = _bilinear(
        points,
        np.asarray(geometry.origin),
        geometry.pitch,
        geometry.shape,
        geometry.periodic,
    )
    return jnp.sum(jnp.asarray(weight) * pixels.reshape(-1)[index], axis=-1)


def _line_permittivity(
    model: Model,
    section: Any,
    frequency: np.ndarray,
    columns: _Columns,
    owner: str,
) -> jax.Array:
    r"""The complex :math:`\varepsilon_r` the line mode read, ``(n_f, n_el, n_q)``.

    Read from ``model`` in JAX at each of ``frequency`` (Hz), so a traced
    material leaf differentiates through :math:`1/\varepsilon_r`: a
    `gfem.Material`'s or `gfem.MaterialField`'s value with its loss tangent
    :math:`\varepsilon_r(1 - i\tan\delta)`, a law at the frequency, the
    conductivity as :math:`-i\sigma/(\omega\varepsilon_0)` (the line mode's
    :math:`e^{+i\omega t}`), and a layer grid at the points of ``columns``.

    Raises:
        NotImplementedError: An anisotropic region, a per-element law blend or
            a layer grid with a conductivity: what the Hz line mode refuses.
    """
    from gfem._dim2 import refuse_anisotropic
    from gfem._materials import MaterialField, _blend_permittivity
    from gfem._optical_shift import _complex_principal

    refuse_anisotropic(model)
    mesh = model.mesh
    cells, tags = _elements(model, section)
    names = mesh._region_names()  # noqa: SLF001
    f = np.asarray(frequency, float)
    out = jnp.zeros((len(f), len(cells), columns.measure.shape[1]), complex)
    for tag in np.unique(tags):
        region = names[int(tag)]
        material = model.materials[region]
        rows = np.flatnonzero(tags == tag)
        grid = _layer_grid(material)
        if grid is not None:
            ends = grid[0]
            if any(n == "conductivity" and (a or b) for n, a, b in ends.others):
                raise NotImplementedError(
                    f"{owner}: region {region!r} beside the port's line is a "
                    "layer-grid design with a conductivity, so its permittivity "
                    "depends on the frequency point by point, which an Hz line "
                    "port does not take. Give the region a gfem.Material."
                )
            assert columns.line_points is not None  # noqa: S101 - a line's columns
            at = columns.line_points[rows]
            rho = _grid_density(grid, at.reshape(-1, 2))
            eps = _blend_permittivity(ends, rho, f).reshape(len(f), *at.shape[:2])
        else:
            if (
                isinstance(material, MaterialField)
                and material.eps_r is None
                and material.blend_ends is not None
            ):
                raise NotImplementedError(
                    f"{owner}: region {region!r} beside the port's line is a "
                    "density blend with a permittivity-law end, so its "
                    "permittivity depends on the frequency element by element, "
                    "which an Hz line port does not take. Give the region a "
                    "gfem.Material."
                )
            pos = np.searchsorted(mesh.elements(region), cells[rows])
            per = jnp.stack([_complex_principal(material, pos, float(x)) for x in f])
            if per.ndim == 3:  # equal principal values of an isotropic region
                per = per[..., 0]
            eps = jnp.broadcast_to(per[..., None], (*per.shape, out.shape[2]))
        out = out.at[:, rows].set(eps)
    return out


def _hz_state(
    model: Model,
    section: Any,
    results: Sequence[Any],
    frequency: np.ndarray,
    *,
    columns: _Columns,
    owner: str,
) -> tuple[np.ndarray | None, jax.Array | None, jax.Array | None]:
    r"""``hz``, ``gamma`` and ``electric`` of `_Waves`, all ``None`` without an Hz wave.

    ``electric`` is :math:`i/(\omega\varepsilon_0\varepsilon_r)` of the Hz waves,
    with :math:`\varepsilon_r` from `_line_permittivity` at each wave's frequency,
    checked against the one the wave was solved on; zero on an Ez wave.
    """
    counts = [len(np.atleast_1d(r.frequency)) for r in results]
    per_wave = [r for r, n in zip(results, counts, strict=True) for _ in range(n)]
    hz = np.array([r.e_field is None for r in per_wave])
    if not hz.any():
        return None, None, None
    which = np.flatnonzero(hz)
    gamma = jnp.concatenate([jnp.atleast_1d(jnp.asarray(r.gamma)) for r in results])
    eps = _line_permittivity(model, section, frequency[which], columns, owner)
    for slot, k in enumerate(which.tolist()):
        _check_permittivity(
            model,
            per_wave[k],
            k,
            eps[slot],
            frequency=float(frequency[k]),
            owner=owner,
        )
    omega = jnp.asarray(2 * math.pi * frequency[which])
    factor = 1j / (omega * scipy.constants.epsilon_0)[:, None, None] / eps
    electric = jnp.zeros((len(per_wave), *eps.shape[1:]), complex)
    return hz, gamma, electric.at[which].set(factor)


#: Relative tolerance of the permittivity guard: the same numbers read by two
#: operation orders (measured 0), far below any change a user would make.
_PERMITTIVITY_RTOL = 1e-12


def _host_complex(value: jax.Array) -> np.ndarray:
    """``value`` as host complex numbers (`gfem._checks.host_values` of each part)."""
    message = "the permittivity is staged by jax.jit"
    return host_values(jnp.real(value), message) + 1j * host_values(
        jnp.imag(value), message
    )


def _solved_section(field: Any) -> Any:
    """The section of a wave's solve with its material values, or ``None``."""
    try:
        if field._real is None:  # noqa: SLF001
            return field._space.section  # noqa: SLF001
        return field._real().section  # noqa: SLF001
    except (TypeError, NonDifferentiableError):
        return None  # under jit, or a traced permeability: nothing to read


def _same_values(a: np.ndarray, b: np.ndarray) -> bool:
    scale = max(float(np.abs(b).max(initial=0.0)), 1e-300)
    return a.shape == b.shape and bool(
        np.all(np.abs(a - b) <= _PERMITTIVITY_RTOL * scale)
    )


def _check_permittivity(
    model: Model,
    result: Any,
    k: int,
    eps: jax.Array,
    *,
    frequency: float,
    owner: str,
) -> None:
    """Raise if Hz wave ``k`` was solved on another permittivity than ``model``'s.

    The wave's electric field reads ``model``'s permittivity ``eps``
    ``(n_el, n_q)``, the solve its own: they must be one. The solve's section
    gives its permittivity at the wave's frequency (a law at it, the
    conductivity as a term); a layer grid gives its pixels and its ends.
    Nothing is checked where the values are not readable: the solve's section
    under `jax.jit`, or a traced permeability.

    Raises:
        ValueError: The permittivity differs.
    """
    from gfem._materials import _blend_permittivity

    solved = _solved_section(_field_of(result))
    if solved is None or len(solved.eps) == 0:
        return
    omega = 2 * math.pi * frequency
    try:
        read = _host_complex(eps[:, 0])
        solve = solved.eps_at(frequency) - 1j * solved.sigma / (
            omega * scipy.constants.epsilon_0
        )
        on_grid = (
            np.zeros(len(solve), bool)
            if solved.grid_index is None
            else np.asarray(solved.grid_index) >= 0
        )
        same = _same_values(read[~on_grid], solve[~on_grid])
        for region, theirs in solved.grids:
            mine = _layer_grid(model.materials.get(region))
            ours = _layer_grid(theirs)
            assert ours is not None  # noqa: S101 - the section's grids are layer grids
            if mine is None:
                same = False
                continue
            ends = jnp.array([0.0, 1.0])
            at = np.array([frequency])
            same = (
                same
                and _same_values(_host_complex(mine[2]), _host_complex(ours[2]))
                and _same_values(
                    _host_complex(_blend_permittivity(mine[0], ends, at)),
                    _host_complex(_blend_permittivity(ours[0], ends, at)),
                )
            )
    except TypeError:  # staged by jax.jit: no value to compare
        return
    if not same:
        raise ValueError(
            f"{owner}: wave {k} (Hz) was solved on another permittivity than "
            f"`model`'s: its in-plane E reads `model`'s permittivity at "
            f"{frequency:.6g} Hz, which differs from the one the mode was solved "
            "on; solve it on `model`."
        )


def _node_state(
    model: Model, results: Sequence[Any], owner: str, *, shape: bool
) -> tuple[bool, str | None]:
    """Whether the model's node coordinates are traced, and a refusal to raise.

    Each solve records whether its node coordinates were traced. The concrete
    field of a solve outside the gradient holds no tracer to compare with the
    model's by identity, so tracedness, not the tracer, is the signal: the
    overlap's node derivative needs the mode's and the model's both traced, or
    neither.

    Raises:
        NonDifferentiableError: Without ``shape``, the model's or a solve's
            node coordinates are traced.
    """
    traced = is_traced(model.mesh.nodes)
    solved = [_field_of(r)._traced_nodes for r in results]  # noqa: SLF001
    if not shape and (traced or any(solved)):
        raise NonDifferentiableError(_NODES.format(owner=owner))
    if all(s == traced for s in solved):
        return traced, None
    return traced, (_SOLVED_CONSTANT if traced else _SOLVED_TRACED).format(owner=owner)


def _at_host_nodes(model: Model, owner: str) -> Model:
    """``model`` with its traced node coordinates replaced by their values."""
    from gfem.optomechanics import _host_nodes

    staged = partial_eval.DynamicJaxprTracer
    if any(isinstance(x, staged) for x in jax.tree.leaves(model.mesh.nodes)):
        raise TypeError(
            f"{owner}: the node coordinates are computed inside jax.jit, but the "
            "section's elements are read at their values. Differentiate with "
            "jax.grad outside jax.jit, or wrap the node coordinates in "
            "jax.lax.stop_gradient."
        )
    return model.replace(mesh=model.mesh.with_nodes(_host_nodes(model.mesh)))


def _moved(model: Model, section: Any) -> tuple[jax.Array, jax.Array]:
    r"""Each section triangle's map from its read shape to its moved one.

    The columns are built on the triangles at the node values the mode was
    read at, :math:`X_0`. With :math:`A_e = J_e(X) J_e(X_0)^{-1}`, the
    Jacobians of the straight triangles at the moved nodes :math:`X` and at
    :math:`X_0`, the physical tangential columns map as
    :math:`W_t(X) = A_e^{-\mathsf{T}} W_t(X_0)` (the covariant Piola
    transport, the DOFs held) and the weights as
    :math:`w_q(X) = w_q(X_0)\,|\det A_e|`; the normal component is
    :math:`H^1` and stays. The section's points are
    :math:`(X/s - o)F_2^\mathsf{T}` with the frame, origin and scale held, as
    `chain_to_nodes` holds them.

    A line port's segments stretch and its frame turns (`_moved_line`).

    Returns:
        ``(n_el, 2, 2)`` the matrices :math:`A_e^{-\mathsf{T}}` and ``(n_el,)``
        the :math:`|\det A_e|`; for a line, the turned frame ``(2, 2)`` and
        the stretch ``(n_seg,)``.
    """
    if len(section.normal) != 3:
        return _moved_line(model, section)
    used = np.unique(np.asarray(model.mesh.triangles)[section.faces])
    frame = jnp.asarray(section.frame[:2])
    points = (jnp.asarray(model.mesh.nodes)[used] / section.scale - section.origin) @ (
        frame.T
    )
    triangles = np.asarray(section.triangles)

    def jacobian(p: Any) -> Any:
        a = p[triangles]
        return jnp.stack([a[:, 1] - a[:, 0], a[:, 2] - a[:, 0]], axis=-1)

    read = np.linalg.inv(np.asarray(jacobian(np.asarray(section.points))))
    a = jacobian(points) @ read
    return jnp.swapaxes(jnp.linalg.inv(a), -1, -2), jnp.abs(jnp.linalg.det(a))


def _moved_line(model: Model, section: Any) -> tuple[jax.Array, jax.Array]:
    r"""A line section's turned frame and each segment's stretch to its moved length.

    The segment's coordinates are :math:`t_k = (X_k/s - o)\cdot\hat t` with
    the frame :math:`\hat t`, origin :math:`o` and scale :math:`s` held, as
    `gfem._engine.line_mode_shape.line_chain_to_nodes` holds them, so
    :math:`a_e = |t_b - t_a| / L_e(X_0)` with :math:`L_e(X_0)` the length the
    columns were read at. The quadrature weights go as :math:`a_e` and the
    slopes along the line as :math:`1/a_e`; the :math:`H^1` values of the mode
    at the points stay (the DOFs are held).

    The frame turns with the line: `gfem._line_section.line_section` fits the
    tangent to the nodes (the leading singular vector about their mean), whose
    first variation under a motion :math:`\delta X_k` is a turn by

    .. math::

        \theta = \frac{\sum_k t_k\,\delta n_k}{\sum_k t_k^2},\qquad
        \delta n_k = \frac{\delta X_k}{s}\cdot\hat n,

    towards :math:`\hat n`, with :math:`t_k` taken from the nodes' mean. The
    returned frame is :math:`(\hat t, \hat n)` rotated by :math:`\theta`,
    where :math:`\delta X = X - \operatorname{sg}(X)` (:math:`\operatorname{sg}`
    the stop-gradient) is zero in value: the frame is the held one and carries
    the turn's derivative. An in-plane
    field composed in it follows a rotation of the line; a stretch along the
    line ignores it, since it moves the nodes along :math:`\hat t` alone.

    Returns:
        The frame ``(2, 2)`` (rows :math:`\hat t`, :math:`\hat n`) and the
        stretches ``(n_seg,)``.
    """
    used = np.unique(np.asarray(model.mesh.surface_elements)[section.faces])
    held = np.asarray(section.frame)
    nodes = jnp.asarray(model.mesh.nodes)[used] / section.scale
    t = (nodes - section.origin) @ jnp.asarray(held[0])
    segments = np.asarray(section.segments)
    read = np.abs(np.diff(np.asarray(section.points)[segments], axis=1))[:, 0]
    stretch = jnp.abs(t[segments[:, 1]] - t[segments[:, 0]]) / read
    # the section's points are the nodes' coordinates from their mean
    along = np.asarray(section.points, float)
    normal = (nodes - jax.lax.stop_gradient(nodes)) @ jnp.asarray(held[1])
    theta = jnp.sum(along * normal) / float(np.sum(along**2))
    c, s = jnp.cos(theta), jnp.sin(theta)
    frame = jnp.stack([c * held[0] + s * held[1], c * held[1] - s * held[0]])
    return frame, stretch


def _check_model(model: Model, section: Any, port: str, owner: str) -> None:
    """Refuse a model whose port is not the section the mode was solved on.

    The section is rebuilt from the model's mesh and port; a mode of another
    mesh (or of moved nodes) would be read at the wrong elements.
    """
    from gfem._line_section import line_section
    from gfem._port_section import port_geometry

    planar = len(section.normal) == 3
    try:
        if planar:
            other = port_geometry(model, section.port)
        else:
            other = line_section(model, section.port, geometry=True)
        same = (
            other.scale == section.scale
            and _same_section(other, section)
            and (
                not planar
                or np.array_equal(np.asarray(other.faces), np.asarray(section.faces))
            )
        )
    except (ValueError, KeyError, IndexError, AttributeError):
        same = False
    if not same:
        raise ValueError(
            f"{owner}: the model is not the one wave port {port!r}'s mode was "
            "solved on: its mesh gives another cross-section."
        )


#: Columns of the sections already read, per mesh topology then ``(port, order)``,
#: with the section they were built on: a traced result rebuilds its space at
#: every call, and the columns cost a few NGSolve assemblies.
_COLUMNS: weakref.WeakKeyDictionary[Any, dict[tuple, tuple[Any, _Columns]]] = (
    weakref.WeakKeyDictionary()
)


def _cached_columns(
    model: Model,
    section: Any,
    port: str,
    space: Any,
    *,
    store: Any = None,
    build: Callable[..., _Columns] | None = None,
) -> _Columns:
    """The columns of ``space``, from the cache ``store`` or built by ``build``."""
    store = (_COLUMNS if store is None else store).setdefault(
        model.mesh._topology,  # noqa: SLF001
        {},
    )
    key = (port, space.order)
    hit = store.get(key)
    if (
        hit is not None
        and hit[0].scale == section.scale
        and _same_section(hit[0], section)
    ):
        return hit[1]
    columns = (build or _columns)(space)
    store[key] = (section, columns)
    return columns
