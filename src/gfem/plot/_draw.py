"""The drawing functions of `gfem.plot`: fields, arrows and spectra on axes."""

from __future__ import annotations

import dataclasses
import math
import weakref
from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING, Any, Literal, overload

import numpy as np
from matplotlib import ticker
from matplotlib.colors import LogNorm
from scipy.constants import c as speed_of_light

import gfem
from gfem._field import Field
from gfem.plot._colormaps import ramp_name
from gfem.plot._rules import KIND_RULES, limits, phase_map

if TYPE_CHECKING:
    from matplotlib.axes import Axes
    from matplotlib.collections import TriMesh
    from matplotlib.image import AxesImage
    from matplotlib.lines import Line2D
    from matplotlib.quiver import Quiver

__all__ = ["arrows", "field", "spectrum"]

ARROWS = 24  # arrows along the longer side of a plane
ARROW_LENGTH = 1.6  # the longest possible arrow, in strides
PI_TICKS = [-math.pi, -math.pi / 2, 0.0, math.pi / 2, math.pi]
PI_LABELS = ["$-\\pi$", "$-\\pi/2$", "0", "$\\pi/2$", "$\\pi$"]
# Tick scales: (divisor of SI data, unit name), ascending.
LENGTH_SCALES = [(1e-9, "nm"), (1e-6, "µm"), (1e-3, "mm"), (1.0, "m")]
FREQUENCY_SCALES = [
    (1.0, "Hz"),
    (1e3, "kHz"),
    (1e6, "MHz"),
    (1e9, "GHz"),
    (1e12, "THz"),
]


@dataclasses.dataclass
class Drawn:
    """What `loop` needs of an artist: its kind, its complex data and its update."""

    kind: str
    complex: bool
    phase: float
    # Sets an artist to the real data at a phase (rad); None when it is static.
    # It takes the artist, so the registry value holds no reference to its key.
    update: Callable[[Any, float], None] | None
    # The colour-limit rule of a drawn field (`gfem.plot._rules.limits`), which the
    # docs' figure tool records beside what the artist drew; None for arrows.
    limits: dict[str, Any] | None = None


# Artist -> Drawn. Kept here, not as an attribute of the matplotlib objects.
REGISTRY: weakref.WeakKeyDictionary[Any, Drawn] = weakref.WeakKeyDictionary()


def _axes(ax: Axes | None) -> Axes:
    if ax is not None:
        return ax
    # Imported here only: importing gfem.plot must not pick a backend.
    import matplotlib.pyplot as plt

    return plt.gca()


def _need_sample(sample: Any, name: str) -> None:
    if isinstance(sample, gfem.FieldSample):
        return
    if isinstance(sample, (Field, gfem.RecoveredField)):
        msg = (
            f"gfem.plot.{name} draws a FieldSample; sample the field first: "
            "gfem.sample(field, x=..., y=..., z=...)"
        )
    elif name == "field":
        msg = (
            "gfem.plot.field draws a FieldSample, a Field or a RecoveredField, "
            f"not {type(sample).__name__}"
        )
    else:
        msg = f"gfem.plot.{name} draws a FieldSample, not {type(sample).__name__}"
    raise TypeError(msg)


def _turn(values: np.ndarray, phase: float) -> np.ndarray:
    r"""$\mathrm{Re}(F e^{i\phi})$ of complex values, the values of real ones."""
    if np.iscomplexobj(values):
        return np.real(values * np.exp(1j * phase))
    return values


def _infer_kind(is_complex: bool, quantity: str, unit: str) -> str:
    """The quantity kind of a field (see `field`), shared with the 3D scenes."""
    if is_complex:
        return "signed"
    if quantity.startswith("|"):
        return "magnitude"
    if unit == "K":
        return "temperature"
    return "signed"


def _kind_of(sample: gfem.FieldSample) -> str:
    return _infer_kind(
        bool(np.iscomplexobj(sample.values)), sample.quantity, sample.unit
    )


def _label_of(quantity: str, unit: str, is_complex: bool, kind: str) -> str:
    """The colour bar label of a field: its quantity and unit under ``kind``."""
    unit = unit or "dimensionless"
    if kind == "phase":
        return f"arg {quantity} (rad)"
    if kind in ("magnitude", "sensitivity") and not quantity.startswith("|"):
        quantity = f"|{quantity}|"
    elif kind == "signed" and is_complex:
        quantity = f"Re {quantity}"
    return f"{quantity} ({unit})"


def _label(sample: gfem.FieldSample, kind: str) -> str:
    return _label_of(
        sample.quantity, sample.unit, bool(np.iscomplexobj(sample.values)), kind
    )


def _log_label(label: str) -> str:
    """``label`` with ", log scale" inside its unit parentheses."""
    return label.rstrip()[:-1] + ", log scale)"


def _scale_of(peak: float, scales: list[tuple[float, str]]) -> tuple[float, str]:
    """The largest scale not above ``peak``, the smallest if ``peak`` is below all."""
    chosen = scales[0]
    for scale in scales:
        if scale[0] <= peak:
            chosen = scale
    return chosen


def _scaled_axis(
    axis: Any, name: str, peak: float, scales: list[tuple[float, str]]
) -> None:
    """Show SI data on ``axis`` in a readable unit: ticks and an empty label only."""
    divisor, unit = _scale_of(peak, scales)
    # ``+ 0.0`` turns a negative zero into 0, which would print as "-0".
    axis.set_major_formatter(
        ticker.FuncFormatter(lambda value, _: f"{value / divisor + 0.0:.6g}")
    )
    if not axis.get_label().get_text():
        axis.set_label_text(f"{name} ({unit})")


def _length_axes(ax: Axes, sample: gfem.FieldSample) -> None:
    """Show the length axes of ``sample`` in one unit, the one its largest asks for.

    The two axes of a plane share one SI prefix, so that an equal-aspect map is not
    read as micrometres across and nanometres up.
    """
    axes = {"x": ax.xaxis, "y": ax.yaxis}
    if len(sample.dims) == 2:
        pairs = [(axes["x"], sample.dims[1]), (axes["y"], sample.dims[0])]
    else:
        pairs = [(axes["x"], sample.dims[0])]
    peak = max(float(np.max(np.abs(getattr(sample, name)))) for _, name in pairs)
    for axis, name in pairs:
        _scaled_axis(axis, name, peak, LENGTH_SCALES)


def _shown(values: np.ndarray, kind: str, phase: float) -> np.ndarray:
    if kind == "signed":
        return _turn(values, phase)
    if kind == "phase":
        return phase_map(values)
    if kind in ("magnitude", "sensitivity"):
        return np.abs(values)
    return values


def _check_kind(kind: str | None, inferred: str, is_complex: bool, phase: float) -> str:
    """The kind to draw, refusing a kind or ``phase`` the data cannot take."""
    kind = inferred if kind is None else kind
    if kind not in KIND_RULES:
        msg = f"unknown kind {kind!r}; choose one of {tuple(KIND_RULES)}"
        raise ValueError(msg)
    if kind == "phase" and not is_complex:
        msg = "a phase needs a complex sample"
        raise ValueError(msg)
    if phase != 0.0:
        if not is_complex:
            msg = "a real sample has no phase: it is static or time-averaged"
            raise ValueError(msg)
        if kind != "signed":
            msg = (
                "phase= sets the instant of a signed field; "
                f"a {kind} map does not depend on it"
            )
            raise ValueError(msg)
    return kind


def _check_field(
    sample: Any, kind: str | None, log: bool, phase: float
) -> tuple[str, dict[str, Any]]:
    _need_sample(sample, "field")
    if sample.values.ndim > len(sample.dims):
        msg = (
            "gfem.plot.field draws a scalar; sample one component "
            "(component='x', 'y', 'z' or 'magnitude'), or draw the in-plane "
            "vectors with gfem.plot.arrows"
        )
        raise ValueError(msg)
    kind = _check_kind(
        kind, _kind_of(sample), bool(np.iscomplexobj(sample.values)), phase
    )
    if not np.isfinite(sample.values).any():
        msg = (
            "nothing to draw: no sample point lies where the field is defined (all NaN)"
        )
        raise ValueError(msg)
    return kind, limits(sample.values, kind, log=log)


@overload
def field(sample: gfem.FieldSample, **kwargs: Any) -> AxesImage | Line2D: ...
@overload
def field(sample: Field | gfem.RecoveredField, **kwargs: Any) -> TriMesh: ...
def field(
    sample: gfem.FieldSample | Field | gfem.RecoveredField,
    *,
    ax: Axes | None = None,
    kind: Literal["signed", "magnitude", "phase", "temperature", "sensitivity"]
    | None = None,
    log: bool = False,
    phase: float = 0.0,
    colorbar: bool = True,
    component: Literal["x", "y", "magnitude"] | None = None,
    regions: str | Sequence[str] | None = None,
    subdivisions: int | None = None,
    **kwargs: Any,
) -> AxesImage | Line2D | TriMesh:
    r"""Draw a scalar map: a `gfem.FieldSample` or a field of a 2D mesh on its mesh.

    A sample is drawn as an image on a plane, a curve on a line. A `gfem.Field` or
    `gfem.RecoveredField` of a 2D mesh is drawn on its mesh: each triangle is cut
    into :math:`n^2` sub-triangles on the lattice :math:`(i, j)/n`, the field is
    evaluated exactly at the lattice points of each element, and the colours are
    interpolated linearly inside each sub-triangle (Gouraud shading). Elements
    share no vertex, so a jump between two elements (the normal field at a
    material interface) is drawn sharp, and a recovered field is smooth inside a
    region and jumps between regions. The axes get an equal aspect.

    The quantity kind is inferred from the data unless ``kind`` is given:

    - complex values: ``"signed"``, drawn as
      :math:`\mathrm{Re}(F e^{i\phi})` with limits
      :math:`\pm\max|F|` (the modulus, so that a static map and its loop share
      one scale);
    - real values whose quantity starts with ``"|"``: ``"magnitude"``, from 0
      to :math:`\max|F|`;
    - real values in kelvin: ``"temperature"``, the data range;
    - any other real values: ``"signed"``, :math:`\pm\max|F|`.

    ``"phase"`` (:math:`\arg F`, complex values) and ``"sensitivity"`` (like a
    magnitude) are never inferred. Colours come from the ``gfem_<kind>`` ramps,
    their ``_dark`` siblings when the text colour of the active style is light:
    draw inside the style context that made the figure. Coordinates stay in
    metres; only the tick labels are scaled (nm, µm, mm, m), and an empty axis
    label is filled in. A field of a 3D mesh is not drawn here: sample a plane
    with `gfem.sample`, or draw its surface or a cut with `gfem.plot.field3d`.
    Only ``ax``'s artist, colour bar, empty labels, tick formatters, aspect and
    grid are touched; ``rcParams`` never.

    Args:
        sample: A scalar sample (one component, or a scalar field), or a
            `gfem.Field` or `gfem.RecoveredField` of a 2D mesh.
        ax: The axes; ``None`` is ``matplotlib.pyplot.gca()``.
        kind: The quantity kind, ``None`` to infer it.
        log: A logarithmic scale for a magnitude or sensitivity, from three
            decades below the maximum; refused when the data do not span them.
        phase: The instant :math:`\phi = \omega t` (rad, under
            :math:`e^{+i\omega t}`) of a signed complex field.
        colorbar: Draw a colour bar on a plane or a mesh (no effect on a line,
            whose y label carries the quantity).
        component: For a vector field on its mesh: ``"x"``, ``"y"`` or
            ``"magnitude"`` (the in-plane :math:`z` component is zero). Required
            for a vector field, refused for a scalar one and for a sample (which
            has already chosen its component).
        regions: For a field on its mesh: the region name or names to draw, among
            the field's support; ``None`` is the whole support. Refused for a
            sample.
        subdivisions: For a field on its mesh: the number :math:`n` of cuts of
            each element edge, an int :math:`\ge 1`; ``None`` is
            :math:`2\max(p, 1)` for a field of order :math:`p` (at least 2 on a
            curved mesh). Refused for a sample.
        **kwargs: Passed to ``imshow`` (plane), ``plot`` (line) or ``tripcolor``
            (mesh), overriding gfem's defaults (``cmap``, ``vmin``, ``vmax``,
            ``norm``, ``interpolation``, ``color``...); ``shading`` is refused on
            a mesh. ``interpolation="bilinear"`` smooths a plane's picture only,
            and it rounds off the jumps a field has at an interface between two
            materials; the default stays ``"nearest"``, which shows the solved
            field as it is. To smooth the field itself and keep those jumps,
            draw `Field.recovered`.

    Returns:
        The `matplotlib.image.AxesImage` of a plane (its colour bar is
        ``image.colorbar``), the `matplotlib.lines.Line2D` of a line, the
        `matplotlib.collections.TriMesh` of a field on its mesh.

    Raises:
        TypeError: ``sample`` is neither a `gfem.FieldSample` nor a field, or a
            field of a 3D mesh or traced by JAX.
        gfem.DistributedUnsupportedError: A field that is one rank's piece.
        gfem.RegionNotFoundError: A name in ``regions`` is not a region of the mesh.
        ValueError: A vector sample, a vector field without ``component`` (or a
            scalar one with it, or ``"z"``), ``component``, ``regions`` or
            ``subdivisions`` with a sample, a region outside the support,
            ``subdivisions`` not an int :math:`\ge 1`, ``shading=`` on a mesh,
            an unknown or unsuitable ``kind``, a ``phase`` the data or kind
            cannot take, nothing to draw, or a ``log`` scale the data do not
            span.
    """
    if isinstance(sample, (Field, gfem.RecoveredField)):
        from gfem.plot._mesh import mesh_field

        return mesh_field(
            sample,
            ax=ax,
            kind=kind,
            log=log,
            phase=phase,
            colorbar=colorbar,
            component=component,
            regions=regions,
            subdivisions=subdivisions,
            kwargs=kwargs,
        )
    if any(v is not None for v in (component, regions, subdivisions)):
        _need_sample(sample, "field")
        msg = (
            "component, regions and subdivisions are for a field on its mesh; a "
            "FieldSample already chose its component and points"
        )
        raise ValueError(msg)
    drawn_kind, found = _check_field(sample, kind, log, phase)
    ax = _axes(ax)
    label = _label(sample, drawn_kind)
    if found["norm"] == "log":
        label = _log_label(label)
    values = sample.values
    shown = _shown(values, drawn_kind, phase)
    if found["norm"] == "log":
        shown = np.maximum(shown, found["vmin"])  # below the span: the floor colour
    drawn = Drawn(drawn_kind, bool(np.iscomplexobj(values)), phase, None, found)
    if len(sample.dims) == 2:
        artist = _image(
            ax,
            sample,
            drawn_kind,
            found,
            shown,
            label=label,
            colorbar=colorbar,
            kwargs=kwargs,
        )
        image = True
    else:
        artist = _curve(
            ax, sample, drawn_kind, found, shown, label=label, kwargs=kwargs
        )
        image = False
    if drawn_kind == "signed" and drawn.complex:

        def update(artist: Any, angle: float) -> None:
            data = _turn(values, angle)
            artist.set_data(data) if image else artist.set_ydata(data)

        drawn.update = update
    REGISTRY[artist] = drawn
    return artist


def _scale_options(found: dict[str, Any], kwargs: dict[str, Any]) -> dict[str, Any]:
    """The colour scale of a map: limits or a log norm, unless ``norm`` is given.

    A caller's ``vmin`` / ``vmax`` bound a log scale (and are taken out of
    ``kwargs``); the rule's fill the rest.
    """
    if "norm" in kwargs:
        return {}
    if found["norm"] == "log":
        return {
            "norm": LogNorm(
                kwargs.pop("vmin", found["vmin"]), kwargs.pop("vmax", found["vmax"])
            )
        }
    return {"vmin": found["vmin"], "vmax": found["vmax"]}


def _image(
    ax: Axes,
    sample: gfem.FieldSample,
    kind: str,
    found: dict[str, Any],
    shown: np.ndarray,
    *,
    label: str,
    colorbar: bool,
    kwargs: dict[str, Any],
) -> AxesImage:
    options: dict[str, Any] = {
        "cmap": ramp_name(kind),
        "origin": "lower",
        "extent": sample.extent,
        "interpolation": "nearest",
        **_scale_options(found, kwargs),
        **kwargs,
    }
    image = ax.imshow(shown, **options)
    ax.grid(visible=False)  # a grid over an image hides the data
    _length_axes(ax, sample)
    if colorbar:
        bar = ax.figure.colorbar(image, ax=ax, label=label)
        if kind == "phase":
            bar.set_ticks(PI_TICKS)
            bar.set_ticklabels(PI_LABELS)
    return image


def _curve(
    ax: Axes,
    sample: gfem.FieldSample,
    kind: str,
    found: dict[str, Any],
    shown: np.ndarray,
    *,
    label: str,
    kwargs: dict[str, Any],
) -> Line2D:
    (line,) = ax.plot(getattr(sample, sample.dims[0]), shown, **kwargs)
    _length_axes(ax, sample)
    if not ax.get_ylabel():
        ax.set_ylabel(label)
    if found["norm"] == "log":
        ax.set_yscale("log")
        ax.set_ylim(found["vmin"], found["vmax"])
    elif kind == "signed":
        ax.set_ylim(-1.05 * found["vmax"], 1.05 * found["vmax"])
    elif kind == "phase":
        ax.set_yticks(PI_TICKS, PI_LABELS)
    return line


def arrows(
    sample: gfem.FieldSample,
    *,
    ax: Axes | None = None,
    phase: float = 0.0,
    **kwargs: Any,
) -> Quiver:
    r"""Draw the in-plane vectors of a vector `gfem.FieldSample` on a plane.

    The two in-plane components of :math:`\mathrm{Re}(\mathbf{F} e^{i\phi})`
    (the real vector for a real sample), one arrow every
    :math:`\lceil \max(n_u, n_v) / 24 \rceil` samples. The out-of-plane
    component is not shown. The scale is fixed over a period: the longest
    possible arrow, :math:`\max\sqrt{|F_u|^2 + |F_v|^2}` (NaN ignored), spans
    1.6 strides (the smaller of the two grid pitches), so no frame of a loop
    overshoots. Arrows are drawn in the text colour of the active style.

    Args:
        sample: A plane sample with vector values, from `gfem.sample` with two
            coordinate arrays and no ``component``.
        ax: The axes; ``None`` is ``matplotlib.pyplot.gca()``.
        phase: The instant :math:`\phi = \omega t` (rad) of a complex sample.
        **kwargs: Passed to ``quiver``, overriding gfem's defaults (``color``,
            ``width``, ``pivot``...).

    Returns:
        The `matplotlib.quiver.Quiver`.

    Raises:
        TypeError: ``sample`` is not a `gfem.FieldSample`.
        ValueError: Not a vector on a plane, ``phase`` on a real sample,
            nothing to draw.
    """
    _need_sample(sample, "arrows")
    values = sample.values
    if len(sample.dims) != 2 or values.ndim != 3:
        msg = (
            "gfem.plot.arrows draws a vector field on a plane; sample it with "
            "two coordinate arrays and no component="
        )
        raise ValueError(msg)
    is_complex = bool(np.iscomplexobj(values))
    if phase != 0.0 and not is_complex:
        msg = "a real sample has no phase: it is static or time-averaged"
        raise ValueError(msg)
    v_axis, u_axis = sample.dims
    xs, ys = getattr(sample, u_axis), getattr(sample, v_axis)
    stride = max(1, math.ceil(max(len(xs), len(ys)) / ARROWS))
    part = (slice(None, None, stride), slice(None, None, stride))
    fu = values[..., "xyz".index(u_axis)][part]
    fv = values[..., "xyz".index(v_axis)][part]
    if not (np.isfinite(fu) & np.isfinite(fv)).any():
        msg = (
            "nothing to draw: no sample point lies where the field is defined (all NaN)"
        )
        raise ValueError(msg)
    longest = float(np.nanmax(np.hypot(np.abs(fu), np.abs(fv))))
    if longest == 0.0:
        msg = "nothing to draw: every arrow is zero"
        raise ValueError(msg)
    ax = _axes(ax)
    import matplotlib as mpl

    pitch = stride * min(
        float(np.abs(np.diff(xs)).mean()), float(np.abs(np.diff(ys)).mean())
    )
    grid_x, grid_y = np.meshgrid(xs[::stride], ys[::stride])
    options: dict[str, Any] = {
        "angles": "xy",
        "scale_units": "xy",
        "scale": longest / (ARROW_LENGTH * pitch),
        "pivot": "mid",
        "width": 0.004,
        "color": mpl.rcParams["text.color"],
        **kwargs,
    }
    quiver = ax.quiver(grid_x, grid_y, _turn(fu, phase), _turn(fv, phase), **options)
    _length_axes(ax, sample)

    def update(artist: Any, angle: float) -> None:
        artist.set_UVC(_turn(fu, angle), _turn(fv, angle))

    REGISTRY[quiver] = Drawn(
        "signed", is_complex, phase, update if is_complex else None
    )
    return quiver


def spectrum(
    network: gfem.NetworkParameters,
    *pairs: tuple[str, str],
    ax: Axes | None = None,
    db: bool = True,
    wavelength: bool = False,
    **kwargs: Any,
) -> list[Line2D]:
    r"""Plot scattering parameters over frequency or vacuum wavelength.

    Args:
        network: The `gfem.NetworkParameters`.
        *pairs: ``(to, source)`` tuples, the key order of ``network[to, source]``.
            None means every ``source`` in ``network.excited`` (outer loop) and
            every ``to`` in ``network.ports`` (inner loop).
        ax: The axes; ``None`` is ``matplotlib.pyplot.gca()``.
        db: :math:`20\log_{10}|S|` (``"|S| (dB)"``), else :math:`|S|^2`.
        wavelength: Plot against :math:`\lambda = c/f`, with :math:`c` the
            speed of light in vacuum, instead of the frequency.
        **kwargs: Passed to ``plot``, overriding gfem's defaults (``label``...).

    Returns:
        One `matplotlib.lines.Line2D` per pair, labelled ``"source → to"``; a
        legend is drawn when there are several.

    Raises:
        TypeError: A pair is not a ``(to, source)`` tuple of strings.
        KeyError: A port name that `gfem.NetworkParameters` does not know (nothing
            is drawn).
        ValueError: Fewer than two frequencies.
    """
    if not pairs:
        pairs = tuple((to, src) for src in network.excited for to in network.ports)
    for pair in pairs:
        if not (
            isinstance(pair, (tuple, list))
            and len(pair) == 2
            and all(isinstance(name, str) for name in pair)
        ):
            msg = "each pair is (to, source), e.g. ('o2', 'o1')"
            raise TypeError(msg)
    # Every pair is read before anything is drawn, so a bad name leaves no artist.
    curves = []
    for to, source in pairs:
        if db:
            data = np.asarray(network.db(to, source), float)
        else:
            data = np.abs(np.asarray(network[to, source])) ** 2
        curves.append((f"{source} → {to}", data))
    freq = np.asarray(network.frequency, float)
    if freq.size < 2:
        msg = f"a spectrum needs at least two frequencies; this network has {freq.size}"
        raise ValueError(msg)
    ax = _axes(ax)
    x = speed_of_light / freq if wavelength else freq
    lines = []
    for name, data in curves:
        options: dict[str, Any] = {"label": name, **kwargs}
        lines.append(ax.plot(x, data, **options)[0])
    if wavelength:
        _scaled_axis(ax.xaxis, "wavelength", float(np.max(np.abs(x))), LENGTH_SCALES)
    else:
        _scaled_axis(ax.xaxis, "frequency", float(np.max(np.abs(x))), FREQUENCY_SCALES)
    if not ax.get_ylabel():
        ax.set_ylabel("|S| (dB)" if db else "|S|² (dimensionless)")
    if len(lines) > 1:
        ax.legend()
    return lines
