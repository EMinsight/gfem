"""Read the card stills' PNGs and check their palette, with the standard library.

A still is a palette PNG whose saturated entries must lie on the hues of its
colormap's ``gfem.plot._rules.RAMPS`` stops, and whose first pixel is the ground.
These helpers decode the header, the corner pixel and the PLTE entries and
compare hues, so a test can check a committed PNG without rendering it. They use
the standard library only (the test environment has no Pillow); they read the
committed sources without importing gfem or matplotlib, the ramps from
``gfem/plot/_rules.py`` with ``ast.literal_eval``. The ramp samples, CIELAB and
the off-curve check of a cyclic ramp use NumPy.
"""

import ast
import re
import struct
import zlib
from pathlib import Path

DOCS = Path(__file__).resolve().parents[1] / "docs"
SRC = Path(__file__).resolve().parents[1] / "src" / "gfem" / "plot"
SIGNATURE = b"\x89PNG\r\n\x1a\n"


def _ramps():
    # Read the literal table from the source, without importing gfem or matplotlib.
    tree = ast.parse((SRC / "_rules.py").read_text(encoding="utf-8"))
    for node in tree.body:
        if (
            isinstance(node, ast.Assign)
            and isinstance(node.targets[0], ast.Name)
            and node.targets[0].id == "RAMPS"
        ):
            return ast.literal_eval(node.value)
    raise AssertionError("gfem.plot._rules.RAMPS not found")


RAMPS = _ramps()


# --- a PNG read with the standard library --------------------------------------


def _chunks(data):
    assert data[:8] == SIGNATURE, "not a PNG"
    at = 8
    while at < len(data):
        length, kind = struct.unpack(">I4s", data[at : at + 8])
        yield kind, data[at + 8 : at + 8 + length]
        at += 12 + length


def header(path):
    """(width, height) from the IHDR chunk."""
    kind, body = next(iter(_chunks(Path(path).read_bytes())))
    assert kind == b"IHDR"
    return struct.unpack(">II", body[:8])


def corner(path):
    """The first pixel of the first row as an RGB triple.

    Whatever the row's filter, the first pixel of the first row is stored raw
    (the left and up neighbours it is predicted from are zero), so it is the
    bytes after the filter byte.
    """
    chunks = list(_chunks(Path(path).read_bytes()))
    depth, colour = struct.unpack(">BB", chunks[0][1][8:10])
    assert chunks[0][0] == b"IHDR"
    data = zlib.decompress(b"".join(body for kind, body in chunks if kind == b"IDAT"))
    first = data[1:]
    if colour == 3:  # palette
        palette = next(body for kind, body in chunks if kind == b"PLTE")
        index = first[0] >> (8 - depth) if depth < 8 else first[0]
        return tuple(palette[3 * index : 3 * index + 3])
    assert depth == 8, "only 8-bit RGB, RGBA and palette PNGs are read"
    if colour in (2, 6):
        return tuple(first[:3])
    raise AssertionError(f"PNG colour type {colour} is not read")


def palette(path):
    """The PLTE entries of a palette PNG as RGB triples."""
    chunks = list(_chunks(Path(path).read_bytes()))
    assert struct.unpack(">B", chunks[0][1][9:10])[0] == 3, (
        "a card still is a palette PNG"
    )
    body = next(body for kind, body in chunks if kind == b"PLTE")
    return [tuple(body[i : i + 3]) for i in range(0, len(body), 3)]


# An entry is a colour (not a grey: the ground, the bodies and the anti-aliased
# edges between them) when its channels span more than 40 of 255. The palette's
# greys are exact (span 0) and the quantiser moves a channel by a few units at
# most, so 40 is far above a grey's span and below any mix of a stop with
# enough ground to keep its hue.
SATURATED = 40
# An antialiased or dithered pixel between a stop and the grey ground is a
# mix of two colours one of which has no hue, so it keeps the stop's hue; the
# quantiser's rounding to 8 bits moves a hue by well under 1 deg at saturation
# 40. The measured entries of the five committed stills sit within 15 deg of a
# stop; 15 deg is also far below the 90 deg between the red and the blue stops.
HUE_TOLERANCE = 15.0  # deg


def hue(rgb):
    """The hue in degrees of an RGB triple (0-255), from the standard hexcone."""
    r, g, b = (float(c) for c in rgb)
    top, bottom = max(r, g, b), min(r, g, b)
    span = top - bottom
    if top == r:
        angle = ((g - b) / span) % 6
    elif top == g:
        angle = (b - r) / span + 2
    else:
        angle = (r - g) / span + 4
    return 60.0 * angle


def _colour(stop):
    """The ``#rrggbb`` of a ``RAMPS`` stop: a colour or a ``(position, colour)``."""
    return stop[1] if isinstance(stop, tuple) else stop


def ramp_hues(name):
    """The hues of the saturated stops of a ``RAMPS`` entry."""
    stops = [
        tuple(int(_colour(h)[i : i + 2], 16) for i in (1, 3, 5)) for h in RAMPS[name]
    ]
    return [hue(c) for c in stops if max(c) - min(c) > SATURATED]


def ramp_samples(name, n=256):
    """``n`` colours of a ramp as an ``(n, 3)`` array of 0-255 values.

    Interpolated linearly in sRGB between the stops, which is what matplotlib's
    ``LinearSegmentedColormap.from_list`` does; a stop without a position is
    placed evenly.
    """
    import numpy as np

    stops = RAMPS[name]
    rgb = np.array(
        [[int(_colour(h)[i : i + 2], 16) for i in (1, 3, 5)] for h in stops], float
    )
    at = np.array(
        [
            h[0] if isinstance(h, tuple) else i / (len(stops) - 1)
            for i, h in enumerate(stops)
        ]
    )
    x = np.linspace(0.0, 1.0, n)
    return np.stack([np.interp(x, at, rgb[:, k]) for k in range(3)], axis=1)


def lab(rgb):
    """CIELAB (D65) of 0-255 sRGB colours, ``(..., 3)`` in and out."""
    import numpy as np

    c = np.asarray(rgb, float) / 255.0
    linear = np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
    to_xyz = np.array(
        [
            [0.4124564, 0.3575761, 0.1804375],
            [0.2126729, 0.7151522, 0.0721750],
            [0.0193339, 0.1191920, 0.9503041],
        ]
    )
    white = np.array([0.95047, 1.0, 1.08883])
    t = (linear @ to_xyz.T) / white
    f = np.where(t > (6 / 29) ** 3, np.cbrt(t), t / (3 * (6 / 29) ** 2) + 4 / 29)
    return np.stack(
        [
            116 * f[..., 1] - 16,
            500 * (f[..., 0] - f[..., 1]),
            200 * (f[..., 1] - f[..., 2]),
        ],
        axis=-1,
    )


def off_curve(entries, curve, greys, tol=12.0):
    """The saturated palette entries farther than ``tol`` from a ramp's colours.

    ``curve`` is a ramp name or an ``(n, 3)`` array of its samples
    (`ramp_samples`), ``greys`` the theme's greys. An entry is on the curve when
    it lies within ``tol`` RGB units of a sample or of the segment from a sample
    to a grey: an anti-aliased or dithered pixel is a mix of the ramp with a
    grey. This replaces the hue check for a cyclic ramp, whose arcs cover every
    hue. The quantiser moves a channel by a few units at most; 12 is a fifth of
    the distance from the ramp to the nearest hue it lacks.
    """
    import numpy as np

    samples = (
        ramp_samples(curve) if isinstance(curve, str) else np.asarray(curve, float)
    )
    ends = np.asarray(greys, float).reshape(-1, 3)
    stray = []
    for rgb in entries:
        if max(rgb) - min(rgb) <= SATURATED:
            continue
        point = np.asarray(rgb, float)
        best = np.linalg.norm(samples - point, axis=1).min()
        for grey in ends:
            seg = grey - samples  # from each sample to the grey
            t = np.clip(((point - samples) * seg).sum(1) / (seg * seg).sum(1), 0.0, 1.0)
            best = min(
                best, np.linalg.norm(samples + t[:, None] * seg - point, axis=1).min()
            )
        if best > tol:
            stray.append(tuple(rgb))
    return stray


def off_ramp(entries, hues):
    """The saturated palette entries farther than the tolerance from every hue."""
    stray = []
    for rgb in entries:
        if max(rgb) - min(rgb) <= SATURATED:
            continue
        gaps = [min(abs(hue(rgb) - h), 360 - abs(hue(rgb) - h)) for h in hues]
        if min(gaps) > HUE_TOLERANCE:
            stray.append(rgb)
    return stray


# --- the site's colours, and the checks of a rendered still ----------------------

_HEX = re.compile(r"(?<![\w.#])#?([0-9a-fA-F]{6})(?![\w.])")


def _literal(name):
    # Read like `_ramps`: from the source, without importing matplotlib.
    tree = ast.parse((DOCS / "_ext" / "gfem_figures.py").read_text(encoding="utf-8"))
    for node in tree.body:
        if (
            isinstance(node, ast.Assign)
            and isinstance(node.targets[0], ast.Name)
            and node.targets[0].id == name
        ):
            return ast.literal_eval(node.value)
    raise AssertionError(f"gfem_figures.{name} not found")


def _style_hex(path):
    """The 6-hex-digit colours written in the values of a matplotlib style file."""
    found = set()
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if line.lstrip().startswith("#") or ":" not in line:
            continue
        value = line.split(":", 1)[1].split("  #")[0]  # a trailing comment
        found |= {"#" + h.lower() for h in _HEX.findall(value)}
    return found


def site_colours():
    """The solid colours a figure may draw, by theme: ``{"light": set, "dark": set}``.

    The recolour table of ``gfem_figures`` (its ``TOKENS`` and ``PLAIN`` pairs)
    plus every colour the light and dark matplotlib styles name, as lower-case
    ``#rrggbb``.
    """
    pairs = {**_literal("TOKENS"), **_literal("PLAIN")}
    return {
        "light": {*pairs, *_style_hex(SRC / "light.mplstyle")},
        "dark": {*pairs.values(), *_style_hex(SRC / "dark.mplstyle")},
    }


def field_kind_problems(record):
    """The fields of a render's sidecar whose kind is not the kind it was saved as.

    A render paints every field (and its scene) with the one ramp of the saved
    ``kind``, so a field helper called with another kind (a signed field saved as a
    magnitude) is drawn on the wrong ramp and limits.
    """
    return [
        f"fields {number}: kind {field.get('kind')!r} is drawn on the "
        f"{record['kind']!r} ramp it was saved with"
        for number, field in enumerate(record.get("fields", []))
        if field.get("kind") != record["kind"]
    ]


def render_problems(png, record, theme, *, size, bodies, ground, ink=None):
    """What is off in a rendered still's PNG against its sidecar, as messages.

    ``record`` is the sidecar, ``theme`` ``"light"`` or ``"dark"``, ``size`` the
    ``(width, height)`` every render has, ``bodies`` the solid grey of each
    theme, ``ground`` its ground colour and ``ink`` the theme's ink, the one other
    solid a recipe figure's glyphs and tubes may take. The checks: the fields are of
    the saved kind, the kind's ramp (and
    only it) is drawn, the solids are the bodies' grey, the PNG has the size and
    corner pixel (the ground) the sidecar records, and no palette entry is off
    the ramp's hues.
    """
    problems = field_kind_problems(record)
    side = record[theme]
    ramp = f"gfem_{record['kind']}" + ("_dark" if theme == "dark" else "")
    if ramp not in RAMPS:
        return [f"{ramp} is not in gfem.plot._rules.RAMPS"]
    if not side["colormaps"]:
        problems.append(f"the {theme} render draws no field")
    if not set(side["colormaps"]) <= {ramp}:
        problems.append(f"colormaps {side['colormaps']} are not {ramp}")
    allowed = {bodies[theme], *([ink] if ink else [])}
    if not set(side["solids"]) <= allowed:
        problems.append(
            f"solids {side['solids']} are not the bodies' {sorted(allowed)}"
        )
    if side["ground"] != ground:
        problems.append(f"ground {side['ground']} is not the theme's {ground}")
    if record["size"] != list(size) or list(header(png)) != list(size):
        problems.append(f"{Path(png).name} is not {size[0]} x {size[1]} px")
    if corner(png) != tuple(int(ground[i : i + 2], 16) for i in (1, 3, 5)):
        problems.append(f"{Path(png).name} does not start on the ground {ground}")
    stray = off_ramp(palette(png), ramp_hues(ramp))
    if stray:
        problems.append(f"{Path(png).name} has off-palette colours {stray}")
    return problems
