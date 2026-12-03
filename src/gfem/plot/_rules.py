"""The colour rules of gfem's plots, numpy and standard library only.

The colormap stops of every quantity kind and theme, the rule that fixes each
kind's colour limits, and the helpers that apply them. This module itself
imports no matplotlib, but importing it runs ``gfem.plot``'s package, which
does, so matplotlib must be installed to read the rules by import.
"""

import math

import numpy as np

# The ramps, stops from low to high, per theme. The sensitivity ramp is one hue
# from the ground to the signal red; the three kind ramps are the ones the card
# stills use: magnitude (grey to red), signed (cycle
# blue, grey at zero, red) and temperature (grey, cycle orange, deep orange).
# The dark grey ends are the dark mesh token, the zero of a field on a dark body.
# The cyclic phase ramp is a list of (position, colour) pairs: the palette's six
# hues, each moved to one lightness (L* 55 light, 65 dark) by mixing with black
# or white, spaced by their CIELAB distance, red at phase 0 and the seam at the
# teal between green and blue, where position 0 and 1 meet.
RAMPS = {
    "gfem_sensitivity": ("#f2f2f2", "#b5262f"),
    "gfem_sensitivity_dark": ("#1b1b1b", "#d63038"),
    "gfem_magnitude": ("#dcdcdc", "#b5262f"),
    "gfem_magnitude_dark": ("#474747", "#f0555a"),
    "gfem_signed": ("#2a78d6", "#dcdcdc", "#b5262f"),
    "gfem_signed_dark": ("#3987e5", "#474747", "#f0555a"),
    "gfem_temperature": ("#dcdcdc", "#eb6834", "#a64600"),
    "gfem_temperature_dark": ("#474747", "#d95926", "#f0904a"),
    "gfem_phase": (
        (0.0, "#229188"),
        (0.19, "#3f85da"),
        (0.28, "#8375df"),
        (0.44, "#c26789"),
        (0.5, "#ca656b"),
        (0.67, "#b17800"),
        (0.93, "#179668"),
        (1.0, "#229188"),
    ),
    "gfem_phase_dark": (
        (0.0, "#49ad9c"),
        (0.19, "#63a1eb"),
        (0.27, "#9d93ec"),
        (0.42, "#e080a3"),
        (0.5, "#f3787c"),
        (0.69, "#cf921c"),
        (0.96, "#43b08a"),
        (1.0, "#49ad9c"),
    ),
}
# Where a cyclic ramp has no value: the masked pixels of a phase map, the signed
# zero of each theme (as the ramps' own grey ends).
BAD = {"gfem_phase": "#dcdcdc", "gfem_phase_dark": "#474747"}

# The 3D scene themes: the site's ground and ink, light and dark.
SCENE_THEMES = {
    "light": {"background": "#f2f2f2", "ink": "#262626"},
    "dark": {"background": "#1b1b1b", "ink": "#ececea"},
}

PHASE_FLOOR = 1e-2  # a phase is masked where |F| is below this fraction of its maximum
LOG_DECADES = 3  # a log norm spans this many decades down from the maximum
# Each quantity kind and the rule that fixes its colour limits: ``zero`` runs
# from 0 to the maximum, ``symmetric`` is +-max|v| about the ramp's zero, ``free``
# is the data range and ``cyclic`` the phase in [-pi, pi]. The card stills keep
# their own limits (see `_classify`); the recipe figures apply the rules.
KIND_RULES = {
    "magnitude": "zero",
    "signed": "symmetric",
    "temperature": "free",
    "sensitivity": "zero",
    "phase": "cyclic",
}


def limits(values, kind, *, log=False):
    r"""The colour limits of ``values`` under the rule of their quantity ``kind``.

    Returns the ``fields`` entry of the sidecar: ``kind``, ``norm`` (``linear``,
    ``log`` or ``cyclic``), ``vmin``, ``vmax``, ``data_max``, ``complex``,
    ``decades_span`` and ``floor``.

    - ``signed``: $\pm\max|F|$, the modulus of a complex field, so that a
      static map ($\mathrm{Re}\,F$) and its loop share one scale;
    - ``magnitude``, ``sensitivity``: from 0 to $\max|F|$; with ``log`` from
      `LOG_DECADES` decades below the maximum, refused when the data do not span
      that many (the 1st percentile of the positive values is above a thousandth
      of the maximum), so that a log scale never hides a flat field;
    - ``temperature``: the data range;
    - ``phase``: $[-\pi, \pi]$, with the field's modulus floor `PHASE_FLOOR`.
    """
    if kind not in KIND_RULES:
        msg = f"unknown kind {kind!r}; choose one of {tuple(KIND_RULES)}"
        raise ValueError(msg)
    array = np.asarray(values)
    is_complex = bool(np.iscomplexobj(array))
    modulus = np.abs(array[np.isfinite(array)])
    peak = float(modulus.max()) if modulus.size else 0.0
    if kind == "temperature":
        if is_complex:
            msg = "a temperature is real"
            raise ValueError(msg)
        finite = array[np.isfinite(array)]
        low, high = float(finite.min()), float(finite.max())
        if low == high:
            msg = "nothing to draw: the temperature is uniform"
            raise ValueError(msg)
        entry = {"vmin": low, "vmax": high, "norm": "linear"}
        peak = high
    elif peak == 0.0:
        msg = f"nothing to draw: every {kind} value is zero"
        raise ValueError(msg)
    elif kind == "signed":
        entry = {"vmin": -peak, "vmax": peak, "norm": "linear"}
    elif kind == "phase":
        entry = {"vmin": -math.pi, "vmax": math.pi, "norm": "cyclic"}
    else:
        entry = {"vmin": 0.0, "vmax": peak, "norm": "linear"}
    decades = None
    if log:
        if kind not in ("magnitude", "sensitivity"):
            msg = f"log scale is for magnitudes and sensitivities, not {kind}"
            raise ValueError(msg)
        positive = modulus[modulus > 0]
        if np.percentile(positive, 1) > 1e-3 * peak:
            msg = (
                "log scale needs data over 3 decades: the 1st percentile of the "
                "positive values is above a thousandth of the maximum; draw it linearly"
            )
            raise ValueError(msg)
        decades = LOG_DECADES
        entry = {"vmin": peak / 10.0**LOG_DECADES, "vmax": peak, "norm": "log"}
    return {
        "kind": kind,
        **entry,
        "data_max": peak,
        "complex": is_complex,
        "decades_span": decades,
        "floor": PHASE_FLOOR if kind == "phase" else None,
    }


def phase_map(values):
    r"""The argument of a complex field in $[-\pi, \pi]$, masked where it is weak.

    Masked where $|F|$ is under `PHASE_FLOOR` of its maximum: the argument of
    noise is noise.
    """
    array = np.asarray(values)
    weak = np.abs(array) < PHASE_FLOOR * np.nanmax(np.abs(array))
    return np.ma.masked_where(weak, np.angle(array))
