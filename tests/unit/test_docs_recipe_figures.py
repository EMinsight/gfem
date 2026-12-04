"""Every recipe that prints a result shows a figure drawn in the site's colours.

A recipe figure is the light/dark pair of one plot or 3D view, written by
``just recipe-figures`` (tools/recipe_figures.py) from the folded "Plot it" code of
its page (an optional sample block, then the draw block, in a
``:::{recipe-figure}`` fence right after the output block it illustrates) and the
metadata script of the same stem in ``docs/_figures`` (names, heights, alt texts).
This reads files only
(the standard library, numpy and gfem.plot's colour rules, so matplotlib is
imported with them; no Pillow): it checks
that every recipe with an output block has a directive unless an allow-list
says why not, that the directives, scripts, sidecars and image files agree,
that every axis of a plot carries a label with a unit, that the drawn colours
are the site's, and that the files stay within their size caps.
"""

import ast
import hashlib
import importlib.util
import json
import os
import pickle
import re
import struct
import zipfile
from pathlib import Path

import docs_pages as dp
import numpy as np
import png_palette as pp
import pytest

DOCS = dp.DOCS
FIGURES = DOCS / "_static" / "figures"
SCRIPTS = DOCS / "_figures"

# Recipes whose output is not a physical quantity: a file listing and a
# logging transcript have nothing to plot.
INFRASTRUCTURE = {
    "recipes/save-and-export",
    "recipes/watch-a-solve",
}
# Recipes with an output block and no figure yet. A figure removes its entry
# (a stale entry fails), so the list only shrinks.
PENDING: set[str] = set()
# Recipes with no output block that still carry a figure, drawn on a stand-in
# mesh built by their script's ``build_stand_in``. The set only grows.
STAND_IN = {
    "recipes/capacitance-gradient",
    "recipes/diffraction-efficiency",
    "recipes/effective-medium",
    "recipes/eigenmode-gradient",
    "recipes/emissivity",
    "recipes/floquet-ports",
    "recipes/loss-budget",
    "recipes/metasurface-from-cells",
    "recipes/periodic-cell",
    "recipes/quantum-metrics",
    "recipes/s-parameter-gradient",
    "recipes/shared-port-surface",
    "recipes/sheet-design",
}

# The caps keep the site small: the largest committed card is 148 KB, and
# about 60 recipes x 1.3 figures x 2 themes x 50 KB is about 8 MB.
MAX_BYTES = {"svg": 150 * 1024, "png": 300 * 1024, "render": 250 * 1024}
MAX_TOTAL = 12 * 1024 * 1024
MAX_SCENE = 1_500_000  # B per .vtksz: a page loads one on a click
MAX_VIDEO = 500_000  # B per .mp4
MAX_SCENES_TOTAL = 16 * 1024 * 1024  # about 12 3D recipes x 2 themes x 0.6 MB
MAX_VIDEOS_TOTAL = 6 * 1024 * 1024
FRAME_RANGE = range(24, 33)  # a loop's frames: seamless loops of 24-32
FIGURE_SUFFIXES = (".svg", ".png", ".json")
MEDIA_EXT = {"scene": "vtksz", "video": "mp4"}
STYLES = {"quiver", "streamlines", "cones", "tubes", "warp"}
FLUX_QUANTITIES = {"power flow", "heat flux"}
GLYPH_QUANTITIES = {"field", "displacement"}
WIDTH_PX = 600  # CSS px: the figure column of the site
SVG_WIDTH = "450pt"  # the same width in the SVG's own unit
PNG_WIDTH = 1200  # px: twice the CSS width, for HiDPI screens

GROUNDS = {"light": "#f2f2f2", "dark": "#1b1b1b"}  # as gfem_scenes.THEMES
NAME = re.compile(r"[a-z0-9]+(-[a-z0-9]+)*")
DIRECTIVE = re.compile(r"\{recipe-figure\}\s+(\S+)")
NOT_A_UNIT = {"a.u.", "arb. units", "au"}
HEX = re.compile(r"#[0-9a-fA-F]{6}(?![0-9a-zA-Z_])")


# --- pure helpers --------------------------------------------------------------


# The unit grammar of an axis label's parenthesis: SI symbols with a prefix, powers
# in mathtext, products (spaces), quotients (``/`` and ``per``), a power-of-ten scale,
# and the few non-SI marks a figure needs. An arbitrary word ("moved by its
# tolerance", "fixed", "wave ratio") is no unit: a quantity without one is declared
# in the sidecar's ``dimensionless`` list instead.
SI_BASE = {
    *("m", "g", "s", "A", "K", "mol", "cd", "Hz", "N", "Pa", "J", "W", "C", "V"),
    *("F", "Ω", "S", "Wb", "T", "H", "lm", "lx", "Bq", "Gy", "Sv", "sr", "eV"),
    *("rad", "dB", "°", "%", "pairs"),  # pairs: a count of photon pairs
}
SI_PREFIXES = {
    *("Y", "Z", "E", "P", "T", "G", "M", "k", "h", "da", "d", "c", "m", "µ", "n"),
    *("p", "f", "a", "z", "y"),
}
WITHOUT_PREFIX = {"°", "%", "dB", "rad", "pairs"}  # a prefix on these is no unit
UNIT_TOKEN = re.compile(
    r"(?P<scale>\$10\^\{?-?\d+\}?\$|10\$\^\{?-?\d+\}?\$)"
    r"|(?P<power>\$\^\{?-?\d+(?:/\d+)?\}?\$)"
    r"|(?P<word>[A-Za-zµΩ°%]+)"
    r"|(?P<number>\d+)"
    r"|(?P<mark>[/ ()])"
)


def is_unit_word(word):
    """Whether ``word`` is an SI symbol with at most one prefix (or a listed mark)."""
    if word in SI_BASE:
        return True
    if word in WITHOUT_PREFIX:
        return False
    return any(
        word.startswith(prefix) and word[len(prefix) :] in SI_BASE - WITHOUT_PREFIX
        for prefix in SI_PREFIXES
    )


def unit_tokens(text):
    """The ``(kind, text)`` tokens of a unit without its spaces; ``None`` if foreign."""
    tokens = []
    at = 0
    while at < len(text):
        match = UNIT_TOKEN.match(text, at)
        if not match:
            return None
        tokens.append((match.lastgroup, match.group()))
        at = match.end()
    return [t for t in tokens if t != ("mark", " ")]


def token_is_placed(number, tokens):
    """Whether the token at ``number`` stands where the grammar lets it."""
    kind, value = tokens[number]
    before = tokens[number - 1] if number else ("mark", "(")
    after = tokens[number + 1] if number + 1 < len(tokens) else ("mark", ")")
    if kind == "scale":
        return number == 0  # a scale only leads
    if kind == "power":
        return before[0] == "word"
    if kind == "number":
        return (after[1] == "/" and before[1] in {"(", "/"}) or before[1] == "per"
    if value in {"/", "per"}:
        return (before[0] in {"word", "power", "number"} or before[1] == ")") and (
            after[0] in {"word", "number"} or after[1] == "("
        )
    return True


def is_unit(text):
    """Whether ``text`` (the inside of a label's parenthesis) is a unit.

    ``dimensionless`` alone is the explicit marker; ``, log scale`` may follow a
    unit (a log colorbar says so).
    """
    text = text.strip().removesuffix(", log scale").strip()
    if text == "dimensionless":
        return True
    tokens = unit_tokens(text)
    words = [w for kind, w in tokens or [] if kind == "word" and w != "per"]
    return (
        bool(words)
        and all(is_unit_word(w) for w in words)
        and all(token_is_placed(n, tokens) for n in range(len(tokens)))
    )


def has_unit(label):
    """Whether ``label`` ends in a parenthesised unit of the grammar above.

    The unit may hold one level of parentheses, ``(ps/(nm km))``; unbalanced
    parentheses anywhere in the label fail.
    """
    depth = 0
    for char in label:
        depth += (char == "(") - (char == ")")
        if depth < 0 or depth > 2:
            return False
    text = label.rstrip()
    if depth or not text.endswith(")"):
        return False
    depth = 0
    for at in range(len(text) - 1, -1, -1):
        depth += (text[at] == ")") - (text[at] == "(")
        if depth == 0:
            unit = text[at + 1 : -1].strip()
            return bool(unit) and unit not in NOT_A_UNIT and is_unit(unit)
    return False


def svg_colours(svg):
    """The lower-case ``#rrggbb`` colours written in an SVG's text."""
    return {c.lower() for c in HEX.findall(svg)}


def directives(page):
    """The ``{recipe-figure}`` fences of a page, in page order: [(name, body, match)].

    Both forms: the backtick fence with no content, and the colon fence that holds
    the figure's python fences (``match.group(0)`` tells them apart).
    """
    found = []
    for match in dp._FENCE.finditer(page):
        lang = DIRECTIVE.fullmatch(match["lang"].strip())
        if lang:
            found.append((lang[1], match["body"], match))
    found += [(m["name"], m["body"], m) for m in dp._FOLD.finditer(page)]
    return sorted(found, key=lambda d: d[2].start())


def fold_problems(name, body):
    """What is wrong inside a colon fence: prose, a non-python fence, >2 blocks."""
    problems = []
    langs = [f["lang"].strip() for f in dp._FENCE.finditer(body)]
    if any(lang != "python" for lang in langs):
        problems.append(f"{name}: a fold holds python fences only")
    if len(langs) > 2:
        problems.append(f"{name}: a fold holds at most two python blocks")
    if dp._FENCE.sub("", body).strip():
        problems.append(f"{name}: a fold holds no prose, only its code")
    return problems


def page_problems(page, stem):
    """What is wrong with the directives of one page, as messages."""
    problems = []
    found = directives(page)
    if page.count("{recipe-figure}") != len(found):
        problems.append(
            "a {recipe-figure} outside a fence of the form ```{recipe-figure} name "
            "or :::{recipe-figure} name"
        )
    if len(found) > 2:
        problems.append(f"{len(found)} directives; at most two figures a page")
    fences = list(dp._FENCE.finditer(page))
    for name, body, match in found:
        colon = match.group(0).startswith(":::")
        if colon:
            problems += fold_problems(name, body)
        elif body.strip():
            problems.append(f"{name}: the backtick directive takes no content")
        if name != stem and not re.fullmatch(
            re.escape(stem) + r"-[a-z0-9]+(-[a-z0-9]+)*", name
        ):
            problems.append(f"{name}: not the page stem or stem-word")
        before = [f for f in fences if f.end() <= match.start()]
        gap = page[before[-1].end() : match.start()].strip() if before else None
        # The fold of the figure before ends with its closing colons.
        if not (
            before
            and (
                before[-1]["lang"].strip() in {"text", "python"}
                or DIRECTIVE.fullmatch(before[-1]["lang"].strip())
            )
            and gap in {"", ":::"}
        ):
            problems.append(f"{name}: not right after an output or a python block")
        elif colon and not dp._FENCE.search(body) and before[-1]["lang"] != "python":
            problems.append(f"{name}: an empty fold follows the python block it shows")
    return problems


def allow_list_problems(with_output, with_figure, infrastructure, pending, recipes):
    """What is wrong with the two allow-lists against the pages, as messages."""
    missing = sorted(with_output - with_figure - infrastructure - pending)
    problems = [
        f"{doc}: has an output block and no figure or allow-list entry"
        for doc in missing
    ]
    for name, entries in (("INFRASTRUCTURE", infrastructure), ("PENDING", pending)):
        for doc in sorted(entries):
            if doc not in recipes:
                problems.append(f"{name} {doc}: not a recipe of the tree")
            elif doc not in with_output:
                problems.append(f"{name} {doc}: the page has no output block")
            elif doc in with_figure:
                problems.append(f"{name} {doc}: stale, the page has a figure")
    problems += [
        f"{doc}: in both INFRASTRUCTURE and PENDING"
        for doc in sorted(infrastructure & pending)
    ]
    return problems


def stand_in_problems(stand_in, with_output, with_figure, with_hook, recipes):
    """What is wrong with the stand-in set against the pages and scripts."""
    problems = []
    for doc in sorted(stand_in):
        if doc not in recipes:
            problems.append(f"STAND_IN {doc}: not a recipe of the tree")
        elif doc in with_output:
            problems.append(f"STAND_IN {doc}: the page has an output block")
        elif doc not in with_figure:
            problems.append(f"STAND_IN {doc}: the page has no figure")
        elif doc not in with_hook:
            problems.append(f"STAND_IN {doc}: the script has no build_stand_in")
    problems += [
        f"{doc}: its script has build_stand_in but the page is not in STAND_IN"
        for doc in sorted(with_hook - stand_in)
    ]
    return problems


# --- the helpers on synthetic input --------------------------------------------

PAGE = """# A

```python
x = 1
```

```text
1
```

```{recipe-figure} a
```
"""


SECOND = "\n```python\ny = 2\n```\n\n```text\n2\n```\n"


def test_a_unit_is_a_parenthesised_tail_that_is_not_arbitrary():
    assert has_unit("wavelength (nm)")
    assert has_unit("$D$ (ps nm$^{-1}$ km$^{-1}$)")
    assert has_unit("incident power (MW/m)")
    assert not has_unit("wavelength")
    assert not has_unit("(nm) wavelength")
    assert not has_unit("signal (a.u.)")
    assert not has_unit("signal (arb. units)")
    assert not has_unit("signal (au)")


def test_a_unit_is_a_si_symbol_with_powers_products_and_a_scale():
    assert has_unit("shear (V cm)")
    assert has_unit("gain (1/(W m))")
    assert has_unit("$g_0$ (10$^4$ rad s$^{-1}$ m$^{1/2}$)")
    assert has_unit("$g_0$ ($10^4$ rad s$^{-1}$ m$^{1/2}$)")
    assert has_unit("loss (dB per 90°)")
    assert has_unit("force (pN/µm per mW)")
    assert has_unit("efficiency (%)")
    assert has_unit("angle (°)")
    assert has_unit("$D$ (dimensionless)")
    assert has_unit("$|E|^2$ (V$^2$/m$^2$, log scale)")


def test_a_parenthetical_that_is_not_a_unit_is_no_unit():
    # A remark in brackets passed as a unit before the grammar.
    assert not has_unit("parameter (moved by its tolerance)")
    assert not has_unit("x (fixed)")
    assert not has_unit("power (normalised)")
    assert not has_unit("step response (wave ratio)")
    assert not has_unit("rate (per)")
    assert not has_unit("rate (m/)")
    assert not has_unit("rate (/m)")
    assert not has_unit("rate (m$^2$$^2$)")
    assert not has_unit("rate (dBm)")  # a prefix on dB is no unit
    assert not has_unit("rate ($^2$ m)")  # a power with nothing to raise
    assert not has_unit("rate (m 10$^4$)")  # a scale leads


def test_a_category_axis_is_declared_not_given_a_unit():
    record = {
        "dimensionless": ["region", "parameter (moved by its tolerance)"],
        "axes": [
            {"x": "region", "y": "parameter (moved by its tolerance)"},
            {"x": "input", "y": "parameter"},
        ],
    }
    assert axis_problems(record) == [
        "axes 1 x: 'input' has no unit and is not declared dimensionless",
        "axes 1 y: 'parameter' has no unit and is not declared dimensionless",
    ]


def test_a_unit_may_nest_one_level_of_parentheses_and_must_balance():
    assert has_unit("$D$ (ps/(nm km))")
    assert has_unit("$|E|^2$ (V$^2$/m$^2$, log scale)")
    assert has_unit("rate (1/(s (m)))") is False  # two levels
    assert not has_unit("rate (ps/(nm km)")  # one opening too many
    assert not has_unit("rate ps/(nm km))")  # one closing too many
    assert not has_unit("rate )nm(")
    assert not has_unit("rate (nm) (")
    assert not has_unit("rate ()")


def test_the_svg_scan_reads_colours_not_ids():
    svg = '<path fill="#2A78D6" style="stroke: #262626"/><use xlink:href="#m1234abcd"/>'
    assert svg_colours(svg) == {"#2a78d6", "#262626"}
    assert svg_colours('<path fill="#28c85a"/>') - pp.site_colours()["light"]
    assert svg_colours('<image href="x.png"/>') == set()


def test_a_directive_after_an_output_block_with_its_stem_is_clean():
    assert page_problems(PAGE, "a") == []
    assert [name for name, _, _ in directives(PAGE)] == ["a"]


def test_a_second_figure_is_named_after_the_stem_with_a_word():
    page = PAGE + SECOND + "\n```{recipe-figure} a-spectrum\n```\n"
    assert page_problems(page, "a") == []
    assert any("not the page stem" in p for p in page_problems(page, "b"))
    bad = PAGE.replace("{recipe-figure} a", "{recipe-figure} a_b")
    assert any("not the page stem" in p for p in page_problems(bad, "a"))


def test_a_directive_with_content_or_three_figures_fails():
    body = PAGE.replace("a\n```\n", "a\ncaption\n```\n")
    assert any("no content" in p for p in page_problems(body, "a"))
    many = PAGE + (SECOND + "\n```{recipe-figure} a-b\n```\n") * 2
    assert any("at most two" in p for p in page_problems(many, "a"))


FOLDED = (
    "# A\n\n```python\nx = 1\n```\n\n```text\n1\n```\n\n"
    ":::{recipe-figure} a\n```python\ny = x\n```\n\n```python\nplt.show()\n```\n:::\n"
)


def test_a_folded_directive_holds_one_or_two_python_blocks_and_no_prose():
    assert page_problems(FOLDED, "a") == []
    assert [name for name, _, _ in directives(FOLDED)] == ["a"]
    three = FOLDED.replace("\n:::\n", "\n```python\nz = 1\n```\n:::\n")
    assert any("at most two python" in p for p in page_problems(three, "a"))
    prose = FOLDED.replace("\n\n```python\nplt", "\nSome prose.\n```python\nplt")
    assert any("no prose" in p for p in page_problems(prose, "a"))
    text = FOLDED.replace("```python\ny = x", "```text\ny = x")
    assert any("python fences only" in p for p in page_problems(text, "a"))
    stray = FOLDED.replace(":::{recipe-figure} a", "::: {recipe-figure} a")
    assert any("outside a fence" in p for p in page_problems(stray, "a"))


def test_an_empty_fold_follows_a_python_block_and_a_fold_may_follow_a_fold():
    after_python = "# A\n\n```python\nplt.show()\n```\n\n:::{recipe-figure} a\n:::\n"
    assert page_problems(after_python, "a") == []
    after_output = after_python.replace("```\n\n:::", "```\n\n```text\n1\n```\n\n:::")
    assert any("empty fold" in p for p in page_problems(after_output, "a"))
    second = FOLDED + "\n:::{recipe-figure} a-more\n```python\nplt.show()\n```\n:::\n"
    assert page_problems(second, "a") == []


def test_a_static_check_reads_the_code_inside_a_fold():
    bad = FOLDED.replace("y = x", "y = gfem.no_such_name")
    assert any("no_such_name" in p for p in dp.static_problems(bad))
    assert dp.static_problems(FOLDED) == []


def test_a_directive_may_follow_another_directive_with_nothing_between():
    page = PAGE + "\n```{recipe-figure} a-map\n```\n"
    assert page_problems(page, "a") == []
    apart = PAGE + "\nProse.\n\n```{recipe-figure} a-map\n```\n"
    assert any("not right after" in p for p in page_problems(apart, "a"))


def test_a_directive_needs_a_code_block_right_before_it():
    prose = PAGE.replace(
        "```\n\n```{recipe-figure}", "```\n\nSome prose.\n\n```{recipe-figure}"
    )
    assert any("not right after" in p for p in page_problems(prose, "a"))
    bash = PAGE.replace("```text", "```bash")
    assert any("not right after" in p for p in page_problems(bash, "a"))
    first = "```{recipe-figure} a\n```\n"
    assert any("not right after" in p for p in page_problems(first, "a"))


def test_the_allow_lists_flag_missing_stale_unknown_and_overlapping_entries():
    recipes = {"a", "b", "c", "d"}
    with_output = {"a", "b", "c"}
    assert allow_list_problems(with_output, {"a"}, {"b"}, {"c"}, recipes) == []
    assert any(
        "no figure or allow-list" in p
        for p in allow_list_problems(with_output, {"a"}, {"b"}, set(), recipes)
    )
    assert any(
        "stale" in p
        for p in allow_list_problems(
            with_output, {"a"}, set(), {"a", "b", "c"}, recipes
        )
    )
    assert any(
        "not a recipe" in p
        for p in allow_list_problems(with_output, {"a"}, {"b"}, {"c", "z"}, recipes)
    )
    assert any(
        "no output block" in p
        for p in allow_list_problems(with_output, {"a"}, {"d"}, {"b", "c"}, recipes)
    )
    assert any(
        "both" in p
        for p in allow_list_problems(with_output, {"a"}, {"b"}, {"b", "c"}, recipes)
    )


def test_the_stand_in_set_flags_missing_figures_hooks_and_unlisted_hooks():
    recipes = {"a", "b", "c", "d"}
    with_output = {"b"}
    figure, hook = {"a", "b", "c"}, {"a", "c"}
    assert stand_in_problems({"a", "c"}, with_output, figure, hook, recipes) == []
    assert any(
        "not a recipe" in p
        for p in stand_in_problems({"a", "c", "z"}, with_output, figure, hook, recipes)
    )
    assert any(
        "has an output block" in p
        for p in stand_in_problems({"a", "b", "c"}, with_output, figure, hook, recipes)
    )
    assert any(
        "has no figure" in p
        for p in stand_in_problems({"a", "c", "d"}, with_output, figure, hook, recipes)
    )
    assert any(
        "no build_stand_in" in p
        for p in stand_in_problems({"a", "c"}, with_output, figure, {"a"}, recipes)
    )
    # Dropping a page from the set while its script keeps the hook fails too.
    assert any(
        "not in STAND_IN" in p
        for p in stand_in_problems({"a"}, with_output, figure, hook, recipes)
    )


# --- quantity kinds and the phase ramp -----------------------------------------------

KIND_RULES = {
    "magnitude": "zero",
    "signed": "symmetric",
    "temperature": "free",
    "sensitivity": "zero",
    "phase": "cyclic",
}
THEMES = ("light", "dark")


def test_each_quantity_kind_has_a_norm_rule_and_a_ramp_per_theme():
    stills = _module("gfem_stills")
    assert dict(stills.KINDS) == KIND_RULES
    for kind in stills.KINDS:
        for theme in THEMES:
            assert stills.ramp_name(kind, theme) in pp.RAMPS


@pytest.mark.parametrize("name", ["gfem_phase", "gfem_phase_dark"])
def test_the_phase_ramp_closes_on_itself_and_keeps_one_lightness_and_pace(name):
    samples = pp.ramp_samples(name)
    # The first and last samples are the same stop, read at both ends.
    assert np.array_equal(samples[0], samples[-1])
    lab = pp.lab(samples)
    assert np.ptp(lab[:, 0]) <= 4.0  # L* spread, of the 52-65 the ramps sit at
    steps = np.linalg.norm(np.diff(lab, axis=0), axis=1)  # CIE76 per 1/255 step
    assert steps.max() / steps.mean() <= 1.4  # measured 1.27 light, 1.18 dark


def test_the_phase_ramp_runs_from_red_through_the_seam_and_back():
    # Red at phase 0 (the signed positive), the +-pi seam teal on the green-blue
    # segment: the ramp's middle sample is red and its ends are not.
    for name in ("gfem_phase", "gfem_phase_dark"):
        samples = pp.ramp_samples(name)
        mid, end = samples[len(samples) // 2], samples[0]
        assert mid[0] > mid[1], name  # red-ish
        assert mid[0] > mid[2], name
        assert end[1] >= end[0], name  # teal-ish
        assert end[2] >= end[0], name


def test_off_curve_names_the_entries_a_ramp_and_its_grey_mixes_do_not_reach():
    curve = np.array([[200.0, 0.0, 0.0], [0.0, 0.0, 200.0]])
    grey = [(242, 242, 242)]
    on = [(200, 0, 0), (221, 121, 121), (0, 0, 205)]  # a stop, a half mix, near a stop
    green = (0, 200, 0)
    assert pp.off_curve([*on, green], curve, grey) == [green]
    assert pp.off_curve([(240, 240, 240), (100, 100, 100)], curve, grey) == []  # greys
    # The tolerance is a distance in RGB units: 13 away fails, 11 away passes.
    assert pp.off_curve([(200, 13, 0)], curve, [(0, 0, 0)], tol=12.0) != []
    assert pp.off_curve([(200, 11, 0)], curve, [(0, 0, 0)], tol=12.0) == []


def test_the_ramps_of_every_kind_are_swapped_for_the_dark_theme():
    pytest.importorskip("matplotlib")
    figures = _module("gfem_figures")
    for kind in KIND_RULES:
        assert figures.CMAP_SWAP[f"gfem_{kind}"] == f"gfem_{kind}_dark"
    # derived from the ramps: every ramp is swapped, a dark one maps to itself
    ramps = importlib.import_module("gfem.plot._rules").RAMPS
    assert set(figures.CMAP_SWAP) == set(ramps)
    for name, swapped in figures.CMAP_SWAP.items():
        assert swapped in ramps
        assert swapped == (name if name.endswith("_dark") else f"{name}_dark")


def test_the_scene_colours_of_the_docs_are_those_of_gfem_plot():
    pytest.importorskip("matplotlib")
    pytest.importorskip("pyvista")
    rules = importlib.import_module("gfem.plot._rules")
    scenes = _module("gfem_scenes")
    for theme, colours in rules.SCENE_THEMES.items():
        assert scenes.THEMES[theme] == {
            "ground": colours["background"],
            "ink": colours["ink"],
        }
        assert GROUNDS[theme] == colours["background"]


# --- the helpers of a figure script, on synthetic input ------------------------------


def _rf():
    return _module("gfem_recipe_figures")


def test_a_signed_map_is_symmetric_about_zero_at_the_modulus_of_a_complex_field():
    rf = _rf()
    field = np.array([[1.0 + 0j, 1j * 3.0], [-2.0 + 0j, 0.5 + 0.5j]])
    found = rf.limits(field, "signed")
    # max |F| is the 3 of the second entry, though no real part reaches it: a
    # loop of Re(F e^{i phi}) then keeps one scale.
    assert (found["vmin"], found["vmax"], found["data_max"]) == (-3.0, 3.0, 3.0)
    assert found["norm"] == "linear"
    assert found["complex"] is True
    real = rf.limits(np.array([-4.0, 1.0]), "signed")
    assert (real["vmin"], real["vmax"], real["complex"]) == (-4.0, 4.0, False)


def test_a_magnitude_or_sensitivity_map_runs_from_zero_and_log_spans_three_decades():
    rf = _rf()
    values = np.array([0.5, 2.0, 10.0, 100.0])
    for kind in ("magnitude", "sensitivity"):
        found = rf.limits(values, kind)
        assert (found["vmin"], found["vmax"], found["norm"]) == (0.0, 100.0, "linear")
    logged = rf.limits(np.logspace(-4, 0, 50), "magnitude", log=True)
    assert logged["norm"] == "log"
    assert logged["decades_span"] == rf.LOG_DECADES
    assert logged["vmax"] / logged["vmin"] == pytest.approx(10.0**rf.LOG_DECADES)


def test_log_is_refused_where_the_data_do_not_need_it_and_for_the_other_kinds():
    rf = _rf()
    flat = np.linspace(0.5, 1.0, 100)  # the 1st percentile is half the maximum
    with pytest.raises(ValueError, match="log"):
        rf.limits(flat, "magnitude", log=True)
    with pytest.raises(ValueError, match="log"):
        rf.limits(np.logspace(-6, 0, 50), "signed", log=True)
    with pytest.raises(ValueError, match="nothing"):
        rf.limits(np.zeros(4), "magnitude")


def test_a_temperature_map_takes_the_data_range_and_a_phase_map_the_circle():
    rf = _rf()
    found = rf.limits(np.array([300.0, 310.0, 340.0]), "temperature")
    assert (found["vmin"], found["vmax"], found["norm"]) == (300.0, 340.0, "linear")
    phase = rf.limits(np.array([1.0 + 1j, 0.1, 0.0]), "phase")
    assert (phase["vmin"], phase["vmax"], phase["norm"]) == (-np.pi, np.pi, "cyclic")
    assert phase["floor"] == rf.PHASE_FLOOR == 1e-2
    assert phase["data_max"] == pytest.approx(np.sqrt(2.0))


def test_the_phase_is_masked_where_the_field_is_under_a_hundredth_of_its_maximum():
    rf = _rf()
    field = np.array([1.0, 1j, 0.0099, -1.0, 0.0101j]) * 10.0
    shown = rf.phase_map(field)
    assert shown.mask.tolist() == [False, False, True, False, False]
    assert shown.data[1] == pytest.approx(np.pi / 2)
    assert shown.data[3] == pytest.approx(np.pi)  # the seam, not a masked value


def _nested_record():
    return {
        "figure": "scene-fig",
        "format": "render",
        "alt": "a scene",
        "media": ["scene"],
    }


def test_a_scene_url_is_named_from_the_static_directory_at_any_page_depth():
    rf = _rf()
    for depth in range(4):
        up = "../" * depth
        html = rf.figure_html(
            _nested_record(),
            lambda t, e, up=up: f"{up}_static/figures/scene-fig-{t}.{e}",
            viewer=f"{up}_static/vtk/viewer.html",
        )
        for theme in ("light", "dark"):
            assert (
                f'data-src="{up}_static/vtk/viewer.html'
                f'?fileURL=figures/scene-fig-{theme}.vtksz"'
            ) in html
        assert "fileURL=.." not in html


def _plain_record(**extra):
    return {
        "figure": "fig",
        "format": "svg",
        "size_px": [600, 300],
        "alt": "a plot",
        "media": [],
        **extra,
    }


def _html(record):
    return _rf().figure_html(record, lambda t, e: f"fig-{t}.{e}", viewer="viewer.html")


def test_a_stand_in_caption_is_escaped_and_absent_without_a_stand_in():
    assert "figcaption" not in _html(_plain_record())
    text = 'a 10 mm cell of \u03b5 < 9 & "pec"'
    page = _html(_plain_record(stand_in=text))
    assert page.count("<figcaption>") == 1
    assert (
        "<figcaption>Drawn on a stand-in mesh: a 10 mm cell of \u03b5 &lt; 9 "
        "&amp; &quot;pec&quot;.</figcaption>\n</figure>"
    ) in page
    assert "<script" not in _html(_plain_record(stand_in="<script>"))


def test_a_stand_in_caption_closes_each_of_the_three_forms():
    scene = _plain_record(format="render", media=["scene"], stand_in="a cell")
    loop = _plain_record(
        media=["video"], video={"size_px": [600, 300]}, stand_in="a cell"
    )
    for record in (_plain_record(stand_in="a cell"), scene, loop):
        page = _html(record)
        assert page.endswith(
            "<figcaption>Drawn on a stand-in mesh: a cell.</figcaption>\n</figure>"
        )
        assert page.count("figcaption") == 2  # the opening and the closing tag
    assert "figcaption" not in _html({**scene, "stand_in": None})


def test_a_render_is_sized_by_its_sidecar_with_the_old_size_as_the_fallback():
    record = _plain_record(format="render", size=[640, 400])
    assert 'width="640" height="400"' in _html(record)
    del record["size"]
    assert 'width="1280" height="800"' in _html(record)


def test_the_phases_of_a_loop_stop_short_of_a_full_turn_so_that_it_closes():
    rf = _rf()
    phases = rf.phases(32)
    assert phases[0] == 0.0
    assert phases[-1] == pytest.approx(2 * np.pi * 31 / 32)
    assert len(phases) == 32
    assert rf.FRAMES == 32


@pytest.fixture
def mpl(monkeypatch):
    """matplotlib on the Agg backend with the gfem ramps registered; the helpers."""
    matplotlib = pytest.importorskip("matplotlib")
    monkeypatch.syspath_prepend(str(DOCS / "_ext"))
    matplotlib.use("Agg")
    figures = importlib.import_module("gfem_figures")
    figures.apply_style()
    return importlib.import_module("gfem_recipe_figures")


def _blob(n=41):
    """A complex field with a Gaussian amplitude and a phase that winds once.

    An odd ``n`` puts a sample on the centre, where the amplitude is exactly 1.
    """
    x = np.linspace(-1.0, 1.0, n)
    xx, yy = np.meshgrid(x, x)
    return x, np.exp(-(xx**2 + yy**2) * 3.0) * np.exp(1j * np.arctan2(yy, xx))


@pytest.mark.usefixtures("mpl")
def test_the_phase_colormap_carries_its_masked_grey_in_both_themes():
    figures = importlib.import_module("gfem_figures")
    assert figures.ramp("gfem_phase").get_bad()[:3] == pytest.approx((0xDC / 255,) * 3)
    assert figures.ramp("gfem_phase_dark").get_bad()[:3] == pytest.approx(
        (0x47 / 255,) * 3
    )


def test_a_colour_mapped_artist_drawn_without_a_helper_is_a_field_of_no_kind(mpl):
    from matplotlib.figure import Figure

    fig = Figure(figsize=(3.0, 3.0))
    ax = fig.subplots()
    ax.imshow(np.eye(4), cmap="gfem_magnitude")
    assert mpl._recorded(fig, mpl._mapped_artists(fig))[0] == [{"kind": None}]


def test_a_contour_with_fixed_colours_is_no_colour_mapped_field(mpl):
    from matplotlib.figure import Figure

    fig = Figure(figsize=(3.0, 3.0))
    ax = fig.subplots()
    grid = np.linspace(-1.0, 1.0, 9)
    radius = np.hypot(*np.meshgrid(grid, grid))
    ax.contour(grid, grid, radius, [0.5], colors="#262626", linewidths=0.7)
    assert mpl._mapped_artists(fig) == []
    colours, cmaps = mpl._drawn(fig)
    assert cmaps == []
    assert "#262626" in colours  # the fixed colour is a drawn colour, checked as such
    # and the dark recolouring takes its line colour, not a map it does not have
    figures = importlib.import_module("gfem_figures")
    with figures.recoloured(fig) as unknown:
        assert unknown == set()
    # the same contour on a colormap is a field of no kind
    ax.contour(grid, grid, radius, [0.5, 0.7], cmap="gfem_magnitude")
    assert mpl._recorded(fig, mpl._mapped_artists(fig))[0] == [{"kind": None}]


def test_a_directive_whose_figure_is_missing_still_shows_its_folded_code(caplog):
    pytest.importorskip("sphinx")
    from docutils import nodes

    rf = _rf()
    directives = {}

    class App:
        def add_directive(self, name, cls):
            directives[name] = cls

    rf.setup(App())

    class State:
        document = type(
            "D",
            (),
            {
                "settings": type(
                    "S", (), {"env": type("E", (), {"docname": "recipes/p"})}
                )
            },
        )

        def nested_parse(self, _content, _offset, node):
            node += nodes.paragraph(text="the code")

    class Machine:
        reporter = None

        def get_source_and_line(self, _line):
            return ("p.md", 1)

    State.document.settings.env.note_dependency = lambda _path: None
    cls = directives["recipe-figure"]
    directive = cls(
        "recipe-figure", ["no-such-figure"], {}, ["code"], 1, 0, "", State(), Machine()
    )
    out = directive.run()
    assert "is missing" in caplog.text
    text = "".join(n.astext() for n in out)
    assert "Plot it" in text
    assert "the code" in text


def _runner():
    spec = importlib.util.spec_from_file_location(
        "gfem_recipe_figures_tool", DOCS.parent / "tools" / "recipe_figures.py"
    )
    module = importlib.util.module_from_spec(spec)
    # The tool sets its process defaults at import (CPU JAX, the OSMesa window):
    # left in this process, they would steer every later in-process render to
    # OSMesa, which a machine with only EGL lacks.
    before = dict(os.environ)
    try:
        spec.loader.exec_module(module)
    finally:
        for key in set(os.environ) - set(before):
            del os.environ[key]
        os.environ.update(before)
    return module


def test_loading_the_runner_leaves_the_environment_as_it_was(monkeypatch):
    monkeypatch.delenv("VTK_DEFAULT_OPENGL_WINDOW", raising=False)
    monkeypatch.delenv("JAX_PLATFORMS", raising=False)
    before = dict(os.environ)
    _runner()
    assert dict(os.environ) == before


# A page of one section whose code prints 2 (``shown`` follows it as an output block).
PAGE_HEAD = "# T\n\n## S\n\n```python\nvalue = 2\nprint(value)\n```\n"


def _fold(name="t", sample="xs = [value, 3]"):
    """A ``:::{recipe-figure}`` fence: a sample block, then a draw block."""
    return (
        f":::{{recipe-figure}} {name}\n"
        f"```python\n{sample}\n```\n\n"
        "```python\nimport matplotlib.pyplot as plt\n\n"
        'plt.style.use("gfem.plot.dark")\n'
        "fig, ax = plt.subplots()\nax.plot(xs)\n"
        'ax.set_xlabel("x (m)")\nax.set_ylabel("y (m)")\nplt.show()\n```\n'
        ":::\n"
    )


# The page with its figure, its output block and prose after the fence.
FOLDED_PAGE = (
    PAGE_HEAD + "\n```text\n2\n```\n\n" + _fold() + "\nProse after the figure.\n"
)
FOLDED_SCRIPT = 'FIGURES = {"t": {"height": 2.0, "alt": "A line"}}\n'
SYNTHETIC_SCRIPT = FOLDED_SCRIPT


def _synthetic(
    runner, monkeypatch, tmp_path, shown, script=SYNTHETIC_SCRIPT, *, page=None
):
    """A recipe ``t`` in ``tmp_path``, its page showing ``shown``; the cache path.

    The runner's repository is ``tmp_path``: its pages, scripts, helper folders and
    figure files are looked for there.
    """
    recipes, scripts = tmp_path / "recipes", tmp_path / "scripts"
    recipes.mkdir(parents=True)
    scripts.mkdir(parents=True)
    out = "" if shown is None else f"\n```text\n{shown}\n```\n"
    text = page or PAGE_HEAD + out + "\n" + _fold()
    (recipes / "t.md").write_bytes(text.encode("utf-8"))  # LF on every platform
    (scripts / "t.py").write_bytes(script.encode("utf-8"))
    monkeypatch.setattr(runner, "RECIPES", recipes)
    monkeypatch.setattr(runner, "SCRIPTS", scripts)
    monkeypatch.setattr(runner, "ROOT", tmp_path)
    monkeypatch.setattr(runner, "FIGURES", tmp_path / "figures")
    return tmp_path / "cache"


def _edit(path, old, new):
    # Bytes, not text mode: a Windows text-mode write turns LF into CRLF, and a text
    # read of the CR CR LF pages some tests build doubles each of their blank lines.
    data = path.read_bytes()
    assert old.encode() in data
    path.write_bytes(data.replace(old.encode(), new.encode()))


def test_a_cache_is_fresh_only_for_the_code_and_script_it_was_computed_from(
    tmp_path, monkeypatch
):
    runner = _runner()
    cache = _synthetic(runner, monkeypatch, tmp_path, "2")
    assert runner.cache_state("t", cache) == "missing"
    runner.compute("t", cache)
    assert runner.cache_state("t", cache) is None
    page, script = tmp_path / "recipes" / "t.md", tmp_path / "scripts" / "t.py"
    # prose is not code: a reworded page keeps the cache
    _edit(page, "# T", "# A new title")
    assert runner.cache_state("t", cache) is None
    _edit(page, "value = 2", "value = 2  # a comment")
    assert runner.cache_state("t", cache) == "stale (code changed since compute)"
    _edit(page, "value = 2  # a comment", "value = 2")
    assert runner.cache_state("t", cache) is None
    _edit(script, '"A line"}}', '"A line"}}\n# a comment')
    assert runner.cache_state("t", cache) == "stale (script changed since compute)"
    _edit(page, "value = 2", "value = 2  # a comment")
    assert "code, script changed" in runner.cache_state("t", cache)
    # A record from before ``sources`` was kept is stale, not an error.
    record = cache / "t.json"
    record.write_text(json.dumps({"commit": "0" * 40}), encoding="utf-8")
    assert "predates sources" in runner.cache_state("t", cache)
    (cache / "t.pkl").unlink()
    assert runner.cache_state("t", cache) == "missing"


def test_a_draw_block_that_reads_a_new_page_name_stales_the_cache(
    tmp_path, monkeypatch
):
    runner = _runner()
    cache = _synthetic(runner, monkeypatch, tmp_path, "2")
    runner.compute("t", cache)
    assert runner.cache_state("t", cache) is None
    # the draw block is not in the cache's hash, yet it can no longer run from it
    _edit(tmp_path / "recipes" / "t.md", "ax.plot(xs)", "ax.plot(xs * value)")
    reason = runner.cache_state("t", cache)
    assert reason.startswith("stale")
    assert "reads new names ['value']" in reason
    with pytest.raises(RuntimeError, match=r"reads new names .*recompute"):
        runner.draw("t", cache, None)
    # a builtin it starts to read needs no page name
    _edit(
        tmp_path / "recipes" / "t.md", "ax.plot(xs * value)", "ax.plot(xs, lw=len(xs))"
    )
    assert runner.cache_state("t", cache) is None


def test_a_page_that_mixes_an_empty_fold_and_a_coded_one_is_refused(
    tmp_path, monkeypatch
):
    runner = _runner()
    empty = ":::{recipe-figure} t-other\n:::\n"
    page = PAGE_HEAD + "\n```text\n2\n```\n\n" + _fold() + "\n" + empty
    _synthetic(runner, monkeypatch, tmp_path, None, FOLDED_SCRIPT, page=page)
    with pytest.raises(ValueError, match=r"mixes empty folds \(t-other\).*\(t\)"):
        runner.empty_fold(page)
    with pytest.raises(ValueError, match="mixes empty folds"):
        runner.plan({}, page)  # so `check` and every command report it


def test_a_draw_that_fails_closes_its_figures_and_drops_what_it_kept(
    tmp_path, monkeypatch
):
    pytest.importorskip("matplotlib").use("Agg")
    import matplotlib.pyplot as plt

    runner = _runner()
    # two figures shown, one name in FIGURES: the count is checked before indexing
    two = _fold().replace("plt.show()", "plt.show()\nplt.figure()\nplt.show()")
    page = PAGE_HEAD + "\n```text\n2\n```\n\n" + two
    cache = _synthetic(runner, monkeypatch, tmp_path, None, FOLDED_SCRIPT, page=page)
    runner.compute("t", cache)
    with pytest.raises(ValueError, match=r"2 figures drawn, FIGURES names \['t'\]"):
        runner.draw("t", cache, None)
    assert plt.get_fignums() == []
    assert runner.KEPT == []
    # a second fold than names: the clear message, not an IndexError
    page = PAGE_HEAD + "\n```text\n2\n```\n\n" + _fold() + "\n" + _fold("t-more")
    cache = _synthetic(
        runner, monkeypatch, tmp_path / "b", None, FOLDED_SCRIPT, page=page
    )
    runner.compute("t", cache)
    with pytest.raises(ValueError, match=r"more figures than FIGURES names"):
        runner.draw("t", cache, None)
    assert runner.KEPT == []


def test_draw_refuses_a_stale_cache_and_asks_to_recompute(tmp_path, monkeypatch):
    runner = _runner()
    cache = _synthetic(runner, monkeypatch, tmp_path, "2")
    runner.compute("t", cache)
    _edit(tmp_path / "recipes" / "t.md", "value = 2", "value = 2  # a comment")
    with pytest.raises(RuntimeError, match=r"stale .*recompute"):
        runner.draw("t", cache, None)
    with pytest.raises(RuntimeError, match=r"missing.*recompute"):
        runner.draw("t", tmp_path / "elsewhere", None)


def test_compute_refuses_a_page_whose_output_differs_from_what_its_code_printed(
    tmp_path, monkeypatch
):
    runner = _runner()
    cache = _synthetic(runner, monkeypatch, tmp_path, "3")
    with pytest.raises(RuntimeError, match=r"t: .*output differs"):
        runner.compute("t", cache)
    assert not (cache / "t.pkl").exists()  # nothing is cached
    cache = _synthetic(runner, monkeypatch, tmp_path / "ok", "2")
    runner.compute("t", cache)
    assert (cache / "t.pkl").is_file()


def test_a_script_tolerance_loosens_the_output_check(tmp_path, monkeypatch):
    runner = _runner()
    # 2 against 2.001 differs by 5e-4 relative: over the default 1e-5, under 1e-3.
    cache = _synthetic(runner, monkeypatch, tmp_path, "2.001")
    with pytest.raises(RuntimeError, match="output differs"):
        runner.compute("t", cache)
    loose = SYNTHETIC_SCRIPT + "\nTOLERANCE = 1e-3\n"
    cache = _synthetic(runner, monkeypatch, tmp_path / "loose", "2.001", loose)
    runner.compute("t", cache)
    assert (cache / "t.pkl").is_file()


def test_a_stand_in_page_is_not_output_checked_and_its_hook_seeds_the_page(
    tmp_path, monkeypatch
):
    runner = _runner()
    page_reads_a_file = (
        "# T\n\n## S\n\n```python\n"
        'value = int(open("n.txt", encoding="utf-8").read()) + seed\n'
        "print(value)\n```\n\n" + _fold()
    )
    hook = (
        "\n\ndef build_stand_in(workdir):\n"
        '    (workdir / "n.txt").write_text("40", encoding="utf-8")\n'
        '    return {"seed": 2}\n'
    )
    cache = _synthetic(runner, monkeypatch, tmp_path, None, SYNTHETIC_SCRIPT + hook)
    (tmp_path / "recipes" / "t.md").write_text(page_reads_a_file, encoding="utf-8")
    runner.compute("t", cache)  # prints 42 with no output block: no complaint
    blob = pickle.loads((cache / "t.pkl").read_bytes())  # noqa: S301
    assert blob["t"]["values"]["xs"] == [42, 3]
    record = json.loads((cache / "t.json").read_text(encoding="utf-8"))
    ran = dp.examples(page_reads_a_file, folds=True)[:-1]  # all but the draw block
    assert record["sources"]["code"] == runner.blocks_hash([e.code for e in ran])


def test_the_runner_finds_the_stand_in_builders_in_tools():
    runner = _runner()
    tools = runner.ROOT / "tools"
    assert str(tools) in runner.sys.path
    import recipe_stand_ins

    assert Path(recipe_stand_ins.__file__).resolve().parent == tools.resolve()
    # the helpers a stand-in script imports, and theirs, are what its figure hashes
    files = runner.helper_files([(SCRIPTS / "periodic-cell.py").read_text("utf-8")])
    assert {"tools/recipe_stand_ins.py", "tools/structured_meshes.py"} <= set(files)


def test_a_cache_is_stale_when_a_helper_it_imports_changed(tmp_path, monkeypatch):
    runner = _runner()
    tools = tmp_path / "tools"
    tools.mkdir()
    (tools / "helper_t.py").write_text("EDGES = 10\n", encoding="utf-8")
    (tools / "deeper_t.py").write_text("N = 1\n", encoding="utf-8")
    (tools / "helper_t.py").write_text(
        "import deeper_t\n\nEDGES = 10\n", encoding="utf-8"
    )
    monkeypatch.syspath_prepend(str(tools))
    hook = (
        "import helper_t\n\n\ndef build_stand_in(workdir):\n"
        '    return {"seed": helper_t.EDGES}\n'
    )
    cache = _synthetic(runner, monkeypatch, tmp_path, None, hook + SYNTHETIC_SCRIPT)
    (tmp_path / "recipes" / "t.md").write_text(
        "# T\n\n## S\n\n```python\nvalue = seed\n```\n\n" + _fold(),
        encoding="utf-8",
    )
    runner.compute("t", cache)
    record = json.loads((cache / "t.json").read_text(encoding="utf-8"))
    assert set(record["sources"]["files"]) == {"tools/helper_t.py", "tools/deeper_t.py"}
    assert runner.cache_state("t", cache) is None
    # one byte of the helper of a helper: the arrays came from another mesh
    (tools / "deeper_t.py").write_text("N = 2\n", encoding="utf-8")
    state = runner.cache_state("t", cache)
    assert state == "stale (files: tools/deeper_t.py changed since compute)"
    (tools / "deeper_t.py").write_text("N = 1\n", encoding="utf-8")
    assert runner.cache_state("t", cache) is None


def test_the_files_a_page_fetches_are_hashed_with_its_sources(tmp_path, monkeypatch):
    runner = _runner()
    cache = _synthetic(
        runner,
        monkeypatch,
        tmp_path,
        None,
        SYNTHETIC_SCRIPT,
        page='# T\n\n## S\n\n```python\nimport gfem\n\ngfem.data.fetch("line.msh")\n'
        "value = 2\n```\n\n" + _fold(),
    )
    data = tmp_path / "docs" / "tutorials" / "data"
    data.mkdir(parents=True)
    (data / "line.msh").write_bytes(b"mesh")  # hashed from the runner's root
    runner.compute("t", cache)
    sources = json.loads((cache / "t.json").read_text(encoding="utf-8"))["sources"]
    assert list(sources["files"]) == ["docs/tutorials/data/line.msh"]


def test_line_endings_do_not_change_a_hash(tmp_path):
    runner = _runner()
    lf, crlf = tmp_path / "lf.py", tmp_path / "crlf.py"
    lf.write_bytes(b"a = 1\nb = 2\n")
    crlf.write_bytes(b"a = 1\r\nb = 2\r\n")
    assert runner.file_hash(lf) == runner.file_hash(crlf)
    assert runner.read_text(crlf) == "a = 1\nb = 2\n"


def test_the_plan_runs_the_page_to_the_last_fold_without_the_draw_blocks():
    runner = _runner()
    import docs_pages

    page = FOLDED_PAGE + "\n```python\nlater = 1\n```\n"
    items = runner.plan({"FIGURES": {}}, page)
    assert [(e.code.splitlines()[0], role) for e, role in items] == [
        ("value = 2", "page"),
        ("xs = [value, 3]", "sample"),
        ("import matplotlib.pyplot as plt", "draw"),
    ]
    # a page with no fold, or a fold of three blocks, has no plan
    with pytest.raises(ValueError, match="no :::"):
        runner.plan({}, PAGE_HEAD)
    three = FOLDED_PAGE.replace("\n:::\n", "\n```python\nz = 1\n```\n:::\n")
    with pytest.raises(ValueError, match="at most two"):
        runner.plan({}, three)
    assert docs_pages.folds(page)[0].draw.startswith("import matplotlib")


def test_the_plan_leaves_out_the_sections_of_skip():
    runner = _runner()
    page = (
        "# T\n\n## A\n\n```python\na = 1\n```\n\n## B\n\n```python\nb = 1\n```\n\n"
        "## C\n\n" + _fold("t", "xs = [a]")
    )
    items = runner.plan({"SKIP": ("B",)}, page)
    assert [e.code.splitlines()[0] for e, _ in items] == [
        "a = 1",
        "xs = [a]",
        "import matplotlib.pyplot as plt",
    ]


def test_free_names_are_what_a_block_reads_and_does_not_bind():
    runner = _runner()
    code = (
        "import numpy as np\nimport matplotlib.pyplot as plt\n\n"
        "def curve(t):\n    return np.sin(t) * gain\n\n"
        "fig, ax = plt.subplots()\nax.plot(xs, curve(xs), label=len(xs))\n"
    )
    assert runner.free_names(code) == ["gain", "xs"]


def test_a_name_read_before_the_block_binds_it_is_the_pages():
    runner = _runner()
    # x is read, then rebound: the page's x is needed; y is the block's own
    assert runner.free_names("x = x * 1e6\ny = 2\nprint(y)\n") == ["x"]
    assert runner.free_names("n += 1\n") == ["n"]
    assert runner.free_names("for i in range(3):\n    k = i\nprint(k)\n") == []
    assert runner.free_names("y = 2\nz = y + w\n") == ["w"]
    # a function that reads a name the block binds at module level reads its own
    assert runner.free_names("def f():\n    return a\n\na = 1\nf()\n") == []
    assert runner.free_names("def f():\n    return a\n\nf()\n") == ["a"]
    # the first iterable of a comprehension runs in the block's scope, in order
    assert runner.free_names("ys = [v for v in vs]\nvs = []\n") == ["vs"]
    assert runner.free_names("vs = []\nys = [v for v in vs]\n") == []
    # what a comprehension or lambda reads outside is read; its own targets are not
    assert runner.free_names("ys = [a * e for e in es]\n") == ["a", "es"]
    assert runner.free_names("f = lambda t, k=s: t * k * g\n") == ["g", "s"]
    assert runner.free_names("d = {k: v for k, v in zip(ks, w)}\n") == ["ks", "w"]
    assert runner.free_names("with open(path) as handle:\n    pass\n") == ["path"]


def test_a_page_name_that_shadows_a_builtin_is_the_pages():
    runner = _runner()
    code = "print(max(xs))\n"
    assert runner.free_names(code) == ["xs"]
    assert runner.free_names(code, {"max": 3.0, "xs": [1]}) == ["max", "xs"]
    frozen = runner.freeze("t", code, {"max": 3.0, "xs": [1]})
    assert set(frozen["values"]) == {"max", "xs"}


def clobbered_names(page):
    """``[(figure, name, start)]``: names a fold assigns that later page code reads.

    A reader runs every block of the page in reading order, the folded ones too, so
    a name a fold block assigns is the page's name from there on: later page code
    that reads it before assigning it again gets the fold's value, not its own.
    """
    runner = _runner()
    examples = dp.examples(page, folds=True)
    found = []
    for at, example in enumerate(examples):
        if example.figure is None:
            continue
        live = set(runner.scan(example.code)[1])
        for later in examples[at + 1 :]:
            if later.figure is not None:
                continue
            reads, assigned = runner.scan(later.code)
            found += [(example.figure, n, later.start) for n in sorted(live & reads)]
            live -= assigned
    return found


def test_a_name_a_fold_block_assigns_is_not_read_by_later_page_code():
    page = (
        "# T\n\n## S\n\n```python\nbody = 1\n```\n\n"
        ":::{recipe-figure} t\n```python\nbody = make(body)\nline = 2\n```\n:::\n\n"
        "```python\nprint(body)\nline = 3\nprint(line)\n```\n"
    )
    # body is read after the fold rebinds it; line is rebound by the page first
    assert [(f, n) for f, n, _ in clobbered_names(page)] == [("t", "body")]
    fixed = page.replace("body = make(body)", "shown = make(body)")
    assert clobbered_names(fixed) == []


@pytest.mark.parametrize("stem", sorted(p.stem for p in SCRIPTS.glob("*.py")))
def test_a_recipe_page_reads_no_name_that_a_fold_block_assigned(stem):
    page = (DOCS / "recipes" / f"{stem}.md").read_text(encoding="utf-8")
    assert clobbered_names(page) == []


def test_a_draw_blocks_names_are_frozen_with_modules_by_name():
    runner = _runner()
    code = "plt.plot(xs, np.sin(xs))\n"
    import matplotlib.pyplot as plt

    namespace = {"plt": plt, "np": np, "xs": np.arange(3.0), "other": 1}
    frozen = runner.freeze("t", code, namespace)
    assert frozen["modules"] == {"plt": "matplotlib.pyplot", "np": "numpy"}
    assert list(frozen["values"]) == ["xs"]
    with pytest.raises(NameError, match=r"reads \['ys'\]"):
        runner.freeze("t", "plt.plot(ys)\n", namespace)
    with pytest.raises(TypeError, match="sample it in the sample block"):
        runner.freeze("t", "print(handle)\n", {"handle": lambda: 1})


def _folded(runner, monkeypatch, tmp_path):
    cache = _synthetic(
        runner, monkeypatch, tmp_path, None, FOLDED_SCRIPT, page=FOLDED_PAGE
    )
    return cache


def test_a_folded_page_is_computed_then_drawn_with_sources_in_every_sidecar(
    tmp_path, monkeypatch
):
    pytest.importorskip("matplotlib").use("Agg")
    runner = _runner()
    cache = _folded(runner, monkeypatch, tmp_path)
    runner.compute("t", cache)
    record = json.loads((cache / "t.json").read_text(encoding="utf-8"))
    assert set(record["sources"]) == {"code", "script", "files"}  # no draw: restyle
    assert (cache / "t.pkl").is_file()
    runner.draw("t", cache, None)
    figures = tmp_path / "figures"
    assert {p.name for p in figures.iterdir()} == {
        "t-light.svg",
        "t-dark.svg",
        "t.json",
    }
    sidecar = json.loads((figures / "t.json").read_text(encoding="utf-8"))
    assert sidecar["alt"] == "A line"
    assert sidecar["sources"] == {
        **record["sources"],
        "draw": sidecar["sources"]["draw"],
    }
    assert sidecar["sources"]["draw"] == runner.sources_now("t")["draw"] is not None
    assert runner.stale("t") == []
    # restyling the draw block stales the figure, not the cache
    _edit(tmp_path / "recipes" / "t.md", "ax.plot(xs)", "ax.plot(xs, lw=3)")
    assert runner.cache_state("t", cache) is None
    (message,) = runner.stale("t")
    assert "draw changed" in message
    assert "just recipe-figures t" in message


def test_a_draw_block_in_another_style_is_refused_and_the_mapped_styles_set_the_size():
    pytest.importorskip("matplotlib").use("Agg")
    import matplotlib as mpl
    import matplotlib.pyplot as plt

    runner = _runner()
    real = (plt.style.use, plt.style.context)
    with runner.docs_matplotlib(3.0):
        plt.style.use("gfem.plot.dark")
        assert tuple(mpl.rcParams["figure.figsize"]) == (runner.WIDTH_IN, 3.0)
        assert mpl.rcParams["figure.constrained_layout.use"]
        with plt.style.context("gfem.plot.light"):
            assert tuple(mpl.rcParams["figure.figsize"]) == (runner.WIDTH_IN, 3.0)
        with pytest.raises(ValueError, match=r"gfem\.plot style"):
            plt.style.use("ggplot")
    assert (plt.style.use, plt.style.context) == real


def test_show_is_captured_for_matplotlib_figures_and_pyvista_plotters_in_order(
    monkeypatch,
):
    pytest.importorskip("matplotlib").use("Agg")
    import sys
    import types

    import matplotlib.pyplot as plt

    class Plotter:
        def show(self, *_args, **_kwargs):
            raise AssertionError("a real show")

    fake = types.SimpleNamespace(Plotter=Plotter, OFF_SCREEN=False)
    monkeypatch.setitem(sys.modules, "pyvista", fake)
    runner = _runner()
    plotter = Plotter()
    show = Plotter.show
    try:
        with runner.captured_shows() as shown:
            assert fake.OFF_SCREEN
            fig = plt.figure()
            plt.show()
            plt.show()  # a figure already shown is not shown twice
            plotter.show()
            other = plt.figure()
            plt.show()
        assert shown == [fig, plotter, other]
        assert not fake.OFF_SCREEN
        assert Plotter.show is show
    finally:
        plt.close("all")


def test_a_scene_keeps_float32_to_within_the_bits_it_drops():
    rf = _rf()
    values = np.array([1.0, -3.14159265358979, 2.5e-6, 7.0e5, np.nan, np.inf])
    coarse = rf._coarse(values)
    assert coarse.dtype == np.float32
    assert np.isnan(coarse[4])
    assert coarse[5] == np.inf
    finite = np.isfinite(values)
    # Clearing the last 5 of 23 mantissa bits truncates by under 2^(5-23) of the
    # value; the float32 rounding of the input adds under 2^-24 (both relative).
    bound = 2.0 ** (rf.SCENE_DROP_BITS - 23) + 2.0**-24
    relative = np.abs(coarse[finite] - values[finite]) / np.abs(values[finite])
    assert relative.max() < bound


def test_a_scene_is_written_from_float32_and_the_plotter_gets_its_data_back():
    pytest.importorskip("matplotlib").use("Agg")
    pv = pytest.importorskip("pyvista")
    rf = _rf()
    mesh = pv.Sphere()
    mesh.points = mesh.points.astype(np.float64)
    mesh["shown"] = np.linspace(0.0, 1.0, mesh.n_points)
    plotter = pv.Plotter(off_screen=True)
    actor = plotter.add_mesh(mesh, scalars="shown")
    try:
        with rf._single_precision(plotter):
            actor.mapper.update()
            inside = actor.mapper.GetInput()
            assert inside.GetPoints().GetData().GetDataTypeAsString() == "float"
            assert (
                inside.GetPointData().GetArray("shown").GetDataTypeAsString() == "float"
            )
        after = actor.mapper.GetInput()
        assert after.GetPoints().GetData().GetDataTypeAsString() == "double"
        assert after.GetPointData().GetArray("shown").GetDataTypeAsString() == "double"
        assert mesh.points.dtype == np.float64  # the page's own mesh is untouched
        # the mapper reads the very object the page gave it, not a copy of it
        selection = getattr(actor.mapper, "_active_scalars_algo", None)
        if selection is not None:
            assert selection.GetInputDataObject(0, 0) is mesh
        else:
            assert actor.mapper.GetInput() is mesh
    finally:
        plotter.close()


def test_a_figure_left_open_before_the_block_is_not_captured():
    pytest.importorskip("matplotlib").use("Agg")
    import matplotlib.pyplot as plt

    runner = _runner()
    plt.figure()  # the page left it open
    try:
        with runner.captured_shows() as shown:
            plt.show()
            assert shown == []
            drawn = plt.figure()
            plt.show()
        assert shown == [drawn]
    finally:
        plt.close("all")


def test_stale_is_pure_and_names_what_changed_and_how_to_redraw(tmp_path, monkeypatch):
    runner = _runner()
    page = (
        "# T\n\n## S\n\n```python\nvalue = 2\n```\n\n"
        + _fold()
        + "\n"
        + _fold("t-more")
    )
    script = (
        'FIGURES = {"t": {"height": 2.0, "alt": "A"}, '
        '"t-more": {"height": 2.0, "alt": "B"}}\n'
    )
    _synthetic(runner, monkeypatch, tmp_path, None, script, page=page)
    figures = tmp_path / "figures"
    figures.mkdir()
    assert "t: no sidecar" in runner.stale("t")[0]

    def write(name, sources):
        record = {"figure": name} if sources is None else {"sources": sources}
        (figures / f"{name}.json").write_text(json.dumps(record), encoding="utf-8")

    write("t", None)
    write("t-more", None)
    assert all("no sources recorded" in m for m in runner.stale("t"))
    good = runner.sources_now("t")
    assert good["draw"] is not None  # the draw blocks of the folds
    write("t", good)
    write("t-more", {**good, "code": "0" * 64})
    (message,) = runner.stale("t")
    assert "t-more records other sources than t" in message
    write("t-more", good)
    assert runner.stale("t") == []
    # a page edit that is not code, and line endings, stale nothing
    _edit(tmp_path / "recipes" / "t.md", "# T", "# Another title")
    page_file = tmp_path / "recipes" / "t.md"
    page_file.write_bytes(page_file.read_bytes().replace(b"\n", b"\r\n"))
    assert runner.stale("t") == []
    _edit(tmp_path / "recipes" / "t.md", "value = 2", "value = 3")
    (message,) = runner.stale("t")
    assert "code changed" in message
    assert "just recipe-figures t" in message
    _edit(tmp_path / "recipes" / "t.md", "value = 3", "value = 2")
    _edit(tmp_path / "scripts" / "t.py", '"A"', '"A."')
    assert "script changed" in runner.stale("t")[0]
    heavy = tmp_path / "scripts" / "t.py"
    heavy.write_text(script + "\nHEAVY = True\n", encoding="utf-8")
    write("t", runner.sources_now("t"))
    write("t-more", runner.sources_now("t"))
    assert runner.stale("t") == []
    _edit(tmp_path / "recipes" / "t.md", "value = 2", "value = 3")
    assert "--heavy" in runner.stale("t")[0]


def test_a_stale_check_runs_without_matplotlib_or_a_solve():
    import subprocess
    import sys

    code = (
        "import importlib.util, sys\n"
        "path = 'tools/recipe_figures.py'\n"
        "spec = importlib.util.spec_from_file_location('r', path)\n"
        "m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)\n"
        "m.stale('cross-sections')\n"
        "assert 'matplotlib' not in sys.modules, 'matplotlib was imported'\n"
    )
    done = subprocess.run(
        [sys.executable, "-c", code],
        cwd=DOCS.parent,
        capture_output=True,
        text=True,
        check=False,
    )
    assert done.returncode == 0, done.stderr


@pytest.mark.parametrize("stem", sorted(p.stem for p in SCRIPTS.glob("*.py")))
def test_a_figure_matches_the_sources_it_was_drawn_from(stem):
    runner = _runner()
    assert runner.stale(stem) == []


# --- fields, vectors, scenes and videos -----------------------------------------------


def _zero_problems(where, kind, field):
    """What is off in a magnitude or sensitivity field: 0 start or a log map."""
    norm, vmin = field["norm"], field["vmin"]
    if norm == "linear":
        return [f"{where}: a {kind} map starts at 0, not {vmin}"] if vmin != 0 else []
    if norm != "log":
        return [f"{where}: norm {norm!r} for a {kind} map"]
    problems = []
    if "log" not in (field.get("label") or ""):
        problems.append(f"{where}: a log map says so in its label")
    if (field.get("decades_span") or 0) < 3:
        problems.append(f"{where}: a log map spans three decades")
    return problems


def field_problems(record):
    """What is off in the ``fields`` of a sidecar against its kind rules."""
    problems = []
    for number, field in enumerate(record["fields"]):
        kind = field.get("kind")
        where = f"fields {number}"
        if kind not in KIND_RULES:
            problems.append(
                f"{where}: kind {kind!r} is not one of {sorted(KIND_RULES)}"
            )
            continue
        vmin, vmax, peak = field["vmin"], field["vmax"], field["data_max"]
        norm = field["norm"]
        if KIND_RULES[kind] == "symmetric":
            if norm != "linear" or vmin != -vmax:
                problems.append(f"{where}: a signed map is linear and symmetric")
            # A plot's limit is the data's maximum; a render's mapper range is
            # all that is checked (its scalars are float32). This compares the
            # record with the rule: that the figure drew them is the drawn_* check.
            if record["format"] != "render" and abs(vmax - peak) > 1e-6 * peak:
                problems.append(f"{where}: signed limit {vmax} is not max|F| = {peak}")
        elif KIND_RULES[kind] == "zero":
            problems += _zero_problems(where, kind, field)
        elif KIND_RULES[kind] == "cyclic":
            ok = (
                norm == "cyclic"
                and abs(vmin + np.pi) < 1e-9
                and abs(vmax - np.pi) < 1e-9
            )
            if not ok or field.get("floor") != 1e-2:
                problems.append(f"{where}: a phase map is cyclic over +-pi, floor 0.01")
        elif norm != "linear":
            problems.append(f"{where}: a temperature map is linear")
        # The limits a plot drew with are the limits it records (the sidecar writes
        # the same floats it read back from the norm); the span is the scale.
        for key, recorded in (("drawn_vmin", vmin), ("drawn_vmax", vmax)):
            if key in field and abs(field[key] - recorded) > 1e-12 * (vmax - vmin):
                problems.append(f"{where}: {key} {field[key]} is not {recorded}")
    return problems


def ramp_problems(record):
    """The colormaps a sidecar names against the ramps of its fields' kinds."""
    if record["format"] == "render" or not record["fields"]:
        return []
    problems = []
    kinds = {f.get("kind") for f in record["fields"]} - {None}
    stills = _module("gfem_stills")
    for theme in THEMES:
        wanted = {stills.ramp_name(k, theme) for k in kinds}
        if set(record["colormaps"][theme]) != wanted:
            problems.append(
                f"{theme}: colormaps {record['colormaps'][theme]} "
                f"are not {sorted(wanted)}"
            )
    return problems


def vector_problems(record):
    """What is off in the ``vectors`` of a sidecar, as messages."""
    problems = []
    for number, vec in enumerate(record["vectors"]):
        where = f"vectors {number}"
        if vec["style"] not in STYLES:
            problems.append(f"{where}: style {vec['style']!r}")
        if vec["colour"] not in {"ink", "magnitude"}:
            problems.append(f"{where}: colour {vec['colour']!r}")
        if "quantity" not in vec:
            # Drawn by gfem.plot.arrows: the registry knows the sample's
            # complexity, not its quantity: a complex field is drawn at a stated
            # phase, a real one (a flux) has none.
            if vec.get("complex") != isinstance(vec["phase"], (int, float)):
                problems.append(f"{where}: a complex field has a phase, a real none")
            continue
        quantity = vec["quantity"]
        if quantity in FLUX_QUANTITIES:
            if vec["phase"] is not None:
                problems.append(f"{where}: a {quantity} is time-averaged, no phase")
        elif quantity in GLYPH_QUANTITIES:
            if not isinstance(vec["phase"], (int, float)):
                problems.append(f"{where}: a {quantity} is drawn at a stated phase")
            if vec["style"] in {"streamlines", "tubes"}:
                problems.append(f"{where}: no streamlines of a raw complex {quantity}")
        else:
            problems.append(f"{where}: quantity {quantity!r}")
        if vec["style"] in {"streamlines", "tubes"} and quantity not in FLUX_QUANTITIES:
            problems.append(f"{where}: {vec['style']} are of a power flow or heat flux")
    return problems


def media_problems(record):
    """What is off in the ``media`` of a sidecar, before any file is read."""
    media = record["media"]
    problems = []
    if len(media) > 1 or not set(media) <= set(MEDIA_EXT):
        problems.append(f"media {media}: at most one of {sorted(MEDIA_EXT)}")
    if "scene" in media and record["format"] != "render":
        problems.append("a scene belongs to a render")
    if "video" in media:
        if record["format"] not in {"png", "render"}:
            problems.append("a loop's poster is a PNG or a render")
        if record["video"]["frames"] not in FRAME_RANGE:
            problems.append(f"{record['video']['frames']} frames: 24 to 32")
    return problems


def mp4_boxes(data, start=0, end=None):
    """The ``(type, offset, size)`` of the boxes of an MP4 between two offsets."""
    end = len(data) if end is None else end
    found = []
    while start + 8 <= end:
        size, kind = struct.unpack(">I4s", data[start : start + 8])
        if size == 1:
            size = struct.unpack(">Q", data[start + 8 : start + 16])[0]
        elif size == 0:
            size = end - start
        found.append((kind.decode("latin-1"), start, size))
        start += size
    return found


def _child(data, box, kind):
    """The first ``kind`` box inside ``box`` (a header of 8 bytes)."""
    _, offset, size = box
    return next(b for b in mp4_boxes(data, offset + 8, offset + size) if b[0] == kind)


def mp4_info(data):
    """The top-level boxes in order, ``avc1``, the video track's size and samples."""
    top = mp4_boxes(data)
    moov = next(b for b in top if b[0] == "moov")
    trak = _child(data, moov, "trak")
    tkhd = _child(data, trak, "tkhd")
    version = data[tkhd[1] + 8]
    # A tkhd body: version and flags, times (4 bytes each, 8 in version 1),
    # track id, a reserved word, the duration, then 52 bytes before width and height.
    at = tkhd[1] + 8 + 4 + (32 if version else 20) + 52
    width, height = (v >> 16 for v in struct.unpack(">II", data[at : at + 8]))
    stbl = _child(data, _child(data, _child(data, trak, "mdia"), "minf"), "stbl")
    stsd, stsz = _child(data, stbl, "stsd"), _child(data, stbl, "stsz")
    return {
        "order": [b[0] for b in top],
        "avc1": b"avc1" in data[stsd[1] : stsd[1] + stsd[2]],
        "size": (width, height),
        "samples": struct.unpack(">I", data[stsz[1] + 16 : stsz[1] + 20])[0],
    }


def video_problems(data, poster_size, frames):
    """What is off in an MP4's bytes against its poster and sidecar, as messages."""
    problems = []
    if len(data) > MAX_VIDEO:
        problems.append(f"{len(data):,d} B over {MAX_VIDEO:,d}")
    info = mp4_info(data)
    if info["order"].index("moov") > info["order"].index("mdat"):
        problems.append(f"boxes {info['order']}: moov after mdat, not faststart")
    if not info["avc1"]:
        problems.append("no avc1: not H.264")
    width, height = poster_size
    if info["size"] != (width, height + height % 2):
        problems.append(f"tkhd {info['size']} is not the poster's {poster_size}, even")
    if info["samples"] != frames:
        problems.append(f"{info['samples']} frames, the sidecar says {frames}")
    return problems


def scene_problems(path):
    """What is off in a ``.vtksz`` file, as messages."""
    problems = []
    if not zipfile.is_zipfile(path):
        problems.append(f"{path.name} is not a zip")
    if path.stat().st_size > MAX_SCENE:
        problems.append(f"{path.name}: {path.stat().st_size:,d} B over {MAX_SCENE:,d}")
    return problems


def _box(kind, size):
    return struct.pack(">I4s", 8 + len(size), kind.encode()) + size


def _mp4(order=("ftyp", "moov", "mdat"), size=(1200, 461), samples=32, avc1=True):
    """A minimal MP4: the boxes the checks read, with a 16.16 width and height."""
    tail = struct.pack(">II", size[0] << 16, size[1] << 16)
    tkhd = _box("tkhd", b"\0" * (4 + 20 + 52) + tail)  # version 0
    stsd = _box("stsd", b"\0" * 8 + (b"avc1" if avc1 else b"hvc1"))
    stsz = _box("stsz", b"\0" * 8 + struct.pack(">I", samples))
    stbl = _box("stbl", stsd + stsz)
    trak = _box("trak", tkhd + _box("mdia", _box("minf", stbl)))
    boxes = {"ftyp": b"isom", "moov": _box("mvhd", b"\0" * 4) + trak, "mdat": b"data"}
    return b"".join(_box(k, boxes.get(k, b"")) for k in order)


def test_an_mp4_is_read_for_its_box_order_codec_track_size_and_frames():
    info = mp4_info(_mp4())
    assert info == {
        "order": ["ftyp", "moov", "mdat"],
        "avc1": True,
        "size": (1200, 461),
        "samples": 32,
    }
    assert mp4_info(_mp4(order=("ftyp", "mdat", "moov")))["order"][1] == "mdat"
    assert mp4_info(_mp4(avc1=False))["avc1"] is False


def test_a_render_of_a_signed_field_saved_as_a_magnitude_fails():
    record = {
        "kind": "magnitude",
        "fields": [{"kind": "signed"}, {"kind": "magnitude"}],
    }
    assert pp.field_kind_problems(record) == [
        "fields 0: kind 'signed' is drawn on the 'magnitude' ramp it was saved with"
    ]
    assert pp.field_kind_problems({"kind": "signed", "fields": []}) == []
    assert pp.field_kind_problems({"kind": "signed"}) == []  # a card still: no fields


def test_a_loop_is_faststart_h264_the_posters_size_rounded_up_to_even_and_its_frames():
    good = _mp4(size=(1200, 462))
    assert video_problems(good, (1200, 461), 32) == []
    assert video_problems(good, (1200, 462), 32) == []
    assert any(
        "faststart" in p
        for p in video_problems(_mp4(order=("ftyp", "mdat", "moov")), (1200, 461), 32)
    )
    assert any("avc1" in p for p in video_problems(_mp4(avc1=False), (1200, 461), 32))
    assert any(
        "tkhd" in p for p in video_problems(_mp4(size=(1200, 460)), (1200, 461), 32)
    )
    assert any("frames" in p for p in video_problems(good, (1200, 461), 24))
    assert any(
        "over" in p for p in video_problems(good + b"x" * MAX_VIDEO, (1200, 461), 32)
    )


def test_encode_writes_a_faststart_h264_clip_of_even_size_and_is_repeatable(
    tmp_path, monkeypatch
):
    pytest.importorskip("imageio_ffmpeg")
    image = pytest.importorskip("PIL.Image")
    monkeypatch.syspath_prepend(str(DOCS / "_ext"))
    rf = _rf()
    frames = tmp_path / "frames"
    frames.mkdir()
    for k in range(32):  # 40 x 31: an odd height the encoder must pad
        grey = 40 + 4 * k
        image.new("RGB", (40, 31), (grey, grey, grey)).save(frames / f"{k:04d}.png")
    first, again = tmp_path / "a.mp4", tmp_path / "b.mp4"
    rf.encode(frames, first, "#f2f2f2")
    rf.encode(frames, again, "#f2f2f2")
    assert video_problems(first.read_bytes(), (40, 31), 32) == []
    # The same ffmpeg with the same flags: the bytes agree (stamps are off).
    assert first.read_bytes() == again.read_bytes()


def _loop_figure(mpl, frames):
    """A complex map and its `gfem.plot.loop` of ``frames`` frames (none for None)."""
    import matplotlib.pyplot as plt

    import gfem
    import gfem.plot

    x, field = _blob(21)
    sample = gfem.FieldSample(
        values=field,
        x=x * 1e-6,
        y=x * 1e-6,
        z=np.asarray(0.0),
        dims=("y", "x"),
        quantity="Ez",
        unit="V/m",
    )
    fig = plt.figure(figsize=(mpl.WIDTH_IN, 2.5), layout="constrained")
    image = gfem.plot.field(sample, ax=fig.subplots())
    return fig, None if frames is None else gfem.plot.loop(image, frames=frames)


def test_the_saver_encodes_the_animation_of_gfem_plot_loop_in_both_themes(
    mpl, tmp_path
):
    pytest.importorskip("imageio_ffmpeg")
    pytest.importorskip("PIL.Image")
    from PIL import Image

    fig, animation = _loop_figure(mpl, 8)
    save = mpl.Saver("t", tmp_path)
    record = save(fig, alt="A map.", frames=animation)
    # The clip has the animation's own 8 frames.
    assert record["video"]["frames"] == 8
    assert record["media"] == ["video"]
    assert record["video"]["fps"] == mpl.FPS
    for theme in ("light", "dark"):
        info = mp4_info((tmp_path / f"t-{theme}.mp4").read_bytes())
        assert info["samples"] == 8
        assert info["order"][:2] == ["ftyp", "moov"]  # faststart
        assert (tmp_path / f"t-{theme}.png").is_file()
    # the clips are checked as the committed ones are (8 frames, not 24 to 32)
    for theme in ("light", "dark"):
        with Image.open(tmp_path / f"t-{theme}.png") as poster:
            data = (tmp_path / f"t-{theme}.mp4").read_bytes()
            assert video_problems(data, poster.size, 8) == []


def test_the_poster_of_a_loop_is_the_still_a_figure_without_a_loop_gets(mpl, tmp_path):
    pytest.importorskip("imageio_ffmpeg")
    fig, animation = _loop_figure(mpl, 4)
    mpl.Saver("loop", tmp_path)(fig, alt="A map.", frames=animation)
    still, _ = _loop_figure(mpl, None)
    mpl.Saver("still", tmp_path)(still, alt="A map.")
    # the same drawing at frame 0 through the same renderer: the same bytes
    for theme in ("light", "dark"):
        assert (tmp_path / f"loop-{theme}.png").read_bytes() == (
            tmp_path / f"still-{theme}.png"
        ).read_bytes()


@pytest.mark.filterwarnings("ignore:Animation was deleted")
def test_the_tool_hangs_the_animation_of_a_draw_block_on_its_figure():
    pytest.importorskip("matplotlib").use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation

    runner = _runner()
    fig, other = plt.figure(), plt.figure()
    animation = FuncAnimation(fig, lambda _k: [], frames=2)
    runner._keep_loop(fig, [animation])
    runner._keep_loop(other, [animation])
    assert fig._recipe_loop is animation  # kept alive past the block's namespace
    assert other._recipe_loop is None
    with pytest.raises(ValueError, match="at most one loop"):
        runner._keep_loop(fig, [animation, FuncAnimation(fig, lambda _k: [], frames=2)])
    plt.close("all")


@pytest.mark.filterwarnings("ignore:Animation was deleted")
def test_an_animation_the_draw_block_never_binds_is_still_collected_and_kept():
    pytest.importorskip("matplotlib").use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation

    runner = _runner()
    real_init = FuncAnimation.__init__
    try:
        with runner.captured_shows() as shown:
            fig = plt.figure()
            # in a list, bound to no name of its own
            [FuncAnimation(fig, lambda _k: [], frames=2)]
            FuncAnimation(plt.figure(), lambda _k: [], frames=2)  # not even a list
            plt.show()
        assert len(shown.animations) == 2
        for figure in shown:
            runner._keep_loop(figure, shown.animations)
            assert figure._recipe_loop is not None
        assert FuncAnimation.__init__ is real_init  # the patch is undone
    finally:
        plt.close("all")


def _field(kind, **over):
    base = {
        "kind": kind,
        "norm": "linear",
        "vmin": 0.0,
        "vmax": 2.0,
        "data_max": 2.0,
        "complex": False,
        "decades_span": None,
        "floor": None,
        "label": "x (V)",
    }
    return {**base, **over}


def test_a_field_is_checked_against_the_rule_of_its_kind():
    plot = {"format": "png", "fields": [_field("signed", vmin=-2.0)]}
    assert field_problems(plot) == []
    for bad, text in (
        (_field("signed", vmin=-1.0), "symmetric"),
        (_field("signed", vmin=-3.0, vmax=3.0), "max|F|"),
        (_field("magnitude", vmin=0.5), "starts at 0"),
        (_field("magnitude", norm="log", label="x (V)", decades_span=3), "label"),
        (
            _field("magnitude", norm="log", label="x (V, log scale)", decades_span=2),
            "decades",
        ),
        (_field("phase", norm="cyclic", vmin=-3.0, vmax=3.0, floor=0.01), "cyclic"),
        (_field("phase", norm="cyclic", vmin=-np.pi, vmax=np.pi, floor=0.1), "cyclic"),
        (_field("temperature", norm="log"), "linear"),
        ({"kind": None}, "kind None"),
        (_field("bright"), "kind 'bright'"),
    ):
        problems = field_problems({"format": "png", "fields": [bad]})
        assert any(text in p for p in problems), (text, problems)
    good_log = _field("magnitude", norm="log", label="x (V, log scale)", decades_span=3)
    assert field_problems({"format": "png", "fields": [good_log]}) == []
    good_phase = _field("phase", norm="cyclic", vmin=-np.pi, vmax=np.pi, floor=0.01)
    assert field_problems({"format": "png", "fields": [good_phase]}) == []
    # A render's limit may differ from the data's maximum in float32: symmetry only.
    render = {"format": "render", "fields": [_field("signed", vmin=-2.0, data_max=2.1)]}
    assert field_problems(render) == []


def test_the_colormaps_of_a_plot_are_the_ramps_of_its_fields_kinds():
    record = {
        "format": "png",
        "fields": [_field("signed", vmin=-2.0), _field("magnitude")],
        "colormaps": {
            "light": ["gfem_magnitude", "gfem_signed"],
            "dark": ["gfem_magnitude_dark", "gfem_signed_dark"],
        },
    }
    assert ramp_problems(record) == []
    record["colormaps"]["dark"] = ["gfem_magnitude", "gfem_signed_dark"]
    assert any("dark" in p for p in ramp_problems(record))


def test_streamlines_are_of_fluxes_and_glyphs_of_a_field_have_a_phase():
    base = {"colour": "ink", "grid": [24, 24]}
    ok = [
        {"style": "streamlines", "quantity": "power flow", "phase": None, **base},
        {"style": "tubes", "quantity": "heat flux", "phase": None, **base},
        {"style": "quiver", "quantity": "field", "phase": 0.5, **base},
        {"style": "cones", "quantity": "displacement", "phase": 0, **base},
        {"style": "warp", "quantity": "displacement", "phase": 1.0, **base},
    ]
    assert vector_problems({"vectors": ok}) == []
    for bad, text in (
        (
            {"style": "streamlines", "quantity": "field", "phase": 0.0, **base},
            "no streamlines",
        ),
        (
            {"style": "tubes", "quantity": "displacement", "phase": 0.0, **base},
            "no streamlines",
        ),
        (
            {"style": "quiver", "quantity": "field", "phase": None, **base},
            "stated phase",
        ),
        (
            {"style": "quiver", "quantity": "power flow", "phase": 0.2, **base},
            "no phase",
        ),
        ({"style": "arrows", "quantity": "field", "phase": 0.0, **base}, "style"),
        (
            {
                "style": "quiver",
                "quantity": "field",
                "phase": 0.0,
                "colour": "red",
                "grid": [],
            },
            "colour",
        ),
        ({"style": "quiver", "quantity": "spin", "phase": 0.0, **base}, "quantity"),
    ):
        assert any(text in p for p in vector_problems({"vectors": [bad]})), text


def test_a_plots_drawn_limits_are_its_recorded_limits():
    record = {"format": "png", "fields": [_field("signed", vmin=-2.0)]}
    record["fields"][0].update(drawn_vmin=-2.0, drawn_vmax=2.0)
    assert field_problems(record) == []
    record["fields"][0]["drawn_vmax"] = 1.5
    assert any("drawn_vmax" in p for p in field_problems(record))


def test_arrows_drawn_by_gfem_plot_are_checked_by_their_complexity():
    base = {"style": "quiver", "colour": "ink"}
    ok = [
        {**base, "complex": True, "phase": 0.0},
        {**base, "complex": False, "phase": None},
    ]
    assert vector_problems({"vectors": ok}) == []
    for bad in (
        {**base, "complex": True, "phase": None},
        {**base, "complex": False, "phase": 0.5},
    ):
        assert any("phase" in p for p in vector_problems({"vectors": [bad]}))


def test_media_are_at_most_one_a_scene_of_a_render_a_loop_of_24_to_32_frames():
    assert media_problems({"media": [], "format": "svg"}) == []
    assert media_problems({"media": ["scene"], "format": "render"}) == []
    video = {"frames": 32, "fps": 16, "size_px": [1200, 462]}
    assert media_problems({"media": ["video"], "format": "png", "video": video}) == []
    for record, text in (
        (
            {"media": ["scene", "video"], "format": "render", "video": video},
            "at most one",
        ),
        ({"media": ["gif"], "format": "png"}, "at most one"),
        ({"media": ["scene"], "format": "png"}, "render"),
        ({"media": ["video"], "format": "svg", "video": video}, "poster"),
        (
            {"media": ["video"], "format": "png", "video": {**video, "frames": 48}},
            "24 to 32",
        ),
    ):
        assert any(text in p for p in media_problems(record)), text


def test_a_scene_is_a_zip_under_its_cap(tmp_path):
    good = tmp_path / "a.vtksz"
    with zipfile.ZipFile(good, "w") as archive:
        archive.writestr("index.json", "{}")
    assert scene_problems(good) == []
    plain = tmp_path / "b.vtksz"
    plain.write_bytes(b"not a zip")
    assert any("zip" in p for p in scene_problems(plain))
    big = tmp_path / "c.vtksz"
    with zipfile.ZipFile(big, "w") as archive:  # stored: an incompressible blob
        archive.writestr("blob", np.random.default_rng(0).bytes(MAX_SCENE + 1))
    assert any("over" in p for p in scene_problems(big))


# --- the site -----------------------------------------------------------------

RECIPES = [
    d for docs in dp.root_tree().values() for d in docs if d.startswith("recipes/")
]
TEXT = {doc: dp.source(doc).read_text(encoding="utf-8") for doc in RECIPES}
WITH_OUTPUT = {
    doc
    for doc, text in TEXT.items()
    if any(e.shown is not None for e in dp.examples(text))
}
WITH_FIGURE = {doc for doc, text in TEXT.items() if directives(text)}
NAMES = sorted(
    name for doc in sorted(WITH_FIGURE) for name, _, _ in directives(TEXT[doc])
)


def _stem_of(name):
    """The recipe stem of a figure name: the page that carries its directive."""
    (stem,) = [
        doc.split("/", 1)[1]
        for doc in WITH_FIGURE
        if name in {n for n, _, _ in directives(TEXT[doc])}
    ]
    return stem


def _sidecar(name):
    return json.loads((FIGURES / f"{name}.json").read_text(encoding="utf-8"))


def _extension(record):
    return "png" if record["format"] == "render" else record["format"]


def _module(name):
    spec = importlib.util.spec_from_file_location(name, DOCS / "_ext" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_the_recipes_are_found():
    assert "recipes/waveguide-dispersion" in RECIPES
    assert len(WITH_OUTPUT) > 40


@pytest.mark.parametrize("doc", sorted(WITH_FIGURE))
def test_the_directives_of_a_page_are_well_formed_and_placed(doc):
    stem = doc.split("/", 1)[1]
    assert page_problems(TEXT[doc], stem) == []


def test_no_figure_name_is_used_twice():
    assert len(NAMES) == len(set(NAMES))


def test_every_recipe_with_an_output_block_has_a_figure_or_an_allow_list_entry():
    problems = allow_list_problems(
        WITH_OUTPUT, WITH_FIGURE, INFRASTRUCTURE, PENDING, set(RECIPES)
    )
    assert problems == []


def _script_tree(path):
    return ast.parse(path.read_text(encoding="utf-8"))


def _literal(tree, name):
    """The string literals bound to ``name`` at the top of a script."""
    return [
        n.value.value
        for n in tree.body
        if isinstance(n, ast.Assign)
        and [t.id for t in n.targets if isinstance(t, ast.Name)] == [name]
        and isinstance(n.value, ast.Constant)
        and isinstance(n.value.value, str)
    ]


WITH_HOOK = {
    f"recipes/{p.stem}"
    for p in SCRIPTS.glob("*.py")
    if any(
        isinstance(n, ast.FunctionDef) and n.name == "build_stand_in"
        for n in _script_tree(p).body
    )
}


def test_the_stand_in_recipes_have_no_output_a_figure_and_a_hook():
    problems = stand_in_problems(
        STAND_IN, WITH_OUTPUT, WITH_FIGURE, WITH_HOOK, set(RECIPES)
    )
    assert problems == []


def test_the_stand_in_set_is_exactly_the_recipes_whose_script_has_a_hook():
    assert STAND_IN == WITH_HOOK


@pytest.mark.parametrize("path", sorted(SCRIPTS.glob("*.py")), ids=lambda p: p.stem)
def test_a_stand_in_hook_and_its_caption_come_together(path):
    tree = _script_tree(path)
    hooks = [
        n
        for n in tree.body
        if isinstance(n, ast.FunctionDef) and n.name == "build_stand_in"
    ]
    captions = _literal(tree, "STAND_IN")
    assert bool(hooks) == bool(captions), f"{path.name}: hook and STAND_IN go together"
    if hooks:
        assert [a.arg for a in hooks[0].args.args] == ["workdir"]
        (caption,) = captions
        assert 1 <= len(caption.split()) <= 30
        assert "$" not in caption
        assert not caption.endswith(".")


@pytest.mark.parametrize("path", sorted(SCRIPTS.glob("*.py")), ids=lambda p: p.stem)
def test_a_figure_script_belongs_to_a_page_with_a_directive_and_defines_its_api(path):
    doc = f"recipes/{path.stem}"
    assert doc in WITH_FIGURE, f"{path.name}: the page has no {{recipe-figure}}"
    tree = ast.parse(path.read_text(encoding="utf-8"))
    functions = {n.name: n for n in tree.body if isinstance(n, ast.FunctionDef)}
    if "compute" not in functions:  # converted: metadata only, the code is on the page
        assert "draw" not in functions, "a converted script has no draw"
        assert _literal(tree, "SECTION") == [], "a converted script has no SECTION"
        figures = next(
            ast.literal_eval(n.value)
            for n in tree.body
            if isinstance(n, ast.Assign)
            and [t.id for t in n.targets if isinstance(t, ast.Name)] == ["FIGURES"]
        )
        assert list(figures) == [name for name, _, _ in directives(TEXT[doc])]
        for name, entry in figures.items():
            if "height" in entry:  # a 3D render has none: the still has its own size
                assert 1.0 <= entry["height"] <= 8.0, f"{name}: height in inches"
            assert entry["alt"].strip(), f"{name}: alt text"
            assert set(entry) <= {"height", "alt", "dimensionless", "vectors"}
        assert all(m.group(0).startswith(":::") for _, _, m in directives(TEXT[doc]))
        return
    assert [a.arg for a in functions["compute"].args.args] == ["ns"]
    assert [a.arg for a in functions["draw"].args.args] == ["data", "save"]
    sections = [
        n.value.value
        for n in tree.body
        if isinstance(n, ast.Assign)
        and [t.id for t in n.targets if isinstance(t, ast.Name)] == ["SECTION"]
        and isinstance(n.value, ast.Constant)
        and isinstance(n.value.value, str)
    ]
    assert len(sections) == 1, "SECTION must be bound once to a string literal"
    headings = re.findall(r"^## (.+)$", TEXT[doc], re.MULTILINE)
    assert sections[0] in headings


@pytest.mark.parametrize("doc", sorted(WITH_FIGURE))
def test_a_page_with_a_directive_has_its_script(doc):
    assert (SCRIPTS / f"{doc.split('/', 1)[1]}.py").is_file()


@pytest.mark.parametrize("name", NAMES)
def test_a_figure_has_a_sidecar_and_both_themes(name):
    record = _sidecar(name)
    assert record["figure"] == name
    assert record["format"] in {"svg", "png", "render"}
    script = _literal(_script_tree(SCRIPTS / f"{_stem_of(name)}.py"), "STAND_IN")
    assert record.get("stand_in") == (script[0] if script else None)
    for theme in ("light", "dark"):
        assert (FIGURES / f"{name}-{theme}.{_extension(record)}").is_file()
        for medium in record["media"]:
            assert (FIGURES / f"{name}-{theme}.{MEDIA_EXT[medium]}").is_file()


def test_nothing_else_is_in_the_figures_directory():
    expected = set()
    for name in NAMES:
        record = _sidecar(name)
        for ext in (_extension(record), *(MEDIA_EXT[m] for m in record["media"])):
            expected |= {f"{name}-light.{ext}", f"{name}-dark.{ext}"}
        expected.add(f"{name}.json")
    found = {p.name for p in FIGURES.glob("*") if not p.name.startswith(".")}
    assert found == expected


# --- axes and units ---------------------------------------------------------------


def axis_problems(record):
    """The axes of a plot that lack a label or a unit, as messages."""
    problems = []
    declared = set(record["dimensionless"])
    for number, axes in enumerate(record["axes"]):
        for which in ("x", "y"):
            label = axes[which]
            if label is None:
                continue
            if not label:
                problems.append(f"axes {number} {which}: an axis without a label")
            elif not has_unit(label) and label not in declared:
                problems.append(
                    f"axes {number} {which}: {label!r} has no unit and is not "
                    "declared dimensionless"
                )
    return problems


def test_an_axis_needs_a_unit_or_a_dimensionless_declaration():
    record = {
        "dimensionless": ["group index $n_g$"],
        "axes": [
            {"x": None, "y": "group index $n_g$"},
            {"x": "wavelength (nm)", "y": "signal (a.u.)"},
            {"x": "", "y": "efficiency"},
        ],
    }
    assert axis_problems(record) == [
        "axes 1 y: 'signal (a.u.)' has no unit and is not declared dimensionless",
        "axes 2 x: an axis without a label",
        "axes 2 y: 'efficiency' has no unit and is not declared dimensionless",
    ]


@pytest.mark.parametrize("name", NAMES)
def test_every_axis_of_a_plot_has_a_label_with_a_unit(name):
    record = _sidecar(name)
    if record["format"] == "render":  # a 3D view has no axes
        return
    assert record["axes"], f"{name}: a plot with no axes"
    assert axis_problems(record) == []


# --- colours -----------------------------------------------------------------------


@pytest.mark.parametrize("name", NAMES)
def test_a_figure_draws_in_the_sites_colours(name):
    record = _sidecar(name)
    site = pp.site_colours()
    if record["format"] == "render":
        stills, scenes = _module("gfem_stills"), _module("gfem_scenes")
        for theme in ("light", "dark"):
            problems = pp.render_problems(
                FIGURES / f"{name}-{theme}.png",
                record,
                theme,
                size=stills.SIZE,
                bodies=stills.BODIES,
                ground=scenes.THEMES[theme]["ground"],
                ink=scenes.THEMES[theme]["ink"],
            )
            assert problems == []
        return
    for theme in ("light", "dark"):
        stray = set(record["colours"][theme]) - site[theme]
        assert not stray, (
            f"{name} {theme}: sidecar colours {sorted(stray)} off the site"
        )
    if record["format"] == "svg":
        for theme in ("light", "dark"):
            svg = (FIGURES / f"{name}-{theme}.svg").read_text(encoding="utf-8")
            assert "<image" not in svg, f"{name}-{theme}.svg embeds an image"
            stray = svg_colours(svg) - site[theme]
            assert not stray, f"{name}-{theme}.svg draws {sorted(stray)} off the site"
        return
    for theme in ("light", "dark"):
        maps = record["colormaps"][theme]
        assert maps, f"{name} {theme}: a PNG plot with no colormap"
        for cmap in maps:
            assert cmap in pp.RAMPS
            assert cmap.endswith("_dark") == (theme == "dark")
        entries = pp.palette(FIGURES / f"{name}-{theme}.png")
        ground = GROUNDS[theme]
        assert pp.corner(FIGURES / f"{name}-{theme}.png") == tuple(
            int(ground[i : i + 2], 16) for i in (1, 3, 5)
        ), f"{name} {theme}: a plot PNG starts on the ground {ground}"
        saturated = []
        for colour in record["colours"][theme]:
            rgb = tuple(int(colour[i : i + 2], 16) for i in (1, 3, 5))
            if max(rgb) - min(rgb) > pp.SATURATED:
                saturated.append(rgb)
        if any(cmap.startswith("gfem_phase") for cmap in maps):
            # A cyclic ramp covers every hue: the hue check cannot fail, so the
            # entries must lie on the ramps' curves or on mixes of them with greys.
            curve = np.concatenate([pp.ramp_samples(cmap) for cmap in maps])
            curve = np.concatenate([curve, np.array(saturated, float).reshape(-1, 3)])
            greys = [
                tuple(int(c[i : i + 2], 16) for i in (1, 3, 5))
                for c in site[theme]
                if max(int(c[i : i + 2], 16) for i in (1, 3, 5))
                - min(int(c[i : i + 2], 16) for i in (1, 3, 5))
                <= pp.SATURATED
            ]
            assert pp.off_curve(entries, curve, greys) == []
            continue
        hues = [h for cmap in maps for h in pp.ramp_hues(cmap)]
        hues += [pp.hue(rgb) for rgb in saturated]
        assert pp.off_ramp(entries, hues) == []


# --- quantity kinds, vectors, scenes and videos of the committed figures --------------


@pytest.mark.parametrize("name", NAMES)
def test_every_field_of_a_figure_follows_the_rule_of_its_quantity_kind(name):
    record = _sidecar(name)
    assert field_problems(record) == []
    assert ramp_problems(record) == []
    assert vector_problems(record) == []
    assert media_problems(record) == []


@pytest.mark.parametrize("name", NAMES)
def test_a_scene_and_a_loop_are_files_within_their_caps(name):
    record = _sidecar(name)
    for theme in THEMES:
        if "scene" in record["media"]:
            assert scene_problems(FIGURES / f"{name}-{theme}.vtksz") == []
        if "video" in record["media"]:
            poster = FIGURES / f"{name}-{theme}.png"
            data = (FIGURES / f"{name}-{theme}.mp4").read_bytes()
            problems = video_problems(
                data, pp.header(poster), record["video"]["frames"]
            )
            assert problems == [], f"{name} {theme}"
            assert record["video"]["size_px"] == list(mp4_info(data)["size"])


# --- sizes -----------------------------------------------------------------------


@pytest.mark.parametrize("name", NAMES)
def test_a_figure_has_the_width_of_the_figure_column_and_stays_under_its_cap(name):
    record = _sidecar(name)
    if record["format"] != "render":
        assert record["size_px"][0] == WIDTH_PX
    for theme in ("light", "dark"):
        path = FIGURES / f"{name}-{theme}.{_extension(record)}"
        assert path.stat().st_size <= MAX_BYTES[record["format"]], path.name
        if record["format"] == "svg":
            head = path.read_text(encoding="utf-8")[:1000]
            assert f'width="{SVG_WIDTH}"' in head, path.name
        elif record["format"] == "png":
            assert pp.header(path)[0] == PNG_WIDTH, path.name


def test_the_figures_directory_stays_under_its_totals():
    def total(suffixes):
        return sum(
            p.stat().st_size
            for p in FIGURES.glob("*")
            if p.is_file() and p.suffix in suffixes
        )

    assert total(FIGURE_SUFFIXES) <= MAX_TOTAL
    assert total((".vtksz",)) <= MAX_SCENES_TOTAL
    assert total((".mp4",)) <= MAX_VIDEOS_TOTAL


# --- the dark swap of a scene's ramps ------------------------------------------

# --- the dark swap of a scene's ramps ---------------------------------------------


def test_each_scalar_bar_follows_the_table_of_its_own_actor_in_the_dark_swap():
    pv = pytest.importorskip("pyvista")
    scenes = _module("gfem_scenes")
    key = scenes._table_key
    figures = scenes._figures()
    plotter = pv.Plotter(off_screen=True)
    spans = {"a": (0.0, 2.0), "b": (-1.0, 3.0), "c": (5.0, 7.0)}
    cmaps = {"a": "gfem_magnitude", "b": "gfem_signed", "c": "viridis"}
    actors = {}
    for k, (name, span) in enumerate(spans.items()):
        mesh = pv.Sphere(center=(2.0 * k, 0.0, 0.0))
        mesh[name] = mesh.points[:, 2]
        actors[name] = plotter.add_mesh(
            mesh,
            scalars=name,
            cmap=figures.ramp(cmaps[name]) if name != "c" else "viridis",
            clim=span,
            n_colors=17 if name == "a" else 256,
            nan_color="#123456" if name == "a" else "white",
            scalar_bar_args={"title": name},
        )
    before = {
        title: key(bar.GetLookupTable()) for title, bar in plotter.scalar_bars.items()
    }
    scenes._swap_ramps(plotter, "dark")
    tables = {name: actor.mapper.lookup_table for name, actor in actors.items()}
    for title, bar in plotter.scalar_bars.items():
        assert key(bar.GetLookupTable()) == key(tables[title]), (
            f"bar {title} is on another actor's table"
        )
    assert tables["a"].cmap.name == "gfem_magnitude_dark"
    assert tables["b"].cmap.name == "gfem_signed_dark"
    assert tables["c"].cmap.name == "viridis"  # not the site's: untouched
    assert key(tables["c"]) == before["c"]
    # the old table's range, number of colours and NaN colour are kept
    assert tuple(tables["a"].scalar_range) == spans["a"]
    assert tuple(tables["b"].scalar_range) == spans["b"]
    assert tables["a"].n_values == 17
    assert tuple(tables["a"].nan_color)[:3] == pytest.approx(
        (0x12 / 255, 0x34 / 255, 0x56 / 255)
    )


def test_git_gives_an_empty_string_without_a_git_executable(monkeypatch):
    runner = _runner()

    def missing(*_args, **_kwargs):
        raise FileNotFoundError(2, "The system cannot find the file specified")

    monkeypatch.setattr(runner.subprocess, "run", missing)
    assert runner.git("rev-parse", "HEAD") == ""


# --- a 3D draw block: the plotter it shows, read off its actors ----------------------


def _plane(pv, values, cmap, title="rise (K)"):
    """A plotter with one flat grid coloured by ``values`` and a grey body.

    The grids are returned too: a mapper holds its dataset weakly.
    """
    plotter = pv.Plotter(off_screen=True)
    x, y = np.meshgrid(np.linspace(0.0, 4.0, 5), np.linspace(0.0, 2.0, 3))
    plane = pv.StructuredGrid(x, y, np.zeros_like(x))
    plane["v"] = np.asarray(values, float).ravel(order="F")  # x fastest in pyvista
    plotter.add_mesh(plane, scalars="v", cmap=cmap, scalar_bar_args={"title": title})
    cube = pv.Cube()
    plotter.add_mesh(cube, color="lightgrey", opacity=0.25)
    return plotter, (plane, cube)


def test_a_plotters_fields_are_read_off_its_actors_and_its_vectors_are_declared():
    pv = pytest.importorskip("pyvista")
    import gfem.plot  # noqa: F401  (registers the gfem_<kind> colormaps)

    runner = _runner()
    values = np.linspace(0.5, 2.5, 15).reshape(3, 5)
    plotter, _alive = _plane(pv, values, "gfem_temperature")
    vectors = [{"style": "tubes", "quantity": "power flow", "phase": None}]
    assert runner.note_plotter(plotter, vectors) == "temperature"
    import gfem_recipe_figures as rf  # the module the tool noted into

    drawn = rf._DRAWN[plotter]
    (field,) = drawn["fields"]  # the grey body is no field
    assert field["kind"] == "temperature"
    assert (field["vmin"], field["vmax"]) == (0.5, 2.5)  # the mapper's drawn range
    assert field["data_max"] == 2.5
    assert field["label"] == "rise (K)"
    assert drawn["vectors"] == vectors
    plotter.close()


def test_a_colormap_that_is_not_gfems_or_two_kinds_in_one_render_are_refused():
    pv = pytest.importorskip("pyvista")
    import gfem.plot  # noqa: F401

    runner = _runner()
    plotter, _alive = _plane(pv, np.ones((3, 5)), "viridis")
    with pytest.raises(ValueError, match="one gfem colormap kind"):
        runner.note_plotter(plotter)
    other = pv.Sphere()
    other["w"] = other.points[:, 2]
    plotter, _alive = _plane(pv, np.ones((3, 5)), "gfem_signed")
    plotter.add_mesh(other, scalars="w", cmap="gfem_magnitude")
    with pytest.raises(ValueError, match="one gfem colormap kind"):
        runner.note_plotter(plotter)


PLOTTER_PAGE = (
    "# T\n\n## S\n\n```python\nvalue = 2\nprint(value)\n```\n\n```text\n2\n```\n\n"
    ":::{recipe-figure} t\n"
    "```python\nimport numpy as np\n\n"
    "rise = value * np.arange(15.0).reshape(3, 5)\n```\n\n"
    "```python\nimport numpy as np\nimport pyvista as pv\n\nimport gfem.plot\n\n"
    'plotter = pv.Plotter(theme=gfem.plot.theme("light"))\n'
    "x, y = np.meshgrid(np.linspace(0, 4, 5), np.linspace(0, 2, 3))\n"
    "plane = pv.StructuredGrid(x, y, np.zeros_like(x))\n"
    'plane["rise (K)"] = rise.ravel(order="F")\n'
    'plotter.add_mesh(plane, cmap="gfem_temperature", clim=(rise.min(), rise.max()))\n'
    'plotter.add_mesh(pv.Cube(), color="lightgrey", opacity=0.25)\n'
    "plotter.show()\n```\n"
    ":::\n"
)
PLOTTER_SCRIPT = (
    "FIGURES = {\n"
    '    "t": {\n'
    '        "alt": "A ramp",\n'
    '        "vectors": [\n'
    '            {"style": "tubes", "quantity": "power flow", "phase": None,\n'
    '             "colour": "ink", "grid": [3]},\n'
    "        ],\n"
    "    }\n"
    "}\n"
)


@pytest.mark.usefixtures("offscreen")
def test_a_3d_draw_block_is_cached_drawn_once_and_saved_as_stills_and_a_scene(
    tmp_path, monkeypatch
):
    # The draw block renders stills and exports a scene: with no OpenGL backend
    # VTK aborts the whole process there, so the fixture probes in a child first.
    pytest.importorskip("matplotlib").use("Agg")
    pytest.importorskip("trame_vtk")
    runner = _runner()
    cache = _synthetic(
        runner, monkeypatch, tmp_path, None, PLOTTER_SCRIPT, page=PLOTTER_PAGE
    )
    runner.compute("t", cache)
    runner.draw("t", cache, None)
    figures = tmp_path / "figures"
    assert {p.name for p in figures.iterdir()} == {
        f"t-{theme}.{ext}" for theme in ("light", "dark") for ext in ("png", "vtksz")
    } | {"t.json"}
    sidecar = json.loads((figures / "t.json").read_text(encoding="utf-8"))
    assert sidecar["format"] == "render"
    assert sidecar["kind"] == "temperature"
    assert sidecar["media"] == ["scene"]
    assert sidecar["alt"] == "A ramp"
    (field,) = sidecar["fields"]
    assert (field["kind"], field["vmin"], field["vmax"]) == ("temperature", 0.0, 28.0)
    assert field["label"] == "rise (K)"
    assert sidecar["vectors"] == [
        {"style": "tubes", "quantity": "power flow", "phase": None, "colour": "ink",
         "grid": [3]},
    ]  # fmt: skip
    assert sidecar["light"]["colormaps"] == ["gfem_temperature"]
    assert sidecar["dark"]["colormaps"] == ["gfem_temperature_dark"]
    assert sidecar["sources"] == runner.sources_now("t")
    assert (figures / "t-light.vtksz").stat().st_size <= MAX_SCENE
    assert runner.stale("t") == []


def test_a_page_with_doubled_carriage_returns_reads_as_the_same_page(
    tmp_path, monkeypatch
):
    # A page converted to CRLF twice (a Windows text-mode write of a CRLF page) ends
    # its lines in CR CR LF; the fence patterns need LF, so it must read as the page.
    runner = _runner()
    _synthetic(runner, monkeypatch, tmp_path, "2")
    page_file = tmp_path / "recipes" / "t.md"
    lf = page_file.read_bytes()
    page_file.write_bytes(lf.replace(b"\n", b"\r\r\n"))
    assert runner.read_text(page_file) == lf.decode("utf-8")
    assert runner.file_hash(page_file) == hashlib.sha256(lf).hexdigest()
    assert runner.plan(runner.metadata("t"), runner.read_text(page_file))
