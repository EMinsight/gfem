"""Every recipe that prints a result shows a figure drawn in the site's colours.

A recipe figure is the light/dark pair of one plot or 3D view, written by
``just recipe-figures`` (tools/recipe_figures.py) from a script in
``docs/_figures`` and placed on its page by a one-line ``{recipe-figure}``
directive right after the output block it illustrates. This reads files only
(the standard library and numpy; no matplotlib, no Pillow, no gfem): it checks
that every recipe with an output block has a directive unless an allow-list
says why not, that the directives, scripts, sidecars and image files agree,
that every axis of a plot carries a label with a unit, that the drawn colours
are the site's, and that the files stay within their size caps.
"""

import ast
import importlib.util
import json
import re

import docs_pages as dp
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
PENDING = {
    "recipes/acousto-optic-shift",
    "recipes/brillouin-gain",
    "recipes/cad-parameter-gradient",
    "recipes/cross-sections",
    "recipes/crystal-kerr",
    "recipes/depletion-phase-shifter",
    "recipes/electro-optic-gradient",
    "recipes/electro-optic-phase",
    "recipes/electromagnetic-heating",
    "recipes/fabricable-layout",
    "recipes/far-field",
    "recipes/fit-measured-data",
    "recipes/free-carriers",
    "recipes/frequency-thickness-gradient",
    "recipes/heater-temperature",
    "recipes/incident-fields",
    "recipes/kerr-ring-bistability",
    "recipes/mechanical-modes",
    "recipes/mechanical-resonators",
    "recipes/metasurface-second-harmonic",
    "recipes/mode-cascade",
    "recipes/mode-shape-gradients",
    "recipes/multipoles",
    "recipes/optical-force",
    "recipes/optomechanical-coupling",
    "recipes/perfectly-matched-layer",
    "recipes/photon-pair-sources",
    "recipes/piezoelectric-admittance",
    "recipes/piezoelectric-gradient",
    "recipes/point-dipoles",
    "recipes/port-mode-gradient",
    "recipes/prepare-a-mesh",
    "recipes/raman-gain",
    "recipes/rational-model",
    "recipes/sax-circuit",
    "recipes/second-harmonic-generation",
    "recipes/solve-a-device",
    "recipes/thermal-gradient",
    "recipes/thermal-step-response",
    "recipes/thermo-optic-phase",
    "recipes/time-responses",
    "recipes/tolerance-report",
    "recipes/vortex-beam-torque",
    "recipes/waveguide-bends",
    "recipes/waveguide-nonlinearity",
}

# The caps keep the site small: the largest committed card is 148 KB, and
# about 60 recipes x 1.3 figures x 2 themes x 50 KB is about 8 MB.
MAX_BYTES = {"svg": 150 * 1024, "png": 300 * 1024, "render": 250 * 1024}
MAX_TOTAL = 12 * 1024 * 1024
WIDTH_PX = 600  # CSS px: the figure column of the site
SVG_WIDTH = "450pt"  # the same width in the SVG's own unit
PNG_WIDTH = 1200  # px: twice the CSS width, for HiDPI screens

NAME = re.compile(r"[a-z0-9]+(-[a-z0-9]+)*")
DIRECTIVE = re.compile(r"\{recipe-figure\}\s+(\S+)")
UNIT = re.compile(r"\(([^()]+)\)\s*$")
NOT_A_UNIT = {"a.u.", "arb. units", "au"}
HEX = re.compile(r"#[0-9a-fA-F]{6}(?![0-9a-zA-Z_])")


# --- pure helpers --------------------------------------------------------------


def has_unit(label):
    """Whether ``label`` ends in a parenthesised unit, an arbitrary one excluded."""
    found = UNIT.search(label)
    return bool(found) and found[1].strip() not in NOT_A_UNIT


def svg_colours(svg):
    """The lower-case ``#rrggbb`` colours written in an SVG's text."""
    return {c.lower() for c in HEX.findall(svg)}


def directives(page):
    """The ``{recipe-figure}`` fences of a page: [(name, body, match)]."""
    found = []
    for match in dp._FENCE.finditer(page):
        lang = DIRECTIVE.fullmatch(match["lang"].strip())
        if lang:
            found.append((lang[1], match["body"], match))
    return found


def page_problems(page, stem):
    """What is wrong with the directives of one page, as messages."""
    problems = []
    found = directives(page)
    if page.count("{recipe-figure}") != len(found):
        problems.append(
            "a {recipe-figure} outside a backtick fence of the form "
            "```{recipe-figure} name"
        )
    if len(found) > 2:
        problems.append(f"{len(found)} directives; at most two figures a page")
    fences = list(dp._FENCE.finditer(page))
    for name, body, match in found:
        if body.strip():
            problems.append(f"{name}: the directive takes no content")
        if name != stem and not re.fullmatch(
            re.escape(stem) + r"-[a-z0-9]+(-[a-z0-9]+)*", name
        ):
            problems.append(f"{name}: not the page stem or stem-word")
        before = [f for f in fences if f.start() < match.start()]
        if not (
            before
            and before[-1]["lang"].strip() in {"text", "python"}
            and not page[before[-1].end() : match.start()].strip()
        ):
            problems.append(f"{name}: not right after an output or a python block")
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


def test_a_directive_with_content_a_colon_fence_or_three_figures_fails():
    body = PAGE.replace("a\n```\n", "a\ncaption\n```\n")
    assert any("no content" in p for p in page_problems(body, "a"))
    colon = PAGE.replace("```{recipe-figure} a\n```", ":::{recipe-figure} a\n:::")
    assert any("outside a backtick fence" in p for p in page_problems(colon, "a"))
    many = PAGE + (SECOND + "\n```{recipe-figure} a-b\n```\n") * 2
    assert any("at most two" in p for p in page_problems(many, "a"))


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


@pytest.mark.parametrize("path", sorted(SCRIPTS.glob("*.py")), ids=lambda p: p.stem)
def test_a_figure_script_belongs_to_a_page_with_a_directive_and_defines_its_api(path):
    doc = f"recipes/{path.stem}"
    assert doc in WITH_FIGURE, f"{path.name}: the page has no {{recipe-figure}}"
    tree = ast.parse(path.read_text(encoding="utf-8"))
    functions = {n.name: n for n in tree.body if isinstance(n, ast.FunctionDef)}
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
    for theme in ("light", "dark"):
        assert (FIGURES / f"{name}-{theme}.{_extension(record)}").is_file()


def test_nothing_else_is_in_the_figures_directory():
    expected = set()
    for name in NAMES:
        ext = _extension(_sidecar(name))
        expected |= {f"{name}.json", f"{name}-light.{ext}", f"{name}-dark.{ext}"}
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
        hues = [h for cmap in maps for h in pp.ramp_hues(cmap)]
        for colour in record["colours"][theme]:
            rgb = tuple(int(colour[i : i + 2], 16) for i in (1, 3, 5))
            if max(rgb) - min(rgb) > pp.SATURATED:
                hues.append(pp.hue(rgb))
        entries = pp.palette(FIGURES / f"{name}-{theme}.png")
        assert pp.off_ramp(entries, hues) == []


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


def test_the_figures_directory_stays_under_its_total():
    total = sum(p.stat().st_size for p in FIGURES.glob("*") if p.is_file())
    assert total <= MAX_TOTAL
