"""The card stills on disk are the ones their sidecars record.

``docs/_static/cards/<still>-{light,dark}.png`` and ``<still>.json`` are
written by ``just stills`` (docs/_ext/gfem_stills.py). This reads files only:
it renders nothing and needs neither PyVista nor Pillow, so the PNG header and
the corner pixel are decoded with the standard library. It checks that the
files come in complete sets, that each sidecar draws from the site's palette
(the ramps of ``gfem.plot._rules.RAMPS``, the bodies' grey and the ground of the
theme), that the PNG is the size and the ground the sidecar says, that every
tutorial has exactly one ``card`` cell and a script, and the pure helpers that
frame a still.
"""

import ast
import importlib.util
import json
import re
import struct
import zlib
from pathlib import Path

import numpy as np
import png_palette as pp
import pytest

DOCS = Path(__file__).resolve().parents[2] / "docs"
CARDS = DOCS / "_static" / "cards"
TUTORIALS = sorted((DOCS / "tutorials").glob("*.ipynb"))


def _module(name):
    spec = importlib.util.spec_from_file_location(name, DOCS / "_ext" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


stills = _module("gfem_stills")
scenes = _module("gfem_scenes")


def test_a_green_pixel_is_off_a_red_and_blue_ramp():
    hues = pp.ramp_hues("gfem_signed")
    assert len(hues) == 2
    assert pp.off_ramp([(242, 242, 242), (181, 38, 47), (42, 120, 214)], hues) == []
    # A mix of a stop and the ground keeps its hue; direct green does not.
    assert pp.off_ramp([(200, 150, 152)], hues) == []  # spans 50, hue 357 deg
    assert pp.off_ramp([(40, 200, 60)], hues) == [(40, 200, 60)]


def test_the_hue_wraps_at_red():
    assert pp.off_ramp([(200, 40, 60)], [5.0]) == []  # 350 deg is 15 deg from 5 deg
    assert pp.off_ramp([(200, 40, 100)], [5.0]) != []  # 340 deg is 25 deg away


def test_a_green_entry_in_the_png_palette_fails_whatever_the_sidecar_says(tmp_path):
    path = tmp_path / "p.png"
    path.write_bytes(_png([bytes([0, 1])], 2, 3, bytes([242, 242, 242, 40, 200, 60])))
    assert pp.off_ramp(pp.palette(path), pp.ramp_hues("gfem_magnitude")) == [
        (40, 200, 60)
    ]


def test_the_palette_reader_returns_the_plte_entries(tmp_path):
    path = tmp_path / "p.png"
    path.write_bytes(_png([bytes([0, 1])], 2, 3, bytes([1, 2, 3, 4, 5, 6])))
    assert pp.palette(path) == [(1, 2, 3), (4, 5, 6)]


def _png(rows, width, colour, palette=None, *, depth=8, filter_byte=0):
    raw = b"".join(
        bytes([filter_byte if i == 0 else 0]) + row for i, row in enumerate(rows)
    )
    ihdr = struct.pack(">IIBBBBB", width, len(rows), depth, colour, 0, 0, 0)

    def chunk(kind, body):
        return (
            struct.pack(">I", len(body))
            + kind
            + body
            + struct.pack(">I", zlib.crc32(kind + body))
        )

    out = pp.SIGNATURE + chunk(b"IHDR", ihdr)
    if palette:
        out += chunk(b"PLTE", palette)
    return out + chunk(b"IDAT", zlib.compress(raw)) + chunk(b"IEND", b"")


@pytest.mark.parametrize("filter_byte", range(5))
def test_the_corner_reader_ignores_the_filter_of_the_first_row(tmp_path, filter_byte):
    # Every filter predicts from neighbours that are zero on the first pixel of
    # the first row, so its stored byte is the pixel.
    palette = bytes([10, 20, 30, 242, 242, 242])
    path = tmp_path / "p.png"
    path.write_bytes(
        _png([bytes([1, 0]), bytes([0, 0])], 2, 3, palette, filter_byte=filter_byte)
    )
    assert pp.corner(path) == (242, 242, 242)
    path.write_bytes(_png([bytes([5, 6, 7, 8, 9, 10])], 2, 2, filter_byte=filter_byte))
    assert pp.corner(path) == (5, 6, 7)
    path.write_bytes(
        _png([bytes([5, 6, 7, 255, 9, 10, 11, 255])], 2, 6, filter_byte=filter_byte)
    )
    assert pp.corner(path) == (5, 6, 7)
    assert pp.header(path) == (2, 1)


def test_the_corner_reader_unpacks_a_palette_of_few_colours(tmp_path):
    # 2-bit pixels: the first pixel is the top two bits of the first byte.
    palette = bytes([0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9])
    path = tmp_path / "p.png"
    path.write_bytes(_png([bytes([0b10_00_01_11])], 4, 3, palette, depth=2))
    assert pp.corner(path) == (4, 5, 6)


# --- the frame of a still ----------------------------------------------------------


def _scene(shape=(160, 300), box=(40, 30, 120, 90), ground=(242, 242, 242)):
    image = np.empty((*shape, 3), dtype=np.uint8)
    image[:] = ground
    x0, y0, x1, y1 = box
    image[y0:y1, x0:x1] = (181, 38, 47)
    return image


def test_the_content_box_is_the_pixels_that_differ_from_the_ground():
    image = _scene()
    image[0, 0] = (
        244,
        242,
        242,
    )  # within the tolerance of the ground: round-off of a render
    assert stills.content_box(image, (242, 242, 242)) == (40, 30, 120, 90)


def test_a_render_of_nothing_but_the_ground_is_an_error():
    with pytest.raises(ValueError, match="nothing"):
        stills.content_box(_scene(box=(0, 0, 0, 0)), (242, 242, 242))


def _contains(outer, inner):
    """Whether the box ``outer`` holds ``inner``, each edge on its own."""
    left, top, right, bottom = outer
    x0, y0, x1, y1 = inner
    return left <= x0 and top <= y0 and right >= x1 and bottom >= y1


def test_containment_compares_every_edge_not_the_corner_lexicographically():
    # A tuple comparison would accept this crop: its left edge is outside the
    # content, which settles (left, top) <= (x0, y0) whatever the top is.
    assert not _contains((0, 20, 100, 80), (10, 10, 50, 50))
    assert not _contains((0, 0, 100, 40), (10, 10, 50, 50))
    assert _contains((0, 0, 100, 80), (10, 10, 50, 50))


@pytest.mark.parametrize(
    "box",
    [(40, 30, 120, 90), (0, 0, 1000, 100), (10, 10, 20, 400), (5, 5, 6, 6)],
)
def test_the_crop_box_is_16_by_10_with_the_margin_and_contains_the_content(box):
    left, top, right, bottom = stills.crop_box(box)
    width, height = right - left, bottom - top
    assert width * 10 == height * 16  # integers: the ratio is exact
    x0, y0, x1, y1 = box
    # The content fits the frame shrunk by the margin on each side. Rounding
    # the crop's corners to whole pixels moves each edge by at most half a
    # pixel, so the check allows one pixel in all.
    shrink = 1 - 2 * stills.MARGIN
    assert x1 - x0 <= shrink * width + 1
    assert y1 - y0 <= shrink * height + 1
    assert _contains((left, top, right, bottom), box)
    assert (left + right) / 2 == pytest.approx((x0 + x1) / 2, abs=1)
    assert (top + bottom) / 2 == pytest.approx((y0 + y1) / 2, abs=1)


def test_the_tall_content_sets_the_crop_height_and_the_wide_content_its_width():
    wide = stills.crop_box((0, 0, 1600, 100))
    tall = stills.crop_box((0, 0, 100, 1000))
    assert wide[2] - wide[0] == pytest.approx(1600 / (1 - 2 * stills.MARGIN), abs=8)
    assert tall[3] - tall[1] == pytest.approx(1000 / (1 - 2 * stills.MARGIN), abs=8)


def test_the_anchor_index_hashes_the_source_the_kernel_sees(tmp_path):
    import hashlib

    def cell(source, tags=()):
        return {"cell_type": "code", "source": source, "metadata": {"tags": list(tags)}}

    notebook = {
        "cells": [cell(["a = 1\n", "b = 2"]), cell(["plot()\n", "show()"], ["card"])]
    }
    (tmp_path / "one.ipynb").write_text(json.dumps(notebook), encoding="utf-8")
    expected = hashlib.sha256(b"plot()\nshow()").hexdigest()
    assert stills.anchors(tmp_path) == {expected: "one"}


# --- the files -----------------------------------------------------------------------


def _stems():
    files = {"light": set(), "dark": set(), "json": set()}
    for path in CARDS.glob("*"):
        if path.name.startswith("."):  # .DS_Store and the like
            continue
        if path.suffix == ".json":
            files["json"].add(path.stem)
        elif path.name.endswith(("-light.png", "-dark.png")):
            files[path.stem.rsplit("-", 1)[1]].add(path.stem.rsplit("-", 1)[0])
        else:
            pytest.fail(f"{path.name} is neither a still nor its sidecar")
    return files


def test_every_still_has_both_pngs_and_a_sidecar_and_nothing_is_left_over():
    files = _stems()
    assert files["json"], "no still found"
    assert files["light"] == files["json"]
    assert files["dark"] == files["json"]


SIDECARS = sorted(CARDS.glob("*.json"))


@pytest.mark.parametrize("path", SIDECARS, ids=lambda p: p.stem)
def test_a_sidecar_names_its_still_and_a_known_kind(path):
    record = json.loads(path.read_text(encoding="utf-8"))
    assert record["still"] == path.stem
    assert record["kind"] in stills.KINDS


@pytest.mark.parametrize("path", SIDECARS, ids=lambda p: p.stem)
def test_a_sidecar_camera_is_the_preset_unless_it_declares_an_override(path):
    camera = json.loads(path.read_text(encoding="utf-8"))["camera"]
    record = json.loads(path.read_text(encoding="utf-8"))
    preset = stills.PRESET
    assert camera["view_angle_deg"] == preset["view_angle_deg"]
    assert camera["up"] == preset["up"]
    if record.get("camera_override"):  # only the direction may change
        return
    assert camera == preset


@pytest.mark.parametrize("path", SIDECARS, ids=lambda p: p.stem)
@pytest.mark.parametrize("theme", ["light", "dark"])
def test_a_png_draws_from_the_sites_palette_in_the_size_its_sidecar_records(
    path, theme
):
    # What the sidecar says is not what was drawn: the helper reads the pixels.
    record = json.loads(path.read_text(encoding="utf-8"))
    problems = pp.render_problems(
        CARDS / f"{path.stem}-{theme}.png",
        record,
        theme,
        size=stills.SIZE,
        bodies=stills.BODIES,
        ground=scenes.THEMES[theme]["ground"],
    )
    assert not problems, problems


# --- the scripts and anchors ---------------------------------------------------


def _anchors(path):
    cells = json.loads(path.read_text(encoding="utf-8"))["cells"]
    return [c for c in cells if "card" in c.get("metadata", {}).get("tags", ())]


@pytest.mark.parametrize("path", TUTORIALS, ids=lambda p: p.stem)
def test_every_tutorial_has_exactly_one_card_anchor_that_is_an_executed_code_cell(path):
    anchors = _anchors(path)
    assert len(anchors) == 1, f"{path.name} has {len(anchors)} cells tagged card"
    assert anchors[0]["cell_type"] == "code"
    assert anchors[0]["execution_count"] is not None


@pytest.mark.parametrize("path", TUTORIALS, ids=lambda p: p.stem)
def test_every_tutorial_has_a_card_script_defining_card(path):
    script = DOCS / "_stills" / f"{path.stem}.py"
    assert script.is_file(), f"docs/_stills/{path.stem}.py is missing"
    tree = ast.parse(script.read_text(encoding="utf-8"))
    functions = {n.name: n for n in tree.body if isinstance(n, ast.FunctionDef)}
    assert "card" in functions, f"{script.name} defines no card(ns)"
    assert [a.arg for a in functions["card"].args.args] in (["ns"], ["_ns"])


@pytest.mark.parametrize("path", TUTORIALS, ids=lambda p: p.stem)
def test_every_tutorial_has_a_still(path):
    for suffix in ("-light.png", "-dark.png", ".json"):
        assert (CARDS / f"{path.stem}{suffix}").is_file(), (
            f"{path.stem}{suffix} is missing"
        )


def test_no_two_tutorials_tag_the_same_source():
    # The kernel recognises the card cell by the hash of its source alone.
    sources = [_anchors(p)[0]["source"] for p in TUTORIALS if _anchors(p)]
    assert len({"".join(s) for s in sources}) == len(sources)


def test_no_tagged_source_is_also_the_source_of_another_code_cell():
    # Not only between anchors: any code cell of any tutorial with the same
    # text would run the card script of the tagged one.
    tagged = {}
    for path in TUTORIALS:
        for cell in _anchors(path):
            tagged["".join(cell["source"])] = path.name
    for path in TUTORIALS:
        cells = json.loads(path.read_text(encoding="utf-8"))["cells"]
        for cell in cells:
            if cell["cell_type"] != "code":
                continue
            source = "".join(cell["source"])
            if source in tagged and "card" not in cell.get("metadata", {}).get(
                "tags", ()
            ):
                pytest.fail(
                    f"{path.name}: an untagged cell repeats the card cell of "
                    f"{tagged[source]}"
                )


def _section_stills():
    stills_named = set()
    for page in sorted((DOCS / "physics").glob("*.md")):
        found = re.search(
            r"^still:\s*(\S+)\s*$", page.read_text(encoding="utf-8"), re.MULTILINE
        )
        if found:
            stills_named.add(found.group(1).strip("'\""))
    return stills_named


def test_every_card_script_is_anchored_or_a_section_still():
    stems = {p.stem for p in TUTORIALS}
    scripts = sorted(p.stem for p in (DOCS / "_stills").glob("*.py"))
    assert scripts
    standalone = [s for s in scripts if s not in stems]
    named = _section_stills()
    for stem in standalone:
        assert (CARDS / f"{stem}.json").is_file(), f"{stem}.py has no still"
        if (DOCS / "physics").is_dir():  # the section pages name the standalone stills
            assert stem in named, (
                f"{stem}.py is neither anchored by a tutorial nor a section still"
            )


@pytest.mark.parametrize(
    ("name", "theme", "expected"),
    [
        ("gfem_magnitude", "dark", "gfem_magnitude_dark"),
        ("gfem_magnitude_dark", "dark", "gfem_magnitude_dark"),
        ("gfem_signed_dark", "light", "gfem_signed"),
        ("gfem_phase", "light", "gfem_phase"),
        ("magma", "dark", None),  # not the site's: left as it is
        ("viridis", "light", None),
    ],
)
def test_theme_ramp_swaps_a_site_ramp_to_the_theme_and_leaves_others(
    name, theme, expected
):
    assert scenes.theme_ramp(name, theme) == expected


def test_every_theme_ramp_answer_is_a_registered_ramp():
    figures = _module("gfem_figures")
    for name in figures.RAMPS:
        for theme in ("light", "dark"):
            assert scenes.theme_ramp(name, theme) in figures.RAMPS
