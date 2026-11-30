"""The patch-antenna tutorial quotes only values its own closing cell asserts.

The page's prose rounds the numbers its cells print (resonances, the match,
directivity, gain and efficiency, the gradient and its finite difference, the
Newton history and the tuned dimensions). The docs build executes no notebook,
so a quoted number that drifted from the code would stay on the site; the CI
tutorials job re-executes the page, and its last code cell asserts each quoted
value against the computed one, and the bands the physics must stay in. This
reads the committed notebook only: every number the closing cell asserts is
quoted in the prose, and the committed outputs are those of a run that reached
that cell without an error.
"""

import json
import re
from pathlib import Path

import pytest

NOTEBOOK = Path(__file__).parents[2] / "docs" / "tutorials" / "patch-antenna.ipynb"
# a decimal literal: -26.4, 10.199, 1.5e-6 (integers are counts, not values)
NUMBER = re.compile(r"-?\d+\.\d+(?:e-?\d+)?")


@pytest.fixture(scope="module")
def cells():
    return json.loads(NOTEBOOK.read_text(encoding="utf-8"))["cells"]


def _source(cell):
    return "".join(cell["source"])


def _code(cells):
    return [c for c in cells if c["cell_type"] == "code"]


def _prose(cells):
    text = " ".join(_source(c) for c in cells if c["cell_type"] == "markdown")
    text = text.replace("\u2212", "-")
    # a value in LaTeX, $1.5\times10^{-6}$, reads as the code's 1.5e-6
    return re.sub(r"(\d+\.\d+)\\times ?10\^\{(-?\d+)\}", r"\1e\2", text)


def test_the_closing_cell_asserts_the_quoted_values(cells):
    closing = _source(_code(cells)[-1])
    assert len(re.findall(r"\bassert_\w+\(", closing)) >= 8, "too few checks"
    tolerances = set(re.findall(r"(?:atol|rtol)=([-\d.e]+)", closing))
    # comments derive the bounds and may cite numbers; only code asserts
    code = re.sub(r"#[^\n]*", "", closing)
    asserted = set(NUMBER.findall(code)) - tolerances
    quoted = set(NUMBER.findall(_prose(cells)))
    assert sorted(asserted - quoted) == [], "asserted but not quoted in the prose"


def test_the_closing_cell_asserts_the_physics_bands(cells):
    closing = _source(_code(cells)[-1])
    for band in (
        "0.06",  # printed resonance above the cavity model, as a fraction
        "5.5",  # directivity band, dBi
        "0.90",  # radiation efficiency band
        "0.03",  # the far-field integral against the radiated power
        "1e-4",  # gradient against the finite difference
        "-30",  # Newton's target, dB
        "1e-9",  # gain = directivity times efficiency
    ):
        assert band in closing, band
    assert "assert_array_less(len(history) - 1, 5)" in closing, "Newton step count"


def test_the_committed_run_reached_the_closing_cell(cells):
    code = _code(cells)
    assert all(c["execution_count"] is not None for c in code), "not executed"
    errors = [o for c in code for o in c["outputs"] if o["output_type"] == "error"]
    assert errors == []


def test_the_page_carries_its_figures_and_its_card_cell(cells):
    code = _code(cells)
    shown = [c for c in code if any("data" in o for o in c["outputs"])]
    assert len(shown) >= 7, "the plan, the 3D views and the plots"
    tagged = [c for c in code if "card" in c["metadata"].get("tags", ())]
    assert len(tagged) == 1


def test_the_page_cites_the_design_example_and_uses_the_exact_speed_of_light(cells):
    prose = _prose(cells)
    assert "Examples 14.1 and 14.3" in prose
    assert "4th ed." in prose
    sources = " ".join(_source(c) for c in _code(cells))
    assert "from scipy.constants import c" in sources
    assert not re.search(r"\b2\.99\d*e8\b|\b3e8\b|\b3\.0e8\b", sources)


def test_the_next_section_links_the_far_field_and_cad_recipes(cells):
    nxt = _prose(cells).split("## Next", 1)[1]
    for page in ("far-field", "cad-parameter-gradient"):
        assert f"{{doc}}`../recipes/{page}`" in nxt, page
