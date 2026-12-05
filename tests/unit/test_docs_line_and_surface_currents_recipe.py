r"""The line-and-surface-currents recipe runs, and its words follow gfem.

docs/recipes/line-and-surface-currents.md runs nothing at docs build time.
This runs its executed blocks on the repository's own
docs/tutorials/data/pml_line.msh and checks what they print against the line's
closed forms (a feed's radiation resistance and half its power into the port,
a sheet's plane-wave power), its public names and glossary links, and ties
each item of its Limits to the refusal tests that hold it, so a new refusal
without a page line fails, and so does a page line without one.
"""

import re

import docs_pages as dp
import pytest

import gfem

PAGE = dp.DOCS / "recipes" / "line-and-surface-currents.md"
REFUSALS = (dp.ROOT / "tests" / "unit" / "test_current_sources.py",)
#: Each item of the page's Limits (its bold lead) -> the tests that refuse it.
LIMITS = {
    "Uniform currents on straight pieces": (
        "test_a_line_refuses_a_zero_length_or_a_non_finite_value",
        "test_a_surface_refuses_parallel_sides_and_a_normal_density",
    ),
    "Inside the lossless, isotropic domain": (
        "test_a_current_leaving_the_domain_is_refused",
        "test_a_current_in_a_layer_is_refused",
        "test_a_current_in_a_lossy_region_is_refused",
    ),
    "No Purcell factor for a current": ("test_a_current_has_no_purcell_factor",),
    "Traced current parameters on a uniform sweep only": (
        "test_a_traced_parameter_is_refused",
        "test_an_adaptive_sweep_refuses_a_traced_current",
    ),
}
#: The user glossary terms the page links.
TERMS = ("Current source", "Point dipole")


@pytest.fixture(scope="module")
def page():
    return PAGE.read_text(encoding="utf-8")


@pytest.fixture(scope="module")
def ran(tmp_path_factory):
    return dp.run_page(PAGE, tmp_path_factory.mktemp("currents_recipe"))


def test_the_page_downloads_the_layer_mesh(page):
    first = dp.examples(page)[0]
    assert 'gfem.data.fetch("pml_line.msh")' in first.code
    assert dp.repo_file("pml_line.msh").is_file()


def test_every_output_block_is_what_the_code_prints(ran):
    assert not dp.output_problems(ran), "\n".join(dp.output_problems(ran))


def test_the_currents_match_the_line_s_closed_forms(ran):
    text = "\n".join(e.printed for e in ran)
    wire = re.search(
        r"wire: P = (\S+) W, R = 2P/\|I\|\^2 = (\S+) ohm, beta = (\S+)", text
    )
    sheet = re.search(r"sheet: P = (\S+) W, .* = (\S+) W", text)
    power, resistance, beta = (float(v) for v in wire.groups())
    # The page prints four significant digits, so each printed value is good to a
    # relative 5e-5 (half a unit of the fourth digit, at worst for a leading 1);
    # the gates are 1e-3, set by the page's own precision and the order-3 mesh,
    # not by round-off. The sheet's power is about 4e-18 W, so every absolute
    # tolerance is stated as zero: a default one would pass anything.
    # R is the page's 2P/|I|^2 with I = 1 mA
    assert resistance == pytest.approx(2 * power / 1e-3**2, rel=1e-3, abs=0)
    # beta is a ratio near 1/2: an absolute gate of 1e-3 is a relative 2e-3
    assert beta == pytest.approx(0.5, rel=0, abs=1e-3)
    # the sheet emits eta |K|^2 A / 4; the order-3 line is good to 1e-4 here
    assert float(sheet[1]) == pytest.approx(float(sheet[2]), rel=1e-3, abs=0)
    # The reciprocal port waves are the solved columns' to the direct solve's
    # round-off, measured against the largest wave as the solve's backward error
    # is (normwise, as in test_reciprocal_port_waves): the sheet's wave is 3e-6
    # of the wire's, so a per-wave relative difference would amplify the same
    # absolute error 3e5 times on it, and the system's condition number times
    # the platform's PARDISO ordering decide that error (3e-15 to 7e-14 here
    # across MKL threading and reproducibility modes, 2.5e-9 per wave seen on
    # Windows). 1e-12 is the sibling test's gate: a few hundred times the
    # measured normwise spread, far below the page's four digits.
    assert float(re.findall(r"difference (\S+) of the largest", text)[0]) < 1e-12


def test_every_gfem_name_on_the_page_is_public(page):
    names = set(re.findall(r"\bgfem\.([A-Za-z_]\w*)", page))
    assert {"LineCurrent", "SurfaceCurrent", "purcell_factor"} <= names
    assert names - {"conventions", "plot"} <= set(gfem.__all__)


def test_the_page_passes_the_static_check(page):
    assert not dp.static_problems(page), dp.static_problems(page)


@pytest.mark.parametrize("term", TERMS)
def test_the_page_links_each_term(page, term):
    linked = set()
    for role in re.findall(r"\{term\}`([^`]+)`", page):
        explicit = re.search(r"<([^>]+)>\s*$", role)
        linked.add(" ".join((explicit[1] if explicit else role).split()).lower())
    assert term.lower() in linked


def test_the_limits_are_the_ones_listed_here(page):
    section = dp.section(page, "Limits")
    assert re.findall(r"^- \*\*(.+?)\*\*", section, re.MULTILINE) == list(LIMITS)


def test_every_refusal_test_has_a_limit_and_every_limit_its_tests():
    text = "\n".join(p.read_text(encoding="utf-8") for p in REFUSALS)
    found = r"^def (test_\w*(?:refuse|needs|no_purcell)\w*)"
    tests = set(re.findall(found, text, re.MULTILINE))
    tied = {t for names in LIMITS.values() for t in names}
    assert tied <= tests, tied - tests
    assert tests - tied == set(), tests - tied
