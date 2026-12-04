r"""The point-dipole recipe runs, and its words follow gfem.

docs/recipes/point-dipoles.md runs nothing at docs build time. This runs its
executed blocks on the repository's own docs/tutorials/data/pml_line.msh and
checks what they print against the page and against the physics: a dipole
in the middle of a TEM line sends half its power each way (beta = 1/2), the
power split adds up, and the best orientation is along the line's field.
It checks the page's bulk power formulas against gfem's, its public names
and glossary links, and ties each item of its Limits to the refusal tests
that hold it, so a new refusal without a page line fails, and so does a page
line without one.
"""

import math
import re

import docs_pages as dp
import numpy as np
import pytest
import scipy.constants as const

import gfem
from gfem import _purcell

PAGE = dp.DOCS / "recipes" / "point-dipoles.md"
REFUSALS = (
    dp.ROOT / "tests" / "unit" / "test_dipoles.py",
    dp.ROOT / "tests" / "unit" / "test_current_sources.py",
)
#: Refusal tests the traced-current slice adds; empty once it has.
PENDING = ()
#: Each item of the page's Limits (its bold lead) -> the tests that refuse it.
LIMITS = {
    "A position inside one lossless, isotropic material": (
        "test_a_dipole_refuses_a_position_without_a_bulk_power",
        "test_a_dipole_refuses_a_material_field",
        "test_a_dipole_refuses_an_excluded_volume",
        "test_a_magnetic_dipole_refuses_like_an_electric_one",
    ),
    "No boundary or sheet face": (
        "test_a_dipole_refuses_a_boundary_or_sheet_face",
        "test_a_dipole_refuses_a_port_face",
        "test_a_dipole_refuses_the_boundary_of_the_solve_domain",
    ),
    "A power side clear of the dipole": (
        "test_power_flow_refuses_a_side_whose_element_layer_holds_a_dipole",
    ),
    "Port waves alone under `source_fields=False`": (
        "test_source_fields_false_refuses_an_adaptive_incident_field",
        "test_source_fields_false_needs_a_port_with_a_defined_wave",
        "test_source_fields_false_without_an_excited_port_refuses_keep_fields",
        "test_a_dipole_without_its_field_refuses_purcell_e_field_and_far_field",
    ),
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
#: Refusal tests of the measurement's input, not limits of the dipole.
INPUT_CHECKS = (
    "test_the_purcell_factor_needs_a_dipole",
    "test_the_purcell_factor_refuses_an_incident_field",
)
#: The user glossary terms the page links.
TERMS = (
    "Point dipole",
    "Source",
    "Emitted power",
    "Bulk power",
    "Purcell factor",
    "Beta factor",
    "Radiative efficiency",
)


@pytest.fixture(scope="module")
def page():
    return PAGE.read_text(encoding="utf-8")


@pytest.fixture(scope="module")
def ran(tmp_path_factory):
    return dp.run_page(PAGE, tmp_path_factory.mktemp("dipole_recipe"))


def test_the_page_downloads_the_layer_mesh():
    first = dp.examples(PAGE.read_text(encoding="utf-8"))[0]
    assert 'gfem.data.fetch("pml_line.msh")' in first.code
    assert dp.repo_file("pml_line.msh").is_file()


def test_every_output_block_is_what_the_code_prints(ran):
    assert not dp.output_problems(ran), "\n".join(dp.output_problems(ran))


def _printed(ran, section):
    (example,) = [e for e in ran if e.section == section]
    return dp.numbers(example.printed)


def test_the_line_takes_half_the_power_each_way(ran):
    power, _, guided, beta = _printed(ran, "Place a dipole")
    assert beta == pytest.approx(0.5, abs=1e-3)
    assert guided == pytest.approx(power / 2, rel=1e-3, abs=0)


def test_the_power_split_adds_up(ran):
    numbers = _printed(ran, "Where the power goes")
    assert numbers[-2] == pytest.approx(1.0, abs=1e-7)  # sum / P
    assert numbers[-1] == 1.0  # lossless: every watt leaves


def test_the_best_orientation_is_along_the_line_field(ran):
    numbers = _printed(ran, "The best orientation")
    np.testing.assert_allclose(numbers[:3], [0.0, 1.0, 0.0], atol=1e-3)
    power = _printed(ran, "Place a dipole")[0]
    assert numbers[3] == pytest.approx(power, rel=1e-3, abs=0)


def test_the_page_formulas_are_gfem_s_bulk_power(page):
    # the page's P0 for each kind, written out, against gfem's
    omega, size = 2 * math.pi * 3e14, 1e-30
    mu0, c = const.mu_0, const.c
    eps_r, mu_r = 2.25, 1.0
    n = math.sqrt(eps_r * mu_r)
    electric = gfem.ElectricDipole("p", position=(0, 0, 0), moment=(0, 0, size))
    magnetic = gfem.MagneticDipole("m", position=(0, 0, 0), moment=(0, 0, size))
    written = {
        electric: mu0 * mu_r * n * omega**4 * size**2 / (12 * math.pi * c),
        magnetic: mu0 * eps_r * n * omega**4 * size**2 / (12 * math.pi * c**3),
    }
    assert r"\frac{\mu_0 \mu_r n\, \omega^4 |p|^2}{12 \pi c}" in page
    assert r"\frac{\mu_0 \varepsilon_r n\, \omega^4 |m|^2}{12 \pi c^3}" in page
    for dipole, value in written.items():
        got = float(_purcell.bulk_power(dipole, omega, eps_r=eps_r, mu_r=mu_r))
        assert got == pytest.approx(value, rel=1e-8, abs=0)


def test_every_gfem_name_on_the_page_is_public(page):
    names = set(re.findall(r"\bgfem\.([A-Za-z_]\w*)", page))
    assert {"ElectricDipole", "MagneticDipole", "purcell_factor"} <= names
    assert names - {"shape", "conventions", "plot"} <= set(gfem.__all__)


def test_the_page_passes_the_static_check(page):
    assert not dp.static_problems(page), dp.static_problems(page)


@pytest.mark.parametrize("term", TERMS)
def test_the_page_links_each_dipole_term(page, term):
    linked = set()
    for role in re.findall(r"\{term\}`([^`]+)`", page):
        explicit = re.search(r"<([^>]+)>\s*$", role)
        linked.add(" ".join((explicit[1] if explicit else role).split()).lower())
    assert term.lower() in linked


def _limits(page):
    section = dp.section(page, "Limits")
    return re.findall(r"^- \*\*(.+?)\*\*", section, re.MULTILINE)


def test_the_limits_are_the_ones_listed_here(page):
    assert _limits(page) == list(LIMITS)


def test_every_refusal_test_has_a_limit_and_every_limit_its_tests():
    text = "\n".join(p.read_text(encoding="utf-8") for p in REFUSALS)
    found = r"^def (test_\w*(?:refuse|needs|no_purcell)\w*)"
    tests = set(re.findall(found, text, re.MULTILINE))
    tied = {t for names in LIMITS.values() for t in names}
    assert tied <= tests | set(INPUT_CHECKS) | set(PENDING), tied - tests
    assert tests - tied == set(INPUT_CHECKS), tests - tied


def test_the_currents_match_the_line_s_closed_forms(ran):
    section = [e.printed for e in ran if e.section == "Line and surface currents"]
    text = "\n".join(section)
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
    # the reciprocal port waves are the solved columns' to the direct solve
    assert float(re.findall(r"difference (\S+) relative", text)[0]) < 1e-9


def test_the_map_has_the_column_s_power_and_the_lines_phase(ran):
    guided = _printed(ran, "Place a dipole")[2]
    _, low, high, slope = _printed(ran, "Many positions: port waves by reciprocity")
    assert low == pytest.approx(guided, rel=1e-3, abs=0)
    assert high == pytest.approx(guided, rel=1e-3, abs=0)
    assert slope == pytest.approx(-1.0, abs=1e-4)


def test_the_reciprocity_formula_is_on_the_page_and_holds(page):
    assert (
        r"b_i = -\frac{i\omega}{4}\,\mathbf{p}\cdot\mathbf{E}_i(\mathbf{r}_0)" in page
    )
    mesh = gfem.Mesh.from_gmsh(str(dp.repo_file("pml_line.msh")), length_unit="um")
    air = gfem.Material()
    model = gfem.Model(
        mesh,
        materials={"air": air, "pml": air},
        boundaries=[gfem.PEC("plates")],
        ports=[gfem.WavePort("p1", "port")],
        pml=gfem.PML("pml"),
    )
    f0 = const.c / 1e-6
    options = gfem.SolverOptions(order=3, linear_solver="direct")
    positions = [(0.07e-6, 0.13e-6, 0.5e-6), (0.07e-6, 0.13e-6, 1.1e-6)]
    moment = (0, 1e-30, 0)
    row = [
        gfem.ElectricDipole(f"z{i}", position=r, moment=moment)
        for i, r in enumerate(positions)
    ]
    reciprocal = gfem.solve(
        model,
        gfem.Driven(f0, excite=(), sources=row, source_fields=False),
        options=options,
    )
    columns = gfem.solve(
        model, gfem.Driven(f0, excite=(), sources=row), options=options
    )
    b = np.asarray(reciprocal.port_waves)[0, 0]
    # the page claims the solved source fields' own port waves, up to the
    # linear solve's accuracy: the direct factorization on this small order-3
    # line leaves about 1e-9 relative (not reciprocity), so the floor is 1e-8
    np.testing.assert_allclose(
        b, np.asarray(columns.port_waves)[0, 0], rtol=0, atol=1e-8 * abs(b).max()
    )
    # and the formula, from the field of port p1 fed 1 W
    fed = gfem.solve(
        model, gfem.Driven(f0, excite=("p1",), keep_fields=True), options=options
    )
    omega = 2 * math.pi * f0
    for value, r in zip(b, positions, strict=True):
        field = fed.e_field(f0, "p1").at(np.array(r))
        written = -1j * omega / 4 * (np.asarray(moment) @ field)
        assert value == pytest.approx(written, rel=1e-6, abs=0)
