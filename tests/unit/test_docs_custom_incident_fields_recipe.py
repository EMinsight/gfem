"""The custom-incident-fields recipe runs, and its words follow gfem.

docs/recipes/custom-incident-fields.md runs nothing at docs build time. This
runs its executed blocks on the repository's own docs/tutorials/data/sphere.msh
and compares what they print with the page; checks that its two functions are
the plane wave they claim to be; checks its public names; and ties each item
of its Limits to the refusal tests that hold it, so a new refusal without a
page line fails, and so does a page line without one.
"""

import ast
import re

import docs_pages as dp
import numpy as np
import pytest

import gfem
from gfem._engine import incident

PAGE = dp.DOCS / "recipes" / "custom-incident-fields.md"
REFUSALS = (
    dp.ROOT / "tests" / "unit" / "test_driven_result_sources.py",
    dp.ROOT / "tests" / "unit" / "test_incident_solve.py",
    dp.ROOT / "tests" / "unit" / "test_incident_field_parameters.py",
    dp.ROOT / "tests" / "unit" / "test_incident_tabulated.py",
)
#: Each item of the page's Limits (its bold lead) -> the tests that refuse it.
LIMITS = {
    "Traced field parameters": (
        "test_a_numpy_function_is_refused_before_anything_is_factored",
        "test_the_parameters_are_refused_on_an_adaptive_sweep",
        "test_a_reader_of_the_field_refuses_traced_parameters",
    ),
    "Port waves alone under `source_fields=False`": (
        "test_an_adaptive_incident_field_is_refused_by_source_fields_false",
        "test_reciprocal_incident_gradients_under_ranks_are_refused",
        "test_reciprocal_incident_plane_heights_are_refused",
    ),
    "A table fits one solve": (
        "test_another_order_is_refused",
        "test_moved_nodes_are_refused",
        "test_a_frequency_that_was_not_tabulated_is_refused",
        "test_walls_of_another_model_are_refused",
        "test_the_node_gradient_is_refused",
        "test_a_traced_frequency_is_refused",
        "test_a_result_of_an_incident_function_cannot_be_written",
        "test_an_incident_field_cannot_be_written",
        "test_a_job_with_an_incident_field_cannot_be_written",
    ),
}
TERMS = ("Incident field", "Scatterer")


@pytest.fixture(scope="module")
def page():
    return PAGE.read_text(encoding="utf-8")


@pytest.fixture(scope="module")
def ran(tmp_path_factory):
    return dp.run_page(PAGE, tmp_path_factory.mktemp("custom_incident_recipe"))


def test_the_page_downloads_the_sphere_mesh(page):
    first = dp.examples(page)[0]
    assert 'gfem.data.fetch("sphere.msh")' in first.code
    assert dp.repo_file("sphere.msh").is_file()


def test_every_output_block_is_what_the_code_prints(ran):
    assert not dp.output_problems(ran), "\n".join(dp.output_problems(ran))


def test_the_page_s_function_is_its_plane_wave(page):
    (block,) = [b for b in dp.blocks(page, "python") if "def te_wave" in b]
    namespace = {"np": np, "gfem": gfem, "theta": np.radians(30)}
    exec(compile(block, str(PAGE), "exec"), namespace)  # noqa: S102
    wave = gfem.PlaneWave("te", theta=np.radians(30), phi=0.0, polarization="TE")
    points = np.random.default_rng(1).uniform(-1e-6, 1e-6, (7, 3))
    background = gfem.Background([gfem.Material()])
    f = 3e14
    np.testing.assert_allclose(
        namespace["te_wave"](points, f),
        incident._incident.values(wave, background, points, f),
        rtol=1e-12,
    )


def test_the_page_s_traced_function_is_its_plane_wave(page):
    (block,) = [b for b in dp.blocks(page, "python") if "def te_angle" in b]
    namespace = {"np": np, "gfem": gfem}
    # only the function: the block's solve is run by the page's examples
    exec(compile(block.split("def energy")[0], str(PAGE), "exec"), namespace)  # noqa: S102
    theta = np.pi - np.radians(30)
    wave = gfem.PlaneWave("te", theta=theta, phi=0.0, polarization="TE")
    points = np.random.default_rng(1).uniform(-1e-6, 1e-6, (7, 3))
    background = gfem.Background([gfem.Material()])
    f = 3e14
    got = namespace["te_angle"](points, f, {"theta": theta})
    # one phase of order 1e1 rad evaluated two ways: a few hundred ulps
    np.testing.assert_allclose(
        np.asarray(got),
        incident._incident.values(wave, background, points, f),
        rtol=1e-12,
        atol=1e-12,
    )


def test_every_gfem_name_on_the_page_is_public(page):
    names = set(re.findall(r"\bgfem\.([A-Za-z_]\w*)", page))
    assert {"IncidentField", "TabulatedIncidentField", "Driven"} <= names
    assert names - {"plot"} <= set(gfem.__all__)
    assert not dp.static_problems(page), dp.static_problems(page)


@pytest.mark.parametrize("term", TERMS)
def test_the_page_links_each_term(page, term):
    linked = set()
    for role in re.findall(r"\{term\}`([^`]+)`", page):
        explicit = re.search(r"<([^>]+)>\s*$", role)
        linked.add(" ".join((explicit[1] if explicit else role).split()).lower())
    assert term.lower() in linked


def _tests():
    names = set()
    for path in REFUSALS:
        tree = ast.parse(path.read_text(encoding="utf-8"))
        names |= {
            node.name
            for node in tree.body
            if isinstance(node, ast.FunctionDef) and node.name.startswith("test_")
        }
    return names


def test_each_limit_on_the_page_has_its_refusal_test(page):
    section = dp.section(page, "Limits")
    assert sorted(re.findall(r"^- \*\*([^*]+)\*\*", section, re.MULTILINE)) == sorted(
        LIMITS
    )
    tests = _tests()
    for limit, names in LIMITS.items():
        assert set(names) <= tests, (limit, sorted(set(names) - tests))
