"""The vortex-beam torque recipe runs, and its words follow gfem.

docs/recipes/vortex-beam-torque.md runs nothing at docs build time. This runs
its executed blocks on the repository's own docs/tutorials/data/sphere.msh,
compares what they print with the page, and checks the physics it states: the
torque along the axis is m P_abs / omega with m = charge + spin, to the
discretization error of the mesh at two orders.
"""

import re
import shutil
import urllib.request

import docs_pages as dp
import numpy as np
import pytest

import gfem

PAGE = dp.DOCS / "recipes" / "vortex-beam-torque.md"
TERMS = ("Laguerre-Gaussian beam", "Topological charge", "Stress shell")
#: The discretization error of tau_z / (m P_abs / omega) - 1 over the page's beams
#: with m != 0, and of |tau_z| omega / P_abs for the beam with m = 0, by order
#: (the sphere.msh mesh is fixed, so the order is the refinement).
#: Measured on one thread (rcp_1, lcp_2, rcp_m2 | lcp_1): order 2 gives
#: +1.92e-2, -1.13e-2, -2.05e-2 | -8.7e-3; order 3 gives +2.9e-3, -9.1e-4,
#: -1.15e-3 | -5.7e-4. The error is the mesh's, set by the fixed .msh and the
#: element order: the threaded factorization changes the solve by about 1e-12
#: relative (round-off), nine orders under it, so the gate is the measured
#: maximum with about 50 % margin, which also covers a different platform's
#: BLAS, and stays an order under the wrong-m error (a factor 2 for the
#: next m, at least 50 %).
TOLERANCE = {2: (3e-2, 1.3e-2), 3: (4.5e-3, 1e-3)}


@pytest.fixture(scope="module")
def page():
    return PAGE.read_text(encoding="utf-8")


@pytest.fixture(scope="module")
def ran(tmp_path_factory):
    return dp.run_page(PAGE, tmp_path_factory.mktemp("vortex_recipe"))


@pytest.fixture(scope="module")
def namespace(ran, tmp_path_factory, monkeypatch_module):
    tmp_path = tmp_path_factory.mktemp("vortex_recipe_ns")

    def urlretrieve(url, filename):
        shutil.copy(dp.MESHES[url], tmp_path / filename)

    monkeypatch_module.setattr(urllib.request, "urlretrieve", urlretrieve)
    monkeypatch_module.chdir(tmp_path)
    space = {}
    for example in ran:
        exec(compile(example.code, str(PAGE), "exec"), space)  # noqa: S102
    return space


@pytest.fixture(scope="module")
def monkeypatch_module():
    with pytest.MonkeyPatch.context() as patch:
        yield patch


def _ratios(space, result):
    """tau_z omega / P_abs of each beam of the page, with its m."""
    model, f, omega = space["model"], space["f"], space["omega"]
    out = {}
    for name, (charge, _, spin) in space["cases"].items():
        field = result.e_field(f, name)
        power = float(gfem.dissipated_power(field, model=model)["sphere"])
        torque = float(gfem.optical_force(field, "sphere", model=model).torque[2])
        out[name] = (charge + spin, torque * omega / power)
    return out


def _errors(ratios):
    """Error of each ratio against its m: relative for m != 0, absolute for 0."""
    return {
        name: (ratio / m - 1 if m else ratio, m) for name, (m, ratio) in ratios.items()
    }


def test_the_page_downloads_the_sphere_mesh(page):
    first = dp.examples(page)[0]
    url = dp.MESH_URL.replace("line.msh", "sphere.msh")
    assert f'"{url}"' in first.code
    assert dp.MESHES[url].is_file()


def test_every_output_block_is_what_the_code_prints(ran):
    assert not dp.output_problems(ran), "\n".join(dp.output_problems(ran))


def test_the_spins_and_charges_are_those_of_the_page(namespace):
    # RCP is +1 along +z in this convention: the torque sign below proves it,
    # these are the page's stated spins
    assert {n: (c, p, s) for n, (c, p, s) in namespace["cases"].items()} == {
        "rcp_1": (1, "RCP", 1),
        "lcp_2": (2, "LCP", -1),
        "rcp_m2": (-2, "RCP", 1),
        "lcp_1": (1, "LCP", -1),
    }


@pytest.mark.parametrize("order", [2, 3])
def test_the_torque_is_m_times_the_absorbed_power_over_omega(namespace, order):
    space = namespace
    if order == 3:
        result = space["result"]
    else:
        options = gfem.SolverOptions(order=2, linear_solver="direct")
        result = gfem.solve(space["model"], space["problem"], options=options)
    tol_m, tol_zero = TOLERANCE[order]
    for name, (error, m) in _errors(_ratios(space, result)).items():
        assert abs(error) < (tol_m if m else tol_zero), (name, order, error)


def test_the_torque_error_falls_with_the_order(namespace):
    space = namespace
    options = gfem.SolverOptions(order=2, linear_solver="direct")
    coarse = _errors(
        _ratios(space, gfem.solve(space["model"], space["problem"], options=options))
    )
    fine = _errors(_ratios(space, space["result"]))
    for name in coarse:
        assert abs(fine[name][0]) < abs(coarse[name][0]), name


def test_the_torque_across_the_axis_vanishes(namespace):
    space = namespace
    field = space["result"].e_field(space["f"], "rcp_1")
    torque = np.asarray(
        gfem.optical_force(field, "sphere", model=space["model"]).torque
    )
    assert np.abs(torque[:2]).max() < 1e-2 * abs(torque[2])


def test_every_gfem_name_on_the_page_is_public(page):
    names = set(re.findall(r"\bgfem\.([A-Za-z_]\w*)", page))
    assert {"LaguerreGaussianBeam", "BesselBeam", "optical_force"} <= names
    assert names <= set(gfem.__all__) | {"conventions"}
    assert not dp.static_problems(page), dp.static_problems(page)


def test_the_page_names_the_charge_phase_constant(page):
    assert "gfem.conventions.CHARGE_PHASE" in page
    assert hasattr(gfem.conventions, "CHARGE_PHASE")


def test_the_page_quotes_no_test(page):
    assert "tests/" not in page


@pytest.mark.parametrize("term", TERMS)
def test_the_page_links_each_term(page, term):
    linked = set()
    for role in re.findall(r"\{term\}`([^`]+)`", page):
        explicit = re.search(r"<([^>]+)>\s*$", role)
        linked.add(" ".join((explicit[1] if explicit else role).split()).lower())
    assert term.lower() in linked
