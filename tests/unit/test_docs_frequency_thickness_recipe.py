"""The frequency and thickness recipe runs and its group delay meets its references.

docs/recipes/frequency-thickness-gradient.md runs nothing at docs build time.
This runs its executed block on the getting-started line and checks what the
page states: the printed output, the group delay by `jax.grad` against the
page's central difference and against the closed-form cascade's phase slope,
and that the static blocks parse and name only public gfem symbols. Each
Limits line points at the test that exercises its refusal.
"""

import ast
import contextlib
import re
import shutil
import urllib.request

import docs_pages as dp
import numpy as np
import pytest

import gfem

PAGE = dp.DOCS / "recipes" / "frequency-thickness-gradient.md"


@pytest.fixture(scope="module")
def ran(tmp_path_factory):
    return dp.run_page(PAGE, tmp_path_factory.mktemp("frequency_thickness"))


@pytest.fixture(scope="module")
def script(ran, tmp_path_factory):
    """The executed block run again in a namespace of its own: unrounded delays."""
    workdir = tmp_path_factory.mktemp("frequency_thickness_script")

    def copy(url, filename):
        shutil.copy(dp.MESHES[url], workdir / filename)

    namespace = {"__name__": "frequency_thickness_script"}
    with (
        pytest.MonkeyPatch.context() as patch,
        contextlib.chdir(workdir),
        contextlib.redirect_stdout(None),
    ):
        patch.setattr(urllib.request, "urlretrieve", copy)
        exec(compile(ran[0].code, str(PAGE), "exec"), namespace)  # noqa: S102
    return namespace


def test_every_output_block_is_what_the_code_prints(ran):
    assert not dp.output_problems(ran), "\n".join(dp.output_problems(ran))


def test_the_group_delay_is_the_central_difference(script):
    tau, tau_fd = np.asarray(script["tau"]), np.asarray(script["tau_fd"])
    # Step h = 1 MHz. Truncation of the second-order difference is
    # (2 pi h / dF)^2 / 6 with the ripple period dF ~ 2.3 GHz, 1.2e-6, times
    # the ripple amplitude ~ 0.4: ~5e-7. Round-off is delta / (h / f) /
    # (2 pi f tau) ~ 1e-8. The gate 1e-5 sits above both and below the page's
    # print resolution (4 digits, 5e-5). Measured at most 7.6e-7.
    np.testing.assert_allclose(tau, tau_fd, rtol=1e-5, atol=0)


def test_the_group_delay_is_the_cascade_phase_slope(script):
    tau, exact = np.asarray(script["tau"]), np.asarray(script["tau_exact"])
    # Mesh error of the 24 074 DOF line against the closed form: measured
    # 2.2e-5 relative at most over the six frequencies, gate 1e-3.
    np.testing.assert_allclose(tau, exact, rtol=1e-3, atol=0)


def test_the_delays_are_physical(script):
    # 20 mm of feeds alone delay by 20e-3 / c = 66.7 ps, the ceramic adds to it
    assert (np.asarray(script["tau"]) > 66.7e-12).all()


def test_the_static_blocks_parse_and_name_public_symbols():
    text = PAGE.read_text(encoding="utf-8")
    static = dp.blocks(text, "py")
    assert len(static) == 3
    for body in static:
        ast.parse(body)
        for name in re.findall(r"\bgfem\.([A-Za-z_]\w*)", body):
            assert hasattr(gfem, name), name
    assert "with_offsets" in static[2]
    assert "Background" in static[1]
    assert "with_nodes" in static[1]


#: The refusal tests of the Limits bullets, in order: file in tests/unit (or
#: tests/verification) and test names. The held PML stretch and the wave
#: ports' modes (third bullet) refuse nothing: a traced frequency on an
#: unpinned layer does, which the first bullet's file covers.
REFUSALS = [
    (
        "unit/test_traced_frequency.py",
        [
            "test_the_adaptive_sweep_refuses",
            "test_a_2d_model_refuses",
            "test_a_bloch_wave_vector_refuses",
            "test_a_floquet_port_refuses",
            "test_an_incident_field_refuses",
            "test_port_waves_read_by_reciprocity_refuse_the_frequency",
            "test_mpi_ranks_refuse_the_frequency_input",
        ],
    ),
    (
        "verification/test_stack_plane_gradient.py",
        [
            "test_an_incident_field_column_by_the_planes_raises",
            "test_the_planes_under_mpi_ranks_are_refused",
        ],
    ),
    ("unit/test_traced_frequency.py", ["test_an_unpinned_layer_refuses"]),
    (
        "unit/test_traced_frequency.py",
        ["test_a_reader_that_needs_the_frequency_values_refuses_by_name"],
    ),
    ("unit/test_bend_junction.py", ["test_a_traced_bend_point_is_refused_by_name"]),
]


def test_each_limit_has_a_refusal_test():
    limits = dp.section(PAGE.read_text(encoding="utf-8"), "Limits")
    assert len(re.findall(r"^- ", limits, re.MULTILINE)) == len(REFUSALS)
    for file, names in REFUSALS:
        source = (dp.DOCS.parent / "tests" / file).read_text(encoding="utf-8")
        for name in names:
            assert f"def {name}(" in source, (file, name)
