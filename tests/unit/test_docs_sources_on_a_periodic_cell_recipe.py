"""The periodic-cell sources recipe names public objects, and its closed form is right.

docs/recipes/sources-on-a-periodic-cell.md runs nothing at docs build time: its
meshes are the reader's own. Its closed-form block is run here with the page's
own variables and compared with the lattice sum the flagship solve test checks
(an independent transcription, same formula), and its words are checked against
gfem.
"""

import importlib.util
import re

import docs_pages as dp
import numpy as np
import pytest
import scipy.constants as sc

import gfem

PAGE = dp.DOCS / "recipes" / "sources-on-a-periodic-cell.md"
FLAGSHIP = dp.ROOT / "tests" / "unit" / "test_periodic_dipole_array.py"


@pytest.fixture(scope="module")
def page():
    return PAGE.read_text(encoding="utf-8")


def test_the_closed_form_block_is_the_lattice_sum(page):
    (block,) = [b for b in dp.blocks(page, "python") if b.startswith("k0 = ")]
    f = sc.c / 0.8e-6
    omega = 2 * np.pi * f
    k = (0.3 * omega / sc.c, -0.2 * omega / sc.c, 0.0)
    moment = np.array([1.0, 0.3j, 0.7]) * 1e-30
    namespace = {"np": np, "sc": sc, "omega": omega, "k": k, "moment": moment}
    exec(compile(block, str(PAGE), "exec"), namespace)  # noqa: S102
    spec = importlib.util.spec_from_file_location("flagship", FLAGSHIP)
    flagship = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(flagship)
    reference = flagship._lattice_sum(1.0, 0.8, k, moment, k=omega / sc.c, omega=omega)
    ours = namespace["exact"]
    assert len(ours) == len(reference) > 4
    for (surface, (m, n), pol), power in reference.items():
        # the same operations in another order: round-off only
        assert ours[
            f"{'top' if surface == 'z_max' else 'bottom'} {m:+d},{n:+d} {pol}"
        ] == (pytest.approx(power, rel=1e-12))


def test_every_gfem_name_on_the_page_is_public(page):
    names = set(re.findall(r"\bgfem\.([A-Za-z_]\w*)", page))
    assert names
    assert names <= set(gfem.__all__)


def test_the_page_names_no_local_note_and_no_other_solver(page):
    lower = page.lower()
    for word in ("palace", "tidy3d", "flexcompute", ".scratch", "adr", "ticket"):
        assert word not in lower
