"""Fixtures shared by the unit tests of one family."""

import importlib
import os

import docs_pages as dp
import offscreen as offscreen_helper
import piezo_cases as pc
import pytest

from gfem import data


@pytest.fixture(scope="session", autouse=True)
def _documentation_files_from_the_repository():
    """`gfem.data.fetch` copies the repository's files, also from an installed wheel.

    Session-wide, so that module-scoped fixtures running a page see it too.
    """
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(data, "_checkout", dp.repo_checkout)
        yield


@pytest.fixture
def ngsolve_with_mpi(monkeypatch):
    """Make the installed NGSolve report an MPI build.

    Tests that fake several ranks to reach a later refusal pin this, so the
    macOS and Windows wheels (built without MPI) do not stop them earlier.
    """
    config = importlib.import_module("netgen.config")
    monkeypatch.setattr(config, "USE_MPI", True, raising=False)


@pytest.fixture(scope="module", params=("lines", "meshed"))
def device(request, tmp_path_factory):
    """``(variant, mesh, model)`` of the piezoelectric transducer section."""
    variant = request.param
    path = tmp_path_factory.mktemp(variant) / "idt.msh"
    mesh = pc.mesh(path, variant)
    return variant, mesh, pc.model(mesh, variant)


@pytest.fixture(scope="session")
def offscreen_probe_result():
    """``(ok, reason)`` of the real probe, which needs pyvista to be importable."""
    pytest.importorskip("pyvista")
    return offscreen_helper.can_render()


@pytest.fixture
def pv():
    """The ``pyvista`` module, or a skip where it is not installed."""
    return pytest.importorskip("pyvista")


@pytest.fixture
def offscreen(pv):
    """``pyvista``, once an off-screen render is known to work in a child process.

    A failed probe skips, or fails when ``GFEM_REQUIRE_RENDERING`` is set (CI legs
    that must render, so a lost EGL fallback cannot silently drop the tests).
    """
    ok, reason = offscreen_helper.can_render()
    if not ok:
        if os.environ.get("GFEM_REQUIRE_RENDERING"):
            pytest.fail(reason)
        pytest.skip(reason)
    return pv
