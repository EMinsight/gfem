"""Fixtures shared by the unit tests of one family."""

import docs_pages as dp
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


@pytest.fixture(scope="module", params=("lines", "meshed"))
def device(request, tmp_path_factory):
    """``(variant, mesh, model)`` of the piezoelectric transducer section."""
    variant = request.param
    path = tmp_path_factory.mktemp(variant) / "idt.msh"
    mesh = pc.mesh(path, variant)
    return variant, mesh, pc.model(mesh, variant)
