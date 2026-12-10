"""The recipe downloads are the page's own code, and the pages fetch their data.

``docs/_ext/gfem_downloads.py`` writes each recipe as a script and a notebook
from the page's Python blocks. This checks, on every recipe, that the export
is the page (same code cells, a valid notebook) and that the pages reach their
data only through ``gfem.data.fetch``, with names its registry knows. One
exported script is then run as a reader runs it: in an empty directory, with
the network blocked. The per-page tests keep executing every page's blocks, so
the exports are not run a second time here.
"""

import json
import os
import re
import subprocess
import sys
from pathlib import Path

import docs_pages as dp
import pytest

import gfem
from gfem import data

sys.path.insert(0, str(dp.DOCS / "_ext"))
import gfem_downloads as gd


def _doc_name(path):
    return f"{path.parent.name}/{path.stem}"


WITH_CODE = [
    path
    for path in sorted((dp.DOCS / "recipes").glob("*.md"))
    if dp.examples(path.read_text(encoding="utf-8"), folds=True)
]
#: Recipes with code that have no export: their code depends on a Python file
#: the page includes with ``literalinclude``, which a downloaded copy lacks.
NO_EXPORT = ["recipes/distributed-solve"]
RECIPES = [path for path in WITH_CODE if _doc_name(path) not in NO_EXPORT]
PAGES = [*WITH_CODE, *sorted((dp.DOCS / "tutorials").glob("*.ipynb"))]

#: Data files that a page reads or writes and does not fetch: the reader's own
#: mesh (a page that cannot run without one) or a file the page writes itself.
#: A name the registry knows is never listed: the page fetches it.
OWN_DATA = {
    "recipes/adaptive-sweep-gradient": {"filter.msh"},
    "recipes/capacitance-gradient": {"stack.msh"},
    "recipes/diffraction-efficiency": {"grating_cell.msh"},
    "recipes/custom-incident-fields": {"job.json"},
    "recipes/dispersive-materials": {"microstrip.msh"},
    "recipes/distributed-solve": {"job.json"},
    "recipes/effective-medium": {"rod_cell.msh"},
    "recipes/eigenmode-gradient": {"resonator.msh"},
    "recipes/emissivity": {"emitter_cell.msh"},
    "recipes/fit-measured-data": {"electrodes.msh"},
    "recipes/floquet-ports": {"grating_cell.msh", "patch_cell.msh", "slab_cell.msh"},
    "recipes/gsim": {"config.json", "device.msh", "thermal.msh"},
    "recipes/mesh-refinement": {"stack.msh"},
    "recipes/metasurface-from-cells": {"ridge_cell.msh", "ridge_response.json"},
    "recipes/metasurface-second-harmonic": {"grating_cell.msh"},
    "recipes/optical-force": {"cavity.msh"},
    "recipes/periodic-stacks": {"lower_cell.msh", "upper_cell.msh"},
    "recipes/perfectly-matched-layer": {"disk.msh", "grating_cell.msh", "strip.msh"},
    "recipes/periodic-cell": {"bragg_cell.msh", "line_cell.msh"},
    "recipes/prepare-a-mesh": {"chip.msh", "coax.msh", "my_line.msh"},
    "recipes/quantum-metrics": {"transmon.msh"},
    "recipes/s-parameter-gradient": {"filter.msh"},
    "recipes/save-and-export": {"job.json", "result.json"},
    "recipes/shared-port-surface": {"strip.msh"},
    "recipes/sources-on-a-periodic-cell": {"dipole_cell.msh", "rod_cell.msh"},
}

#: Own meshes that share a registered name without being that file: the
#: quantum-metrics page names surfaces ("pads") the committed transmon.msh lacks.
SAME_NAME = {"recipes/quantum-metrics": {"transmon.msh"}}

_DATA_LITERAL = re.compile(r"""["']([\w./-]+\.(?:msh|npz|csv|json))["']""")
_FETCH = re.compile(r"""gfem\.data\.fetch\(\s*["']([^"'\n]+)["']""")


_doc = _doc_name


def _id(path):
    return _doc(path)


def _code(path):
    """The Python blocks of a page, joined (a notebook's code cells too)."""
    return "\n".join(e.code for e in dp.examples(dp.page_text(path), folds=True))


def _cells(script):
    """The cells of a percent script as ``(kind, text)`` after its header."""
    parts = re.split(r"^# %%(?: \[markdown\])?$", script, flags=re.MULTILINE)
    kinds = re.findall(r"^# %%( \[markdown\])?$", script, flags=re.MULTILINE)
    return [
        ("prose" if kind else "code", body.strip("\n"))
        for kind, body in zip(kinds, parts[1:], strict=True)
    ]


@pytest.mark.parametrize("path", RECIPES, ids=_id)
def test_the_script_is_the_pages_code(path):
    text = path.read_text(encoding="utf-8")
    script = gd.script(text, title=dp.title(text), stem=path.stem)
    compile(script, f"{path.stem}.py", "exec")
    # the code of a figure's fold is the reader's too: it is exported in its place
    codes = [e.code for e in dp.examples(text, folds=True)]
    assert gd.code_cells(text) == codes
    # Same cells, same order as the notebook; the code is the page's verbatim.
    assert [b for k, b in _cells(script) if k == "code"] == [
        c.strip("\n") for c in codes
    ]
    assert f"python {path.stem}.py" in script.splitlines()[3]
    assert "folder" in script.splitlines()[3]


def test_the_pages_without_an_export_are_those_that_include_python_files():
    # The page's code runs a Python file the page includes with literalinclude:
    # the downloaded copy would not have it, so no export and no download line.
    found = [
        _doc(path)
        for path in WITH_CODE
        if gd.has_python_include(path.read_text(encoding="utf-8"))
    ]
    assert found == NO_EXPORT
    assert not {_doc(path) for path in RECIPES} & set(NO_EXPORT)
    for doc in NO_EXPORT:
        path = dp.DOCS / f"{doc}.md"
        assert gd._kind(doc, path) is None


@pytest.mark.parametrize("path", RECIPES, ids=_id)
def test_an_export_has_no_myst_syntax_left(path):
    text = path.read_text(encoding="utf-8")
    script = gd.script(text, title=dp.title(text), stem=path.stem)
    book = gd.notebook(text, title=dp.title(text))
    prose = [
        body for kind, body in gd._cells(text) if kind == "prose"
    ]  # what both exports write
    assert prose == [c["source"] for c in book["cells"] if c["cell_type"] != "code"]
    for body in (*prose, *(b for k, b in _cells(script) if k == "prose")):
        assert not re.search(r"\{[\w:.-]+\}`", body), body
        assert not re.search(r"^#? ?\([\w.:-]+\)=\s*$", body, re.MULTILINE), body
        assert not re.search(r"^#? ?[ \t]*:{3,}", body, re.MULTILINE), body


@pytest.mark.parametrize("path", RECIPES, ids=_id)
def test_the_notebook_is_a_valid_nbformat_45_notebook(path):
    text = path.read_text(encoding="utf-8")
    book = gd.notebook(text, title=dp.title(text))
    book = json.loads(json.dumps(book))  # serialisable, and read back as written
    assert (book["nbformat"], book["nbformat_minor"]) == (4, 5)
    assert book["metadata"]["kernelspec"]["name"] == "python3"
    ids = [cell["id"] for cell in book["cells"]]
    assert len(set(ids)) == len(ids)
    for cell_id in ids:
        assert re.fullmatch(r"[A-Za-z0-9_-]{1,64}", cell_id)
    for cell in book["cells"]:
        assert isinstance(cell["source"], str)
        assert isinstance(cell["metadata"], dict)
        if cell["cell_type"] == "code":
            assert cell["outputs"] == []
            assert cell["execution_count"] is None
        else:
            assert cell["cell_type"] == "markdown"
            assert set(cell) == {"id", "cell_type", "metadata", "source"}
    codes = [c["source"] for c in book["cells"] if c["cell_type"] == "code"]
    assert codes == [c.strip("\n") for c in gd.code_cells(text)]
    # The script and the notebook cut the page the same way.
    script = gd.script(text, title=dp.title(text))
    assert [k for k, _ in _cells(script)] == [
        "code" if c["cell_type"] == "code" else "prose" for c in book["cells"]
    ]


def test_an_export_drops_outputs_figures_and_roles_and_keeps_commands():
    page = (
        "---\ntitle: x\n---\n\n# A page\n\nUse {py:func}`gfem.solve` here.\n\n"
        "```bash\npip install gfem\n```\n\n```python\n    x = 1\n```\n\n"
        "```text\n1\n```\n\n```{recipe-figure} name\n```\n\nAfter.\n"
    )
    script = gd.script(page, title="A page", stem="a_page")
    assert "recipe-figure" not in script
    assert "title: x" not in script
    assert "{py:func}" not in script
    assert "# Use `gfem.solve` here." in script
    assert "# $ pip install gfem" in script
    assert "\n# %%\nx = 1\n" in script  # dedented, as the per-page tests run it
    assert "\n1\n" not in script
    book = gd.notebook(page, title="A page")
    assert [c["cell_type"] for c in book["cells"]] == ["markdown", "code", "markdown"]
    assert "```bash\npip install gfem\n```" in book["cells"][0]["source"]
    assert book["cells"][2]["source"] == "After."


def test_prose_cleanup_flattens_wrapped_roles_targets_and_colon_fences():
    page = (
        "# T\n\n(my-label)=\n## Heading\n\n"
        "See {py:func}`gfem.solve\nand more` and {term}`mode <mode-glossary>` and\n"
        "{doc}`the guide <../guide>` and {term}`plain`.\n\n"
        ":::{note}\nKept text.\n:::\n\n::::{tip}\nAlso kept.\n::::\n\n"
        "```python\nx = 1\n```\n"
    )
    script = gd.script(page, title="T", stem="t")
    assert "# See `gfem.solve and more` and mode and" in script
    assert "# the guide and plain." in script
    assert "my-label" not in script
    assert ":::" not in script
    assert "# Kept text." in script
    assert "# Also kept." in script
    book = gd.notebook(page, title="T")
    text = "\n".join(c["source"] for c in book["cells"])
    assert "{" not in text.replace("{note", "")
    assert ":::" not in text
    assert "(my-label)=" not in text
    assert "Kept text." in text


# -- Pages fetch their data ----------------------------------------------------


@pytest.mark.parametrize("path", PAGES, ids=_id)
def test_a_page_does_not_download_by_hand(path):
    text = path.read_text(encoding="utf-8")
    assert "urlretrieve" not in text
    assert "raw.githubusercontent.com" not in text


@pytest.mark.parametrize("path", PAGES, ids=_id)
def test_a_fetched_name_is_in_the_registry(path):
    for name in _FETCH.findall(_code(path)):
        assert name in data._FILES, f"{_doc(path)}: {name!r} is not in gfem.data._FILES"


def test_a_registry_path_exists_in_the_repository():
    for name, repo_path in data._FILES.items():
        assert (dp.ROOT / repo_path).is_file(), f"{name}: {repo_path}"
        assert repo_path.rpartition("/")[2] == name


@pytest.mark.parametrize("path", PAGES, ids=_id)
def test_a_data_file_of_a_page_is_fetched_or_the_readers_own(path):
    code = _code(path)
    named = {literal.rpartition("/")[2] for literal in _DATA_LITERAL.findall(code)}
    own = OWN_DATA.get(_doc(path), set())
    left = named - set(_FETCH.findall(code)) - own
    assert not left, f"{_doc(path)}: {sorted(left)} neither fetched nor in OWN_DATA"
    assert own <= named, (
        f"{_doc(path)}: OWN_DATA names {sorted(own - named)} not on the page"
    )


def test_the_readers_own_data_is_not_in_the_registry():
    for doc, names in OWN_DATA.items():
        assert (dp.DOCS / f"{doc}.md").is_file(), doc
        clash = set(names) & set(data._FILES) - SAME_NAME.get(doc, set())
        assert not clash, f"{doc}: fetch {sorted(clash)} instead"


# -- One exported script, as a reader runs it ------------------------------------

#: The cheapest recipe the per-page tests execute that also fetches a file.
SMOKE = "recipes/point-dipoles"

#: Run first in the subprocess: connections and name lookups fail, `gfem.data.fetch`
#: copies the repository's files (argv[2]; the package may be an installed wheel),
#: then the script runs.
WRAPPER = """
import pathlib
import runpy
import socket
import sys

from gfem import data


def _blocked(*args, **kwargs):
    raise OSError("network access is blocked in this test")


def _repository(repo_path):
    path = pathlib.Path(sys.argv[2]) / repo_path
    return path if path.is_file() else None


socket.socket.connect = _blocked
socket.getaddrinfo = _blocked
data._checkout = _repository
runpy.run_path(sys.argv[1], run_name="__main__")
"""


def test_an_exported_script_runs_in_an_empty_directory_offline(tmp_path):
    page = dp.DOCS / f"{SMOKE}.md"
    text = page.read_text(encoding="utf-8")
    (tmp_path / "recipe.py").write_text(
        gd.script(text, title=dp.title(text), stem=page.stem), encoding="utf-8"
    )
    assert _FETCH.search(_code(page)), "the smoke recipe must fetch a file"
    # No -I: the runners put gfem on PYTHONPATH, and isolation would import another.
    # The child imports the gfem under test even when the parent's PYTHONPATH is
    # relative (the child's working directory is tmp_path).
    gfem_root = str(Path(gfem.__file__).resolve().parents[1])
    inherited = os.environ.get("PYTHONPATH")
    # Agg: an exported figure block ends with plt.show(), which must not open a window
    env = {
        **os.environ,
        "MPLBACKEND": "Agg",
        "PYTHONPATH": os.pathsep.join([gfem_root, *([inherited] if inherited else [])]),
    }
    run = subprocess.run(
        [sys.executable, "-c", WRAPPER, "recipe.py", str(dp.ROOT)],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        encoding="utf-8",
        errors="replace",
        timeout=300,
        check=False,
    )
    assert run.returncode == 0, run.stderr[-2000:]
    fetched = _FETCH.findall(_code(page))
    assert all((tmp_path / name).is_file() for name in fetched)
