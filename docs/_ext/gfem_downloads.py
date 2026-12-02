r"""Recipe downloads: a script and a notebook generated from the page's own blocks.

A recipe page is prose and fenced Python blocks. This module cuts the page
Markdown into that sequence and writes it twice, from the same cut:

- ``script`` is a jupytext "percent" file: a header comment, then a
  ``# %% [markdown]`` cell for each run of prose and a ``# %%`` cell for each
  Python block, the code verbatim;
- ``notebook`` is the same cells as an nbformat 4.5 notebook without outputs;
- ``code_cells`` is the list of Python blocks, the ones the per-page tests run.

``text`` output blocks, figure directives (any fence whose language is a
``{directive}``) and the front matter are dropped; ``bash`` blocks stay in the
prose, as ``# $ command`` lines in the script and as fenced blocks in the
notebook. MyST roles (``{py:func}`name```) become plain code spans, since a
notebook does not resolve them; ``{term}`` and ``{doc}`` roles keep their text,
``(label)=`` target lines go, and ``:::`` fence lines go with their content kept.
A page that includes a Python file with ``literalinclude`` has no export (the
file is not in the downloaded copy).

On a recipe page with at least one Python block, `setup` puts one line right
after the title with links to the two files, and writes them into
``<outdir>/_downloads/recipes/`` when the build finishes; a tutorial page gets
a link to its committed notebook, copied as is to
``<outdir>/_downloads/tutorials/``. The files are generated from the source at
the end of each build, so an incremental build never serves a stale export.

The module imports only the standard library at the top; docutils and Sphinx
are imported inside `setup`.
"""

import json
import re
import shutil
import textwrap
from pathlib import Path

DOCS = Path(__file__).resolve().parents[1]
OUT_DIR = "_downloads"
CSS_CLASS = "gfem-downloads"

# The fence pattern of tests/docs_pages.py (a block may be indented in a list).
_FENCE = re.compile(
    r"^(?P<indent>[ \t]*)```(?P<lang>[^\n`]*)\n(?P<body>.*?)^(?P=indent)```[ \t]*$",
    re.MULTILINE | re.DOTALL,
)
# A role may wrap onto the next line; its text is flattened to one line.
_ROLE = re.compile(r"\{(?P<name>[\w:.-]+)\}`(?P<text>[^`]+)`")
_TARGET_ROLES = {"term", "doc", "ref", "numref"}
_TITLED = re.compile(r"\A(?P<text>.*?)\s*<[^<>]*>\Z", re.DOTALL)
_LABEL = re.compile(r"^[ \t]*\([\w.:-]+\)=[ \t]*\n", re.MULTILINE)
_COLON_FENCE = re.compile(r"^[ \t]*:{3,}[^\n]*\n?", re.MULTILINE)
# A page whose code depends on a Python file the page includes cannot be
# exported: the included file is not in the downloaded copy.
_PY_INCLUDE = re.compile(r"^[ \t]*```\{literalinclude\}[ \t]+\S+\.py\b", re.MULTILINE)
_FRONT = re.compile(r"\A---\n.*?\n---\n", re.DOTALL)
_TITLE = re.compile(r"^# (.+)$", re.MULTILINE)


def _version():
    """The installed gfem version, or ``unknown`` when it cannot be imported."""
    try:
        import gfem
    except Exception:  # noqa: BLE001 - a header line must never fail the build
        return "unknown"
    return gfem.__version__


def _plain(role):
    """The text of a MyST role match as a code span, or plain text for a target."""
    text = " ".join(role["text"].split())
    if role["name"] in _TARGET_ROLES:
        titled = _TITLED.match(text)
        return titled["text"] if titled else text
    return f"`{text}`"


def _prose(run):
    """Prose without MyST syntax: roles, ``(label)=`` targets and ``:::`` fences."""
    run = _COLON_FENCE.sub("", _LABEL.sub("", run))
    return _ROLE.sub(_plain, run)


def has_python_include(text):
    """Whether the page includes a Python file with a ``literalinclude`` fence."""
    return _PY_INCLUDE.search(text) is not None


def _cells(text):
    """The page as ``[(kind, body)]``: ``"code"`` blocks and ``"prose"`` runs.

    A prose run keeps its ``bash`` fences, which `script` and `notebook` write
    differently; empty runs are dropped.
    """
    text = _FRONT.sub("", text, count=1)
    cells = []
    prose = []
    at = 0

    def flush():
        run = "".join(prose).strip("\n")
        run = _prose(run).strip("\n") if run.strip() else run
        if run.strip():
            cells.append(("prose", run))
        prose.clear()

    for fence in _FENCE.finditer(text):
        lang = fence["lang"].strip()
        prose.append(text[at : fence.start()])
        at = fence.end()
        if lang == "python":
            flush()
            cells.append(("code", textwrap.dedent(fence["body"])))
        elif lang == "text" or lang.startswith("{"):
            continue
        else:
            prose.append(fence.group(0))
    prose.append(text[at:])
    flush()
    return cells


def code_cells(text):
    """The Python blocks of the page ``text`` in order, dedented."""
    return [
        textwrap.dedent(fence["body"])
        for fence in _FENCE.finditer(text)
        if fence["lang"].strip() == "python"
    ]


def _commented(run):
    """A prose run as comment lines; a ``bash`` fence becomes ``$ command`` lines."""

    def commands(fence):
        if fence["lang"].strip() != "bash":
            return fence.group(0)
        body = textwrap.dedent(fence["body"]).rstrip("\n").splitlines()
        return "\n".join(f"$ {line}" if line.strip() else "" for line in body)

    run = _FENCE.sub(commands, run)
    return "\n".join(f"# {line}" if line else "#" for line in run.splitlines())


def script(text, *, title, stem=None):
    """The page ``text`` as a jupytext percent script titled ``title``.

    ``stem`` is the file name the header tells the reader to run (the page's
    own stem); by default it is made from the title.
    """
    stem = stem or re.sub(r"\W+", "_", title.lower()).strip("_") or "recipe"
    header = (
        f"# {title}\n#\n# Generated from the gfem documentation (gfem {_version()}).\n"
        f"# Run: cd to this file's folder, then python {stem}.py\n"
        "# (helper modules are fetched into the current directory and imported there)\n"
    )
    parts = [header]
    for kind, body in _cells(text):
        if kind == "code":
            parts.append("# %%\n" + body.rstrip("\n") + "\n")
        else:
            parts.append("# %% [markdown]\n" + _commented(body) + "\n")
    return "\n".join(parts)


def notebook(text, *, title):
    """The page ``text`` as an nbformat 4.5 notebook (a dict), without outputs."""
    cells = []
    for index, (kind, body) in enumerate(_cells(text)):
        cell = {
            "id": f"cell-{index:03d}",
            "cell_type": "code" if kind == "code" else "markdown",
            "metadata": {},
            "source": body.rstrip("\n"),
        }
        if kind == "code":
            cell["execution_count"] = None
            cell["outputs"] = []
        cells.append(cell)
    return {
        "cells": cells,
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3",
            },
            "language_info": {"name": "python"},
            "title": title,
            "gfem_version": _version(),
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }


def title(text):
    """The first-level heading of the page ``text``."""
    found = _TITLE.search(_FRONT.sub("", text, count=1))
    return found[1].strip() if found else "recipe"


def _kind(docname, path):
    """``"recipes"`` for a recipe page with code, ``"tutorials"`` for a notebook."""
    head, _, stem = docname.partition("/")
    if "/" in stem:
        return None
    if head == "recipes" and path.suffix == ".md":
        text = path.read_text(encoding="utf-8")
        return "recipes" if code_cells(text) and not has_python_include(text) else None
    if head == "tutorials" and path.suffix == ".ipynb":
        return "tutorials"
    return None


def _line(kind, docname):
    """The HTML of the link line of a page, relative to the page."""
    stem = docname.rpartition("/")[2]
    up = "../" * docname.count("/")
    base = f"{up}{OUT_DIR}/{kind}/{stem}"

    def link(suffix):
        return f'<a href="{base}.{suffix}" download>{stem}.{suffix}</a>'

    if kind == "recipes":
        return (
            f'<p class="{CSS_CLASS}">Download this recipe: {link("py")} · '
            f"{link('ipynb')}</p>"
        )
    return f'<p class="{CSS_CLASS}">Download this tutorial: {link("ipynb")}</p>'


def setup(app):
    """Add the link line after each title and write the files at build end."""
    from docutils import nodes

    def link_line(app, doctree):
        docname = app.env.docname
        kind = _kind(docname, Path(app.env.doc2path(docname)))
        section = doctree.next_node(nodes.section)
        if kind is None or section is None:
            return
        raw = nodes.raw("", _line(kind, docname), format="html")
        section.insert(1, raw)

    def write(app, exception):
        if exception is not None or app.builder.format != "html":
            return
        for docname in sorted(app.env.found_docs):
            path = Path(app.env.doc2path(docname))
            kind = _kind(docname, path)
            if kind is None:
                continue
            out = Path(app.outdir) / OUT_DIR / kind
            out.mkdir(parents=True, exist_ok=True)
            stem = path.stem
            if kind == "tutorials":
                shutil.copyfile(path, out / path.name)
                continue
            text = path.read_text(encoding="utf-8")
            name = title(text)
            (out / f"{stem}.py").write_text(
                script(text, title=name, stem=stem), encoding="utf-8"
            )
            (out / f"{stem}.ipynb").write_text(
                json.dumps(notebook(text, title=name), indent=1) + "\n",
                encoding="utf-8",
            )

    app.connect("doctree-read", link_line)
    app.connect("build-finished", write)
    return {"parallel_read_safe": True, "parallel_write_safe": True}
