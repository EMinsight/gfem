"""Write the recipe figures: docs/_static/figures/*.

Usage: python tools/recipe_figures.py [--compute] [--heavy] [--cache DIR]
                                      [--preview DIR] [compute|draw|sizes] [name ...]
(``just recipe-figures ...``)

A name is a recipe stem with a script in ``docs/_figures``; none means every
script. The script runs the recipe's own Python blocks (tests/docs_pages.py,
meshes swapped for the repository's copies), cut after the script's
``SECTION``, then ``compute(ns)`` turns the page's variables into plain arrays,
cached in ``<cache>/<stem>.npz`` beside ``<stem>.json`` (the hashes of the page,
of the script and, for a stand-in script, of its mesh builders; the commit, the
host and the seconds taken). ``draw(data, save)`` draws from the cache only, so
restyling never solves again.

- no subcommand: compute the names whose cache is missing or stale, then draw;
- ``compute``: solve and cache only (``--compute`` forces a re-solve with no
  subcommand); a script with ``HEAVY = True`` needs ``--heavy``, so that it is
  solved where the memory is, with ``--cache`` pointing at the results to draw;
- ``update``: ``compute`` for the names whose cache is missing or stale only;
- ``draw``: draw from the cache; a cache missing, or stale (the page or the
  script changed since its compute), is reported as such, asks to recompute and
  is not drawn;
- ``sizes [--against REV]``: the bytes of the figures, scenes and videos now,
  at REV and their difference.

``--preview DIR`` also writes a PNG of both themes of each figure for review by
eye (not committed): the committed SVGs rasterised in the preinstalled Chromium
(Playwright; the figure is drawn again without it), the PNGs and renders as they
are, and frames 0 and 8 of a loop decoded from its MP4. Scenes and loops need
``uv run --with imageio-ffmpeg`` (``just recipe-figures``). A name that fails does
not stop the others: they are listed at the end and the exit status is 1.
"""

import argparse
import ast
import contextlib
import hashlib
import importlib.util
import json
import os
import socket
import subprocess
import sys
import tempfile
import time
import traceback
from pathlib import Path

os.environ.setdefault("JAX_PLATFORMS", "cpu")
os.environ.setdefault("VTK_DEFAULT_OPENGL_WINDOW", "vtkOSOpenGLRenderWindow")

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"
SCRIPTS = DOCS / "_figures"
RECIPES = DOCS / "recipes"
FIGURES = DOCS / "_static" / "figures"
DEFAULT_CACHE = DOCS / "_build" / "recipe-figures"
# tools: the stand-in mesh builders (structured_meshes, recipe_stand_ins).
#: The files a stand-in script's arrays also depend on: the builders it calls.
TOOL_FILES = tuple(
    ROOT / "tools" / f
    for f in ("recipe_stand_ins.py", "structured_meshes.py", "bend3d_mesh.py")
)
sys.path[:0] = [str(DOCS / "_ext"), str(ROOT / "tests"), str(ROOT / "tools")]

COMMANDS = ("compute", "update", "draw", "sizes")
KINDS = {
    "figures": (".svg", ".png", ".json"),
    "scenes": (".vtksz",),
    "videos": (".mp4",),
}


def stems():
    """The recipes that have a figure script."""
    return sorted(p.stem for p in SCRIPTS.glob("*.py"))


def load_script(stem):
    """Import ``docs/_figures/<stem>.py`` by path."""
    spec = importlib.util.spec_from_file_location(
        f"gfem_figure_{stem.replace('-', '_')}", SCRIPTS / f"{stem}.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def page_hash(stem):
    """The sha256 of a recipe page."""
    return hashlib.sha256((RECIPES / f"{stem}.md").read_bytes()).hexdigest()


def script_hash(stem):
    """The sha256 of a recipe's figure script (``compute`` is part of it)."""
    return hashlib.sha256((SCRIPTS / f"{stem}.py").read_bytes()).hexdigest()


def has_stand_in(stem):
    """Whether the script of ``stem`` defines ``build_stand_in`` (read, not run)."""
    tree = ast.parse((SCRIPTS / f"{stem}.py").read_text(encoding="utf-8"))
    return any(
        isinstance(n, ast.FunctionDef) and n.name == "build_stand_in" for n in tree.body
    )


def tools_hash():
    """The sha256 of the stand-in builders (``TOOL_FILES``), in order."""
    digest = hashlib.sha256()
    for path in TOOL_FILES:
        digest.update(path.read_bytes())
    return digest.hexdigest()


def cache_state(stem, cache):
    """Why the cache of ``stem`` cannot be drawn from, or ``None`` if it can.

    A cache is the arrays and the record of the page and script they came from:
    missing when either file is absent, stale when the page or the script changed
    since (or the record predates the script's hash). A script with a stand-in also
    depends on the builders it calls (``TOOL_FILES``): stale when they changed, or
    when the record has no ``tools_sha256``.
    """
    if not (cache / f"{stem}.npz").is_file() or not (cache / f"{stem}.json").is_file():
        return "missing"
    meta = json.loads((cache / f"{stem}.json").read_text(encoding="utf-8"))
    hashes = [("page", page_hash(stem)), ("script", script_hash(stem))]
    if has_stand_in(stem):
        hashes.append(("tools", tools_hash()))
    changed = [what for what, now in hashes if meta.get(f"{what}_sha256") != now]
    return f"stale ({' and '.join(changed)} changed since compute)" if changed else None


def skipped_sections(page, script):
    """The sections a page run leaves out: ``SKIP`` and those after ``SECTION``."""
    import docs_pages as dp

    order = []
    for example in dp.examples(page):
        if example.section not in order:
            order.append(example.section)
    if script.SECTION not in order:
        msg = f"SECTION {script.SECTION!r} has no Python block on the page"
        raise ValueError(msg)
    after = order[order.index(script.SECTION) + 1 :]
    return (*getattr(script, "SKIP", ()), *after)


def git(*args):
    """The output of a git command in the repository ("" if it fails)."""
    try:
        done = subprocess.run(
            ["git", *args],  # noqa: S607
            cwd=ROOT,
            capture_output=True,
            text=True,
            check=False,
        )
    except OSError:  # no git executable on the PATH (some Windows runners)
        return ""
    return done.stdout.strip() if done.returncode == 0 else ""


def check_output(stem, script, ran):
    """Raise when the page's output blocks differ from what its code printed.

    ``script.TOLERANCE`` (optional) is the loosest relative tolerance of the page's
    own test, for a page whose printed numbers move more than the default between
    runs; the page test stays the precise gate.
    """
    import docs_pages as dp

    options = {"tolerance": script.TOLERANCE} if hasattr(script, "TOLERANCE") else {}
    problems = dp.output_problems(ran, **options)
    if problems:
        msg = f"{stem}: the page's output differs from what its code printed:\n"
        raise RuntimeError(msg + "\n".join(problems))


def compute(stem, cache):
    """Run the page, call the script's ``compute`` and cache the arrays."""
    import docs_pages as dp
    import numpy as np

    script = load_script(stem)
    path = RECIPES / f"{stem}.md"
    page = path.read_text(encoding="utf-8")
    started = time.perf_counter()
    namespace = {"__name__": stem}
    with tempfile.TemporaryDirectory() as workdir:
        sys.path.insert(0, workdir)  # a recipe imports the files it downloads
        try:
            stand_in = getattr(script, "build_stand_in", None)
            if stand_in is not None:  # writes the files the page reads, seeds names
                namespace.update(stand_in(Path(workdir)) or {})
            ran = dp.run_page(
                path,
                Path(workdir),
                skip=skipped_sections(page, script),
                namespace=namespace,
            )
            if stand_in is None:  # a stand-in page shows no output to compare
                check_output(stem, script, ran)
            data = script.compute(namespace)
        finally:
            sys.path.remove(workdir)
    cache.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache / f"{stem}.npz", **data)
    seconds = time.perf_counter() - started
    record = {
        "page_sha256": page_hash(stem),
        "script_sha256": script_hash(stem),
        "commit": git("rev-parse", "HEAD"),
        "host": socket.gethostname(),
        "seconds": round(seconds, 1),
    }
    if stand_in is not None:
        record["tools_sha256"] = tools_hash()
    (cache / f"{stem}.json").write_text(
        json.dumps(record, indent=1) + "\n", encoding="utf-8"
    )
    print(f"{stem}: computed in {seconds:.0f} s on {record['host']}")


def draw(stem, cache, preview):
    """Draw the script's figures from the cache."""
    import gfem_figures
    import gfem_recipe_figures
    import numpy as np

    script = load_script(stem)
    state = cache_state(stem, cache)
    if state:
        msg = f"{stem}: cache {state}, recompute: just recipe-figures compute {stem}"
        raise RuntimeError(msg)
    with np.load(cache / f"{stem}.npz", allow_pickle=False) as npz:
        data = {key: npz[key] for key in npz.files}
    gfem_figures.apply_style()
    save = gfem_recipe_figures.Saver(
        stem, FIGURES, preview, stand_in=getattr(script, "STAND_IN", None)
    )
    script.draw(data, save)
    if not save.records:
        msg = f"{stem}: draw saved no figure"
        raise RuntimeError(msg)
    print(f"{stem}: drew {', '.join(save.records)}")


def total(directory, suffixes):
    """The bytes of the files of ``directory`` with one of ``suffixes``."""
    return sum(
        p.stat().st_size
        for p in Path(directory).glob("*")
        if p.is_file() and p.suffix in suffixes
    )


def at_rev(rev):
    """The bytes of each kind of figure file in ``docs/_static/figures`` at ``rev``."""
    out = git("ls-tree", "-r", "-l", rev, "--", "docs/_static/figures")
    sizes = dict.fromkeys(KINDS, 0)
    for line in out.splitlines():
        meta, name = line.split("\t", 1)
        size = int(meta.split()[3])
        for kind, suffixes in KINDS.items():
            if name.endswith(suffixes):
                sizes[kind] += size
    return sizes


def sizes(against):
    """Print the bytes of the figures, scenes and videos, and the change."""
    now = {kind: total(FIGURES, suffixes) for kind, suffixes in KINDS.items()}
    before = at_rev(against) if against else None
    for kind, size in now.items():
        line = f"{kind:8s} {size:>10,d} B"
        if before is not None:
            delta = size - before[kind]
            line += f"   at {against}: {before[kind]:>10,d} B   delta {delta:+,d} B"
        print(line)


def main(argv=None):
    """Run the command; return the exit status."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--compute", action="store_true", help="force a re-solve")
    parser.add_argument("--heavy", action="store_true", help="compute HEAVY scripts")
    parser.add_argument("--cache", type=Path, default=DEFAULT_CACHE)
    parser.add_argument("--preview", type=Path, default=None)
    parser.add_argument("--against", default="HEAD", help="sizes: the revision")
    parser.add_argument("words", nargs="*", help="[compute|draw|sizes] [name ...]")
    args = parser.parse_args(argv)
    command = args.words[0] if args.words and args.words[0] in COMMANDS else None
    names = args.words[1:] if command else args.words
    if command == "sizes":
        sizes(args.against)
        return 0
    known = stems()
    unknown = [n for n in names if n not in known]
    if unknown:
        print(f"no figure script for {', '.join(unknown)}; known: {', '.join(known)}")
        return 1
    failed = []
    for stem in names or known:
        try:
            state = cache_state(stem, args.cache)
            forced = command == "compute" or (command is None and args.compute)
            solve = command != "draw" and (forced or state is not None)
            if solve and _blocked(stem, args):
                solve = False
                if state is not None:  # nothing to draw from
                    print(f"{stem}: cache {state}")
                    continue
            if solve:
                if state is not None and not forced:
                    print(f"{stem}: cache {state}")
                compute(stem, args.cache)
            if command not in ("compute", "update"):
                draw(stem, args.cache, args.preview)
        except Exception:  # noqa: BLE001  (report every recipe, then fail)
            traceback.print_exc()
            failed.append(stem)
    if failed:
        print(f"failed: {', '.join(failed)}")
        return 1
    return 0


def _blocked(stem, args):
    """Whether ``stem`` is heavy and ``--heavy`` is not given: say so."""
    if getattr(load_script(stem), "HEAVY", False) and not args.heavy:
        print(
            f"{stem}: heavy: compute with --heavy --cache DIR elsewhere, "
            "then draw --cache DIR"
        )
        return True
    return False


if __name__ == "__main__":
    with contextlib.suppress(BrokenPipeError):
        sys.exit(main())
