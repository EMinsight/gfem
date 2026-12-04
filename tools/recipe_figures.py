r"""Write the recipe figures: docs/_static/figures/*.

Usage: python tools/recipe_figures.py [--compute] [--heavy] [--cache DIR]
                                      [--preview DIR]
                                      [compute|update|draw|check|sizes] [name ...]
(``just recipe-figures ...``)

A name is a recipe stem with a script in ``docs/_figures``; none means every
script. A script holds metadata only (``FIGURES``, optional ``HEAVY``,
``STAND_IN`` with ``build_stand_in``, ``TOLERANCE``, ``SKIP``): the figure's code
is on the page, in the folded "Plot it" block of its ``:::{recipe-figure}`` fence
(an optional sample block, then the draw block). ``compute`` runs the page's
python blocks in reading order up to the last fold (the draw blocks of the folds
are left out), the fold's sample block included, and pickles the names each draw
block reads into ``<cache>/<stem>.pkl``, beside ``<stem>.json`` (the hashes of
what ran, the gfem version, the commit, the host and the seconds taken). ``draw``
unpickles them and runs each draw block with every ``gfem.plot.light`` or
``gfem.plot.dark`` style mapped to the docs' light stack at the figure column's
size, ``plt.show()`` and ``Plotter.show()`` collected in order, so restyling never
solves again. A fold with no content is the figure that the page's own preceding
block draws: nothing is cached and ``draw`` runs the page.

Either way the sidecar of each figure carries ``sources``, the sha256 of what
drew it: ``code`` (the executed page and sample blocks), ``draw`` (the draw
blocks), ``script`` and ``files`` (the helpers under
``tools/`` and ``tests/`` it imports and every data file ``gfem.data.fetch``
returned), line endings read as ``\\n``. ``stale`` compares them with the files
now; gfem itself is not hashed.

- no subcommand: compute the names whose cache is missing or stale, then draw;
- ``compute``: solve and cache only (``--compute`` forces a re-solve with no
  subcommand); a script with ``HEAVY = True`` needs ``--heavy``, so that it is
  solved where the memory is, with ``--cache`` pointing at the results to draw;
- ``update``: ``compute`` for the names whose cache is missing or stale only;
- ``draw``: draw from the cache; a cache missing, or stale (the code that made it
  changed since), is reported as such, asks to recompute and is not drawn;
- ``check [name ...]``: print each figure whose ``sources`` no longer match, as the
  unit test does, and exit 1 if there is one (no solve, no matplotlib);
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
import builtins
import contextlib
import hashlib
import importlib
import importlib.util
import json
import os
import pickle
import re
import socket
import subprocess
import sys
import tempfile
import time
import traceback
import types
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"
SCRIPTS = DOCS / "_figures"
RECIPES = DOCS / "recipes"
FIGURES = DOCS / "_static" / "figures"
DEFAULT_CACHE = DOCS / "_build" / "recipe-figures"
#: The helper modules a figure depends on are looked for in these folders.
HELPER_FOLDERS = ("tools", "tests")
#: The runner's own page reader: a change to it restyles nothing.
RUNNER_MODULES = frozenset({"docs_pages"})
CACHE_WARN = 20_000_000  # B: a pickle over this is worth a look
sys.path[:0] = [str(DOCS / "_ext"), str(ROOT / "tests"), str(ROOT / "tools")]

COMMANDS = ("compute", "update", "draw", "check", "sizes")
KINDS = {
    "figures": (".svg", ".png", ".json"),
    "scenes": (".vtksz",),
    "videos": (".mp4",),
}
#: The namespaces of the draw blocks that showed a plotter. A mapper holds its
#: dataset weakly, so a render is only drawable while the names that built it live.
KEPT = []
WIDTH_IN = 6.25  # in: the figure column (gfem_recipe_figures.WIDTH_IN)
DOCS_STYLES = ("gfem.plot.light", "gfem.plot.dark")
_DIRECTIVE = re.compile(r"^(?:```|:::)\{recipe-figure\}[ \t]+(\S+)", re.MULTILINE)
# A line end is ``\n``, ``\r\n``, or ``\r\r\n`` (a ``\n`` file converted twice, as a
# Windows text-mode write of an already converted file does); a stray ``\r`` left
# before the newline would break every ``^...\n`` pattern of the page parsers.
_LINE_END = re.compile(rb"\r+\n")


# --- what a stem is: its script read as data, its page -------------------------------


def stems():
    """The recipes that have a figure script."""
    return sorted(p.stem for p in SCRIPTS.glob("*.py"))


def read_text(path):
    r"""A file's text with line endings read as ``\\n`` (a Windows checkout agrees)."""
    return _LINE_END.sub(b"\n", Path(path).read_bytes()).decode("utf-8")


def file_hash(path):
    r"""The sha256 of a file's bytes, line endings read as ``\\n``."""
    data = _LINE_END.sub(b"\n", Path(path).read_bytes())
    return hashlib.sha256(data).hexdigest()


def blocks_hash(blocks):
    """The sha256 of a list of code blocks (the JSON of the list)."""
    return hashlib.sha256(json.dumps(list(blocks)).encode("utf-8")).hexdigest()


def load_script(stem):
    """Import ``docs/_figures/<stem>.py`` by path."""
    spec = importlib.util.spec_from_file_location(
        f"gfem_figure_{stem.replace('-', '_')}", SCRIPTS / f"{stem}.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def metadata(stem):
    """The script of ``stem`` read, not run: its literals.

    The top-level constants that ``ast.literal_eval`` reads (``SKIP``,
    ``FIGURES``, ``HEAVY``, ``TOLERANCE``, ``STAND_IN``...).
    """
    tree = ast.parse(read_text(SCRIPTS / f"{stem}.py"))
    found = {}
    for node in tree.body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1:
            target = node.targets[0]
            if isinstance(target, ast.Name):
                with contextlib.suppress(ValueError):
                    found[target.id] = ast.literal_eval(node.value)
    return found


def figure_names(page):
    """The names of the ``{recipe-figure}`` directives of a page, both forms."""
    return _DIRECTIVE.findall(page)


def empty_fold(page):
    """Whether the folds of ``page`` have no code: the page's own blocks draw them.

    Raises ``ValueError`` for a page that mixes empty folds and folds with code: a
    page is drawn from its cache or by running itself, not both.
    """
    import docs_pages as dp

    empty = [f.name for f in dp.folds(page) if not f.blocks]
    if empty and len(empty) != len(dp.folds(page)):
        coded = [f.name for f in dp.folds(page) if f.blocks]
        msg = (
            f"the page mixes empty folds ({', '.join(empty)}) and folds with code "
            f"({', '.join(coded)}); give every figure its folded code or none"
        )
        raise ValueError(msg)
    return bool(empty)


# --- what a run executes, and what it depends on -------------------------------------


def plan(meta, page):
    """The blocks a run of the stem executes, ``[(example, role)]`` in page order.

    A stem runs the python blocks of the page in reading order up to the end of its
    last fold, fold blocks included; ``role`` is ``"page"``, ``"sample"`` or
    ``"draw"`` (the last block of a fold, read by `draw`, not run with the page).
    The sections of ``SKIP`` are left out.

    Raises ``ValueError`` for a page with no fold, a fold of more than two
    python blocks or a page mixing empty and coded folds.
    """
    import docs_pages as dp

    skip = tuple(meta.get("SKIP", ()))
    folds = dp.folds(page)
    if not folds:
        msg = "the page has no :::{recipe-figure} fence"
        raise ValueError(msg)
    empty_fold(page)  # refuses a page that mixes the two kinds of fold
    if any(len(f.blocks) > 2 for f in folds):
        msg = "a recipe-figure fence holds at most two python blocks"
        raise ValueError(msg)
    last = max(f.end for f in folds)
    by_name = {f.name: f for f in folds}
    seen = {}
    items = []
    for example in dp.examples(page, folds=True):
        if example.start >= last or example.section in skip:
            continue
        if example.figure is None:
            items.append((example, "page"))
            continue
        fold = by_name[example.figure]
        seen[fold.name] = seen.get(fold.name, 0) + 1
        items.append(
            (example, "draw" if seen[fold.name] == len(fold.blocks) else "sample")
        )
    return items


def helper_files(texts):
    """The helper modules (``tools/``, ``tests/``) that ``texts`` import, transitively.

    Read from the imports of each source, nested ones too; the repository-relative
    POSIX paths, sorted.
    """
    found = {}
    todo = list(texts)
    while todo:
        try:
            tree = ast.parse(todo.pop())
        except SyntaxError:
            continue
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                names = [a.name.split(".")[0] for a in node.names]
            elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                names = [node.module.split(".")[0]]
            else:
                continue
            for name in names:
                if name in found or name in RUNNER_MODULES:
                    continue
                for folder in HELPER_FOLDERS:
                    path = ROOT / folder / f"{name}.py"
                    if path.is_file():
                        found[name] = path
                        todo.append(read_text(path))
                        break
    return sorted(p.relative_to(ROOT).as_posix() for p in found.values())


def sources_now(stem, files=None, *, extra=()):
    """The ``sources`` of ``stem`` from the files as they are.

    ``files`` are the repository-relative paths to hash (those a sidecar recorded);
    by default the helpers the script and the executed code import, with the
    ``extra`` paths (the data files fetched). ``draw`` is the hash of the draw
    blocks, ``None`` when there are none.
    """
    meta = metadata(stem)
    page = read_text(RECIPES / f"{stem}.md")
    items = plan(meta, page)
    code = [e.code for e, role in items if role != "draw"]
    draw = [e.code for e, role in items if role == "draw"]
    if files is None:
        script = read_text(SCRIPTS / f"{stem}.py")
        files = {*helper_files([script, *code]), *extra}
    return {
        "code": blocks_hash(code),
        "draw": blocks_hash(draw) if draw else None,
        "script": file_hash(SCRIPTS / f"{stem}.py"),
        "files": {path: file_hash(ROOT / path) for path in sorted(files)},
    }


def compare(recorded, now):
    """What differs between two ``sources``, as words: ``code``, ``files: x``..."""
    changed = [k for k in ("code", "draw", "script") if recorded.get(k) != now.get(k)]
    before = recorded.get("files", {})
    paths = [p for p in sorted(before) if now["files"].get(p) != before[p]]
    if paths:
        changed.append(f"files: {', '.join(paths)}")
    return changed


def stale(stem):
    """The reasons the figures of ``stem`` no longer match their sources, as messages.

    Pure: the script and the page are read, never run, and the files are hashed; no
    matplotlib, no solve, no network. Empty when every sidecar of the page's
    ``{recipe-figure}`` directives records the sources of the files now.
    """
    redraw = f"redraw: just recipe-figures {stem}"
    if metadata(stem).get("HEAVY"):
        redraw += " (heavy: compute with --heavy on MN5, then draw --cache DIR)"
    page = read_text(RECIPES / f"{stem}.md")
    records, problems = {}, []
    for name in figure_names(page):
        sidecar = FIGURES / f"{name}.json"
        record = json.loads(read_text(sidecar)) if sidecar.is_file() else {}
        if not record:
            problems.append(f"{name}: no sidecar; {redraw}")
        elif not record.get("sources"):
            problems.append(f"{name}: no sources recorded; {redraw}")
        else:
            records[name] = record["sources"]
    if problems:
        return problems
    if not records:
        return [f"{stem}: the page has no recipe figure; {redraw}"]
    (first_name, first), *others = records.items()
    for name, sources in others:
        if sources != first:
            return [
                (
                    f"{stem}: {name} records other sources than {first_name}; "
                    f"redraw the figures together: {redraw}"
                )
            ]
    try:
        now = sources_now(stem, files=first.get("files", {}))
    except ValueError as error:
        return [f"{stem}: {error}; fix docs/_figures/{stem}.py or the page"]
    changed = compare(first, now)
    if changed:
        return [f"{stem}: figure stale ({', '.join(changed)} changed); {redraw}"]
    return []


# --- the cache -----------------------------------------------------------------------


def cache_files(stem, cache):
    """The two files of a stem's cache: the data and the record."""
    return cache / f"{stem}.pkl", cache / f"{stem}.json"


def cache_state(stem, cache):
    """Why the cache of ``stem`` cannot be drawn from, or ``None`` if it can.

    A cache is the data and the record of the ``sources`` they came from: missing
    when either file is absent, stale when the code, the script or a file it
    depends on changed since (or the record predates ``sources``). A page whose
    figure its own block draws has no cache to be stale. The draw blocks are not
    part of the cache: restyling does not stale it.
    """
    page = read_text(RECIPES / f"{stem}.md")
    if empty_fold(page):
        return None
    data, record = cache_files(stem, cache)
    if not data.is_file() or not record.is_file():
        return "missing"
    recorded = json.loads(record.read_text(encoding="utf-8")).get("sources")
    if not recorded:
        return "stale (record predates sources)"
    now = sources_now(stem, files=recorded["files"])
    changed = [c for c in compare(recorded, now) if c != "draw"]
    if changed:
        return f"stale ({', '.join(changed)} changed since compute)"
    return _new_names(page, data)


def _new_names(page, data):
    """The draw blocks' names the pickle lacks, as a stale-cache reason (else None).

    A draw block restyled to read a page name it did not read at compute time
    leaves the sources fresh (the draw blocks are not in the cache's hash) yet
    cannot run from the pickle.
    """
    import docs_pages as dp

    blob = pickle.loads(data.read_bytes())  # noqa: S301
    for fold in dp.folds(page):
        saved = blob.get(fold.name)
        if saved is None:
            return f"stale (the cache holds no names of {fold.name})"
        have = {*saved["values"], *saved["modules"]}
        new = [
            n for n in scan(fold.draw)[0] if n not in have and not hasattr(builtins, n)
        ]
        if new:
            return (
                f"stale (the draw block of {fold.name} reads new names {sorted(new)})"
            )
    return None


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


def check_output(stem, meta, ran):
    """Raise when the page's output blocks differ from what its code printed.

    ``TOLERANCE`` (optional) is the loosest relative tolerance of the page's own
    test, for a page whose printed numbers move more than the default between
    runs; the page test stays the precise gate.
    """
    import docs_pages as dp

    options = {"tolerance": meta["TOLERANCE"]} if "TOLERANCE" in meta else {}
    problems = dp.output_problems(ran, **options)
    if problems:
        msg = f"{stem}: the page's output differs from what its code printed:\n"
        raise RuntimeError(msg + "\n".join(problems))


# --- running the page ----------------------------------------------------------------


_COMPREHENSIONS = (ast.ListComp, ast.SetComp, ast.GeneratorExp, ast.DictComp)
_FUNCTIONS = (ast.Lambda, ast.FunctionDef, ast.AsyncFunctionDef)


class _Scope(ast.NodeVisitor):
    """The names a scope's own code stores and loads (nested scopes included).

    Nested scopes add what they read and do not bind themselves, so ``loads`` less
    ``stores`` are the names the scope reads from outside.
    """

    def __init__(self):
        self.stores, self.loads = set(), set()

    def visit_Name(self, node):
        (self.loads if isinstance(node.ctx, ast.Load) else self.stores).add(node.id)

    def visit_Import(self, node):
        self.stores |= {a.asname or a.name.split(".")[0] for a in node.names}

    def visit_ImportFrom(self, node):
        self.stores |= {a.asname or a.name for a in node.names}

    def visit_ExceptHandler(self, node):
        if node.name:
            self.stores.add(node.name)
        self.generic_visit(node)

    def _nested(self, node):
        if hasattr(node, "name"):
            self.stores.add(node.name)
        for outer in _evaluated_now(node):
            self.visit(outer)
        self.loads |= free_in(node)

    visit_FunctionDef = visit_AsyncFunctionDef = visit_Lambda = _nested  # noqa: N815
    visit_ClassDef = visit_ListComp = visit_SetComp = _nested  # noqa: N815
    visit_GeneratorExp = visit_DictComp = _nested  # noqa: N815


def _evaluated_now(node):
    """What a nested scope's definition evaluates in the enclosing scope."""
    yield from getattr(node, "decorator_list", ())
    yield from getattr(node, "bases", ())
    arguments = getattr(node, "args", None)
    if arguments is not None:
        for default in (*arguments.defaults, *arguments.kw_defaults):
            if default is not None:
                yield default


def free_in(scope):
    """The names that a function, lambda, class or comprehension reads from outside."""
    inner = _Scope()
    if isinstance(scope, _FUNCTIONS):
        arguments = scope.args
        every = [*arguments.posonlyargs, *arguments.args, *arguments.kwonlyargs]
        every += [a for a in (arguments.vararg, arguments.kwarg) if a]
        inner.stores |= {a.arg for a in every}
        body = scope.body if isinstance(scope.body, list) else [scope.body]
    elif isinstance(scope, ast.ClassDef):
        body = scope.body
    elif isinstance(scope, ast.DictComp):
        body = [*scope.generators, scope.key, scope.value]
    else:
        body = [*scope.generators, scope.elt]
    for node in body:
        inner.visit(node)
    return inner.loads - inner.stores


class _Order(ast.NodeVisitor):
    """The module-level names of a block in execution order: read before bound.

    ``reads`` are the names the block reads before it binds them (a name read after
    its own binding is the block's, not the page's); ``bound`` all the names it
    binds; ``later`` the names read inside functions, lambdas, classes and
    comprehensions, which run after the code around them.
    """

    def __init__(self):
        self.reads, self.bound, self.later = set(), set(), set()
        self.imported = set()

    def visit_Name(self, node):
        if isinstance(node.ctx, ast.Load):
            if node.id not in self.bound:
                self.reads.add(node.id)
        elif isinstance(node.ctx, ast.Store):
            self.bound.add(node.id)

    def visit_Assign(self, node):
        self.visit(node.value)
        for target in node.targets:
            self.visit(target)

    def visit_AnnAssign(self, node):
        if node.value is not None:
            self.visit(node.value)
        self.visit(node.target)

    def visit_AugAssign(self, node):
        self.visit(node.value)
        if isinstance(node.target, ast.Name):  # x += 1 reads x first
            if node.target.id not in self.bound:
                self.reads.add(node.target.id)
            self.bound.add(node.target.id)
        else:
            self.visit(node.target)

    def visit_NamedExpr(self, node):
        self.visit(node.value)
        self.visit(node.target)

    def visit_For(self, node):
        self.visit(node.iter)
        self.visit(node.target)
        for child in (*node.body, *node.orelse):
            self.visit(child)

    visit_AsyncFor = visit_For  # noqa: N815

    def _scope(self, node):
        """A nested scope: what it reads runs later, its decorators and defaults now."""
        for outer in _evaluated_now(node):
            self.visit(outer)
        if isinstance(node, _COMPREHENSIONS):
            self.visit(node.generators[0].iter)  # the one part run in this scope
        if hasattr(node, "name"):
            self.bound.add(node.name)
        self.later |= free_in(node)

    visit_FunctionDef = visit_AsyncFunctionDef = visit_Lambda = _scope  # noqa: N815
    visit_ClassDef = visit_ListComp = visit_SetComp = _scope  # noqa: N815
    visit_GeneratorExp = visit_DictComp = _scope  # noqa: N815

    def visit_Import(self, node):
        for alias in node.names:
            self.imported.add(alias.asname or alias.name.split(".")[0])
            self.bound.add(alias.asname or alias.name.split(".")[0])

    def visit_ImportFrom(self, node):
        for alias in node.names:
            self.imported.add(alias.asname or alias.name)
            self.bound.add(alias.asname or alias.name)

    def visit_ExceptHandler(self, node):
        if node.type is not None:
            self.visit(node.type)
        if node.name:
            self.bound.add(node.name)
        for child in node.body:
            self.visit(child)


def scan(code):
    """``(reads, assigned)`` of a block: names read before binding, names it assigns.

    ``assigned`` leaves out the names it only imports (importing a module again
    binds the same object). Builtins are not set aside here (see `free_names`). A
    name read inside a
    function, lambda, class or comprehension counts when the block binds it
    nowhere at module level (the function may run after the binding).
    """
    order = _Order()
    order.visit(ast.parse(code))
    return order.reads | (order.later - order.bound), order.bound - order.imported


def free_names(code, namespace=None):
    """The names a block reads that it neither binds first nor imports.

    A name read before the block binds it (``x = x * 1e6``, ``n += 1``) comes from
    the page. A builtin is set aside unless ``namespace`` (the page's names) binds
    it: a page may shadow ``max`` or ``sum``.
    """
    reads = scan(code)[0]
    keep = set(namespace or ())
    return sorted(n for n in reads if n not in dir(builtins) or n in keep)


def freeze(name, code, namespace):
    """The names the draw block ``code`` reads, from ``namespace``, ready to pickle.

    Modules are kept by import name. A name the page never binds, or one that does
    not pickle, raises with what to do about it.
    """
    wanted = free_names(code, namespace)
    missing = [n for n in wanted if n not in namespace]
    if missing:
        msg = f"{name}: the draw block reads {missing}, which the page never binds"
        raise NameError(msg)
    modules = {
        n: namespace[n].__name__
        for n in wanted
        if isinstance(namespace[n], types.ModuleType)
    }
    values = {n: namespace[n] for n in wanted if n not in modules}
    for n, value in values.items():
        try:
            pickle.dumps(value)
        except Exception as error:  # any pickling failure
            msg = (
                f"{name}: the draw block reads {n!r} ({type(value).__name__}), "
                f"which cannot be pickled ({error}); sample it in the sample block"
            )
            raise TypeError(msg) from error
    return {"modules": modules, "values": values}


@contextlib.contextmanager
def fetched_files():
    """Route ``gfem.data.fetch`` to the repository's copies; yield the paths it used.

    The run needs no installed checkout and no network, and the yielded list fills
    with the data files the figure depends on (repository-relative POSIX paths).
    """
    import docs_pages as dp

    from gfem import data

    used = []
    original = data._checkout  # noqa: SLF001

    def checkout(repo_path):
        path = dp.repo_checkout(repo_path)
        if path is not None and repo_path not in used:
            used.append(repo_path)
        return path

    data._checkout = checkout  # noqa: SLF001
    try:
        yield used
    finally:
        data._checkout = original  # noqa: SLF001


def run_page(stem, meta, page, *, on_draw=None, on_page=None):
    """Execute the blocks of `plan` in one namespace, as a reader runs the page.

    ``on_draw(fold, namespace)`` is called where a fold's draw block stands (the
    block is not run); ``on_page(example, namespace)`` after each other block.
    Returns ``(ran, namespace, files, seconds)``: the blocks with what they
    printed, the namespace, the data files fetched, the seconds taken.
    """
    import dataclasses
    import io

    import docs_pages as dp

    hook = getattr(load_script(stem), "build_stand_in", None)
    folds = {f.name: f for f in dp.folds(page)}
    namespace = {"__name__": stem}
    ran = []
    started = time.perf_counter()
    with tempfile.TemporaryDirectory() as workdir:
        sys.path.insert(0, workdir)  # a recipe imports the files it downloads
        try:
            if hook is not None:  # writes the files the page reads, seeds names
                namespace.update(hook(Path(workdir)) or {})
            with dp.no_network(), contextlib.chdir(workdir), fetched_files() as files:
                for example, role in plan(meta, page):
                    if role == "draw":
                        if on_draw is not None:
                            on_draw(folds[example.figure], namespace)
                        continue
                    out = io.StringIO()
                    with contextlib.redirect_stdout(out):
                        exec(compile(example.code, f"{stem}.md", "exec"), namespace)  # noqa: S102
                    ran.append(dataclasses.replace(example, printed=out.getvalue()))
                    if on_page is not None:
                        on_page(example, namespace)
        finally:
            sys.path.remove(workdir)
    return ran, namespace, files, time.perf_counter() - started


def compute(stem, cache):
    """Run the page, cache what the figures are drawn from, write the record."""
    import gfem

    meta = metadata(stem)
    page = read_text(RECIPES / f"{stem}.md")
    if empty_fold(page):
        print(f"{stem}: the page's own block draws the figure; nothing to cache")
        return
    script = load_script(stem)
    snapshots = {}

    def on_draw(fold, namespace):
        snapshots[fold.name] = freeze(fold.name, fold.draw, namespace)

    ran, _namespace, files, seconds = run_page(stem, meta, page, on_draw=on_draw)
    if getattr(script, "build_stand_in", None) is None:  # a stand-in shows no output
        check_output(stem, meta, ran)
    cache.mkdir(parents=True, exist_ok=True)
    data_file, record_file = cache_files(stem, cache)
    blob = pickle.dumps(snapshots)
    data_file.write_bytes(blob)
    if len(blob) > CACHE_WARN:
        print(f"{stem}: warning: the cache is {len(blob) / 1e6:.0f} MB")
    sources = sources_now(stem, extra=files)
    del sources["draw"]  # a restyle must not stale the cache
    record = {
        "sources": sources,
        "gfem_version": gfem.__version__,
        "commit": git("rev-parse", "HEAD"),
        "host": socket.gethostname(),
        "seconds": round(seconds, 1),
    }
    record_file.write_text(json.dumps(record, indent=1) + "\n", encoding="utf-8")
    print(f"{stem}: computed in {seconds:.0f} s on {record['host']}")


# --- drawing -------------------------------------------------------------------------


@contextlib.contextmanager
def docs_matplotlib(height):
    """The ``gfem.plot`` styles mapped to the docs' light stack at the figure column.

    Inside the block ``plt.style.use`` and ``plt.style.context`` of
    ``gfem.plot.light`` or ``gfem.plot.dark`` apply ``gfem.plot.light``, the Barlow
    style and a figure `WIDTH_IN` by ``height`` inches in constrained layout; any
    other style raises. The dark figure of the docs is this one recoloured.
    """
    import gfem_figures
    import matplotlib as mpl
    from matplotlib import style as mstyle

    import gfem.plot  # noqa: F401  (registers the styles)

    gfem_figures.apply_style()
    size = {"figure.figsize": (WIDTH_IN, height), "figure.constrained_layout.use": True}
    stack = ["gfem.plot.light", gfem_figures.FONT_STYLE, size]
    real_use, real_context = mstyle.use, mstyle.context

    def mapped(style):
        if style is stack:  # matplotlib's own context() calls use() with it
            return stack
        names = [style] if isinstance(style, str) else list(style)
        if not all(n in DOCS_STYLES for n in names):
            msg = f"a recipe figure draws in a gfem.plot style, not {style!r}"
            raise ValueError(msg)
        return stack

    mstyle.use = lambda style: real_use(mapped(style))
    mstyle.context = lambda style, after_reset=False: real_context(
        mapped(style), after_reset
    )
    try:
        with mpl.rc_context():
            real_use(stack)
            yield
    finally:
        mstyle.use, mstyle.context = real_use, real_context


class Shown(list):
    """What a draw block showed, in call order, and ``animations``, those it made."""

    def __init__(self):
        """An empty list with no animations."""
        super().__init__()
        self.animations = []


@contextlib.contextmanager
def captured_shows(code=""):
    """Collect what ``plt.show()`` and ``Plotter.show()`` show, in call order.

    ``plt.show()`` becomes a no-op that appends each figure not shown yet and not
    open before the block started (a figure the page left open is not the draw
    block's); with
    PyVista loaded it goes off-screen and ``Plotter.show()`` appends the plotter and
    returns (PyVista is loaded here when ``code``, the block about to run, names it,
    so that the block's own import finds ``show`` already replaced). Every
    ``FuncAnimation`` made while the block runs is collected too (an animation
    stops working when garbage collected, bound to a name or not). Yields the
    `Shown` list, which fills as the draw block runs.
    """
    import matplotlib.pyplot as plt
    from matplotlib._pylab_helpers import Gcf
    from matplotlib.animation import FuncAnimation

    shown = Shown()
    real_show = plt.show
    already_open = [m.canvas.figure for m in Gcf.get_all_fig_managers()]

    def show(*_args, **_kwargs):
        for number in plt.get_fignums():
            fig = plt.figure(number)
            if not any(fig is s for s in shown + already_open):
                shown.append(fig)

    plt.show = show
    real_init = FuncAnimation.__init__

    def init(self, *args, **kwargs):
        real_init(self, *args, **kwargs)
        shown.animations.append(self)

    FuncAnimation.__init__ = init
    pv = sys.modules.get("pyvista")
    if pv is None and "pyvista" in code and importlib.util.find_spec("pyvista"):
        pv = importlib.import_module("pyvista")  # the block imports it itself
    if pv is not None:
        real_plotter_show, real_off_screen = pv.Plotter.show, pv.OFF_SCREEN
        pv.OFF_SCREEN = True
        pv.Plotter.show = lambda self, *_a, **_k: shown.append(self)
    try:
        yield shown
    finally:
        plt.show = real_show
        FuncAnimation.__init__ = real_init
        if pv is not None:
            pv.Plotter.show, pv.OFF_SCREEN = real_plotter_show, real_off_screen


def suffix_of(stem, name):
    """The ``Saver`` suffix of figure ``name``: ``""`` for the stem, else the word."""
    return "" if name == stem else name.removeprefix(f"{stem}-")


def figures_from_cache(stem, meta, page, cache):
    """The figures the draw blocks show, ``[(name, figure)]`` in capture order.

    Each fold's draw block runs in a fresh namespace of its pickled names; the
    height of the fold's first figure sets the figure size of the block.
    """
    import docs_pages as dp

    names = list(meta["FIGURES"])
    blob = pickle.loads(cache_files(stem, cache)[0].read_bytes())  # noqa: S301
    figures = []
    for fold in dp.folds(page):
        saved = blob[fold.name]
        namespace = {"__name__": "__main__", **saved["values"]}
        for name, module in saved["modules"].items():
            namespace[name] = importlib.import_module(module)
        if len(figures) >= len(names):
            msg = (
                f"{stem}: the draw blocks show more figures than FIGURES names {names}"
            )
            raise ValueError(msg)
        height = meta["FIGURES"][names[len(figures)]].get("height", 3.0)  # 3D: none
        with docs_matplotlib(height), captured_shows(fold.draw) as shown:
            exec(compile(fold.draw, f"{fold.name}:draw", "exec"), namespace)  # noqa: S102
        animations = shown.animations
        shown = [s for s in shown if not any(s is f for f in figures)]  # earlier folds
        KEPT.append(namespace)
        if not shown:
            msg = f"{fold.name}: the draw block never calls plt.show()"
            raise ValueError(msg)
        for fig in shown:
            if hasattr(fig, "savefig"):
                _keep_loop(fig, animations)
        figures += shown
    return figures


def note_plotter(plotter, vectors=()):
    """The ``fields`` and ``vectors`` of a plotter's render, read off its actors.

    Each coloured actor is a field: its kind is the one in the name of its lookup
    table's colormap (``gfem_<kind>`` or ``gfem_<kind>_dark``), its limits are the
    range the mapper draws, so that a wrong ``clim`` is seen by the guard, its
    ``data_max`` comes from the values it maps (``values_real`` and ``values_imag``
    of a `gfem.plot.field3d` actor, the active scalars of a plain mesh) and its label
    from the scalar bar's title. A colormap that is not gfem's is a field of
    ``kind: null``, which the guard fails. ``vectors`` are the records the figure
    declares for what pyvista datasets cannot say (the warp and the tubes): the
    glyph's quantity and phase are the author's, not read from a mesh. Returns the
    kind of the render (one: the still takes one).
    """
    import gfem_recipe_figures as rf
    import numpy as np
    import pyvista as pv

    from gfem.plot._rules import limits

    titles = {
        bar.GetLookupTable().GetAddressAsString(""): title
        for title, bar in plotter.scalar_bars.items()
    }
    kinds = set()
    for actor in plotter.renderer.actors.values():
        if not isinstance(actor, pv.Actor) or not rf._coloured(actor):  # noqa: SLF001
            continue
        table = actor.mapper.lookup_table
        name = getattr(getattr(table, "cmap", None), "name", None) or ""
        kind = (
            name.removeprefix("gfem_").removesuffix("_dark")
            if name.startswith("gfem_")
            else None
        )
        data = actor.mapper.dataset
        if "values_real" in data.point_data:
            values = np.asarray(data.point_data["values_real"])
            if "values_imag" in data.point_data:
                values = values + 1j * np.asarray(data.point_data["values_imag"])
        else:
            values = np.asarray(data.active_scalars)
        if kind is None:
            entry = {"kind": None}
        else:
            entry = limits(values, kind, log=bool(table.log_scale))
            low, high = actor.mapper.scalar_range
            entry = {**entry, "vmin": float(low), "vmax": float(high)}
            entry["label"] = titles.get(table.GetAddressAsString(""))
        rf._note(plotter, "fields", entry, actor)  # noqa: SLF001
        kinds.add(kind)
    for record in vectors:
        rf._note(plotter, "vectors", dict(record))  # noqa: SLF001
    if len(kinds) != 1 or None in kinds:
        msg = f"a render has one gfem colormap kind, found {sorted(map(str, kinds))}"
        raise ValueError(msg)
    return kinds.pop()


def _keep_loop(fig, animations):
    """Hang the draw block's animation of ``fig`` on it, for the Saver to encode.

    ``animations`` are all the ``FuncAnimation`` the block made, bound to a name or
    not. A `gfem.plot.loop` animation stops working when it is garbage collected,
    which the end of the block's namespace would do; a figure with none keeps no
    loop.
    """
    loops = [a for a in animations if a._fig is fig]  # noqa: SLF001
    if len(loops) > 1:
        msg = f"{len(loops)} animations on one figure, at most one loop"
        raise ValueError(msg)
    fig._recipe_loop = loops[0] if loops else None  # noqa: SLF001


def figures_from_page(stem, meta, page):
    """Run the page and take, for each empty fold, the figure its previous block opened.

    Returns ``(figures, files)``.
    """
    import docs_pages as dp
    import matplotlib.pyplot as plt

    items = plan(meta, page)
    after = {}  # the page block right before each fold -> the fold
    for fold in dp.folds(page):
        previous = [e for e, _ in items if e.start < fold.start][-1]
        after[previous.start] = fold.name
    figures = {}
    known = set(plt.get_fignums())

    def on_page(example, _namespace):
        nonlocal known
        if example.start in after:
            fresh = [n for n in plt.get_fignums() if n not in known]
            if len(fresh) != 1:
                msg = f"{after[example.start]}: the block opened {len(fresh)} figures"
                raise ValueError(msg)
            figures[after[example.start]] = plt.figure(fresh[0])
        known = set(plt.get_fignums())

    height = next(iter(meta["FIGURES"].values()))["height"]
    with docs_matplotlib(height):
        files = run_page(stem, meta, page, on_page=on_page)[2]
    return list(figures.values()), files


def draw(stem, cache, preview):
    """Draw the script's figures from the cache (or from the page: empty fold).

    Whatever happens, the figures it opened are closed and the namespaces it kept
    are dropped.
    """
    import matplotlib.pyplot as plt

    try:
        _draw(stem, cache, preview)
    finally:
        KEPT.clear()
        plt.close("all")


def _draw(stem, cache, preview):
    import gfem_figures
    import gfem_recipe_figures
    import matplotlib.pyplot as plt

    state = cache_state(stem, cache)
    if state:
        msg = f"{stem}: cache {state}, recompute: just recipe-figures compute {stem}"
        raise RuntimeError(msg)
    meta = metadata(stem)
    page = read_text(RECIPES / f"{stem}.md")
    gfem_figures.apply_style()
    if empty_fold(page):
        figures, files = figures_from_page(stem, meta, page)
        sources = sources_now(stem, extra=files)
    else:
        record = json.loads(cache_files(stem, cache)[1].read_text("utf-8"))
        files = record["sources"]["files"]
        sources = sources_now(stem, files=files)
        figures = figures_from_cache(stem, meta, page, cache)
    names = list(meta["FIGURES"])
    if len(figures) != len(names):
        msg = f"{stem}: {len(figures)} figures drawn, FIGURES names {names}"
        raise ValueError(msg)
    script = load_script(stem)
    save = gfem_recipe_figures.Saver(
        stem,
        FIGURES,
        preview,
        stand_in=getattr(script, "STAND_IN", None),
        sources=sources,
    )
    height = meta["FIGURES"][names[0]].get("height", 3.0)
    # The figures are written with the style they were drawn in still applied.
    with docs_matplotlib(height):
        for name, fig in zip(names, figures, strict=True):
            entry = meta["FIGURES"][name]
            if hasattr(fig, "savefig"):
                if "height" not in entry:
                    msg = f"{name}: a plot needs its figure height in FIGURES"
                    raise ValueError(msg)
                save(
                    fig,
                    suffix_of(stem, name),
                    alt=entry["alt"],
                    dimensionless=tuple(entry.get("dimensionless", ())),
                    frames=getattr(fig, "_recipe_loop", None),
                )
                plt.close(fig)
            else:  # a pyvista plotter: the render and its scene
                kind = note_plotter(fig, entry.get("vectors", ()))
                save(fig, suffix_of(stem, name), kind=kind, alt=entry["alt"])
                fig.close()
    if not save.records:
        msg = f"{stem}: draw saved no figure"
        raise RuntimeError(msg)
    print(f"{stem}: drew {', '.join(save.records)}")


def check(names):
    """Print the stale figures of ``names`` (every stem when empty); the status."""
    known = stems()
    unknown = [n for n in names if n not in known]
    if unknown:
        print(f"no figure script for {', '.join(unknown)}; known: {', '.join(known)}")
        return 1
    problems = [p for stem in names or known for p in stale(stem)]
    if problems:
        print("\n".join(problems))
    return 1 if problems else 0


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


def _process_defaults():
    """Set the run's defaults: CPU JAX, the off-screen VTK window, Agg.

    Set by the command, not at import: a test that loads this module would
    otherwise steer every later render of its process to OSMesa.
    """
    os.environ.setdefault("JAX_PLATFORMS", "cpu")
    os.environ.setdefault("VTK_DEFAULT_OPENGL_WINDOW", "vtkOSOpenGLRenderWindow")
    os.environ.setdefault("MPLBACKEND", "Agg")  # a draw block ends with plt.show()


def main(argv=None):
    """Run the command; return the exit status."""
    _process_defaults()
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--compute", action="store_true", help="force a re-solve")
    parser.add_argument("--heavy", action="store_true", help="compute HEAVY scripts")
    parser.add_argument("--cache", type=Path, default=DEFAULT_CACHE)
    parser.add_argument("--preview", type=Path, default=None)
    parser.add_argument("--against", default="HEAD", help="sizes: the revision")
    parser.add_argument(
        "words", nargs="*", help="[compute|update|draw|check|sizes] [name ...]"
    )
    args = parser.parse_args(argv)
    command = args.words[0] if args.words and args.words[0] in COMMANDS else None
    names = args.words[1:] if command else args.words
    if command == "sizes":
        sizes(args.against)
        return 0
    if command == "check":
        return check(names)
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
    if metadata(stem).get("HEAVY") and not args.heavy:
        print(
            f"{stem}: heavy: compute with --heavy --cache DIR elsewhere, "
            "then draw --cache DIR"
        )
        return True
    return False


if __name__ == "__main__":
    with contextlib.suppress(BrokenPipeError):
        sys.exit(main())
