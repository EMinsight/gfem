"""The ``gfem.plot`` package: import isolation, the guard message and the styles."""

import ast
import logging
import os
import subprocess
import sys
from importlib import resources
from pathlib import Path

import pytest

import gfem

GUARD_MESSAGE = 'gfem.plot needs matplotlib: pip install "gfem[plot]".'


def _run_fresh(code: str) -> str:
    """Run ``code`` in a fresh interpreter, so no other test has loaded matplotlib."""
    result = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=True,
        env=os.environ.copy(),
    )
    return result.stdout.strip()


def _runtime_nodes(tree: ast.AST):
    """The nodes of ``tree`` outside any ``if TYPE_CHECKING:`` block (never run)."""
    for node in ast.iter_child_nodes(tree):
        if isinstance(node, ast.If) and (
            getattr(node.test, "id", getattr(node.test, "attr", "")) == "TYPE_CHECKING"
        ):
            continue
        yield node
        yield from _runtime_nodes(node)


def _imports(path: Path) -> set[str]:
    """The top-level package of every import statement run in ``path``."""
    out = set()
    for node in _runtime_nodes(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Import):
            out |= {alias.name.split(".")[0] for alias in node.names}
        elif isinstance(node, ast.ImportFrom) and node.module and not node.level:
            out.add(node.module.split(".")[0])
    return out


def _dynamic_imports(path: Path) -> set[str]:
    """The top-level package of every literal ``import_module`` or ``__import__``."""
    out = set()
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if not isinstance(node, ast.Call) or not node.args:
            continue
        func = node.func
        name = func.attr if isinstance(func, ast.Attribute) else getattr(func, "id", "")
        first = node.args[0]
        if (
            name in {"import_module", "__import__"}
            and isinstance(first, ast.Constant)
            and isinstance(first.value, str)
        ):
            out.add(first.value.split(".")[0])
    return out


def test_importing_gfem_leaves_matplotlib_out():
    out = _run_fresh(
        "import sys, gfem; "
        "print(sorted(m for m in sys.modules if m.split('.')[0] == 'matplotlib'))"
    )
    assert out == "[]"


def test_only_the_plot_package_imports_matplotlib():
    root = Path(gfem.__file__).parent
    offenders = [
        str(p.relative_to(root))
        for p in root.rglob("*.py")
        if p.relative_to(root).parts[0] != "plot"
        and "matplotlib" in (_imports(p) | _dynamic_imports(p))
    ]
    assert offenders == []


def test_plot_without_matplotlib_names_the_extra():
    # A None entry in sys.modules makes `import matplotlib` raise ImportError.
    out = _run_fresh(
        "import sys, gfem\n"
        "sys.modules['matplotlib'] = None\n"
        "try:\n"
        "    import gfem.plot\n"
        "except ImportError as err:\n"
        "    print(err)\n"
        "else:\n"
        "    print('imported')\n"
    )
    assert out == GUARD_MESSAGE


@pytest.mark.parametrize(
    ("name", "text_colour"), [("light", "#262626"), ("dark", "#ececea")]
)
def test_package_style_resolves_by_dotted_name(name, text_colour):
    # Runs against the installed package, so it also proves the stylesheets ship.
    mpl = pytest.importorskip("matplotlib")
    import matplotlib.style  # noqa: F401

    sheet = resources.files("gfem.plot") / f"{name}.mplstyle"
    assert sheet.is_file()
    with mpl.style.context(f"gfem.plot.{name}"):
        assert mpl.colors.to_hex(mpl.rcParams["text.color"]) == text_colour


@pytest.mark.parametrize("name", ["light", "dark"])
def test_package_styles_draw_without_font_manager_logs(name, caplog):
    # The styles name no typeface and no font weight: a library import must not make
    # matplotlib log "findfont" warnings on every text lookup.
    mpl = pytest.importorskip("matplotlib")
    import matplotlib.style  # noqa: F401
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    caplog.set_level(logging.WARNING, logger="matplotlib.font_manager")
    with mpl.style.context(f"gfem.plot.{name}"):
        fig = Figure()
        FigureCanvasAgg(fig)
        ax = fig.subplots()
        ax.plot([0, 1], [0, 1], label="ω µ $\\alpha^2$")
        ax.set_title("Title")
        ax.set_xlabel("x (µm)")
        ax.set_ylabel("$\\omega$ (rad/s)")
        ax.legend()
        for fmt in ("png", "svg"):
            fig.savefig(os.devnull, format=fmt)
    assert [r.getMessage() for r in caplog.records if "font_manager" in r.name] == []


def test_importing_gfem_plot_leaves_the_3d_stack_out():
    # The 3D stack is heavy: gfem.plot loads it only when a scene is drawn.
    out = _run_fresh(
        "import sys, gfem, gfem.plot\n"
        "heavy = ('pyvista', 'vtk', 'vtkmodules', 'imageio', 'imageio_ffmpeg')\n"
        "print(sorted(m for m in sys.modules\n"
        "             if m.split('.')[0] in heavy or m.startswith('trame')))"
    )
    assert out == "[]"


def test_only_the_field_and_the_scene_module_import_pyvista():
    root = Path(gfem.__file__).parent
    allowed = {Path("_field.py"), Path("plot") / "_scene.py"}
    offenders = [
        str(p.relative_to(root))
        for p in root.rglob("*.py")
        if p.relative_to(root) not in allowed
        and "pyvista" in (_imports(p) | _dynamic_imports(p))
    ]
    assert offenders == []


def test_gfem_never_imports_imageio_or_trame_itself():
    # imageio_ffmpeg is allowed: gfem.plot._loop asks it for the ffmpeg path.
    root = Path(gfem.__file__).parent
    banned = {"imageio", "trame", "trame_vtk", "trame_pyvista"}
    offenders = [
        str(p.relative_to(root))
        for p in root.rglob("*.py")
        if banned & (_imports(p) | _dynamic_imports(p))
    ]
    assert offenders == []


def test_every_dynamic_import_of_the_plot_package_names_a_literal():
    # The import guards above read literal names only; a computed name would hide
    # an import from them.
    root = Path(gfem.__file__).parent / "plot"
    computed = []
    for path in root.glob("*.py"):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if not isinstance(node, ast.Call):
                continue
            func = node.func
            name = (
                func.attr
                if isinstance(func, ast.Attribute)
                else getattr(func, "id", "")
            )
            if name not in {"import_module", "__import__", "find_spec"}:
                continue
            first = node.args[0] if node.args else None
            if not (isinstance(first, ast.Constant) and isinstance(first.value, str)):
                computed.append(f"{path.name}:{node.lineno}")
    assert computed == []


def test_loop_overloads_type_2d_and_3d_inputs_apart(tmp_path):
    # The 2D artists give a FuncAnimation and the 3D actors a SceneLoop, as the
    # type checker sees it.
    ty = Path(sys.executable).parent / "ty"
    if not ty.exists():
        pytest.skip("ty is not installed in this environment")
    pytest.importorskip("pyvista")
    snippet = tmp_path / "loop_types.py"
    snippet.write_text(
        "from typing import assert_type\n"
        "import pyvista as pv\n"
        "from matplotlib.animation import FuncAnimation\n"
        "from matplotlib.image import AxesImage\n"
        "from matplotlib.lines import Line2D\n"
        "import gfem.plot\n"
        "def draw(image: AxesImage, line: Line2D, actor: pv.Actor) -> None:\n"
        "    assert_type(gfem.plot.loop(image, line, frames=4), FuncAnimation)\n"
        "    assert_type(gfem.plot.loop(actor, actor), gfem.plot.SceneLoop)\n"
        "    gfem.plot.loop(image, actor)  # error: not both kinds\n",
        encoding="utf-8",
    )
    done = subprocess.run(
        [str(ty), "check", "--python", sys.prefix, str(snippet)],
        capture_output=True,
        text=True,
        check=False,
    )
    # exactly the one deliberate error, on the mixed call, and no assert_type failure
    assert "assert-type" not in done.stdout
    assert done.stdout.count("error[") == 1, done.stdout
    assert "loop_types.py:10" in done.stdout, done.stdout
