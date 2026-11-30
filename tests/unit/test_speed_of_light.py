"""The speed of light is the exact SI value everywhere, never a rounded literal."""

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

# Three times ten to the eighth, or 2.998 and the like, in e-notation with
# exponent 8 as a standalone literal; the exact 299792458 (scipy.constants.c)
# is the only accepted value.
ROUNDED_C = re.compile(r"(?<![\w.])(?:3(?:\.0*)?|2\.99\d*)[eE]\+?0?8(?![\w.])")
DIRS = ("src", "tests", "docs", "examples")
SUFFIXES = {".py", ".md", ".rst", ".txt"}
SKIP = {"_build", "__pycache__", "jupyter_execute", ".ipynb_checkpoints"}


def _text_files():
    for top in DIRS:
        for path in (ROOT / top).rglob("*"):
            if (
                path.suffix in SUFFIXES
                and path.is_file()
                and not SKIP & set(path.parts)
            ):
                yield path


def test_no_rounded_speed_of_light():
    hits = []
    for path in _text_files():
        text = path.read_text(encoding="utf-8", errors="replace")
        for n, line in enumerate(text.splitlines(), 1):
            if ROUNDED_C.search(line):
                hits.append(f"{path.relative_to(ROOT)}:{n}: {line.strip()}")
    assert not hits, "use scipy.constants.c, not a rounded value:\n" + "\n".join(hits)
