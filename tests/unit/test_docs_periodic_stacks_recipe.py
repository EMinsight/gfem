"""The "Cascade periodic layers" recipe is right.

docs/recipes/periodic-stacks.md builds its cells from the reader's own meshes,
which this repository does not ship, so its blocks are not run here. This
checks the two claims that need no mesh: the doubling function joins copies as
one plain interconnection does, and the order-count table is the lattice count.
"""

import re

import docs_pages as dp
import numpy as np
import pytest

import gfem

PAGE = dp.DOCS / "recipes" / "periodic-stacks.md"


def _section(page: str, title: str) -> str:
    return page.split(f"## {title}\n", 1)[1].split("\n## ", 1)[0]


@pytest.fixture(scope="module")
def doubling():
    """The page's ``join`` and ``double`` functions, run from their own block."""
    text = _section(PAGE.read_text(encoding="utf-8"), "Many copies")
    (block,) = [b for b in dp.blocks(text, "python") if b.startswith("def join")]
    namespace = {"gfem": gfem}
    exec(compile(block, str(PAGE), "exec"), namespace)  # noqa: S102
    return namespace["join"], namespace["double"]


def _plain(cell, n, gap):
    """N copies through N - 1 sections of ``gap``, in one interconnection."""
    entries = []
    for k in range(n):
        names = {}
        if k:
            names["bot"] = f"g{k}"
        if k < n - 1:
            names["top"] = f"g{k + 1}"
        entries.append((cell, names))
    return gfem.cascade(entries, {f"g{k}": gap for k in range(1, n)})


def _unitary_cell(modes: int = 3):
    """A synthetic lossless cell: ports bot@1..n and top@1..n, no FEM."""
    import cascade_cases as cc

    rng = np.random.default_rng(7)
    gamma = {}
    for face in ("bot", "top"):
        for m in range(1, modes):
            gamma[f"{face}@{m}"] = 1j * (1.5 + m) * cc.k0()
        gamma[f"{face}@{modes}"] = cc.evanescent(modes)
    ports = cc.section_ports("bot", modes) + cc.section_ports("top", modes)
    return cc.random_block(rng, ports, kind="unitary", gamma=gamma)


def _condition(cell, n, gap):
    """``cond(I - S_ii Gamma)`` of the plain interconnection of N copies, NumPy."""
    p = len(cell.s.ports) // 2
    s = np.asarray(cell.s.values)[0]
    gam = np.array([cell.port_modes[f"top@{m}"].gamma[0] for m in range(1, p + 1)])
    decay = np.exp(-gam * gap)
    joined = [(k, 1) for k in range(n - 1)] + [(k, 0) for k in range(1, n)]
    index = {j: i for i, j in enumerate(joined)}
    sii = np.zeros((len(joined) * p,) * 2, complex)
    g = np.zeros_like(sii)
    for (k, f), i in index.items():
        for (k2, f2), i2 in index.items():
            if k == k2:
                sii[i * p : (i + 1) * p, i2 * p : (i2 + 1) * p] = s[
                    f * p : (f + 1) * p, f2 * p : (f2 + 1) * p
                ]
    for k in range(n - 1):
        a, b = index[k, 1], index[k + 1, 0]
        g[a * p : (a + 1) * p, b * p : (b + 1) * p] = np.diag(decay)
        g[b * p : (b + 1) * p, a * p : (a + 1) * p] = np.diag(decay)
    return np.linalg.cond(np.eye(len(g)) - sii @ g), np.abs(s).max()


@pytest.mark.parametrize("n", [3, 13])
def test_the_periodic_stacks_doubling_function_is_plain_interconnection(doubling, n):
    _, double = doubling
    cell, gap = _unitary_cell(), 0.3e-6
    plain = np.asarray(_plain(cell, n, gap).s.values)
    doubled = np.asarray(double(cell, n, gap).s.values)
    assert plain.shape == doubled.shape
    # Both eliminate the same joined ports in solves against nested pairs: each
    # solve has a relative error of a few eps cond(I - S_ii Gamma), and 64 eps
    # covers the pivoting growth and the sum of the log2(N) steps.
    cond, smax = _condition(cell, n, gap)
    atol = 64 * np.finfo(float).eps * cond * max(1.0, smax)
    assert np.abs(plain - doubled).max() <= atol


def test_the_order_count_table_is_the_lattice_count():
    rows = re.findall(
        r"\|\s*\$\\lambda/(\d+)\$\s*\|\s*(\d+)\s*\|\s*(\d+)\s*\|",
        _section(PAGE.read_text(encoding="utf-8"), "How many orders"),
    )
    assert [int(r[0]) for r in rows] == [2, 4, 10]
    tolerance = 1e-4  # the default floquet_order_tolerance, as the page states
    assert gfem.SolverOptions().floquet_order_tolerance == tolerance
    for divisor, count, ports in rows:
        # In units of the wavelength: period 1, k = 2 pi, kappa = 2 pi (m, n),
        # d = 1 / divisor, so |kappa|^2 <= k^2 + alpha^2 reads
        # m^2 + n^2 <= 1 + (alpha / 2 pi)^2 with alpha = ln(1/tol) / (2 d).
        alpha = np.log(1 / tolerance) * int(divisor) / 2
        limit = 1 + (alpha / (2 * np.pi)) ** 2
        reach = int(np.sqrt(limit)) + 1
        lattice = sum(
            m * m + n * n <= limit
            for m in range(-reach, reach + 1)
            for n in range(-reach, reach + 1)
        )
        assert lattice == int(count)  # an integer count of one computation
        assert 2 * lattice == int(ports)
