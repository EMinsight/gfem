"""The "Length sweeps by mode cascade" recipe runs and is right.

docs/recipes/mode-cascade.md runs nothing at docs build time. This runs its
blocks in order, as a reader does, on the repository's own
docs/recipes/mmi_blocks.py, and compares what they print with the page's output
blocks. Then it rebuilds what the page claims without the cascade: the optimum
and two table lengths from full finite element solves of the whole coupler,
and the gradient from a central difference of the printed power.
"""

import re

import docs_pages as dp
import numpy as np
import pytest
from scipy.constants import c

import gfem

PAGE = dp.DOCS / "recipes" / "mode-cascade.md"
RECIPES = dp.DOCS / "recipes"
SWEEP = "Sweep the length"
KEPT = "Kept modes"
DIFFERENTIATE = "Differentiate in the length"


@pytest.fixture(scope="module")
def ran(tmp_path_factory):
    workdir = tmp_path_factory.mktemp("mode_cascade")
    with pytest.MonkeyPatch.context() as patch:
        patch.syspath_prepend(str(workdir))  # the page imports its geometry script
        # the section's cells are the reader's own meshes: its claims are checked below
        yield dp.run_page(PAGE, workdir, skip=("Periodic stacks",))


def _printed(ran, section: str) -> list[str]:
    return [e.printed for e in ran if e.section == section]


def test_every_output_block_is_what_the_code_prints(ran):
    assert not dp.output_problems(ran), "\n".join(dp.output_problems(ran))


def test_the_page_names_no_local_notes():
    text = PAGE.read_text(encoding="utf-8").lower()
    for word in ("eme", "adr"):
        assert not re.search(rf"\b{word}\b", text), word
    for word in (".scratch", "ticket"):
        assert word not in text, word


def test_every_gfem_name_on_the_page_is_public():
    text = PAGE.read_text(encoding="utf-8")
    names = {
        name
        for name in dp._DOTTED.findall(text)
        if name.rsplit(".", 1)[-1] not in dp._FILE_SUFFIXES
        and name.split(".")[1] != "plot"  # the draw block's gfem.plot and its style
    }
    assert "gfem.cascade" in names
    for name in sorted(names):
        assert name.split(".")[1] in gfem.__all__, name
        dp.resolve(name)


def _full_power(length_um: float) -> float:
    """T at the first output of the whole coupler, one full solve."""
    with pytest.MonkeyPatch.context() as patch:
        patch.syspath_prepend(str(RECIPES))
        import mmi_blocks

        mesh = mmi_blocks.full_device(length_um)
    model = gfem.Model(
        mesh,
        materials={
            "core": gfem.Material(eps_r=2.0**2),
            "clad": gfem.Material(eps_r=1.444**2),
        },
        boundaries=[gfem.PEC("side")],
        ports=[
            gfem.WavePort("in1", "left"),
            gfem.WavePort("out1", "right", mode=1),
            gfem.WavePort("out2", "right", mode=2),
        ],
    )
    result = gfem.solve(
        model,
        gfem.Driven(c / 1.55e-6, polarization="Ez"),
        options=gfem.SolverOptions(order=4, linear_solver="direct", threads=1),
    )
    return float(abs(np.asarray(result.s.values)[0, 1, 0]) ** 2)


def test_the_optimum_is_what_one_full_solve_gives(ran):
    sweep = _printed(ran, SWEEP)[0].splitlines()
    best, power = dp.numbers(sweep[0])[:2]
    assert 3.0 < best < 3.5  # the paraxial 1x2 length 3 L_pi / 8 is 3.5 um
    # The cascade and the full solve differ by 6e-8 in S at N = 12 (measured);
    # the page prints T to 5 digits (rounding 5e-6) and L* to 3 digits, where
    # dT/dL = 0 makes the rounding of L* second order. 3e-5 covers both, with
    # margin 5 on the rounding.
    assert _full_power(best) == pytest.approx(power, abs=3e-5)


def test_the_table_lengths_are_what_full_solves_give(ran):
    lines = _printed(ran, SWEEP)[0].splitlines()[1:]
    rows = {float(dp.numbers(line)[0]): dp.numbers(line)[1] for line in lines}
    assert set(rows) >= {3.0, 10.0}
    # the table prints T to 4 digits (rounding 5e-5); the S difference of the
    # two routes at N = 12 is below 1e-6 (measured 6e-8 at L*, and not growing
    # with the length), so 6e-5 is the rounding plus a small margin
    for length in (3.0, 10.0):
        assert _full_power(length) == pytest.approx(rows[length], abs=6e-5)


def test_the_kept_mode_errors_fall_with_the_modes_kept(ran):
    errors = [dp.numbers(line)[-1] for line in _printed(ran, KEPT)[0].splitlines()]
    assert len(errors) == 4
    # measured 1.9e-4, 4.4e-6, 9.5e-8, 5.6e-8: dropping the evanescent modes
    # costs orders of magnitude, and the last step reaches the floor of the
    # two discretizations (mesh and block planes), so it is not strict
    assert errors[0] > 10 * errors[1] > 100 * errors[2]
    assert errors[3] <= 2 * errors[2]
    assert errors[0] > 1e-5 > errors[3]


def test_the_gradient_is_the_central_difference_of_the_power(ran):
    (line,) = _printed(ran, DIFFERENTIATE)
    gradient, difference = dp.numbers(line)[1:]
    # the page's central difference has truncation T''' h^2 / 6 with h = 1e-3
    # um and |T'''| below (2 beta)^3 / 4 of about 1e3 /um^3 (the power is a sum
    # of fringes at the 2 beta ripple, beta about 8 /um): 2e-4. It is measured
    # at 1e-5 or less here, its printed digits agree to 5e-6.
    assert gradient == pytest.approx(difference, abs=2e-4)
    assert gradient == pytest.approx(0.12934, abs=2e-5)


def test_the_check_agrees_to_its_printed_digits(ran):
    cascade, full = dp.numbers(_printed(ran, "Check your results")[0])
    assert cascade == pytest.approx(full, abs=3e-5)


# --- the "Periodic stacks" section ---------------------------------------------------


def _section(page: str, title: str) -> str:
    return page.split(f"## {title}\n", 1)[1].split("\n## ", 1)[0]


@pytest.fixture(scope="module")
def doubling():
    """The page's ``join`` and ``double`` functions, run from their own block."""
    text = _section(PAGE.read_text(encoding="utf-8"), "Periodic stacks")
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
        _section(PAGE.read_text(encoding="utf-8"), "Periodic stacks"),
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
