"""The objective estimates' effectivity, on known answers.

A `gfem.QuantityEstimator(objective=J)` estimates how far an objective
``J(result, model)`` of a solved result is from its value on the same
geometry with an infinitely fine mesh. Its effectivity is the estimate over
``|J(S_h) - J(S_ref)|``, with ``J`` evaluated on the result whose S is
replaced by the reference S; every estimate must lie in its case's range of
`EFFECTIVITY_BY_KIND`, keyed by the estimate's kind (`ErrorEstimate.kind`).
Order 2, direct solves.

A row is not asserted where the reference's own uncertainty, carried into
J (sum |ct| bound plus the remainder of the bound), exceeds 20 % of the
error, or where the error is below 1e-12 (the rule of the S cases).

Objectives of S (kind ``objective of s``, the cotangent-weighted form):

- lossy line: the parallel-plate line between 50 and 30 ohm lumped ports,
  eps_r 4 with tan_delta 0.3, at 3, 8, 15, 25 GHz on n = 4, 8, 16, against
  its ABCD closed form: |S21|^2 at each frequency, the band mean of
  1 - |S21|^2, the mean of |S11|^2, |S11|^2 at each frequency, the sheet
  objective mean((|S21|^2 - 1/2)^2 + |S11|^2), the absorbed power
  mean(1 - |S11|^2 - |S21|^2), mean |S11|^2 + |S22|^2 and mean |S21|^2 +
  |S12|^2;
- block guide (`refinement_cases.block_guide_model`, n = 4; n = 8 in the
  reference tier): the conversion |S(b2, a1)|^2, its total with
  |S(a2, a1)|^2, |S(b1, a1)|^2, 1 - |S(b1, a1)|^2 - |S(b2, a2)|^2,
  |S(a1, a1)|^2 + |S(a2, a2)|^2 and a signed weighted sum over six entries
  of two sources, against `refinement_cases.BLOCK_GUIDE_S`;
- lossy guides (`refinement_cases.lossy_guide_model`, uniform, slab and
  step, tan_delta 0.05 and 0.3, wave ports de-embedded by 0 and 1 mm,
  n = 4): |S21|^2, |S11|^2, the absorbed power 1 - |S11|^2 - |S21|^2,
  (|S21|^2 + |S12|^2) / 2 and |S11|^2 + |S22|^2, against
  `refinement_cases.LOSSY_GUIDE_S`; the slab and step read a hybrid lossy
  port mode, whose functional is parallel to its load like every wave
  port's, so its dual is the port's own field;
- deep metal (`contrast_cases.metal_floor_model`, wedge and flat at Re eps
  -29.7, n = 1, 2): |S21|^2 against `contrast_cases.METAL_FLOOR_S`.

Objectives of S on lossless models with lumped ports (kind ``objective of
s, lossless rewrite``):

- step line (`refinement_cases.step_model`, 3 and 8 GHz, n = 2, 4; both
  ports excited, and p1 alone): |S21|^2 at each frequency, the band mean of
  1 - |S21|^2, the mean of |S11|^2, |S11|^2 at each frequency and the sheet
  objective, against `refinement_cases.STEP_S` (p1 alone: the S21 ones);
- the 50/30 line, lossless (eps_r 4), n = 4, 8, 16: the lossy line's
  objectives against the same closed form;
- matched and near-matched lines: both ports at Z0 = 94.17 ohm and at 0.9
  and 1.3 Z0, n = 4, 8 (1.05 and 1.1 Z0, and n = 16, in the reference
  tier): the transmission and mixed objectives, |S21|^2 at each frequency,
  the band mean of 1 - |S21|^2, the sheet objective, the absorbed power and
  mean |S21|^2 + |S12|^2.

Every row of the rewrite also passes the inner gate: the rewritten
objective's own estimate C(J_lam) against its own error err(J) - lam . D,
asserted >= 0.9 (not quoted), so the computed defect does not prop it up.

Objectives of omega (kind ``objective of omega``):
free duals, the Re rule per mode read plus the Hessian remainder, against
exact omegas:

- L cavity (`refinement_cases.cavity_model`, eps_r 4, lossless and 5 S/m,
  n = 2, 4, 8): the frequency in GHz, (f/f0 - 1)^2 off target (f0 0.99 of
  the exact f) and on target (f0 the solved f), and 1/q;
- lumped-R line (50 and 30 ohm ports, n = 4, 16, 64): 1/q, and the
  detuning off (0.99 f_h) and on target;
- two-mode box (eps_r 4, 0.5 S/m, modes 110 and 210, m = 1, 2): the ratio
  f2/f1 off target, the split in GHz and the sum of 1/q.

Objectives of participation (kind ``objective of participation``):
the mode-field dual with its flux equilibrated, plus the remainder
R2, on a 1 x 0.7 x 0.2 mm box at 140 GHz with eps_r 4 in a region:

- slab (0.3 < x < 0.6 across the section, m = 1, 2): PEC, tan_delta 0.05,
  and an `Impedance` end wall of 50 and 377 ohm/sq, against the exact E_z
  modes (a transcendental equation);
- block (0.3-0.6 x 0.2-0.5 x 0-0.1 mm, 3D corners, m = 2, 3): PEC and a
  377 ohm/sq `Impedance` top, against `BLOCK_PARTICIPATION` (Richardson;
  rows within 5 times its uncertainty are not asserted).

Overestimates (`OVERESTIMATES`), asserted >= 0.9 and quoted on their own:

- an objective at its target, (|S|^2 - |S_h|^2)^2 and |S - S_h|^2 on the
  first entry of the lossy line and of the block guide, whose cotangent is
  zero, so that only the Hessian remainder is left;
- a reflection objective near a reflection zero: the mean of |S11|^2, |S11|^2
  at each frequency and mean |S11|^2 + |S22|^2 on the matched and the 0.9 Z0
  lines (n = 4, 8), where dS11 is mostly orthogonal to a small S11 and no
  column constraint removes it.
- several modes at their target: (f2/f1 - its solved value)^2 on the
  two-mode box;
- participation times frequency: p f on the slab, whose two errors cancel
  in J.

A robust max over frequencies or entries is not estimated: it branches on
what it reads and raises ``"non-smooth objective"``
(`tests/unit/test_refine_objective.py`).

Measured (ostau, 2 threads):

    lossy line            1.90 - 38.2
    block guide           7.82 - 42.3   (n = 4)
    lossy guides          2.08 - 175    (uniform 0.05: 175, 0.3: 2.45 - 26.8;
                                         slab 2.21 - 49.4; step 2.08 - 120)
    deep metal            2.53 - 4.77
    plate line, impedance wall   1.93 - 26.9   (n = 1, 2, order 2)
    plate line, absorbing wall   1.76 - 21.7   (n = 1, 2, order 2)
    at its target         3.56 - 53.7   (lossy line n = 4, block guide; on
                                         the finer lines the error is under
                                         1e-12)

    lossless rewrite:
    step line             1.76 - 10.3
    50/30 line            1.32 - 24.1
    matched and near      1.00 - 496    (n = 4, 8)
    inner gate            1.19 and up
    reflection near zero  1.19 - 5.63e3 (matched n = 4, 15 GHz: 5.63e3)

    omega and participation:
    L cavity              2.15 - 14.4
    lumped-R line         1.04 - 36.8   (1.04: detuning at n = 64)
    two-mode box          8.53 - 16.0
    modes at target       162 - 176
    slab                  2.88 - 3.87
    block                 2.07 - 2.68   (Impedance top 2.17 - 2.25)
    p f on the slab       26.3 - 1.32e3

The lossy guide's slab at tan_delta 0.05 without offset is not run: its
reference uncertainty exceeds 20 % of every row's error. The top, 175, is
the near-lossless uniform guide's |S21|^2, whose error is second order and
mostly a phase error of S21 that the magnitude form cannot see.

Electrostatic objectives, on the split two bars
(`refinement_cases.bars_split_model`, near and screen, n = 4, 8) against
`refinement_cases.BARS_SPLIT_REFERENCE`, and the coax (n = 2, 4, 8)
against `refinement_cases.COAX_C`; the effectivity is the estimate over
``|J(result) - J(reference values)|``:

- ``objective of capacitance``: C_ab, the mutual capacitances to ground,
  the inverse's (a, a) and (a, b), C_ab / C_aa and a sum of squares on the
  bars; C, 1/C, C^2 and (C - C_h)^2 (at its target: the remainder alone)
  on the coax;
- ``objective of electrostatic energy``: each excitation's energy in each
  region (the stationary row, a region holding its own bar, is carried by
  its remainder);
- ``objective of potential means``: each potential's mean over each
  region, and (several reads within the kind) the mean over "left" minus
  the mean over "right", measured here first.

Measured (ostau, 2 threads):

    capacitance, bars     1.65 - 6.30
    capacitance, coax     1.58 - 3.03   (on target 2.50 - 3.03)
    energy, bars          2.28 - 5.52
    means, bars           1.71 - 15.3
    means, two regions    1.65 - 2.18

Objectives of driven fields, each reading port
p1's excitation through ``-gfem.power_flow`` over a lossy side (kind
``objective of absorbed power``) or ``gfem.region_mean`` (Re of its E_z
and |mean E|^2: ``objective of field means``), against the stored
references of `field_objective_cases`; the dual's flux is recovered
equilibrated with its load:

- block guide (n = 2, 3, 4): the power absorbed in the lossy block and in
  its corner octant, which touch no wall (3D dielectric corners); means
  over the octant and the block, and over two air regions, one sharing the
  block's edge;
- stepped line (n = 4, 6, 8): the power absorbed in a lossy layer and in its
  middle; means over a box touching the re-entrant edge, whose top face
  crosses E_z inside the domain (the case the plain recovered dual flux
  underestimates);
- half-width guide (n = 2, 4) and edge-box line (n = 4, 8): full-height
  regions, the absorbed power and the means over air regions and over a box
  at the edge.

Measured (ostau, 2 threads):

    absorbed, block guide        3.63 - 8.51
    absorbed, stepped line       1.45 - 1.54
    absorbed, half-width guide   20.0 - 24.7   (|sum c| and k0^2 |sum m|
                                                cancel in the signed sum)
    absorbed, edge-box line      4.77 - 5.88
    means, block guide           2.49 - 4.28
    means, block guide, air      5.77 - 55.9   (the same cancellation)
    means, stepped line          1.55 - 2.11
    means, half-width guide      5.24 - 8.01
    means, edge-box line         2.64 - 10.7
"""

import cmath
import dataclasses
import math

import contrast_cases as cc
import field_objective_cases as foc
import jax.numpy as jnp
import numpy as np
import pytest
import refinement_cases as rc
import scipy.constants as const
import structured_meshes as sm

import gfem
from gfem import _objective

OPTIONS = gfem.SolverOptions(order=2, linear_solver="direct")

#: Asserted effectivity at order 2, per estimate kind (`ErrorEstimate.kind`),
#: then per case (measured, with margin). The docs quote each kind's span.
EFFECTIVITY_BY_KIND = {
    "objective of s": {
        "lossy line": (0.9, 45.0),
        "block guide": (0.9, 50.0),
        "lossy guides": (0.9, 200.0),
        "deep metal": (0.9, 8.0),
        "silicon strip with offset": (0.9, 12.0),
        # |S21|^2 peaks at 26.9 (impedance, n = 1), 22.8 (absorbing, n = 4);
        # Re S11 at 2.1. At order 3, which is refused, the impedance wall's
        # |S21|^2 reads 49.8: 75 is 1.5 times that.
        "impedance wall": (0.9, 75.0),
        # 35 is 1.5 times 22.8, the absorbing wall's |S21|^2 at n = 4.
        "absorbing wall": (0.9, 35.0),
    },
    "objective of s, lossless rewrite": {
        "step line": (0.9, 12.0),
        "50/30 line": (0.9, 28.0),
        "matched and near-matched lines": (0.9, 600.0),
    },
    "objective of capacitance": {"bars": (0.9, 8.0), "coax": (0.9, 8.0)},
    "objective of electrostatic energy": {"bars": (0.9, 7.0)},
    "objective of potential means": {
        "bars": (0.9, 18.0),
        "bars, two regions": (0.9, 18.0),
    },
    "objective of absorbed power": {
        "block guide": (0.9, 10.0),
        "stepped line": (0.9, 10.0),
        "half-width guide": (0.9, 30.0),
        "edge-box line": (0.9, 10.0),
    },
    "objective of field means": {
        "block guide": (0.9, 60.0),
        "block guide, air": (0.9, 60.0),
        "stepped line": (0.9, 60.0),
        "half-width guide": (0.9, 60.0),
        "edge-box line": (0.9, 60.0),
    },
    "objective of omega": {
        "L cavity": (0.9, 40.0),
        "lumped-R line": (0.9, 40.0),
        "two-mode box": (0.9, 40.0),
    },
    "objective of participation": {
        "slab": (0.9, 6.0),
        "block": (0.9, 6.0),
    },
}

#: Cases asserted >= 0.9 whose high end the docs quote on its own (Limits)
#: instead of widening their kind's range: name -> (kind, (low, high)).
OVERESTIMATES = {
    "objective at its target": ("objective of s", (0.9, 2e5)),
    "reflection objective near a reflection zero": (
        "objective of s, lossless rewrite",
        (0.9, 7e3),
    ),
    "several modes at their target": ("objective of omega", (0.9, 200.0)),
    "participation times frequency": ("objective of participation", (0.9, 1.5e3)),
}

#: Configurations that are not claimed: name -> (kind, (low, high)).
WITNESSES: dict[str, tuple[str, tuple[float, float]]] = {}


def _a2(s):
    """|s|^2, smooth at 0."""
    return jnp.real(s) ** 2 + jnp.imag(s) ** 2


def _with_s(result, values):
    """``result`` with its S values replaced (the reference's)."""
    return dataclasses.replace(
        result, s=dataclasses.replace(result.s, values=jnp.asarray(values))
    )


def _measured(model, result, reference, bound, objective):
    """The estimate, the true error and the reference's uncertainty in J.

    ``reference`` is the reference S, shaped as ``result.s.values`` (NaN
    where there is none); ``bound`` its uncertainty per entry, carried into
    J as sum |ct| bound plus the remainder of the bound.
    """
    estimate = gfem.error_estimate(
        result, gfem.QuantityEstimator(objective=objective), model=model
    )
    error = float(objective(result, model)) - float(
        objective(_with_s(result, reference), model)
    )
    assert math.isfinite(error)
    classified = _objective.classify(objective, result, model)
    ct = np.array([abs(r.cotangent) for r in classified.reads])
    uncertainty = bound * ct.sum() + 0.5 * classified.curvature.sum() * bound**2
    return estimate, error, uncertainty


def _ratio(estimate, error, uncertainty):
    """The effectivity, or ``None`` for a row not asserted."""
    if abs(error) < 1e-12 or uncertainty > 0.2 * abs(error):
        return None
    return estimate.value / abs(error)


def _effectivity(model, result, reference, bound, objective):
    """The estimate and its effectivity, or ``None`` for a row not asserted."""
    estimate, error, uncertainty = _measured(model, result, reference, bound, objective)
    return estimate, _ratio(estimate, error, uncertainty)


def _assert_rows(kind, case, rows):
    ratios = [ratio for _, ratio in rows if ratio is not None]
    assert ratios, case  # at least one row asserted
    low, high = EFFECTIVITY_BY_KIND[kind][case]
    for estimate, ratio in rows:
        assert estimate.kind == kind, (case, estimate.kind)
        if ratio is not None:
            assert low <= ratio <= high, (case, ratio)


def _assert_overestimate(name, rows):
    kind, (low, high) = OVERESTIMATES[name]
    for estimate, ratio in rows:
        assert estimate.kind == kind
        if ratio is not None:
            assert low <= ratio <= high, (name, ratio)


@pytest.mark.parametrize("n", [1, 2])
@pytest.mark.parametrize(
    ("case", "side"),
    [
        ("impedance wall", gfem.Impedance("side", resistance=100.0)),
        ("absorbing wall", gfem.Absorbing("side")),
    ],
    ids=["impedance", "absorbing"],
)
@pytest.mark.parametrize(
    "objective",
    [
        lambda r, _m: _a2(r.s["p2", "p1"][0]),
        lambda r, _m: jnp.real(r.s["p1", "p1"][0]),
    ],
    ids=["|S21|^2", "Re S11"],
)
def test_objective_of_s_on_a_side_wall_of_the_plate_line(
    tmp_path, case, side, n, objective
):
    # The wall's current enters through the estimate's surface term. Against
    # order 4 on the same mesh, order 2 (measured at n = 1, 2; |S21|^2 then
    # Re S11): impedance 26.9, 21.1 and 1.98, 1.93; absorbing 19.9, 21.7
    # and 1.76, 1.92. Both solves are direct, so the effectivity is stable
    # to round-off times the condition number (below 1e-8 relative of J)
    # against errors of 1e-4 of J or more: the bands' margin is far larger.
    model = cc.plate_line_model(tmp_path, n, side=side)
    problem = gfem.Driven([cc.PLATE_LINE_FREQUENCY], keep_fields=True)
    result = gfem.solve(model, problem, options=OPTIONS)
    reference = gfem.solve(
        model, problem, options=gfem.SolverOptions(order=4, linear_solver="direct")
    )
    estimate = gfem.error_estimate(
        result, gfem.QuantityEstimator(objective=objective), model=model
    )
    error = float(objective(result, model)) - float(objective(reference, model))
    low, high = EFFECTIVITY_BY_KIND["objective of s"][case]
    assert estimate.kind == "objective of s"
    assert low <= estimate.value / abs(error) <= high, estimate.value / abs(error)


def _s(result, to, source, f=None):
    s = result.s[to, source]
    return s if f is None else s[f]


def _on_target(result, to, source):
    """The two objectives at their target on ``s[to, source]`` at frequency 0."""
    s_h = complex(np.asarray(result.s[to, source])[0])

    def distance(r, _model):
        return _a2(_s(r, to, source, 0) - s_h)

    def power(r, _model):
        return (_a2(_s(r, to, source, 0)) - abs(s_h) ** 2) ** 2

    return [distance, power]


# --- lossy line -----------------------------------------------------------------

_LINE = {"length": 10e-3, "height": 1e-3, "width": 2e-3}
_R1, _R2 = 50.0, 30.0
LINE_FREQUENCIES = (3e9, 8e9, 15e9, 25e9)
_LOSSY_EPS = 4.0 * (1 - 0.3j)


def _line_s(f, eps_r, r1=_R1, r2=_R2):
    """The line's S between its ``r1`` and ``r2`` ports, from its ABCD matrix."""
    beta = 2 * math.pi * f / const.c * cmath.sqrt(eps_r)
    eta0 = math.sqrt(const.mu_0 / const.epsilon_0)
    z0 = eta0 / cmath.sqrt(eps_r) * _LINE["height"] / _LINE["width"]
    c, s = cmath.cos(beta * _LINE["length"]), cmath.sin(beta * _LINE["length"])
    a, b, cc_, d = c, 1j * z0 * s, 1j * s / z0, c
    den = a * r2 + b + cc_ * r1 * r2 + d * r1
    k = math.sqrt(r1 * r2)
    s11 = (a * r2 + b - cc_ * r1 * r2 - d * r1) / den
    s22 = (-a * r2 + b - cc_ * r1 * r2 + d * r1) / den
    return np.array([[s11, 2 * k * (a * d - b * cc_) / den], [2 * k / den, s22]])


def _lossy_line(directory, n, tan_delta=0.3, r1=_R1, r2=_R2):
    path = sm.write_msh22(
        directory / "line.msh", sm.strip_line(10.0, 2.0, 1.0, (n, 1, 1))
    )
    model = gfem.Model(
        gfem.Mesh.from_gmsh(path, length_unit="mm"),
        materials={"dielectric": gfem.Material(eps_r=4.0, tan_delta=tan_delta)},
        boundaries=[gfem.PEC("bottom"), gfem.PEC("top")],
        ports=[
            gfem.LumpedPort("p1", "port1", "+z", resistance=r1),
            gfem.LumpedPort("p2", "port2", "+z", resistance=r2),
        ],
    )
    problem = gfem.Driven(list(LINE_FREQUENCIES), keep_fields=True)
    return model, gfem.solve(model, problem, options=OPTIONS)


def _per_frequency(to, source):
    return [(lambda r, _m, f=f: _a2(_s(r, to, source, f))) for f in range(4)]


def _line_objectives():
    s21, s11 = ("p2", "p1"), ("p1", "p1")
    return [
        *_per_frequency(*s21),
        lambda r, _m: jnp.mean(1 - _a2(_s(r, *s21))),
        lambda r, _m: jnp.mean(_a2(_s(r, *s11))),
        *_per_frequency(*s11),
        lambda r, _m: jnp.mean((_a2(_s(r, *s21)) - 0.5) ** 2 + _a2(_s(r, *s11))),
        lambda r, _m: jnp.mean(1 - _a2(_s(r, *s11)) - _a2(_s(r, *s21))),
        lambda r, _m: jnp.mean(_a2(_s(r, *s11)) + _a2(_s(r, "p2", "p2"))),
        lambda r, _m: jnp.mean(_a2(_s(r, *s21)) + _a2(_s(r, "p1", "p2"))),
    ]


@pytest.fixture(scope="module", params=[4, 8, 16])
def lossy_line(request, tmp_path_factory):
    model, result = _lossy_line(tmp_path_factory.mktemp("line"), request.param)
    reference = np.array([_line_s(f, _LOSSY_EPS) for f in LINE_FREQUENCIES])
    return model, result, reference


def test_objective_of_s_on_the_lossy_line(lossy_line):
    model, result, reference = lossy_line
    rows = [
        _effectivity(model, result, reference, 1e-12, objective)
        for objective in _line_objectives()
    ]
    _assert_rows("objective of s", "lossy line", rows)


def test_objective_of_s_at_its_target_on_the_lossy_line(lossy_line):
    model, result, reference = lossy_line
    rows = [
        _effectivity(model, result, reference, 1e-12, objective)
        for objective in _on_target(result, "p2", "p1")
    ]
    _assert_overestimate("objective at its target", rows)


# --- block guide ------------------------------------------------------------------

_BLOCK_WEIGHTS = (1.0, 0.5, 2.0, -1.0, 1.0, 0.3)
_BLOCK_ENTRIES = (
    ("b1", "a1"),
    ("b2", "a2"),
    ("b2", "a1"),
    ("a2", "a1"),
    ("a1", "a1"),
    ("a2", "a2"),
)


def _block_objectives():
    def entry(r, to, source):
        return _s(r, to, source, 0)

    return [
        lambda r, _m: _a2(entry(r, "b2", "a1")),
        lambda r, _m: _a2(entry(r, "b2", "a1")) + _a2(entry(r, "a2", "a1")),
        lambda r, _m: _a2(entry(r, "b1", "a1")),
        lambda r, _m: 1 - _a2(entry(r, "b1", "a1")) - _a2(entry(r, "b2", "a2")),
        lambda r, _m: _a2(entry(r, "a1", "a1")) + _a2(entry(r, "a2", "a2")),
        lambda r, _m: sum(
            w * _a2(entry(r, *e))
            for w, e in zip(_BLOCK_WEIGHTS, _BLOCK_ENTRIES, strict=True)
        ),
    ]


def _reference(result, entries):
    """The result's S shape filled from ``entries[(to, from)]``, NaN elsewhere."""
    s = result.s
    out = np.full(np.shape(s.values), np.nan + 0j)
    for (to, source), value in entries.items():
        out[0, s.ports.index(to), s.excited.index(source)] = value
    return out


def _block_guide(directory, n):
    model = rc.block_guide_model(directory, n)
    problem = gfem.Driven([rc.BLOCK_GUIDE_FREQUENCY], keep_fields=True)
    result = gfem.solve(model, problem, options=OPTIONS)
    return model, result, _reference(result, rc.BLOCK_GUIDE_S)


@pytest.fixture(scope="module")
def block_guide(tmp_path_factory):
    return _block_guide(tmp_path_factory.mktemp("block"), 4)


def _block_rows(model, result, reference):
    return [
        _effectivity(model, result, reference, 6.4e-5, objective)
        for objective in _block_objectives()
    ]


def test_objective_of_s_on_the_block_guide(block_guide):
    _assert_rows("objective of s", "block guide", _block_rows(*block_guide))


@pytest.mark.reference
def test_objective_of_s_on_the_block_guide_at_n_8(tmp_path):
    rows = _block_rows(*_block_guide(tmp_path, 8))
    _assert_rows("objective of s", "block guide", rows)


def test_objective_of_s_at_its_target_on_the_block_guide(block_guide):
    model, result, reference = block_guide
    rows = [
        _effectivity(model, result, reference, 6.4e-5, objective)
        for objective in _on_target(result, "b2", "a1")
    ]
    _assert_overestimate("objective at its target", rows)


# --- lossy guides -----------------------------------------------------------------


def _guide_objectives():
    def entry(r, to, source):
        return _s(r, to, source, 0)

    return [
        lambda r, _m: _a2(entry(r, "p2", "p1")),
        lambda r, _m: _a2(entry(r, "p1", "p1")),
        lambda r, _m: 1 - _a2(entry(r, "p1", "p1")) - _a2(entry(r, "p2", "p1")),
        lambda r, _m: (_a2(entry(r, "p2", "p1")) + _a2(entry(r, "p1", "p2"))) / 2,
        lambda r, _m: _a2(entry(r, "p1", "p1")) + _a2(entry(r, "p2", "p2")),
    ]


@pytest.mark.parametrize(
    ("kind", "tan_delta", "offset"),
    [
        (kind, tan_delta, offset)
        for kind in ("uniform", "slab", "step")
        for tan_delta in (0.05, 0.3)
        for offset in (0, 1)
        if (kind, tan_delta, offset) != ("slab", 0.05, 0)
    ],
)
def test_objective_of_s_on_the_lossy_guides(tmp_path, kind, tan_delta, offset):
    model = rc.lossy_guide_model(tmp_path, 4, kind, tan_delta, offset * 1e-3)
    problem = gfem.Driven([rc.LOSSY_GUIDE_FREQUENCY], keep_fields=True)
    result = gfem.solve(model, problem, options=OPTIONS)
    reference = _reference(result, rc.LOSSY_GUIDE_S[kind, tan_delta, offset])
    bound = 1e-6 if kind == "uniform" else 2e-4
    rows = [
        _effectivity(model, result, reference, bound, objective)
        for objective in _guide_objectives()
    ]
    _assert_rows("objective of s", "lossy guides", rows)


# --- silicon strip guide, de-embedded ---------------------------------------------


def test_objective_of_s_on_the_silicon_strip_with_offsets(tmp_path):
    # S21 de-embedded over half the 4 mm guide, read through its real part: the
    # port mode's own error enters through the offsets, once per port, and the
    # objective's estimate adds it combined per port. The closed form uses the
    # extrapolated gamma; its own uncertainty (2.5e-3 1/m over 2 mm) is 5e-6
    # against an error of 0.1 and is passed as the reference's bound.
    offsets = (1e-3, 1e-3)
    model = rc.silicon_strip_model(tmp_path, 4, offsets)
    problem = gfem.Driven([rc.SILICON_STRIP_FREQUENCY], keep_fields=True)
    result = gfem.solve(model, problem, options=OPTIONS)
    exact = np.exp(-rc.SILICON_STRIP_GAMMA * (4e-3 - sum(offsets)))
    reference = _reference(result, {("p2", "p1"): exact})
    # the objective moves a single real number: |Re dS21| must carry the
    # error, or the imaginary part is the one to read
    shift = complex(result.s["p2", "p1"][0]) - exact
    assert abs(shift.real) >= 0.3 * abs(shift), shift
    row = _effectivity(
        model,
        result,
        reference,
        rc.SILICON_GAMMA_BOUND * 2e-3,
        lambda r, _m: jnp.real(_s(r, "p2", "p1", 0)),
    )
    # Measured effectivity 7.13 (the port term in the expm1 form), in the band.
    _assert_rows("objective of s", "silicon strip with offset", [row])


# --- deep metal ---------------------------------------------------------------------


@pytest.mark.parametrize("n", [1, 2])
@pytest.mark.parametrize("geometry", ["wedge", "flat"])
def test_objective_of_s_on_deep_metal(tmp_path, geometry, n):
    model = cc.metal_floor_model(tmp_path, geometry, n)
    problem = gfem.Driven([cc.METAL_DEEP], keep_fields=True)
    result = gfem.solve(model, problem, options=OPTIONS)
    reference = _reference(result, cc.METAL_FLOOR_S[geometry, n, cc.METAL_DEEP])
    row = _effectivity(
        model, result, reference, 0.0, lambda r, _m: _a2(_s(r, "p2", "p1", 0))
    )
    _assert_rows("objective of s", "deep metal", [row])


# --- the lossless rewrite ---------------------------------------------------------

#: The line's characteristic impedance, eta0 / sqrt(4) x height / width.
_Z0 = math.sqrt(const.mu_0 / const.epsilon_0) / 2 * _LINE["height"] / _LINE["width"]


def _inner(estimate, error, uncertainty):
    """The rewritten objective's own effectivity, C(J_lam) / |err(J) - lam . D|.

    ``None`` where that error is below 1e-12 or within 5 times the
    reference's uncertainty carried into J.
    """
    defect = estimate._defect
    inner = error - defect
    if abs(inner) < 1e-12 or abs(inner) < 5 * uncertainty:
        return None
    return (estimate.value - abs(defect)) / abs(inner)


def _rewrite_rows(model, result, reference, bound, objectives):
    """(estimate, ratio) per objective, and the inner gate (>= 0.9) on each."""
    rows = []
    for objective in objectives:
        measured = _measured(model, result, reference, bound, objective)
        inner = _inner(*measured)
        assert inner is None or inner >= 0.9, inner
        rows.append((measured[0], _ratio(*measured)))
    return rows


_REWRITE = "objective of s, lossless rewrite"

# step line: 3 and 8 GHz, every objective of S above but the robust max


def _step_objectives(reflection=True):
    s21, s11 = ("p2", "p1"), ("p1", "p1")
    out = [
        *[(lambda r, _m, f=f: _a2(_s(r, *s21, f))) for f in range(2)],
        lambda r, _m: jnp.mean(1 - _a2(_s(r, *s21))),
    ]
    if reflection:
        out += [
            lambda r, _m: jnp.mean(_a2(_s(r, *s11))),
            *[(lambda r, _m, f=f: _a2(_s(r, *s11, f))) for f in range(2)],
            lambda r, _m: jnp.mean((_a2(_s(r, *s21)) - 0.5) ** 2 + _a2(_s(r, *s11))),
        ]
    return out


def _step_reference(result):
    out = np.full(np.shape(result.s.values), np.nan + 0j)
    for f, value in enumerate(rc.STEP_S.values()):
        out[f, 1, 0], out[f, 0, 0] = value["S21"], value["S11"]
    return out


#: The step reference's largest uncertainty per entry (`STEP_S`).
_STEP_BOUND = 1.4e-6


@pytest.mark.parametrize("excite", [None, ["p1"]])
@pytest.mark.parametrize("n", [2, 4])
def test_objective_of_s_lossless_rewrite_on_the_step_line(tmp_path, n, excite):
    model = rc.step_model(tmp_path, n)
    problem = gfem.Driven(list(rc.STEP_S), excite=excite, keep_fields=True)
    result = gfem.solve(model, problem, options=OPTIONS)
    rows = _rewrite_rows(
        model,
        result,
        _step_reference(result),
        _STEP_BOUND,
        _step_objectives(reflection=excite is None),
    )
    _assert_rows(_REWRITE, "step line", rows)


# the 50/30 line, lossless


@pytest.mark.parametrize("n", [4, 8, 16])
def test_objective_of_s_lossless_rewrite_on_the_50_30_line(tmp_path, n):
    model, result = _lossy_line(tmp_path, n, tan_delta=0.0)
    reference = np.array([_line_s(f, 4.0) for f in LINE_FREQUENCIES])
    rows = _rewrite_rows(model, result, reference, 1e-12, _line_objectives())
    _assert_rows(_REWRITE, "50/30 line", rows)


# matched (both ports at Z0) and near-matched lines (0.9, 1.05, 1.1, 1.3 Z0)


def _transmission_objectives():
    s21, s11 = ("p2", "p1"), ("p1", "p1")
    return [
        *_per_frequency(*s21),
        lambda r, _m: jnp.mean(1 - _a2(_s(r, *s21))),
        lambda r, _m: jnp.mean((_a2(_s(r, *s21)) - 0.5) ** 2 + _a2(_s(r, *s11))),
        lambda r, _m: jnp.mean(1 - _a2(_s(r, *s11)) - _a2(_s(r, *s21))),
        lambda r, _m: jnp.mean(_a2(_s(r, *s21)) + _a2(_s(r, "p1", "p2"))),
    ]


def _reflection_objectives():
    s11 = ("p1", "p1")
    return [
        lambda r, _m: jnp.mean(_a2(_s(r, *s11))),
        *_per_frequency(*s11),
        lambda r, _m: jnp.mean(_a2(_s(r, *s11)) + _a2(_s(r, "p2", "p2"))),
    ]


def _near_line(directory, n, ratio):
    r = ratio * _Z0
    model, result = _lossy_line(directory, n, tan_delta=0.0, r1=r, r2=r)
    reference = np.array([_line_s(f, 4.0, r, r) for f in LINE_FREQUENCIES])
    return model, result, reference


@pytest.fixture(scope="module", params=[(1.0, 4), (1.0, 8), (0.9, 4), (0.9, 8)])
def near_line(request, tmp_path_factory):
    ratio, n = request.param
    return _near_line(tmp_path_factory.mktemp("near"), n, ratio)


@pytest.mark.parametrize("ratio", [1.3])
@pytest.mark.parametrize("n", [4, 8])
def test_objective_of_s_lossless_rewrite_on_a_near_matched_line(tmp_path, ratio, n):
    model, result, reference = _near_line(tmp_path, n, ratio)
    rows = _rewrite_rows(model, result, reference, 1e-12, _transmission_objectives())
    _assert_rows(_REWRITE, "matched and near-matched lines", rows)


def test_objective_of_s_lossless_rewrite_on_the_matched_lines(near_line):
    model, result, reference = near_line
    rows = _rewrite_rows(model, result, reference, 1e-12, _transmission_objectives())
    _assert_rows(_REWRITE, "matched and near-matched lines", rows)


@pytest.mark.reference
@pytest.mark.parametrize(
    ("ratio", "n"),
    [(1.05, 4), (1.05, 8), (1.1, 4), (1.1, 8), *[(r, 16) for r in (1.0, 0.9, 1.3)]],
)
def test_objective_of_s_lossless_rewrite_on_more_near_matched_lines(tmp_path, ratio, n):
    model, result, reference = _near_line(tmp_path, n, ratio)
    rows = _rewrite_rows(model, result, reference, 1e-12, _transmission_objectives())
    _assert_rows(_REWRITE, "matched and near-matched lines", rows)


def test_objective_of_s_lossless_rewrite_of_a_reflection_near_its_zero(near_line):
    model, result, reference = near_line
    rows = _rewrite_rows(model, result, reference, 1e-12, _reflection_objectives())
    _assert_overestimate("reflection objective near a reflection zero", rows)


# --- electrostatic objectives -----------------------------------------------------
#
# Each objective is written once on a reader of the quantities it needs, and
# evaluated on the result (the objective gfem classifies) and on the
# reference values (the infinitely fine mesh's).

ELECTROSTATIC = gfem.SolverOptions(order=2, linear_solver="direct")


class _Solved:
    """Reads a solved electrostatic result: C, energies and potential means."""

    def __init__(self, result):
        self.result = result

    def c(self):
        return self.result.capacitance

    def energy(self, region, terminal):
        return self.result.energy[region][self.result.terminals.index(terminal)]

    def mean(self, region, terminal):
        return gfem.region_mean(self.result.potential[terminal], region)


class _Reference:
    """The same reads on a case's reference values."""

    def __init__(self, reference, terminals):
        self.reference = reference
        self.terminals = terminals

    def c(self):
        return jnp.asarray(self.reference["C"])

    def energy(self, region, terminal):
        return self.reference["energy"][region][self.terminals.index(terminal)]

    def mean(self, region, terminal):
        return self.reference["mean"][region][self.terminals.index(terminal)]


def _electrostatic_effectivity(model, result, reference, relative, g):
    """``g``'s estimate and effectivity on ``result``; ``None`` if not asserted.

    ``g(reader)`` is the objective; ``relative`` bounds every reference
    value relative to it, carried into J by its cotangents and curvature.
    """

    def objective(r, _model):
        return g(_Solved(r))

    estimate = gfem.error_estimate(
        result, gfem.QuantityEstimator(objective=objective), model=model
    )
    exact = float(g(_Reference(reference, list(result.terminals))))
    error = float(objective(result, model)) - exact
    classified = _objective.classify(objective, result, model)
    bounds = np.array([relative * abs(r.value) for r in classified.reads])
    ct = np.array([abs(r.cotangent) for r in classified.reads])
    uncertainty = ct @ bounds + 0.5 * bounds @ classified.curvature @ bounds
    if error == 0 or uncertainty > 0.2 * abs(error):
        return estimate, None
    return estimate, estimate.value / abs(error)


def _capacitance_objectives():
    return [
        lambda q: q.c()[0, 1],
        lambda q: q.c().sum(axis=1)[0],
        lambda q: q.c().sum(axis=1)[1],
        lambda q: jnp.linalg.inv(q.c())[0, 0],
        lambda q: jnp.linalg.inv(q.c())[0, 1],
        lambda q: q.c()[0, 1] / q.c()[0, 0],
        lambda q: (q.c()[0, 0] ** 2 + q.c()[0, 1] ** 2) / 1e-34,
    ]


def _energy_objectives():
    return [
        (lambda q, r=r, t=t: q.energy(r, t))
        for r in ("left", "right")
        for t in ("a", "b")
    ]


def _mean_objectives():
    return [
        (lambda q, r=r, t=t: q.mean(r, t))
        for r in ("left", "right")
        for t in ("a", "b")
    ]


@pytest.fixture(
    scope="module", params=[(c, n) for c in ("near", "screen") for n in (4, 8)]
)
def split_bars(request, tmp_path_factory):
    case, n = request.param
    model = rc.bars_split_model(tmp_path_factory.mktemp("bars"), case, n)
    result = gfem.solve(model, rc.BARS_PROBLEM, options=ELECTROSTATIC)
    return model, result, rc.BARS_SPLIT_REFERENCE[case]


def _bars_rows(split_bars, objectives):
    model, result, reference = split_bars
    return [
        _electrostatic_effectivity(model, result, reference, rc.BARS_SPLIT_BOUND, g)
        for g in objectives
    ]


def test_objective_of_capacitance_on_the_bars(split_bars):
    rows = _bars_rows(split_bars, _capacitance_objectives())
    _assert_rows("objective of capacitance", "bars", rows)


def test_objective_of_capacitance_on_the_coax(tmp_path):
    rows = []
    c_ref = rc.COAX_C * const.epsilon_0 * rc._QUARTER
    for n in (2, 4, 8):
        model = rc.coax_model(tmp_path, n)
        result = gfem.solve(model, rc.COAX_PROBLEM, options=ELECTROSTATIC)
        c_h = float(result.capacitance[0, 0])
        reference = {"C": ((c_ref,),)}
        objectives = [
            lambda q: q.c()[0, 0],
            lambda q: 1 / q.c()[0, 0],
            lambda q: (q.c()[0, 0] / 1e-17) ** 2,
            lambda q, c_h=c_h: ((q.c()[0, 0] - c_h) / 1e-17) ** 2,
        ]
        relative = rc.COAX_C_BOUND / rc.COAX_C
        rows += [
            _electrostatic_effectivity(model, result, reference, relative, g)
            for g in objectives
        ]
    _assert_rows("objective of capacitance", "coax", rows)


def test_objective_of_electrostatic_energy_on_the_bars(split_bars):
    rows = _bars_rows(split_bars, _energy_objectives())
    _assert_rows("objective of electrostatic energy", "bars", rows)


def test_objective_of_potential_means_on_the_bars(split_bars):
    rows = _bars_rows(split_bars, _mean_objectives())
    _assert_rows("objective of potential means", "bars", rows)


def test_objective_of_potential_means_over_two_regions(split_bars):
    """Several reads within the kind: mean of phi_a over "left" minus "right"."""
    rows = _bars_rows(
        split_bars,
        [
            lambda q: q.mean("left", "a") - q.mean("right", "a"),
            lambda q: q.mean("left", "b") - q.mean("right", "b"),
        ],
    )
    _assert_rows("objective of potential means", "bars, two regions", rows)


# --- objectives of driven fields ---------------------------------------------------
#
# Each objective reads the excitation of port p1 at the case's frequency,
# through gfem.power_flow (absorbed power: minus the power leaving a lossy
# side) or gfem.region_mean; the effectivity is the estimate over
# |J(result) - J_ref|, J_ref a stored reference (`field_objective_cases`).


def _field(result):
    return result.e_fields[0]


def _absorbed(regions):
    return lambda r, m: -gfem.power_flow(_field(r), list(regions), model=m)


def _mean_z(regions):
    return lambda r, _m: jnp.real(gfem.region_mean(_field(r), list(regions))[2])


def _mean_squared(regions):
    return lambda r, _m: jnp.sum(_a2(gfem.region_mean(_field(r), list(regions))))


_FIELD_OBJECTIVES = {"abs": _absorbed, "mz": _mean_z, "m2": _mean_squared}


def _field_rows(model, result, references, objectives):
    """Per objective name: its estimate and effectivity (``None``: not asserted).

    ``objectives[name]`` is the objective; ``references[name]`` its
    reference value and uncertainty.
    """
    rows = {}
    for name, objective in objectives.items():
        estimate = gfem.error_estimate(
            result, gfem.QuantityEstimator(objective=objective), model=model
        )
        reference, uncertainty = references[name]
        error = float(objective(result, model)) - reference
        ratio = None if uncertainty > 0.2 * abs(error) else estimate.value / abs(error)
        rows[name] = (estimate, ratio)
    return rows


def _named_objectives(names, regions):
    return {
        name: _FIELD_OBJECTIVES[name.split("_")[0]](regions[name.split("_", 1)[1]])
        for name in names
    }


def _solve_field_case(model, frequency):
    problem = gfem.Driven([frequency], excite=["p1"], keep_fields=True)
    return gfem.solve(model, problem, options=OPTIONS)


@pytest.fixture(scope="module", params=[2, 3, 4])
def block_guide_fields(request, tmp_path_factory):
    model = foc.block_guide_model(tmp_path_factory.mktemp("bguide"), request.param)
    result = _solve_field_case(model, foc.BLOCK_GUIDE_F)
    objectives = _named_objectives(foc.BLOCK_GUIDE_J, foc.BLOCK_GUIDE_REGIONS)
    return _field_rows(model, result, foc.BLOCK_GUIDE_J, objectives)


@pytest.fixture(scope="module", params=[4, 6, 8])
def stepped_line_fields(request, tmp_path_factory):
    model = foc.stepped_line_model(tmp_path_factory.mktemp("sline"), request.param)
    result = _solve_field_case(model, foc.STEPPED_LINE_F)
    objectives = _named_objectives(foc.STEPPED_LINE_J, foc.STEPPED_LINE_REGIONS)
    return _field_rows(model, result, foc.STEPPED_LINE_J, objectives)


def _pick(rows, prefixes, names=None):
    return [
        row
        for name, row in rows.items()
        if name.split("_")[0] in prefixes and (names is None or name in names)
    ]


def test_objective_of_absorbed_power_on_the_block_guide(block_guide_fields):
    rows = _pick(block_guide_fields, ("abs",))
    _assert_rows("objective of absorbed power", "block guide", rows)


def test_objective_of_absorbed_power_on_the_stepped_line(stepped_line_fields):
    rows = _pick(stepped_line_fields, ("abs",))
    _assert_rows("objective of absorbed power", "stepped line", rows)


def test_objective_of_field_means_in_the_block_on_the_block_guide(
    block_guide_fields,
):
    rows = _pick(block_guide_fields, ("mz", "m2"), ("mz_sub", "m2_sub", "mz_blk"))
    _assert_rows("objective of field means", "block guide", rows)


def test_objective_of_field_means_in_air_on_the_block_guide(block_guide_fields):
    names = ("mz_far", "m2_far", "mz_edge", "m2_edge")
    rows = _pick(block_guide_fields, ("mz", "m2"), names)
    _assert_rows("objective of field means", "block guide, air", rows)


def test_objective_of_field_means_at_the_edge_of_the_stepped_line(
    stepped_line_fields,
):
    rows = _pick(stepped_line_fields, ("mz", "m2"))
    _assert_rows("objective of field means", "stepped line", rows)


@pytest.mark.parametrize("n", [2, 4])
def test_absorbed_power_and_field_means_on_the_half_width_guide(tmp_path, n):
    model = foc.half_width_guide_model(tmp_path, n)
    result = _solve_field_case(model, foc.HALF_WIDTH_GUIDE_F)
    regions = {"far": ("rfar",), "edge": ("redge",)}
    objectives = {"absorbed": _absorbed(("block",))} | _named_objectives(
        ("mz_far", "m2_far", "mz_edge", "m2_edge"), regions
    )
    rows = _field_rows(model, result, foc.HALF_WIDTH_GUIDE_J[n], objectives)
    absorbed = rows.pop("absorbed")
    _assert_rows("objective of absorbed power", "half-width guide", [absorbed])
    _assert_rows("objective of field means", "half-width guide", list(rows.values()))


@pytest.mark.parametrize("n", [4, 8])
def test_absorbed_power_and_field_means_on_the_edge_box_line(tmp_path, n):
    model = foc.edge_box_line_model(tmp_path, n)
    result = _solve_field_case(model, foc.EDGE_BOX_LINE_F)
    objectives = {
        "absorbed": _absorbed(("lossy",)),
        "mz": _mean_z(("rbox",)),
        "m2": _mean_squared(("rbox",)),
    }
    rows = _field_rows(model, result, foc.EDGE_BOX_LINE_J, objectives)
    absorbed = rows.pop("absorbed")
    _assert_rows("objective of absorbed power", "edge-box line", [absorbed])
    _assert_rows("objective of field means", "edge-box line", list(rows.values()))


# --- objectives of omega ------------------------------------------------------------

_ETA0 = const.mu_0 * const.c


def _lossy_omega(k0_squared, eps_c, sigma, near):
    """The root of eps_c k^2 - i eta0 sigma k - k0^2 = 0 nearest ``near``, rad/s."""
    roots = np.roots([eps_c, -1j * _ETA0 * sigma, -k0_squared]) * const.c
    return complex(roots[np.argmin(abs(roots - near))])


def _inverse_q(omega):
    return 2 * jnp.abs(jnp.imag(omega)) / jnp.abs(omega)


def _hz(omega):
    return jnp.real(omega) / (2 * jnp.pi)


def _omega_rows(model, result, exact, objectives):
    """Per objective, its estimate and effectivity against the exact omegas.

    ``exact`` maps a mode index of ``result`` to its exact omega; the error
    is J on the result minus J with those omegas put in.
    """
    omega = np.asarray(result.omega).copy()
    for mode, value in exact.items():
        omega[mode] = value
    reference = dataclasses.replace(result, omega=jnp.asarray(omega))
    rows = []
    for objective in objectives:
        estimate = gfem.error_estimate(
            result, gfem.QuantityEstimator(objective=objective), model=model
        )
        error = float(objective(result, model)) - float(objective(reference, model))
        assert error != 0
        rows.append((estimate, estimate.value / abs(error)))
    return rows


def _detunings(f0, f_h, mode=0):
    """(f/f0 - 1)^2 off target (f0) and on target (the solved f_h)."""

    def off(r, _model):
        return (_hz(r.omega[mode]) / f0 - 1) ** 2

    def on(r, _model):
        return (_hz(r.omega[mode]) / f_h - 1) ** 2

    return [off, on]


@pytest.mark.parametrize("sigma", [0.0, 5.0])
@pytest.mark.parametrize("n", [2, 4, 8])
def test_objective_of_omega_on_the_l_cavity(tmp_path, n, sigma):
    # Singular corner, eps_r 4, lossless or 5 S/m: exact omega (the fill's
    # scaling of the L cavity's eigenvalue). Frequency, detuning off and on
    # target, and 1/q on the lossy fill.
    lossless = rc.cavity_model(tmp_path, n)
    fill = gfem.Material(eps_r=4.0, conductivity=sigma)
    model = gfem.Model(
        lossless.mesh, materials={"air": fill}, boundaries=lossless.boundaries
    )
    near = 2 * math.pi * rc.CAVITY_F1 / 2
    exact = _lossy_omega(rc.CAVITY_LAMBDA1 * 1e6, 4.0, sigma, near)
    problem = gfem.Eigenmode(target=exact.real / (2 * math.pi), n_modes=1)
    result = gfem.solve(model, problem, options=OPTIONS)
    f_h = float(_hz(np.asarray(result.omega)[0]))
    objectives = [
        lambda r, _m: _hz(r.omega[0]) * 1e-9,
        *_detunings(0.99 * exact.real / (2 * math.pi), f_h),
    ]
    if sigma:
        objectives.append(lambda r, _m: _inverse_q(r.omega[0]))
    rows = _omega_rows(model, result, {0: exact}, objectives)
    _assert_rows("objective of omega", "L cavity", rows)


#: The parallel-plate line closed by 50 and 30 ohm lumped ports (Q 1.8).
_LINE_EPS = 4.0


def _line_resonance(near):
    """The resonance nearest ``near``, rad/s: Gamma1 Gamma2 e^{-2j beta L} = 1."""
    eta0 = math.sqrt(const.mu_0 / const.epsilon_0)
    z0 = eta0 * _LINE["height"] / (_LINE["width"] * math.sqrt(_LINE_EPS))
    gammas = ((_R1 - z0) / (_R1 + z0)) * ((_R2 - z0) / (_R2 + z0))
    speed = const.c / math.sqrt(_LINE_EPS)
    n = round(near.real * _LINE["length"] / (speed * math.pi))
    return complex((math.pi * n - 0.5j * np.log(gammas)) * speed / _LINE["length"])


@pytest.mark.parametrize("n", [4, 16, 64])
def test_objective_of_omega_on_the_lumped_resistor_line(tmp_path, n):
    # The only loss is in the two port resistors: closed-form omega. 1/q,
    # detuning off (0.99 f_h) and on target.
    path = sm.write_msh22(
        tmp_path / "line.msh", sm.strip_line(10.0, 2.0, 1.0, (n, 1, 1))
    )
    model = gfem.Model(
        gfem.Mesh.from_gmsh(path, length_unit="mm"),
        materials={"dielectric": gfem.Material(eps_r=_LINE_EPS)},
        boundaries=[gfem.PEC("bottom"), gfem.PEC("top")],
        ports=[
            gfem.LumpedPort("p1", "port1", "+z", resistance=_R1),
            gfem.LumpedPort("p2", "port2", "+z", resistance=_R2),
        ],
    )
    problem = gfem.Eigenmode(target=7.5e9, n_modes=1)
    result = gfem.solve(model, problem, options=OPTIONS)
    omega = complex(np.asarray(result.omega)[0])
    f_h = omega.real / (2 * math.pi)
    objectives = [
        lambda r, _m: _inverse_q(r.omega[0]),
        *_detunings(0.99 * f_h, f_h),
    ]
    rows = _omega_rows(model, result, {0: _line_resonance(omega)}, objectives)
    _assert_rows("objective of omega", "lumped-R line", rows)


_BOX = (1e-3, 0.7e-3, 0.4e-3)


def _two_mode_box(directory, m):
    """The box filled with eps_r 4, 0.5 S/m: its modes 110 and 210, exact."""
    cells = sm.plate(1.0, 0.7, (("air", 0.4),), (5 * m, 4 * m, 2 * m))
    path = sm.write_msh22(directory / "box.msh", cells)
    model = gfem.Model(
        gfem.Mesh.from_gmsh(path, length_unit="mm"),
        materials={"air": gfem.Material(eps_r=4.0, conductivity=0.5)},
        boundaries=[gfem.PEC(s) for s in ("bottom", "top", "side")],
    )
    exact = []
    for mode in ((1, 1, 0), (2, 1, 0)):
        k0_squared = math.pi**2 * sum(
            (i / a) ** 2 for i, a in zip(mode, _BOX, strict=True)
        )
        near = const.c * math.sqrt(k0_squared / 4.0)
        exact.append(_lossy_omega(k0_squared, 4.0, 0.5, near))
    problem = gfem.Eigenmode(target=exact[0].real / (2 * math.pi), n_modes=2)
    result = gfem.solve(model, problem, options=OPTIONS)
    omega = np.asarray(result.omega)
    by_mode = {
        i: exact[int(np.argmin(abs(np.asarray(exact) - omega[i])))] for i in range(2)
    }
    return model, result, by_mode


def _omega_ratio(r):
    return jnp.real(r.omega[1]) / jnp.real(r.omega[0])


@pytest.mark.parametrize("m", [1, 2])
def test_objective_of_omega_on_two_modes_of_a_box(tmp_path, m):
    # Two modes read together, each followed on its own track: the ratio
    # f2/f1 off target, the split in GHz and the sum of 1/q.
    model, result, exact = _two_mode_box(tmp_path, m)
    ratio_h = float(_omega_ratio(result))
    objectives = [
        lambda r, _m: (_omega_ratio(r) - 1.02 * ratio_h) ** 2,
        lambda r, _m: (_hz(r.omega[1]) - _hz(r.omega[0])) * 1e-9,
        lambda r, _m: _inverse_q(r.omega[0]) + _inverse_q(r.omega[1]),
    ]
    rows = _omega_rows(model, result, exact, objectives)
    _assert_rows("objective of omega", "two-mode box", rows)


@pytest.mark.parametrize("m", [1, 2])
def test_objective_of_omega_with_two_modes_at_their_target(tmp_path, m):
    # (f2/f1 - its solved value)^2: zero cotangent, the remainder alone
    model, result, exact = _two_mode_box(tmp_path, m)
    ratio_h = float(_omega_ratio(result))
    rows = _omega_rows(
        model, result, exact, [lambda r, _m: (_omega_ratio(r) - ratio_h) ** 2]
    )
    _assert_overestimate("several modes at their target", rows)


# --- objectives of participation -----------------------------------------------------

#: The participation boxes (mm): 1 x 0.7 x 0.2, eps_r 4 in "block".
_PBOX = (1.0, 0.7, 0.2)
_PEPS = 4.0
_PTARGET = 140e9
#: The block's extent per axis, mm: the slab spans the section.
_SLAB = ((0.3, 0.6), (-1.0, 2.0), (-1.0, 2.0))
_BLOCK = ((0.3, 0.6), (0.2, 0.5), (0.0, 0.1))
#: The block's participation of its two modes by Richardson extrapolation
#: of order-2 solves on m = 2, 3, 4 (fitted rate 1.58 to 1.65), with its
#: uncertainty (the larger difference to the rate-4/3 extrapolation and to
#: the m = 1, 2, 3 fit), by variant and mode: (p, uncertainty).
BLOCK_PARTICIPATION = {
    ("pec", 0): (0.19092525691418702, 1.7021294958671773e-4),
    ("pec", 1): (0.1612304796735319, 1.0444788009938977e-4),
    ("impedance", 0): (0.10020139077778502, 1.1157790198222661e-4),
}


def _participation_box(directory, m, block, *, top=None, end=None, tan_delta=0.0):
    """The box with eps_r 4 in ``block``, 0.1 / m mm cells, PEC but ``top``/``end``."""
    edges = tuple(np.linspace(0, a, round(a * 10 * m) + 1) for a in _PBOX)

    def volume(c):
        inside = all(lo < v < hi for v, (lo, hi) in zip(c, block, strict=True))
        return "block" if inside else "air"

    def surface(c):
        tol = 1e-9
        if abs(c[2] - _PBOX[2]) < tol:
            return "top"
        if abs(c[0] - _PBOX[0]) < tol:
            return "end"
        on = (
            abs(c[0]) < tol,
            abs(c[1]) < tol,
            abs(c[1] - _PBOX[1]) < tol,
            abs(c[2]) < tol,
        )
        return "walls" if any(on) else ""

    path = sm.write_msh22(directory / "pbox.msh", sm.structured(edges, volume, surface))
    return gfem.Model(
        gfem.Mesh.from_gmsh(path, length_unit="mm"),
        materials={
            "air": gfem.Material(),
            "block": gfem.Material(eps_r=_PEPS, tan_delta=tan_delta),
        },
        boundaries=[gfem.PEC("walls"), top or gfem.PEC("top"), end or gfem.PEC("end")],
    )


def _slab_exact(k_h, eps_c, resistance=None):
    """The slab box's E_z mode nearest ``k_h`` (mm^-1): (k, participation).

    E_z = X(x) sin(beta y), beta = n pi / 0.7; X is sin(q1 x) in the air
    before the slab, a cosine-sine pair in it, and closes at x = 1 on PEC or
    on the Robin condition of an `Impedance` of ``resistance`` ohm/sq.
    """
    from scipy import integrate, optimize

    a, b, _ = _PBOX
    x1, x2 = _SLAB[0]

    def solve(n):
        beta = n * math.pi / b

        def delta(k):
            if resistance is None:
                return 0.0
            omega = k * const.c / 1e-3
            return -resistance / (1j * omega * const.mu_0) / 1e-3

        def right(k, q1, x):
            s, d = a - x, delta(k)
            return (
                np.sin(q1 * s) - d * q1 * np.cos(q1 * s),
                -q1 * (np.cos(q1 * s) + d * q1 * np.sin(q1 * s)),
            )

        def parts(k):
            q1 = np.sqrt(complex(k * k - beta * beta))
            q2 = np.sqrt(complex(eps_c * k * k - beta * beta))
            c1, c2 = np.sin(q1 * x1), q1 * np.cos(q1 * x1) / q2
            w = x2 - x1
            x_2 = c1 * np.cos(q2 * w) + c2 * np.sin(q2 * w)
            dx_2 = -c1 * q2 * np.sin(q2 * w) + c2 * q2 * np.cos(q2 * w)
            return q1, q2, c1, c2, x_2, dx_2

        def f(k):
            q1, _, _, _, x_2, dx_2 = parts(k)
            xr, dxr = right(k, q1, x2)
            return x_2 * dxr - dx_2 * xr

        start = complex(k_h) * (1 if complex(k_h).imag else 1 + 1e-6j)
        k = complex(optimize.newton(f, start, tol=1e-15, maxiter=200))
        q1, q2, c1, c2, x_2, _ = (complex(v) for v in parts(k))
        closing = x_2 / right(k, q1, x2)[0]

        def x_of(x):
            if x <= x1:
                return np.sin(q1 * x)
            if x <= x2:
                return c1 * np.cos(q2 * (x - x1)) + c2 * np.sin(q2 * (x - x1))
            return closing * right(k, q1, x)[0]

        def energy(lo, hi):
            return integrate.quad(
                lambda x: abs(x_of(x)) ** 2, lo, hi, limit=200, epsrel=1e-13
            )[0]

        inside = energy(x1, x2) * _PEPS
        outside = energy(0, x1) + energy(x2, a)
        return k, inside / (inside + outside), abs(abs(k) - beta) < 1e-6

    best = None
    for n in (1, 2, 3):
        try:
            k, p, spurious = solve(n)
        except (RuntimeError, ZeroDivisionError):
            continue
        if not spurious and (best is None or abs(k - k_h) < abs(best[0] - k_h)):
            best = (k, p)
    return best


def _participation(mode):
    def objective(r, _model):
        return r.bulk_participation["block"][mode]

    return objective


def _participation_row(model, result, objective, reference, uncertainty):
    """An estimate and its effectivity, ``None`` past the 20 % rule."""
    estimate = gfem.error_estimate(
        result, gfem.QuantityEstimator(objective=objective), model=model
    )
    error = float(objective(result, model)) - reference
    if uncertainty > 0.2 * abs(error):
        return estimate, None
    return estimate, estimate.value / abs(error)


_SLAB_WALLS = {
    "pec": {},
    "tan_delta": {"tan_delta": 0.05},
    "impedance 50": {"end": gfem.Impedance("end", resistance=50.0)},
    "impedance 377": {"end": gfem.Impedance("end", resistance=377.0)},
}


def _slab(directory, m, variant):
    model = _participation_box(directory, m, _SLAB, **_SLAB_WALLS[variant])
    problem = gfem.Eigenmode(target=_PTARGET, n_modes=2)
    result = gfem.solve(model, problem, options=OPTIONS)
    end = _SLAB_WALLS[variant].get("end")
    eps_c = _PEPS * (1 - 1j * _SLAB_WALLS[variant].get("tan_delta", 0.0))
    scale = 1e-3 / const.c
    exact = [
        _slab_exact(w * scale, eps_c, None if end is None else end.resistance)
        for w in np.asarray(result.omega)
    ]
    return model, result, exact


def _participation_times_frequency(mode):
    def objective(r, _model):
        return r.bulk_participation["block"][mode] * _hz(r.omega[mode]) * 1e-11

    return objective


@pytest.mark.parametrize("variant", list(_SLAB_WALLS))
@pytest.mark.parametrize("m", [1, 2])
def test_objective_of_participation_on_the_slab(tmp_path, m, variant):
    # The slab spans the box's section: exact E_z modes (tan_delta and the
    # Robin condition of an Impedance end wall included). Both modes'
    # participation; no interior face crosses E's normal component.
    model, result, exact = _slab(tmp_path, m, variant)
    rows = [
        _participation_row(model, result, _participation(j), exact[j][1], 0.0)
        for j in range(2)
    ]
    _assert_rows("objective of participation", "slab", rows)


@pytest.mark.parametrize("m", [1, 2])
def test_objective_of_participation_times_frequency_on_the_slab(tmp_path, m):
    # p f mixes the two kinds: their errors cancel in J, which the magnitude
    # form cannot see, so it is quoted on its own
    model, result, exact = _slab(tmp_path, m, "pec")
    rows = []
    for j in range(2):
        k, p = exact[j]
        f = (k * const.c / 1e-3).real / (2 * math.pi) * 1e-11
        objective = _participation_times_frequency(j)
        rows.append(_participation_row(model, result, objective, p * f, 0.0))
    _assert_overestimate("participation times frequency", rows)


@pytest.mark.parametrize("variant", ["pec", "impedance"])
@pytest.mark.parametrize("m", [2, pytest.param(3, marks=pytest.mark.reference)])
def test_objective_of_participation_on_the_block(tmp_path, m, variant):
    # A block with 3D corners whose top face crosses E's normal component:
    # the dual flux must be equilibrated with its load. The
    # Impedance variant holds a 377 ohm/sq top (a very lossy mode).
    top = gfem.Impedance("top", resistance=377.0) if variant == "impedance" else None
    model = _participation_box(tmp_path, m, _BLOCK, top=top)
    problem = gfem.Eigenmode(target=_PTARGET, n_modes=2)
    result = gfem.solve(model, problem, options=OPTIONS)
    rows = [
        _participation_row(model, result, _participation(j), *BLOCK_PARTICIPATION[key])
        for j in range(2)
        if (key := (variant, j)) in BLOCK_PARTICIPATION
    ]
    _assert_rows("objective of participation", "block", rows)
