"""`gfem.size_field`: the equidistributing rule, clamps, refusals and the .pos file.

Every check reads the field of the square coax at n = 2 (72 tetrahedra, built
without gmsh). The rule is checked on synthetic indicators (a closed form), the
order on two real solves.
"""

import dataclasses
import re

import jax
import numpy as np
import pytest
import refinement_cases as rc
from strip2d import write_strip

import gfem
from gfem.refinement import _element_sizes

#: A few operations (squares, sums, powers with exponents of at most (2p+3)/(2p) =
#: 7/4 and 1/(2p+3)), each correct to 1.1e-16 relative, so the computed sizes of two
#: arrangements of the same formula agree to a few ulps; 1e-12 leaves 4 orders
#: of margin on every platform (MKL or not changes only sums of 72 terms).
RTOL = 1e-12

FIELD = gfem.FieldEstimator()
CAPACITANCE = gfem.QuantityEstimator(capacitance=("inner", "inner"))


@pytest.fixture(scope="module")
def model(tmp_path_factory):
    return rc.coax_model(tmp_path_factory.mktemp("coax"), 2)


def _estimate(indicators, *, kind="field", value=1.0, order=2):
    return gfem.ErrorEstimate(
        estimator=FIELD if kind == "field" else CAPACITANCE,
        kind=kind,
        values=(value,),
        indicators=np.asarray(indicators, float),
        _order=order,
    )


def _edges(model):
    """The volume-equivalent edge of each tetrahedron, from a determinant."""
    corners = model.mesh.nodes[np.asarray(model.mesh.tetrahedra)[:, :4]]
    volume = np.abs(np.linalg.det(corners[:, 1:] - corners[:, :1])) / 6
    return (6 * np.sqrt(2) * volume) ** (1 / 3)


def _tets(model):
    return np.asarray(model.mesh.tetrahedra)[:, :4]


@pytest.mark.parametrize(("kind", "s"), [("field", 2), ("capacitance", 1)])
@pytest.mark.parametrize("order", [2, 3])
def test_uniform_indicators_give_h_times_tolerance_ratio_to_s_over_2p(
    model, kind, s, order
):
    n = len(_tets(model))
    value, tol = 1.0, 0.5 ** (2 * order / s)  # the ratio is 0.5, inside [1/4, 2]
    ratio = (tol / value) ** (s / (2 * order))
    assert 0.25 < ratio < 2
    est = _estimate(np.full(n, 0.3), kind=kind, value=value, order=order)
    sizes = _element_sizes(est, tol, _edges(model))
    np.testing.assert_allclose(sizes, _edges(model) * ratio, rtol=RTOL)


def test_the_predicted_count_is_the_sum_of_inverse_cubed_ratios(model):
    # Unclamped, each region holds r_K^-3 new elements and the closed form
    # N = (sum_K (e_K/T)^(3/(2p+3)))^((2p+3)/(2p)) says how many in all.
    # Indicators within a factor 1.5 and tol/value = 0.35 keep r in [1/4, 2].
    n, p = len(_tets(model)), 2
    rng = np.random.default_rng(3)
    indicators = rng.uniform(1.0, 1.5, n)
    est = _estimate(indicators, kind="capacitance", value=1.0, order=p)
    edge = _edges(model)
    sizes = _element_sizes(est, 0.35, edge)
    ratio = sizes / edge
    assert ratio.min() > 0.25  # nothing clamped
    assert ratio.max() < 2
    e = indicators**2
    target = e.sum() * 0.35
    predicted = np.sum((e / target) ** (3 / (2 * p + 3))) ** ((2 * p + 3) / (2 * p))
    # a handful of powers of positive numbers: 1e-12 relative as above
    np.testing.assert_allclose(np.sum(ratio**-3), predicted, rtol=RTOL)


def test_a_tetrahedron_without_error_takes_the_upper_clamp(model):
    n = len(_tets(model))
    indicators = np.full(n, 0.3)
    indicators[::3] = 0.0
    edge = _edges(model)
    sizes = _element_sizes(_estimate(indicators), 0.2, edge)
    np.testing.assert_allclose(sizes[::3], 2 * edge[::3], rtol=RTOL)
    assert np.all(sizes <= 2 * edge * (1 + RTOL))


def test_no_error_at_all_asks_for_nothing_finer(model):
    edge = _edges(model)
    n = len(edge)
    for est in (
        _estimate(np.zeros(n)),
        _estimate(np.full(n, 0.3), value=0.0),
    ):
        np.testing.assert_allclose(_element_sizes(est, 0.1, edge), 2 * edge, rtol=RTOL)


def test_the_ratio_never_goes_below_a_quarter(model):
    n = len(_tets(model))
    est = _estimate(np.full(n, 0.3))
    edge = _edges(model)
    sizes = _element_sizes(est, 1e-9, edge)  # asks for far finer than a quarter
    np.testing.assert_allclose(sizes, edge / 4, rtol=RTOL)


def test_min_and_max_size_clamp_in_metres(model):
    n = len(_tets(model))
    rng = np.random.default_rng(4)
    est = _estimate(rng.uniform(0.1, 1.0, n), kind="capacitance")
    free = gfem.size_field(est, model, tolerance=0.3)
    lo, hi = np.quantile(free.sizes, [0.3, 0.7])
    clamped = gfem.size_field(est, model, tolerance=0.3, min_size=lo, max_size=hi)
    # clipping is monotone and the vertex step is a minimum: both commute
    # exactly with a clip, so the arrays agree to the last bit here
    np.testing.assert_array_equal(clamped.sizes, np.clip(free.sizes, lo, hi))
    assert clamped.sizes.min() == lo
    assert clamped.sizes.max() == hi


def test_a_tuple_takes_the_elementwise_minimum(model):
    n = len(_tets(model))
    rng = np.random.default_rng(5)
    a = _estimate(rng.uniform(0.1, 1.0, n), kind="capacitance")
    b = _estimate(rng.uniform(0.1, 1.0, n), kind="capacitance", value=2.0)
    both = gfem.size_field((a, b), model, tolerance=(0.3, 0.4))
    one, two = (
        gfem.size_field(a, model, tolerance=0.3),
        gfem.size_field(b, model, tolerance=0.4),
    )
    # a minimum of minima is exact: no rounding to tolerate
    np.testing.assert_array_equal(both.sizes, np.minimum(one.sizes, two.sizes))
    same = gfem.size_field((a, b), model, tolerance=0.3)
    np.testing.assert_array_equal(
        same.sizes,
        np.minimum(one.sizes, gfem.size_field(b, model, tolerance=0.3).sizes),
    )


def test_a_vertex_takes_the_smallest_size_of_its_tetrahedra(model):
    n = len(_tets(model))
    rng = np.random.default_rng(6)
    est = _estimate(rng.uniform(0.1, 1.0, n), kind="capacitance")
    field = gfem.size_field(est, model, tolerance=0.3)
    element = _element_sizes(est, 0.3, _edges(model))
    # the test's edges come from a determinant, the field's from a cross
    # product: equal to a few ulps, not bitwise
    for vertex, size in enumerate(field.sizes):
        holders = np.flatnonzero((field.tetrahedra == vertex).any(axis=1))
        np.testing.assert_allclose(size, element[holders].min(), rtol=RTOL)
    assert field.sizes.shape == (len(field.nodes),)
    assert not field.sizes.flags.writeable
    assert not field.nodes.flags.writeable
    assert field.length_unit == "um"


def _parse_pos(path):
    text = path.read_text()
    rows = re.findall(r"SS\(([^)]*)\)\{([^}]*)\};", text)
    return np.array(
        [
            [float(x) for x in c.split(",")] + [float(x) for x in s.split(",")]
            for c, s in rows
        ]
    )


def test_the_pos_file_holds_each_tetrahedron_in_the_chosen_unit(model, tmp_path):
    n = len(_tets(model))
    est = _estimate(np.linspace(0.1, 1.0, n), kind="capacitance")
    field = gfem.size_field(est, model, tolerance=0.3)
    for unit, scale in (("um", 1e-6), ("nm", 1e-9)):
        path = tmp_path / f"size_{unit}.pos"
        field.write(path, length_unit=unit)
        rows = _parse_pos(path)
        assert rows.shape == (n, 16)  # x1,y1,z1 .. x4,y4,z4 then 4 sizes
        coords = rows[:, :12].reshape(n, 4, 3) * scale
        # 12 significant digits are written: 5e-13 relative per number; a
        # coordinate near zero is compared to the mesh's extent
        extent = np.abs(field.nodes).max()
        np.testing.assert_allclose(
            coords, field.nodes[field.tetrahedra], rtol=1e-11, atol=1e-11 * extent
        )
        np.testing.assert_allclose(
            rows[:, 12:] * scale, field.sizes[field.tetrahedra], rtol=1e-11
        )
    default = tmp_path / "default.pos"
    field.write(default)  # the mesh's own unit, um
    np.testing.assert_array_equal(
        _parse_pos(default), _parse_pos(tmp_path / "size_um.pos")
    )


def test_an_unknown_length_unit_raises(model, tmp_path):
    n = len(_tets(model))
    field = gfem.size_field(_estimate(np.full(n, 0.3)), model, tolerance=0.1)
    with pytest.raises(ValueError, match="length_unit"):
        field.write(tmp_path / "x.pos", length_unit="furlong")
    with pytest.raises(ValueError, match="length_unit"):
        field.add_to_gmsh(length_unit="furlong")


@pytest.mark.parametrize("order", [2, 3])
def test_an_estimate_records_the_order_of_its_result(model, order):
    result = rc.solve(model, rc.COAX_PROBLEM, order=order)
    assert gfem.error_estimate(result, FIELD, model=model)._order == order
    est = gfem.error_estimate(result, CAPACITANCE, model=model)
    assert est._order == order
    assert "_order" not in repr(est)


def test_a_real_estimate_gives_finite_positive_sizes_below_twice_the_edge(model):
    result = rc.solve(model, rc.COAX_PROBLEM)
    est = gfem.error_estimate(result, FIELD, model=model)
    field = gfem.size_field(est, model, tolerance=0.05)
    assert np.isfinite(field.sizes).all()
    assert (field.sizes > 0).all()
    assert field.sizes.max() <= 2 * _edges(model).max() * (1 + RTOL)


def test_size_field_refuses(model):
    n = len(_tets(model))
    est = _estimate(np.full(n, 0.3))
    with pytest.raises(ValueError, match="indicators"):
        gfem.size_field(_estimate(np.full(n - 1, 0.3)), model, tolerance=0.1)
    for bad in (np.nan, np.inf):
        indicators = np.full(n, 0.3)
        indicators[3] = bad
        with pytest.raises(ValueError, match="finite"):
            gfem.size_field(_estimate(indicators), model, tolerance=0.1)
    with pytest.raises(ValueError, match="finite"):
        gfem.size_field(_estimate(np.full(n, 0.3), value=np.nan), model, tolerance=0.1)
    for tol in (0.0, -1.0, np.nan):
        with pytest.raises(ValueError, match="tolerance"):
            gfem.size_field(est, model, tolerance=tol)
    with pytest.raises(ValueError, match="tolerance"):
        gfem.size_field(est, model, tolerance=(0.1, 0.1))
    with pytest.raises(ValueError, match="tolerance"):
        gfem.size_field((est, est), model, tolerance=(0.1,))
    for kwargs in (
        {"min_size": 0.0},
        {"max_size": -1e-6},
        {"min_size": 2e-6, "max_size": 1e-6},
    ):
        with pytest.raises(ValueError, match="size"):
            gfem.size_field(est, model, tolerance=0.1, **kwargs)
    with pytest.raises(TypeError, match="ErrorEstimate"):
        gfem.size_field(None, model, tolerance=0.1)


def test_size_field_refuses_a_2d_mesh(tmp_path):
    mesh = gfem.Mesh.from_gmsh(write_strip(tmp_path / "strip.msh"), length_unit="um")
    flat = gfem.Model(
        mesh,
        materials={name: gfem.Material(eps_r=2.0) for name in "abc"},
        boundaries=(gfem.PEC("outer"),),
    )
    est = gfem.ErrorEstimate(
        estimator=FIELD, kind="field", values=(1.0,), indicators=np.ones(3)
    )
    with pytest.raises(ValueError, match="2D"):
        gfem.size_field(est, flat, tolerance=0.1)


def test_size_field_refuses_a_traced_model(model):
    n = len(_tets(model))
    est = _estimate(np.full(n, 0.3))

    def objective(eps):
        traced = model.replace(materials={"dielectric": gfem.MaterialField(eps_r=eps)})
        return gfem.size_field(est, traced, tolerance=0.1).sizes.sum()

    nt = len(model.mesh.elements("dielectric"))
    with pytest.raises(gfem.NonDifferentiableError, match="size_field"):
        jax.grad(objective)(np.ones(nt))
    with pytest.raises(gfem.NonDifferentiableError, match="size_field"):
        jax.jit(lambda: gfem.size_field(est, model, tolerance=0.1))()


def test_a_size_field_is_a_frozen_value(model):
    n = len(_tets(model))
    field = gfem.size_field(_estimate(np.full(n, 0.3)), model, tolerance=0.1)
    with pytest.raises(dataclasses.FrozenInstanceError):
        field.sizes = None  # type: ignore[misc]


def test_a_size_field_hashes_and_compares_by_identity(model):
    n = len(_tets(model))
    est = _estimate(np.full(n, 0.3))
    one = gfem.size_field(est, model, tolerance=0.1)
    two = gfem.size_field(est, model, tolerance=0.1)
    assert hash(one) == hash(one)  # a generated __hash__ would raise on arrays
    assert {one: 1}[one] == 1  # usable as a dict key
    assert one != two
