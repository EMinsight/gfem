"""A `Material` whose eps_r is a tensor of permittivity laws: the form.

The three entries are the principal values along `axes`, each a law or a
number. This file tests construction, refusals, pytree leaves, the job codec
and the mirror-symmetry check; the engines read the form in later slices.
"""

from __future__ import annotations

import json

import jax
import numpy as np
import pytest
from symmetry_cases import box_mesh

import gfem
from gfem import _codec
from gfem import job as _job  # noqa: F401  (registers the value classes)


def _law(eps_inf=2.0, delta_eps=1.0, resonance=1e14, damping=1e12, rng=None):
    return gfem.PermittivityLaw(
        eps_inf=eps_inf,
        terms=[
            gfem.Lorentz(
                delta_eps=delta_eps, resonance_frequency=resonance, damping=damping
            )
        ],
        frequency_range=rng,
    )


L_O = _law(2.0)
L_E = _law(2.2, 1.3)
Z_UP = ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))
# axes turned 45 degrees about z: an in-plane principal axis couples x and y
C, S = np.cos(np.pi / 4), np.sin(np.pi / 4)
OBLIQUE = ((C, S, 0.0), (-S, C, 0.0), (0.0, 0.0, 1.0))
LEFT_HANDED = ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, -1.0))
# LiNbO3 r_ij (pm/V) in 1e-12 m/V: a sparse 6x3 tensor is enough for a form test
R = np.zeros((6, 3))
R[2, 2] = 30.8e-12
R[0, 1] = -3.4e-12


# --- accepted forms -----------------------------------------------------------------


def test_three_laws_construct_and_stay_anisotropic_even_when_equal():
    m = gfem.Material(eps_r=(L_O, L_O, L_E), axes=Z_UP)
    assert m.eps_r == (L_O, L_O, L_E)
    assert not m.isotropic
    same = gfem.Material(eps_r=(L_O, L_O, L_O))
    assert same.eps_r == (L_O, L_O, L_O)  # no collapse to the one law
    assert not same.isotropic
    hash(m)
    assert "PermittivityLaw" in repr(m)


def test_a_list_and_mixed_numbers_construct():
    m = gfem.Material(eps_r=[L_O, L_O, 9.0], axes=Z_UP, name="hbn")
    assert m.eps_r == (L_O, L_O, 9.0)
    assert isinstance(m.eps_r[2], float)
    assert gfem.Material(eps_r=(4, L_O, 5)).eps_r == (4.0, L_O, 5.0)


def test_the_tensors_of_a_crystal_sit_beside_the_laws():
    m = gfem.Material(
        eps_r=(L_O, L_O, L_E),
        axes=Z_UP,
        electro_optic_tensor=R,
        photoelastic_tensor=np.eye(6) * 0.1,
    )
    assert m.electro_optic_tensor is not None
    assert m.photoelastic_tensor is not None
    # in the global frame without axes
    assert gfem.Material(eps_r=(L_O, L_O, L_E), electro_optic_tensor=R).axes is None


def test_axes_are_normalized_to_tuples():
    m = gfem.Material(eps_r=(L_O, L_O, L_E), axes=np.asarray(OBLIQUE))
    assert m.axes == tuple(tuple(float(x) for x in row) for row in OBLIQUE)


# --- refusals -----------------------------------------------------------------------


@pytest.mark.parametrize(
    ("kwargs", "error", "match"),
    [
        (
            {"eps_r": [[L_O, 0, 0], [0, L_O, 0], [0, 0, L_E]]},
            ValueError,
            "matrix holding a permittivity law.*principal values",
        ),
        (
            {"eps_r": (L_O, L_O)},
            ValueError,
            "takes three principal values",
        ),
        (
            {
                "eps_r": (
                    L_O,
                    gfem.Lorentz(delta_eps=1.0, resonance_frequency=1e14, damping=1e12),
                    L_E,
                )
            },
            TypeError,
            r"eps_r\[1\] is a bare Lorentz term.*PermittivityLaw\(",
        ),
        (
            {"eps_r": (L_O, -1.0, L_E)},
            ValueError,
            "eps_r",
        ),
        (
            {"eps_r": (L_O, L_O, L_E), "tan_delta": 0.01},
            ValueError,
            "djordjevic_sarkar",
        ),
        (
            {"eps_r": (L_O, L_O, L_E), "mu_r": (1.0, 2.0, 3.0)},
            ValueError,
            "mu_r must be one value beside a permittivity law",
        ),
        (
            {"eps_r": (L_O, L_O, L_E), "conductivity": (1.0, 2.0, 3.0)},
            ValueError,
            "conductivity must be one value beside a permittivity law",
        ),
        (
            {"eps_r": (L_O, L_O, L_E), "conductivity": np.diag([1.0, 2.0, 3.0])},
            ValueError,
            "conductivity must be one value beside a permittivity law",
        ),
        (
            {
                "eps_r": (L_O, L_O, L_E),
                "stiffness": np.eye(6) * 2e11,
            },
            ValueError,
            "stiffness sits beside laws in eps_r",
        ),
        (
            {
                "eps_r": (L_O, L_O, L_E),
                "stiffness": np.eye(6) * 2e11,
                "piezoelectric_tensor": np.ones((3, 6)),
            },
            ValueError,
            "sits beside laws in eps_r",
        ),
        (
            {
                "eps_r": (L_O, L_O, L_E),
                "nonlinear_index": 1e-19,
                "nonlinear_anisotropy": 1.0,
            },
            ValueError,
            "nonlinear_anisotropy.*one constant eps_r",
        ),
        (
            {"eps_r": L_O, "axes": Z_UP},
            ValueError,
            "scalar permittivity law is isotropic.*three laws or numbers",
        ),
        (
            {"eps_r": L_O, "electro_optic_tensor": R},
            ValueError,
            "electro_optic_tensor needs a constant eps_r.*three laws",
        ),
        (
            {"eps_r": L_O, "photoelastic_tensor": np.eye(6) * 0.1},
            ValueError,
            "photoelastic_tensor needs a constant eps_r.*three laws",
        ),
        (
            {
                "eps_r": (L_O, L_O, L_E),
                "axes": LEFT_HANDED,
                "electro_optic_tensor": R,
            },
            ValueError,
            "left-handed",
        ),
        (
            {"eps_r": (L_O, L_O, L_E), "axes": np.ones((3, 3))},
            ValueError,
            "orthonormal",
        ),
    ],
)
def test_refused_forms_raise_with_the_remedy(kwargs, error, match):
    with pytest.raises(error, match=match):
        gfem.Material(**kwargs, name="m")


def test_a_refusal_no_longer_says_laws_are_isotropic():
    with pytest.raises(ValueError, match="mu_r must be one value") as e:
        gfem.Material(eps_r=(L_O, L_O, L_E), mu_r=(1.0, 2.0, 3.0))
    assert "isotropic only" not in str(e.value)
    assert "not supported: a permittivity law is isotropic" not in str(e.value)


# --- pytree -------------------------------------------------------------------------


def _paths(tree):
    return [
        jax.tree_util.keystr(p) for p, _ in jax.tree_util.tree_leaves_with_path(tree)
    ]


def test_the_leaves_of_a_tuple_come_from_its_law_entries_keyed_by_axis():
    m = gfem.Material(eps_r=(L_O, 9.0, L_E), axes=Z_UP, conductivity=2.0)
    law = [
        ".eps_inf",
        ".terms[0].delta_eps",
        ".terms[0].resonance_frequency",
        ".terms[0].damping",
    ]
    assert _paths(m) == [f".eps_r[0]{p}" for p in law] + [f".eps_r[2]{p}" for p in law]
    paths = jax.tree_util.tree_leaves_with_path(m)
    key = paths[0][0]
    assert key[0] == jax.tree_util.GetAttrKey("eps_r")
    assert key[1] == jax.tree_util.SequenceKey(0)


def test_a_tuple_material_rebuilds_with_its_numbers_and_axes():
    m = gfem.Material(
        eps_r=(L_O, 9.0, L_E), axes=OBLIQUE, conductivity=2.0, electro_optic_tensor=R
    )
    doubled = jax.tree.map(lambda x: 2 * x, m)
    assert doubled.eps_r[1] == 9.0
    assert doubled.eps_r[0].eps_inf == 2 * L_O.eps_inf
    assert doubled.eps_r[2].terms[0].damping == 2 * L_E.terms[0].damping
    assert doubled.axes == m.axes
    assert doubled.conductivity == 2.0
    assert doubled.electro_optic_tensor == m.electro_optic_tensor
    same = jax.tree.map(lambda x: x, m)
    assert same == m
    leaves, tree = jax.tree.flatten(m)
    assert jax.tree.unflatten(tree, leaves) == m


def test_a_scalar_law_and_a_constant_keep_their_leaves():
    gold = gfem.Material(eps_r=L_O, conductivity=3.0)
    assert _paths(gold) == [
        ".eps_r.eps_inf",
        ".eps_r.terms[0].delta_eps",
        ".eps_r.terms[0].resonance_frequency",
        ".eps_r.terms[0].damping",
    ]
    assert _paths(gfem.Material(eps_r=(2.0, 2.0, 3.0), axes=Z_UP)) == []


def test_the_law_entries_are_differentiable_through_a_material():
    def total(m):
        return sum(jax.tree.leaves(m))

    m = gfem.Material(eps_r=(L_O, 9.0, L_E))
    grads = jax.grad(total)(m)
    assert grads.eps_r[1] == 9.0  # a number is aux data, not a leaf
    assert grads.eps_r[0].eps_inf == 1.0


# --- job codec ----------------------------------------------------------------------


def test_a_law_tuple_round_trips_through_the_codec(tmp_path):
    ctx = _codec.Context(tmp_path)
    for m in (
        gfem.Material(eps_r=(L_O, L_O, L_E), axes=OBLIQUE, electro_optic_tensor=R),
        gfem.Material(eps_r=(L_O, 9.0, _law(rng=(1e14, 2e14))), name="hbn"),
    ):
        enc = _codec.Encoder(ctx)
        doc = json.loads(json.dumps(enc.encode(m), allow_nan=False))
        back = _codec.Decoder(ctx, enc.arrays).decode(doc)
        assert back == m
        assert type(back.eps_r) is tuple


# --- symmetry check -----------------------------------------------------------------


@pytest.fixture(scope="module")
def box(tmp_path_factory):
    return box_mesh(tmp_path_factory.mktemp("laws") / "t.msh")


PMC_X = gfem.SymmetryPlane("x", "PMC")


def _model(mesh, material):
    return gfem.Model(mesh, materials={"box": material}, symmetry_planes=PMC_X)


def test_symmetry_accepts_axes_along_the_coordinate_axes(box):
    m = gfem.Material(eps_r=(L_O, L_O, L_E), axes=Z_UP)
    assert _model(box, m).symmetry_planes == (PMC_X,)
    # without axes (global frame) and with a number entry
    assert _model(box, gfem.Material(eps_r=(L_O, 9.0, L_E))).symmetry_planes


def test_symmetry_refuses_an_oblique_axis_with_distinct_entries(box):
    m = gfem.Material(eps_r=(L_O, L_E, L_E), axes=OBLIQUE)
    with pytest.raises(ValueError, match=r"permittivity of region 'box'.*x and y"):
        _model(box, m)
    mixed = gfem.Material(eps_r=(L_O, 9.0, L_E), axes=OBLIQUE)
    with pytest.raises(ValueError, match="permittivity of region 'box'"):
        _model(box, mixed)


def test_symmetry_refuses_an_oblique_axis_even_when_the_entries_are_the_same_law(box):
    # each law axis carries its own parameter: the oblique projectors a_0 a_0^T
    # and a_1 a_1^T are mirror images of each other, not invariant, so a
    # per-axis gradient on the half model would be wrong; align an axis
    m = gfem.Material(eps_r=(L_O, L_O, L_E), axes=OBLIQUE)
    with pytest.raises(ValueError, match="lies along the plane's normal or in the"):
        _model(box, m)
    # equal numbers still group: the tensor is isotropic in the plane
    n = gfem.Material(eps_r=(4.0, 4.0, L_E), axes=OBLIQUE)
    assert _model(box, n).symmetry_planes == (PMC_X,)


def test_symmetry_reads_a_law_tuple_with_traced_entries_conservatively(box):
    # a traced law compares as distinct: the oblique tensor is refused
    def build(delta):
        # two separate tracers: Python's identity shortcut makes laws holding
        # the very same tracer compare equal (whether the law keeps the
        # object depends on the jax version), so the second entry holds a
        # distinct tracer of the same value, which cannot be compared
        m = gfem.Material(
            eps_r=(_law(delta_eps=delta), _law(delta_eps=delta + 0.0), L_E),
            axes=OBLIQUE,
        )
        return _model(box, m).mesh.nodes.sum()

    with pytest.raises(ValueError, match="permittivity of region 'box'"):
        jax.jit(build)(1.0)


# --- per-entry law checks -----------------------------------------------------------


def test_a_law_entry_built_by_tree_map_is_checked_per_entry_at_solve_time():
    # tree.map rebuilds without the constructor's checks, as a trace does: a
    # negated law has a negative damping, which the solve-time check refuses
    m = gfem.Material(eps_r=(L_O, 9.0, L_E), axes=Z_UP)
    bad = jax.tree.map(lambda x: -x, m)
    assert bad.eps_r[2].terms[0].damping < 0
    with pytest.raises(ValueError, match=r"region 'slab', axis 0"):
        gfem._materials.check_field_values({"slab": bad})


def test_a_concrete_tuple_passes_the_per_entry_check():
    gfem._materials.check_field_values(
        {"slab": gfem.Material(eps_r=(L_O, 9.0, L_E), axes=Z_UP)}
    )
