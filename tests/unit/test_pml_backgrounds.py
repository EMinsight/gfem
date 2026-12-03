r"""A perfectly matched layer over any background: laws, fields, tilted tensors.

The stretch composes with a background by the congruence
:math:`\det J\,J^{-1}\varepsilon J^{-1}` (value kinds) and
:math:`J\nu J/\det J` (curl kind), `gfem._engine.stretch.StretchMetric`.
"""

import math
import warnings

import numpy as np
import pml_cases
import pytest

import gfem
from gfem import _pml
from gfem._engine import dispersion, terms
from gfem._engine.mesh import to_ngsolve
from gfem._engine.stretch import pml_tensor, stretch_factors, stretch_metric

AIR = gfem.Material()

#: Unit round-off of IEEE double.
U = 2.0**-53

DIRECT = gfem.SolverOptions(order=2, linear_solver="direct")

#: A lossy Drude plus a Lorentz line, the law of the equalities (Hz).
LAW = gfem.PermittivityLaw(
    eps_inf=1.5,
    terms=[
        gfem.Drude(plasma_frequency=0.3 * pml_cases.F0, damping=0.1 * pml_cases.F0),
        gfem.Lorentz(
            delta_eps=0.5,
            resonance_frequency=2 * pml_cases.F0,
            damping=0.2 * pml_cases.F0,
        ),
    ],
)

_ANGLE = 0.4
#: Principal axes of a uniaxial-in-yz background, tilted about x (rows).
TILT_AXES = (
    (1.0, 0.0, 0.0),
    (0.0, math.cos(_ANGLE), math.sin(_ANGLE)),
    (0.0, -math.sin(_ANGLE), math.cos(_ANGLE)),
)
TILT_VALUES = (2.25, 3.0, 4.0)


def _box(tmp_path, sides=("+x",)):
    return gfem.Mesh.from_gmsh(pml_cases.box(tmp_path / "box.msh", sides))


def _ngsolve_box():
    from netgen.occ import Box, OCCGeometry
    from ngsolve import Mesh

    geo = OCCGeometry(Box((-0.5, -0.5, -0.5), (1.5, 1.5, 1.5)))
    return Mesh(geo.GenerateMesh(maxh=1.0))


# --- U-C: the helper against the numpy congruence ------------------------------------


def _random_symmetric(rng, complex_valued):
    a = rng.normal(size=(3, 3)) + 2.0 * np.eye(3)
    c = a + a.T
    if complex_valued:
        b = rng.normal(size=(3, 3))
        c = c - 0.3j * (b + b.T)
    return c


@pytest.mark.parametrize("kind", ["value", "curl"])
def test_the_metric_composes_the_transformation_optics_congruence(tmp_path, kind):
    import ngsolve as ngs

    model = gfem.Model(
        _box(tmp_path, ("+x", "-y", "+z")),
        materials={"air": AIR, "pml": AIR},
        pml=gfem.PML("pml", target_reflection=1e-4),
    )
    stretch = _pml.Stretch(model._layers, 1e-4, _pml.C0 / 1e-6)
    metric = stretch_metric(stretch, kind, scale=1e-6)
    mesh = _ngsolve_box()
    rng = np.random.default_rng(7)
    c = _random_symmetric(rng, complex_valued=True)
    cf = ngs.CF(tuple(complex(v) for v in c.ravel()), dims=(3, 3))
    diag = np.diag(rng.normal(size=3) + 3.0)
    cf_diag = ngs.CF(tuple(complex(v) for v in diag.ravel()), dims=(3, 3))
    lam, lam_inv = pml_tensor(stretch, scale=1e-6)
    composed, composed_diag = metric.compose(cf), metric.compose(cf_diag)
    factors = stretch_factors(stretch, 1e-6)
    for point in [
        (0.5, 0.5, 0.5),
        (1.25, 0.5, 0.5),
        (1.4, -0.2, 0.3),
        (1.1, -0.3, 1.45),
    ]:
        mp = mesh(*point)
        # the reference reads the very factors the coefficient reads, at the
        # mesh point (coordinates as netgen reconstructs them), so only the
        # operation chains differ
        s = np.array([complex(f(mp)) for f in factors])
        jac = np.diag(s)
        inv = np.linalg.inv(jac)
        det = np.prod(s)
        want = det * inv @ c @ inv if kind == "value" else jac @ c @ jac / det
        got = np.array(composed(mp)).reshape(3, 3)
        # per entry, relative: both sides start from the same s_i, so only
        # operation chains differ: the CF forms one product M_ij C_ij with
        # M_ij from at most one product and one quotient of the s_i (about 7u
        # at worst per complex operation chain), the numpy reference three
        # operations of 2-5u each (det, two quotients, one product), so
        # the two differ by at most ~25u; 64u leaves a 2.5x margin
        np.testing.assert_allclose(got, want, rtol=64 * U, atol=0)
        # symmetric in, symmetric out: the same operations on equal entries
        # and the same M_ij = M_ji; allow the 4u of a differing evaluation
        np.testing.assert_allclose(got, got.T, rtol=4 * U, atol=0)
        # a diagonal tensor takes the PML tensor's factor, L C or L^-1 C
        factor = lam if kind == "value" else lam_inv
        want_diag = np.array(factor(mp)).reshape(3, 3) @ diag
        got_diag = np.array(composed_diag(mp)).reshape(3, 3)
        # the PML tensor is built from the same factors at the same point;
        # two complex products per entry (2 * 3u) remain: 64u covers them
        np.testing.assert_allclose(got_diag, want_diag, rtol=64 * U, atol=0)
        # an isotropic coefficient keeps C * Lambda^{+-1}
        iso = np.array(metric.compose(ngs.CF(2.5))(mp)).reshape(3, 3)
        np.testing.assert_allclose(
            iso, 2.5 * np.array(factor(mp)).reshape(3, 3), rtol=4 * U, atol=0
        )


def test_the_metric_pair_reproduces_the_congruence(tmp_path):
    # C' = w T C T entry by entry: the pair the sensitivity kernels read
    model = gfem.Model(
        _box(tmp_path, ("+x", "-y")),
        materials={"air": AIR, "pml": AIR},
        pml=gfem.PML("pml", target_reflection=1e-4),
    )
    stretch = _pml.Stretch(model._layers, 1e-4, _pml.C0 / 1e-6)
    mesh = _ngsolve_box()
    mp = mesh(1.4, -0.2, 0.3)
    c = _random_symmetric(np.random.default_rng(3), complex_valued=True)
    import ngsolve as ngs

    cf = ngs.CF(tuple(complex(v) for v in c.ravel()), dims=(3, 3))
    for kind in ("value", "curl"):
        metric = stretch_metric(stretch, kind, scale=1e-6)
        t = np.array(metric.T(mp)).reshape(3, 3)
        w = complex(metric.w(mp))
        got = np.array(metric.compose(cf)(mp)).reshape(3, 3)
        # about 40 flops per entry of 1-5u each, vs 64u relative
        np.testing.assert_allclose(got, w * t @ c @ t, rtol=64 * U, atol=0)


# --- U-A: the former refusals are accepted -------------------------------------------

_ROT = gfem.Material(eps_r=TILT_VALUES, axes=TILT_AXES)


def _matrix(values, axes):
    r = np.array(axes)
    return r.T @ np.diag(values) @ r


@pytest.mark.parametrize(
    "background",
    [
        gfem.Material(eps_r=LAW),
        gfem.MaterialField.uniform("pml", AIR),
        _ROT,
        gfem.Material(eps_r=_matrix(TILT_VALUES, TILT_AXES)),
        gfem.MaterialField.uniform("pml", _ROT),
        "law-blend",
    ],
    ids=["law", "material-field", "rotated", "matrix", "field-with-axes", "law-blend"],
)
def test_any_background_builds_without_a_warning(tmp_path, background):
    mesh = _box(tmp_path)
    if isinstance(background, str):
        ones = np.ones(len(mesh.elements("pml")))
        background = gfem.MaterialField.interpolate(ones, AIR, gfem.Material(eps_r=LAW))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        gfem.Model(mesh, materials={"air": AIR, "pml": background}, pml=gfem.PML("pml"))


def test_with_material_accepts_a_field_in_the_layer(tmp_path):
    model = gfem.Model(
        _box(tmp_path), materials={"air": AIR, "pml": AIR}, pml=gfem.PML("pml")
    )
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        model.with_material("pml", gfem.MaterialField.uniform("pml", AIR))


def _interior_law_pieces(tmp_path, material, layer_material):
    mesh = gfem.Mesh.from_gmsh(pml_cases.slab_line(tmp_path / "slab.msh"))
    model = gfem.Model(
        mesh,
        materials={"air": AIR, "slab": material, "pml": layer_material},
        pml=gfem.PML("pml"),
    )
    stretch = _pml.Stretch(model._layers, 1e-4, _pml.C0 / 1e-6)
    built = to_ngsolve(mesh)
    out = terms.susceptibility_pieces(model, built, 2, stretch=stretch)
    return out + terms.blend_pieces(model, built, 2, stretch=stretch)


def test_a_law_region_off_the_layer_is_not_stretched(tmp_path):
    ones = np.ones(
        len(
            gfem.Mesh.from_gmsh(pml_cases.slab_line(tmp_path / "n.msh")).elements(
                "slab"
            )
        )
    )
    blend = gfem.MaterialField.interpolate(ones, AIR, gfem.Material(eps_r=LAW))
    for interior in (gfem.Material(eps_r=LAW), blend):
        pieces = _interior_law_pieces(tmp_path, interior, AIR)
        assert pieces
        assert all(p.stretch is None and not p.position for p in pieces)
    # negative control: the same law in the layer is stretched
    pieces = _interior_law_pieces(tmp_path, AIR, gfem.Material(eps_r=LAW))
    assert pieces
    assert all(p.stretch is not None and p.position for p in pieces)


# --- U-K: the energy check skips the layer -------------------------------------------

#: Below its damping frequency a Drude metal has no positive energy weight.
METAL = gfem.PermittivityLaw(
    eps_inf=1.0, terms=[gfem.Drude(plasma_frequency=1e15, damping=1e14)]
)


def test_check_energy_skips_a_lossy_law_in_the_layer(tmp_path):
    mesh = _box(tmp_path)
    layered = gfem.Model(
        mesh,
        materials={"air": AIR, "pml": gfem.Material(eps_r=METAL)},
        pml=gfem.PML("pml"),
    )
    dispersion.check_energy(layered, 1e13, "mode")
    # negative control: the same law in a physical region raises
    physical = gfem.Model(
        mesh,
        materials={"air": gfem.Material(eps_r=METAL), "pml": AIR},
        pml=gfem.PML("pml"),
    )
    with pytest.raises(ValueError, match=r"region 'air'"):
        dispersion.check_energy(physical, 1e13, "mode")


# --- U-EQ: alternate representations of one background --------------------------------

F_REF = 0.8 * pml_cases.F0
FREQUENCIES = (0.9 * pml_cases.F0, 1.1 * pml_cases.F0)


def _s11(tmp_path, layer, frequencies=FREQUENCIES):
    mesh = gfem.Mesh.from_gmsh(pml_cases.tem_line(tmp_path / "line.msh", cells=6))
    model = gfem.Model(
        mesh,
        materials={"air": AIR, "pml": layer},
        boundaries=[gfem.PEC("pec")],
        ports=[gfem.WavePort("p1", "port")],
        # pinned: a single-frequency solve would otherwise re-normalize the
        # stretch at its own frequency
        pml=gfem.PML("pml", target_reflection=1e-2, reference_frequency=F_REF),
    )
    result = gfem.solve(model, gfem.Driven(tuple(frequencies)), options=DIRECT)
    return np.asarray(result.s.values)[:, 0, 0]


def _eps_of(law, f):
    return law.eps_inf + dispersion.susceptibility(law, 2 * math.pi * f)


def _agree(got, want):
    # Gate 1e-12 max|S|. The coefficients of the two representations differ
    # by at most 2 ulp (4.4e-16 relative), the assembly order by about
    # gamma_n ~ 1e-14, and the LU of the perturbed matrix by the 2e-14
    # (MKL, MN5) to 5e-14 (macOS) of the rotated-versus-matrix line
    # precedent: 1e-12 is 20x that.
    assert np.abs(got - want).max() <= 1e-12 * max(
        np.abs(got).max(), np.abs(want).max()
    )


def test_a_law_in_the_layer_equals_its_value_as_a_field(tmp_path):
    got = _s11(tmp_path, gfem.Material(eps_r=LAW))
    want = np.array(
        [
            _s11(tmp_path, gfem.MaterialField(eps_r=complex(_eps_of(LAW, f))), (f,))[0]
            for f in FREQUENCIES
        ]
    )
    assert np.abs(got).min() > 1e-3  # the layer is not matched to vacuum
    _agree(got, want)


def test_a_uniform_field_equals_its_material(tmp_path):
    material = gfem.Material(eps_r=2.25)
    got = _s11(tmp_path, gfem.MaterialField.uniform("pml", material))
    _agree(got, _s11(tmp_path, material))


def test_a_tilted_background_equals_its_matrix_and_its_field(tmp_path):
    rotated = _s11(tmp_path, _ROT)
    assert np.abs(rotated).min() > 1e-3
    matrix = _s11(tmp_path, gfem.Material(eps_r=_matrix(TILT_VALUES, TILT_AXES)))
    field = _s11(tmp_path, gfem.MaterialField.uniform("pml", _ROT))
    _agree(rotated, matrix)
    _agree(rotated, field)


def test_a_blend_at_full_density_equals_the_law(tmp_path):
    mesh = gfem.Mesh.from_gmsh(pml_cases.tem_line(tmp_path / "n.msh", cells=6))
    ones = np.ones(len(mesh.elements("pml")))
    blend = gfem.MaterialField.interpolate(ones, AIR, gfem.Material(eps_r=LAW))
    _agree(_s11(tmp_path, blend), _s11(tmp_path, gfem.Material(eps_r=LAW)))
