"""`gfem.PermeabilityLaw`: the form of a dispersive permeability and its helpers."""

import dataclasses
import json
from pathlib import Path

import jax
import numpy as np
import pytest
import structured_meshes as sm

import gfem
from gfem import _codec
from gfem._engine import coefficients, dispersion

RING = gfem.Lorentz(delta_eps=0.5, resonance_frequency=10e9, damping=0.5e9)
LAW = gfem.PermeabilityLaw(mu_inf=1.2, terms=[RING])
EPS_LAW = gfem.PermittivityLaw(eps_inf=2.0, terms=[RING])


# --- the law ------------------------------------------------------------------------


def test_a_law_is_mu_inf_plus_its_terms_and_broadcasts():
    f = np.array([1e9, 9e9, 10e9, 12e9])
    expected = 1.2 + RING(f)
    np.testing.assert_array_equal(np.asarray(LAW(f)), np.asarray(expected))
    assert LAW(f).shape == (4,)
    assert LAW(3e9).dtype == np.complex128
    # same operations as the permittivity law with the same numbers: bitwise
    twin = gfem.PermittivityLaw(eps_inf=1.2, terms=[RING])
    np.testing.assert_array_equal(np.asarray(LAW(f)), np.asarray(twin(f)))


def test_a_law_is_passive_on_the_real_axis_and_lossy_under_e_plus_iwt():
    f = np.linspace(1e9, 30e9, 200)
    assert np.all(np.imag(np.asarray(LAW(f))) <= 0)
    assert np.imag(complex(LAW(10e9))) < 0


@pytest.mark.parametrize(
    ("make", "match"),
    [
        (lambda: gfem.PermeabilityLaw(mu_inf=0.0, terms=[RING]), "mu_inf"),
        (lambda: gfem.PermeabilityLaw(mu_inf=-1.0, terms=[RING]), "mu_inf"),
        (lambda: gfem.PermeabilityLaw(mu_inf=float("nan"), terms=[RING]), "finite"),
        (lambda: gfem.PermeabilityLaw(mu_inf=1.0j, terms=[RING]), "real"),
        (lambda: gfem.PermeabilityLaw(terms=[]), "at least one term.*mu_r=<number>"),
        (lambda: gfem.PermeabilityLaw(terms=[3.0]), "PermeabilityLaw: each term"),
        (lambda: gfem.PermeabilityLaw(terms=RING), "PermeabilityLaw: terms takes"),
        (
            lambda: gfem.PermeabilityLaw(terms=[RING], frequency_range=(2e9, 1e9)),
            "PermeabilityLaw: frequency_range",
        ),
        (
            lambda: gfem.PermeabilityLaw(terms=[RING], frequency_range=1e9),
            "frequency_range takes two numbers",
        ),
    ],
)
def test_a_bad_law_is_refused_by_name(make, match):
    with pytest.raises((ValueError, TypeError), match=match):
        make()


def test_a_negative_term_strength_is_refused_as_a_gain():
    with pytest.raises(ValueError, match="not passive"):
        gfem.Lorentz(delta_eps=-0.5, resonance_frequency=1e10, damping=1e9)


def test_the_permittivity_law_keeps_its_messages_and_repr():
    with pytest.raises(ValueError, match="PermittivityLaw needs at least one term"):
        gfem.PermittivityLaw(terms=[])
    assert repr(EPS_LAW).startswith("PermittivityLaw(eps_inf=2.0, terms=(Lorentz(")
    assert repr(LAW).startswith("PermeabilityLaw(mu_inf=1.2, terms=(Lorentz(")
    assert LAW != gfem.PermittivityLaw(eps_inf=1.2, terms=[RING])


def test_the_law_keeps_its_fitted_range_under_replace():
    law = gfem.PermeabilityLaw(terms=[RING], frequency_range=(1e9, 20e9))
    assert dataclasses.replace(law, mu_inf=2.0).frequency_range == (1e9, 20e9)


# --- Material -----------------------------------------------------------------------


def test_a_material_takes_a_law_as_mu_r_beside_any_eps_r():
    for eps in (
        2.0,
        (2.0, 3.0, 4.0),
        np.diag([2.0, 3.0, 4.0]),
        EPS_LAW,
        (EPS_LAW, 3.0, EPS_LAW),
    ):
        m = gfem.Material(eps_r=eps, mu_r=LAW, name="m")
        assert m.mu_r is LAW
        assert m.isotropic == (
            np.ndim(eps) == 0 or isinstance(eps, gfem.PermittivityLaw)
        )
    m = gfem.Material(eps_r=2.0, mu_r=LAW, tan_delta=0.01, conductivity=3.0)
    assert (m.tan_delta, m.conductivity) == (0.01, 3.0)
    hash(m)
    assert "PermeabilityLaw" in repr(m)


def test_a_constant_material_with_a_mu_law_keeps_eps_checks():
    with pytest.raises(ValueError, match="eps_r"):
        gfem.Material(eps_r=-1.0, mu_r=LAW)
    with pytest.raises(ValueError, match="tan_delta must be 0 beside"):
        gfem.Material(eps_r=EPS_LAW, mu_r=LAW, tan_delta=0.01)


@pytest.mark.parametrize(
    ("kwargs", "error", "match"),
    [
        (
            {"mu_r": EPS_LAW},
            TypeError,
            r"gfem\.PermeabilityLaw\(mu_inf=law\.eps_inf, terms=law\.terms\)",
        ),
        (
            {"eps_r": LAW},
            TypeError,
            r"gfem\.PermittivityLaw\(eps_inf=law\.mu_inf, terms=law\.terms\)",
        ),
        (
            {"eps_r": (1.0, LAW, 2.0)},
            TypeError,
            r"eps_r\[1\] is a PermeabilityLaw",
        ),
        (
            {"eps_r": EPS_LAW, "mu_r": EPS_LAW},
            TypeError,
            r"PermeabilityLaw\(mu_inf=law\.eps_inf",
        ),
        (
            {"mu_r": RING},
            TypeError,
            r"bare Lorentz term.*PermeabilityLaw\(mu_inf=\.\.\., terms=\[",
        ),
        (
            {"mu_r": (1.0, LAW, 2.0)},
            ValueError,
            "per-axis permeability laws are not supported; give one law",
        ),
        (
            {"mu_r": (LAW, LAW, LAW)},
            ValueError,
            "per-axis permeability laws are not supported",
        ),
        (
            {"mu_r": [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, LAW]]},
            ValueError,
            "per-axis permeability laws are not supported",
        ),
        (
            {"eps_r": EPS_LAW, "mu_r": (1.0, LAW, 2.0)},
            ValueError,
            "per-axis permeability laws are not supported",
        ),
        ({"tan_delta": LAW}, ValueError, "only eps_r"),
        ({"conductivity": LAW}, ValueError, "only eps_r"),
    ],
)
def test_unsupported_forms_raise_with_a_remedy(kwargs, error, match):
    with pytest.raises(error, match=match):
        gfem.Material(**kwargs, name="m")


def test_a_material_field_does_not_hold_a_permeability_law():
    with pytest.raises(TypeError, match="cannot be a"):
        gfem.MaterialField(mu_r=LAW)


# --- pytrees ------------------------------------------------------------------------


def _paths(tree):
    return [
        jax.tree_util.keystr(p) for p, _ in jax.tree_util.tree_leaves_with_path(tree)
    ]


def test_a_law_is_a_pytree_of_its_numbers():
    assert _paths(LAW) == [
        ".mu_inf",
        ".terms[0].delta_eps",
        ".terms[0].resonance_frequency",
        ".terms[0].damping",
    ]


def test_mu_law_leaves_are_keyed_mu_r_after_eps_r():
    ring = gfem.Material(eps_r=2.0, mu_r=LAW, conductivity=3.0, name="ring")
    mu_paths = [
        ".mu_r.mu_inf",
        ".mu_r.terms[0].delta_eps",
        ".mu_r.terms[0].resonance_frequency",
        ".mu_r.terms[0].damping",
    ]
    assert _paths(ring) == mu_paths
    back = jax.tree.map(lambda x: x, ring)
    assert back == ring
    assert (back.conductivity, back.name, back.eps_r) == (3.0, "ring", 2.0)

    both = gfem.Material(eps_r=EPS_LAW, mu_r=LAW)
    eps_paths = _paths(gfem.Material(eps_r=EPS_LAW))
    assert eps_paths[0] == ".eps_r.eps_inf"
    assert _paths(both) == eps_paths + mu_paths
    assert jax.tree.map(lambda x: x, both) == both

    tensor = gfem.Material(eps_r=(EPS_LAW, 3.0, 4.0), mu_r=LAW)
    paths = _paths(tensor)
    assert paths == _paths(gfem.Material(eps_r=(EPS_LAW, 3.0, 4.0))) + mu_paths
    assert paths[0].startswith(".eps_r[0]")
    assert jax.tree.map(lambda x: x, tensor) == tensor


def test_eps_law_and_constant_materials_keep_their_leaves():
    assert _paths(gfem.Material(eps_r=EPS_LAW)) == [
        ".eps_r.eps_inf",
        ".eps_r.terms[0].delta_eps",
        ".eps_r.terms[0].resonance_frequency",
        ".eps_r.terms[0].damping",
    ]
    for m in (gfem.Material(eps_r=3.9), gfem.Material(mu_r=(1.0, 2.0, 3.0))):
        assert jax.tree.leaves(m) == []
        assert jax.tree.map(lambda x: x, m) == m


def test_jax_grad_reaches_the_mu_law_through_a_material():
    def mu_real(material):
        return jax.numpy.real(material.mu_r(8e9))

    g = jax.grad(mu_real)(gfem.Material(eps_r=2.0, mu_r=LAW))
    assert isinstance(g, gfem.Material)
    # d mu / d mu_inf = 1 exactly: the law adds mu_inf to the terms
    assert float(g.mu_r.mu_inf) == 1.0
    # below the resonance a stronger term raises Re mu
    assert float(g.mu_r.terms[0].delta_eps) > 0


def test_a_mu_law_built_under_a_transformation_skips_the_check():
    def f(damping):
        law = gfem.PermeabilityLaw(
            terms=[
                gfem.Lorentz(delta_eps=0.5, resonance_frequency=1e10, damping=damping)
            ]
        )
        return jax.numpy.imag(gfem.Material(mu_r=law).mu_r(9e9))

    assert np.isfinite(float(jax.grad(f)(5e8)))


def test_the_concrete_check_reruns_on_a_mu_law():
    from gfem._materials import check_field_values  # noqa: PLC0415

    bad = jax.tree.map(lambda x: x, LAW)
    object.__setattr__(bad, "mu_inf", -1.0)
    material = gfem.Material(eps_r=2.0, mu_r=LAW)
    object.__setattr__(material, "mu_r", bad)
    with pytest.raises(ValueError, match=r"region 'ring'.*permeability law"):
        check_field_values({"ring": material})


# --- serialization ------------------------------------------------------------------


def test_a_material_with_a_mu_law_round_trips_through_the_codec():
    for material in (
        gfem.Material(eps_r=2.0, mu_r=LAW, conductivity=0.5, name="ring"),
        gfem.Material(eps_r=EPS_LAW, mu_r=LAW, name="both"),
        gfem.Material(
            mu_r=gfem.PermeabilityLaw(terms=[RING], frequency_range=(1e9, 2e10))
        ),
    ):
        enc = _codec.Encoder(_codec.Context(Path()))
        doc = json.loads(json.dumps(enc.encode(material), allow_nan=False))
        assert doc["mu_r"]["$type"] == "PermeabilityLaw"
        assert enc.arrays == {}
        back = _codec.Decoder(_codec.Context(Path()), enc.arrays).decode(doc)
        assert back == material
        assert isinstance(back.mu_r, gfem.PermeabilityLaw)
    assert "frequency_range" not in doc["mu_r"] or material.mu_r.frequency_range


def test_a_law_without_a_range_omits_the_key_and_both_laws_keep_their_tags():
    enc = _codec.Encoder(_codec.Context(Path()))
    doc = enc.encode(gfem.Material(eps_r=EPS_LAW, mu_r=LAW))
    assert "frequency_range" not in doc["mu_r"]
    assert doc["eps_r"]["$type"] == "PermittivityLaw"


def _model(tmp_path, *, mu=LAW):
    path = sm.write_msh22(
        tmp_path / "stack.msh", sm.plate(4.0, 3.0, (("a", 0.5), ("b", 0.25)), (1, 1, 1))
    )
    ring = gfem.Material(eps_r=2.0, mu_r=mu, name="ring")
    return gfem.Model(
        gfem.Mesh.from_gmsh(path), materials={"a": ring, "b": gfem.Material()}
    )


def test_a_job_with_a_mu_law_round_trips(tmp_path):
    model = _model(tmp_path)
    job = gfem.Job(model, gfem.Driven(frequency=[1e9]))
    back = gfem.Job.from_json(job.to_json(tmp_path / "job.json"))
    assert back.model.materials["a"] == model.materials["a"]
    assert back.model.materials["a"].mu_r == LAW


# --- engine helpers -----------------------------------------------------------------


def test_mu_law_regions_lists_the_region_law_and_mask(tmp_path):
    model = _model(tmp_path)
    (region,) = dispersion.mu_law_regions(model)
    assert (region.region, region.law, region.key) == ("a", LAW, "a")
    assert region.where == "region 'a'"
    expected = np.zeros(len(model.mesh.volume_elements), bool)
    expected[model.mesh.elements("a")] = True
    np.testing.assert_array_equal(region.mask, expected)
    assert dispersion.mu_law_regions(_model(tmp_path, mu=2.0)) == ()


def test_the_refusal_helper_names_what_and_the_region(tmp_path):
    with pytest.raises(
        NotImplementedError,
        match=r"^the thing does not support a permeability law \(region 'a'\); ",
    ):
        dispersion.refuse_mu_laws(_model(tmp_path), "the thing")
    dispersion.refuse_mu_laws(_model(tmp_path, mu=2.0), "the thing")


def test_readers_of_mu_r_refuse_a_mu_law_naming_mu_r(tmp_path):
    model = _model(tmp_path)
    with pytest.raises(NotImplementedError, match=r"mu_r.*permeability law.*'a'"):
        coefficients.element_values(model, "mu_r")
    with pytest.raises(NotImplementedError, match=r"mu_r.*permeability law.*'a'"):
        coefficients.element_values(model, "mu_r", per_axis=1.0, law=1.0)
    with pytest.raises(NotImplementedError, match=r"mu_r.*permeability law.*'a'"):
        coefficients.principal_values(model, "mu_r")
    # the other properties of the same model read as before
    np.testing.assert_array_equal(
        coefficients.principal_values(model, "eps_r")[model.mesh.elements("a")],
        2.0,
    )
    # a constant mu_r is untouched
    plain = _model(tmp_path, mu=2.0)
    np.testing.assert_array_equal(
        coefficients.principal_values(plain, "mu_r")[plain.mesh.elements("a")], 2.0
    )
