"""Error estimates and mesh refinement refuse currents and source quantities.

The estimators' residuals know nothing of a line or surface current, so they
would mark its position spuriously: every estimator and `gfem.refine_mesh`
refuse a problem with one by name. An incident field is admitted by every
estimator; without a layer it needs an absorbing face, whose first-order
term the quantity estimate reads and whose second-order term refuses it by
its own rule. A point dipole is admitted by the field
estimator only (outside its source ball). A unit cube of air closed by an
absorbing face.
"""

import jax.numpy as jnp
import pml_cases as pc
import pytest

import gfem

AIR = gfem.Material()
OPTIONS = gfem.SolverOptions(order=2, linear_solver="direct")
F = pc.F0
WAVE = gfem.PlaneWave("w", theta=0.4, phi=0.3, polarization="TM")
CURRENT = gfem.LineCurrent(
    "d", start=(0.3e-6, 0.4e-6, 0.2e-6), end=(0.3e-6, 0.4e-6, 0.8e-6), current=1.0
)
SHEET = gfem.SurfaceCurrent(
    "d",
    corner=(0.3e-6, 0.3e-6, 0.45e-6),
    sides=((0.3e-6, 0.0, 0.0), (0.0, 0.3e-6, 0.0)),
    density=(1.0, 0.0, 0.0),
)
SOURCES = {"line current": CURRENT, "surface current": SHEET}


@pytest.fixture(scope="module")
def model(tmp_path_factory):
    path = pc.box(tmp_path_factory.mktemp("refusals") / "c.msh", (), cells=2)
    return gfem.Model(
        gfem.Mesh.from_gmsh(path),
        materials={"air": AIR},
        boundaries=[gfem.Absorbing("outer")],
        background=AIR,
    )


@pytest.fixture(scope="module")
def results(model):
    return {
        feature: gfem.solve(
            model, gfem.Driven(F, sources=source, keep_fields=True), options=OPTIONS
        )
        for feature, source in {**SOURCES, "incident field": WAVE}.items()
    }


ESTIMATORS = [
    gfem.FieldEstimator(),
    gfem.QuantityEstimator(objective=lambda r, _: abs(r.emitted_power["d"][0])),
]


@pytest.mark.parametrize("feature", SOURCES)
@pytest.mark.parametrize("estimator", ESTIMATORS, ids=["field", "objective"])
def test_an_error_estimate_of_a_source_column_is_refused(
    model, results, feature, estimator
):
    name = SOURCES[feature].name
    subject = type(estimator).__name__
    with pytest.raises(
        gfem.MeshRefinementUnsupportedError,
        match=rf"^gfem.{subject} has no path for the {feature} {name!r}",
    ) as caught:
        gfem.error_estimate(results[feature], estimator, model=model)
    assert caught.value.feature == feature


@pytest.mark.parametrize("feature", SOURCES)
def test_refine_mesh_refuses_a_source_before_any_solve(model, monkeypatch, feature):
    from gfem import refinement

    def no_solve(*_, **__):
        raise AssertionError("solved")

    monkeypatch.setattr(refinement, "_solve", no_solve)
    source = SOURCES[feature]
    with pytest.raises(
        gfem.MeshRefinementUnsupportedError,
        match=rf"^gfem.refine_mesh has no path for the {feature} {source.name!r}",
    ) as caught:
        gfem.refine_mesh(model, gfem.Driven(F, sources=source))
    assert caught.value.feature == feature


def test_the_source_is_named_before_the_layer(tmp_path):
    # refining the model closed by an absorbing face, as the layer's refusal
    # advises, would refuse the source next: name it first
    path = pc.box(tmp_path / "l.msh", pc.SIDES, cells=2)
    model = gfem.Model(
        gfem.Mesh.from_gmsh(path),
        materials={"air": AIR, "pml": AIR},
        pml=gfem.PML("pml"),
        background=AIR,
    )
    with pytest.raises(gfem.MeshRefinementUnsupportedError) as caught:
        gfem.refine_mesh(model, gfem.Driven(F, sources=CURRENT))
    assert caught.value.feature == "line current"


def _mean_ez(result, _model):
    return jnp.real(gfem.region_mean(result.e_field(F, "w"), ["air"])[2])


def test_a_quantity_estimate_of_an_incident_column_reads_the_absorbing_face(
    model, results
):
    estimate = gfem.error_estimate(
        results["incident field"],
        gfem.QuantityEstimator(objective=_mean_ez),
        model=model,
    )
    assert estimate.kind == "objective of field means"
    assert estimate.value > 0


def test_the_field_estimate_of_an_incident_column_is_admitted(model, results):
    estimate = gfem.error_estimate(
        results["incident field"], gfem.FieldEstimator(), model=model
    )
    assert estimate.kind == "field"
    assert estimate.value > 0


def test_refine_mesh_refuses_a_quantity_beside_a_second_order_face_before_any_solve(
    tmp_path, monkeypatch
):
    from gfem import refinement

    path = pc.box(tmp_path / "c.msh", (), cells=2)
    model = gfem.Model(
        gfem.Mesh.from_gmsh(path),
        materials={"air": AIR},
        boundaries=[gfem.Absorbing("outer", order=2)],
        background=AIR,
    )

    def no_solve(*_, **__):
        raise AssertionError("solved")

    monkeypatch.setattr(refinement, "_solve", no_solve)
    with pytest.raises(
        gfem.MeshRefinementUnsupportedError,
        match=r"impedance or absorbing surface \('outer'\)",
    ) as caught:
        gfem.refine_mesh(
            model,
            gfem.Driven(F, sources=WAVE),
            estimator=gfem.QuantityEstimator(objective=_mean_ez),
            tolerance=1.0,
        )
    assert caught.value.feature == "impedance or absorbing surface"
