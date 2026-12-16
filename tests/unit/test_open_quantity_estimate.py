r"""Quantity estimates on a model with a layer and under an incident field.

The pieces the estimate's verification (`test_open_estimate.py`) does not
reach by name: the guards of the layer (a `power_flow` side holding layer
regions; no lossless rewrite), an objective of a result with no excited port,
the duals of an incident column on the finished and the forward-ridden paths,
an S entry read beside an incident column, and an incident column that kept
no field.
"""

import free_space_cases as fs
import jax.numpy as jnp
import pytest

import gfem
from gfem import _objective
from gfem._estimate_kinds import _conserves_power
from gfem.measurements import _check_estimated_side

OPTIONS = gfem.SolverOptions(order=2, linear_solver="direct")
F = fs.F0 / 2
WAVE = gfem.PlaneWave("w", theta=0.4, phi=0.3, polarization="TM")
#: The relative agreement of two estimates that differ by the order of a
#: direct solve's operations only. A direct solve is accurate to
#: kappa * 1e-16 relative for a condition number kappa, and the estimate is a
#: sum of products of recovered errors with duals, a fraction of the field's
#: own size (estimates 0.3 to 1 of it here), so it moves by at most about 10
#: times that: 1e-8 holds for kappa up to 1e6, far above a well-shaped order-2
#: mesh of 1296 tetrahedra off resonance. Measured 1e-15.
RTOL = 1e-8


@pytest.fixture(scope="module")
def ported(tmp_path_factory):
    path = fs.scatterer_box(
        tmp_path_factory.mktemp("oq") / "s.msh", cells=4, thickness=0.25
    )
    return fs.scatterer_model(path)


@pytest.fixture(scope="module")
def lossy(ported):
    """The box with a lossy block and no port."""
    air = gfem.Material()
    return gfem.Model(
        ported.mesh,
        materials={
            "air": air,
            "pml": air,
            "scat": gfem.Material(eps_r=3.0, tan_delta=0.1),
        },
        pml=gfem.PML("pml"),
        background=air,
    )


def test_a_power_flow_side_holding_layer_regions_is_refused(lossy):
    with pytest.raises(gfem.MeshRefinementUnsupportedError) as caught:
        _check_estimated_side(("pml",), lossy)
    assert caught.value.feature == "power absorbed in a perfectly matched layer"
    assert "FieldEstimator()" in str(caught.value)
    # a physical region stays admitted (the block of the portless model)
    _check_estimated_side(("scat",), lossy)


def test_a_layer_takes_the_lossless_rewrite_away(ported):
    # Radiated power leaves S: the same lossless model conserves power
    # without its layer's stretch only.
    unstretched = gfem.Model(
        ported.mesh,
        materials=ported.materials,
        ports=ported.ports,
        background=ported.background,
    )
    assert _conserves_power(unstretched)
    assert not _conserves_power(ported)


def _means(result, _model):
    return jnp.abs(gfem.region_mean(result.e_field(F, "w"), ["scat"])[2]) ** 2


def test_an_objective_of_a_result_with_no_excited_port_classifies(lossy):
    result = gfem.solve(
        lossy,
        gfem.Driven(F, excite=(), sources=WAVE, keep_fields=True),
        options=OPTIONS,
    )
    classified = _objective.classify(_means, result, lossy)
    assert classified.kind == "objective of field means"
    assert float(classified.value) > 0


def _absorbed(result, model):
    return -gfem.power_flow(result.e_field(F, "w"), ["scat"], model=model)


@pytest.mark.filterwarnings("ignore::gfem.MeshRefinementNotConvergedWarning")
def test_the_duals_of_an_incident_column_are_the_same_finished_and_ridden(lossy):
    problem = gfem.Driven(F, excite=(), sources=WAVE, keep_fields=True)
    estimator = gfem.QuantityEstimator(objective=_absorbed)
    finished = gfem.error_estimate(
        gfem.solve(lossy, problem, options=OPTIONS), estimator, model=lossy
    ).value
    # One cycle: the estimate rides on the forward solve's factorization; a
    # tolerance under the estimate keeps it from stopping the loop early.
    ridden = (
        gfem.refine_mesh(
            lossy,
            problem,
            estimator=estimator,
            tolerance=1e-21,
            max_cycles=1,
            options=OPTIONS,
        )
        .cycles[0]
        .estimate
    )
    assert finished > 0
    assert ridden == pytest.approx(finished, rel=RTOL)


def test_an_s_entry_beside_an_incident_column_is_that_of_the_port_alone(ported):
    estimator = gfem.QuantityEstimator(s=("p1", "p1"))
    alone = gfem.solve(
        ported, gfem.Driven(F, excite="p1", keep_fields=True), options=OPTIONS
    )
    both = gfem.solve(
        ported,
        gfem.Driven(F, excite="p1", sources=WAVE, keep_fields=True),
        options=OPTIONS,
    )
    value = gfem.error_estimate(both, estimator, model=ported)
    assert value.kind == "s"
    # The incident column is not an S column: S11 reads the port's own.
    assert value.value == pytest.approx(
        gfem.error_estimate(alone, estimator, model=ported).value, rel=RTOL
    )


def _scatterer_mean(result, _model):
    return jnp.real(gfem.region_mean(result.e_field(F, "p1"), ["scat"])[2])


def test_an_incident_column_without_its_field_is_no_column_of_the_estimate(ported):
    # An objective of the port's field on a result whose incident column kept
    # none: the dual is solved on the port's column alone. The port's solution
    # does not depend on the incident column, so the estimate equals the one
    # with the field kept up to the order of a direct solve's operations.
    estimator = gfem.QuantityEstimator(objective=_scatterer_mean)
    values = []
    for kept in (True, False):
        problem = gfem.Driven(
            F, excite="p1", sources=WAVE, source_fields=kept, keep_fields=True
        )
        result = gfem.solve(ported, problem, options=OPTIONS)
        values.append(gfem.error_estimate(result, estimator, model=ported).value)
    assert values[1] > 0
    assert values[1] == pytest.approx(values[0], rel=RTOL)
