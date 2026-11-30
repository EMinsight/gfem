"""The rule-contracted table: listed (kind, form) pairs pass the kernel gate.

A rule-contracted input is differentiated by its own rule, not by the kernel
passes: `unsupported` returns ``None`` for a listed pair, `sensitivity` never
assembles the operator for it, and a wanted kind that the rule returns no term
for is an internal error naming the kind.
"""

import dataclasses

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import structured_meshes as sm

import gfem
from gfem._adjoint import solve_vjp
from gfem._adjoint.solve_vjp import _describe
from gfem._engine import sensitivity as sens
from gfem._engine.sensitivity import (
    BACKGROUND_GROUND_KIND,
    BACKGROUND_INTERFACES_KIND,
    BEND_AT_KIND,
    BEND_RADIUS_KIND,
    FREQUENCY_KIND,
    is_source_leaf,
    sensitivity,
    unsupported,
)
from gfem._pytree import register_fields


def test_a_hidden_frequency_kind_reads_as_the_public_name():
    assert _describe(FREQUENCY_KIND) == "problem.frequency"


def test_a_bend_radius_is_listed_for_the_port_mode_form_only():
    assert unsupported("port mode", BEND_RADIUS_KIND) is None
    assert unsupported("driven", BEND_RADIUS_KIND) is not None


def test_the_placeholder_kind_is_unlisted_until_its_input_ships():
    assert unsupported("driven", BEND_AT_KIND) is not None
    assert unsupported("port mode", BEND_AT_KIND) is not None


def test_the_frequency_is_listed_for_the_driven_form_only():
    assert unsupported("driven", FREQUENCY_KIND) is None
    # (a self-contracted form, the Kerr line's, answers for its own problem
    # leaves: the kernel gate passes it every one)
    for form in ("port mode", "eigenmode", "electrostatic"):
        assert unsupported(form, FREQUENCY_KIND) is not None


@pytest.mark.parametrize("kind", [BACKGROUND_INTERFACES_KIND, BACKGROUND_GROUND_KIND])
def test_the_stack_planes_are_listed_for_the_driven_form_only(kind):
    assert unsupported("driven", kind) is None
    for form in ("port mode", "eigenmode", "electrostatic", "steady_thermal"):
        assert unsupported(form, kind) is not None


def test_a_dipole_position_leaf_refuses_by_the_kernel_default():
    reason = unsupported("driven", ("problem", ".sources[0].position"))
    assert reason is not None
    assert not is_source_leaf(("problem", ".sources[0].position"))


@pytest.mark.parametrize("part", ["re", "im"])
def test_a_polarization_tail_passes_the_kernel_gate(part):
    kind = ("problem", f".sources[3].{part}")
    assert is_source_leaf(kind)
    assert unsupported("driven", kind) is None
    assert unsupported("eigenmode", kind) is not None


def test_a_listed_pair_passes_the_gate_and_never_reaches_the_terms(monkeypatch):
    kind = ("model", "unlisted")
    assert unsupported("driven", kind) is not None
    monkeypatch.setattr(
        sens, "RULE_CONTRACTED", [*sens.RULE_CONTRACTED, (kind, frozenset({"driven"}))]
    )
    assert unsupported("driven", kind) is None
    # another form still refuses it
    assert unsupported("eigenmode", kind) is not None

    def terms(nodes):  # noqa: ARG001
        msg = "terms() assembled the operator for a rule-contracted kind"
        raise AssertionError(msg)

    assert sensitivity(None, [], {kind}, form="driven", terms=terms) == {}


# --- a wanted listed kind the rule gives no term for ------------------------


@dataclasses.dataclass(frozen=True)
class Scaled:
    """A problem with one array leaf."""

    scale: object


register_fields(Scaled, ("scale",))


class ContractedRule:
    """Reads ``problem.scale``; returns its term (or none) in `explicit_problem`."""

    physics = "em"
    form = "driven"
    differentiable_outputs = frozenset({"y"})
    gives_term = True

    def __init__(self, problem):
        self.problem = problem
        self.options = gfem.SolverOptions()

    def output_specs(self, model):  # noqa: ARG002
        return {"y": jax.ShapeDtypeStruct((), jnp.float64)}

    def role(self, kind):
        return "read" if kind[0] == "problem" else "unread"

    def forward(self, model, *, keep, request=None):  # noqa: ARG002
        return {"y": 2.0 * float(np.asarray(self.problem.scale))}, None

    def backward(self, model, entry, cotangents, *, wanted):  # noqa: ARG002
        return []

    def explicit_problem(self):
        if not self.gives_term:
            return {}
        return {("problem", ".scale"): np.asarray(2.0)}


class SilentRule(ContractedRule):
    gives_term = False


@pytest.fixture(scope="module")
def model(tmp_path_factory):
    path = tmp_path_factory.mktemp("mesh") / "box.msh"
    sm.write_msh22(path, sm.plate(1.0, 1.0, (("box", 1.0),), (1, 1, 1)))
    mesh = gfem.Mesh.from_gmsh(path)
    n = len(mesh.elements("box"))
    return gfem.Model(mesh, materials={"box": gfem.MaterialField(eps_r=np.ones(n))})


@pytest.fixture
def listed(monkeypatch):
    monkeypatch.setattr(
        sens,
        "RULE_CONTRACTED",
        [*sens.RULE_CONTRACTED, (("problem", ".scale"), frozenset({"driven"}))],
    )


def _grad(rule_type, model, scale):
    def objective(s):
        problem = Scaled(s)
        return solve_vjp(rule_type(problem), model, problem)["y"]

    return jax.grad(objective)(scale)


def test_a_rule_that_gives_its_listed_term_is_differentiated(model, listed):  # noqa: ARG001
    # y = 2 s is linear, so the term the rule returns is the exact derivative
    assert float(_grad(ContractedRule, model, 3.0)) == 2.0


def test_a_listed_kind_without_a_term_is_an_internal_error_naming_it(model, listed):  # noqa: ARG001
    with pytest.raises(RuntimeError, match=r"no term.*problem\.scale"):
        _grad(SilentRule, model, 3.0)
