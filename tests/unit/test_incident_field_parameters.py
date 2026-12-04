r"""The parameters of an `gfem.IncidentField`: the value, its pytree, its refusals.

The function of a field with parameters takes them as a third argument and is
written with `jax.numpy` (`incident_parameter_cases`); under `jax.grad` they are
tracers, which the pytree carries to the host kernels. These checks are
identities of the type and refusals, which hold on any mesh: the gradients
against differences are in `tests/verification/test_incident_parameter_gradients.py`.
"""

import math

import free_space_cases as fsc
import incident_parameter_cases as ipc
import jax
import jax.numpy as jnp
import numpy as np
import pytest
import scipy.constants as sc

import gfem
from gfem import _codec, _incident
from gfem._background import Background
from gfem._engine import driven as engine
from gfem._engine.driven import DrivenRule

F = fsc.F0 / 2
OPTIONS = gfem.SolverOptions(order=2, linear_solver="direct")
POINTS = np.array([[0.31, 0.42, 0.53], [0.6, 0.2, 0.7], [0.1, 0.9, 0.4]]) * 1e-6


def _field(theta=0.4, amplitude=1.0, name="w"):
    return gfem.IncidentField(
        name, ipc.plane_wave, parameters={"theta": theta, "amplitude": amplitude}
    )


def _zero_field(points, _frequency):
    return np.zeros((len(points), 3), complex)


@pytest.fixture(scope="module")
def cube(tmp_path_factory):
    return fsc.scatterer_model(
        fsc.scatterer_box(tmp_path_factory.mktemp("cube") / "cube.msh"), field=True
    )


# --- the value ---------------------------------------------------------------------


def test_a_field_without_parameters_is_as_before():
    field = gfem.IncidentField("f", _zero_field)
    assert field.parameters is None
    assert jax.tree.leaves(field) == []
    assert "parameters=" not in repr(field)
    values = _incident.values(field, Background(gfem.Material()), POINTS, F)
    np.testing.assert_array_equal(values, 0)


def test_concrete_parameters_are_stored_as_float_arrays():
    field = _field(theta=0.4, amplitude=2.0)
    theta = field.parameters["theta"]
    assert isinstance(theta, np.ndarray)
    assert theta.shape == ()
    assert theta.dtype == np.float64


def test_an_integer_leaf_is_refused_with_its_path():
    with pytest.raises(TypeError, match=r"parameters\['n'\].*float or complex"):
        gfem.IncidentField("f", ipc.plane_wave, parameters={"theta": 0.4, "n": 3})
    with pytest.raises(TypeError, match=r"parameters\[1\]"):
        gfem.IncidentField("f", ipc.plane_wave, parameters=(0.4, True))
    with pytest.raises(TypeError, match=r"parameters\.scale"):
        gfem.IncidentField("f", ipc.plane_wave, parameters=_Box("big"))


class _Box:
    """A parameters container with an attribute leaf of a given value."""

    def __init__(self, scale):
        self.scale = scale


jax.tree_util.register_pytree_with_keys(
    _Box,
    lambda b: (((jax.tree_util.GetAttrKey("scale"), b.scale),), None),
    lambda _aux, kids: _Box(*kids),
)


def test_parameters_are_the_leaves_of_the_pytree():
    field = _field(theta=0.4, amplitude=1.5)
    assert sorted(float(x) for x in jax.tree.leaves(field)) == [0.4, 1.5]
    doubled = jax.tree.map(lambda x: 2 * x, field)
    assert isinstance(doubled, gfem.IncidentField)
    assert doubled.function is ipc.plane_wave
    assert doubled.name == "w"
    assert float(doubled.parameters["theta"]) == 0.8


def test_a_traced_parameter_is_kept_under_grad_and_jit():
    seen = []

    def read(theta):
        field = gfem.IncidentField("f", ipc.plane_wave, parameters={"theta": theta})
        seen.append(field.parameters["theta"])
        return theta

    jax.grad(read)(0.3)
    assert isinstance(seen[0], jax.core.Tracer)
    seen.clear()
    jax.jit(read)(0.3)
    assert isinstance(seen[0], jax.core.Tracer)


def test_equality_and_hash_follow_the_name_function_and_parameters():
    a, b = _field(0.4, 1.0), _field(0.4, 1.0)
    assert a == b
    assert hash(a) == hash(b)
    assert a != _field(0.5, 1.0)
    assert a != _field(0.4, 1.0, name="v")
    assert a != gfem.IncidentField("w", _zero_field)
    assert a != gfem.IncidentField(
        "w", _zero_field, parameters={"theta": 0.4, "amplitude": 1.0}
    )
    # another tree structure
    assert a != gfem.IncidentField("w", ipc.plane_wave, parameters=[0.4, 1.0])
    assert a != "w"


def test_traced_parameters_compare_by_identity():
    out = {}

    def read(t):
        one = gfem.IncidentField("w", ipc.plane_wave, parameters={"theta": t})
        out["same"] = one == gfem.IncidentField(
            "w", ipc.plane_wave, parameters={"theta": t}
        )
        out["other"] = one == gfem.IncidentField(
            "w", ipc.plane_wave, parameters={"theta": t + 0.0}
        )
        return t

    jax.grad(read)(0.3)
    assert out == {"same": True, "other": False}


def test_a_field_with_parameters_is_a_valid_static_of_a_jit_argument():
    @jax.jit
    def twice(field):
        return 2 * field.parameters["theta"]

    assert float(twice(_field(0.4))) == 0.8


# --- the pullback ------------------------------------------------------------------


def _e_x(points, frequency, parameters):
    """``a e^{-i s k x}`` along x: a complex amplitude, a real wavenumber scale."""
    k = 2 * math.pi * frequency / sc.c
    phase = jnp.exp(-1j * parameters["scale"] * k * jnp.asarray(points)[:, 0])
    return jnp.stack([parameters["a"] * phase, 0 * phase, 0 * phase], axis=1)


def test_the_parameter_cotangent_is_the_contraction_with_the_derivative():
    # w = a exp(-i s k x) along x: dw/da = exp(-i s k x) (holomorphic in the
    # complex a: JAX's cotangent of a complex leaf is z.dw/da with no
    # conjugate, dJ/dx - i dJ/dy of J = Re sum z.w), and dw/ds = -i k x w for
    # the real s: Re sum z.dw/ds
    a, s = 0.7 - 0.2j, 1.3
    field = gfem.IncidentField("f", _e_x, parameters={"a": a, "scale": s})
    rng = np.random.default_rng(0)
    z = rng.standard_normal((3, 3)) + 1j * rng.standard_normal((3, 3))
    got = _incident.kind_of(field).parameter_cotangent(field, POINTS, F, z)
    k = 2 * math.pi * F / sc.c
    phase = np.exp(-1j * s * k * POINTS[:, 0])
    d_a = np.sum(z[:, 0] * phase)
    d_s = np.real(np.sum(z[:, 0] * a * phase * (-1j * k * POINTS[:, 0])))
    # each is a sum of three products of order one: a few ulps (3 * 2.2e-16
    # relative to the sum of the magnitudes), and the real leaf's is a real part
    scale = np.sum(np.abs(z[:, 0]))
    assert abs(complex(got["a"]) - d_a) <= 4e-15 * scale
    assert got["scale"].dtype == np.float64
    assert (
        abs(float(got["scale"]) - d_s) <= 4e-15 * scale * k * np.abs(POINTS[:, 0]).max()
    )


def test_a_numpy_function_has_no_parameter_cotangent():
    field = gfem.IncidentField("f", _numpy_wave, parameters={"theta": 0.4})
    with pytest.raises(gfem.NonDifferentiableError, match=r"jax\.numpy"):
        _incident.kind_of(field).parameter_cotangent(
            field, POINTS, F, np.ones((3, 3), complex)
        )


def _numpy_wave(points, frequency, parameters):
    """The plane wave of ``parameters["theta"]`` written with NumPy only."""
    k = 2 * math.pi * frequency / sc.c
    theta = np.asarray(parameters["theta"])
    phase = np.exp(-1j * k * (points @ np.array([np.sin(theta), 0.0, np.cos(theta)])))
    return phase[:, None] * np.array([0.0, 1.0, 0.0])


def test_the_forward_of_a_numpy_function_with_parameters_works():
    values = _incident.values(
        gfem.IncidentField("f", _numpy_wave, parameters={"theta": 0.4}),
        Background(gfem.Material()),
        POINTS,
        F,
    )
    assert values.shape == (3, 3)


# --- refusals ----------------------------------------------------------------------


def test_a_reader_of_the_field_refuses_traced_parameters():
    def read(theta):
        field = _field(theta)
        return jnp.abs(
            _incident.values(field, Background(gfem.Material()), POINTS, F)
        ).sum()

    with pytest.raises(
        gfem.NonDifferentiableError,
        match=r"IncidentField 'w' has traced parameters.*fixed numbers.*"
        r"port waves, kept fields and e_field\(part=\.\.\.\)",
    ):
        jax.grad(read)(0.4)


def _objective(model, make):
    """The coupling of a field ``make(theta)`` into the port, by ``theta``."""

    def objective(theta):
        problem = gfem.Driven(F, excite=(), sources=make(theta))
        result = gfem.solve(model, problem, options=OPTIONS)
        return jnp.abs(result.port_wave("p1", "w")[0]) ** 2

    return objective


@pytest.fixture
def unfactored(monkeypatch):
    """Fail the test when a system is built: the refusals come first."""

    def started(*_args, **_kwargs):
        pytest.fail("a system was built before the refusal")

    monkeypatch.setattr(DrivenRule, "system", started)


@pytest.mark.usefixtures("unfactored")
def test_a_numpy_function_is_refused_before_anything_is_factored(cube):
    objective = _objective(
        cube, lambda t: gfem.IncidentField("w", _numpy_wave, parameters={"theta": t})
    )
    # raised in the host callback of the solve, which JAX wraps
    with pytest.raises(
        jax.errors.JaxRuntimeError,
        match=r"IncidentField 'w' cannot be differentiated in its parameters.*"
        r"jax\.numpy",
    ):
        jax.grad(objective)(0.4)


@pytest.mark.usefixtures("unfactored")
def test_the_parameters_are_refused_on_an_adaptive_sweep(cube):
    grid = tuple(np.linspace(F, 1.05 * F, 9))

    def objective(theta):
        source = _field(theta)
        problem = gfem.Driven(
            grid,
            excite=(),
            sources=source,
            sweep="adaptive",
            samples=(grid[0], grid[-1]),
        )
        result = gfem.solve(cube, problem, options=OPTIONS)
        return jnp.abs(result.port_wave("p1", "w")[0]) ** 2

    with pytest.raises(
        gfem.NonDifferentiableError,
        match=r"parameters of an IncidentField are not available on an adaptive "
        r"sweep with the incident field 'w' in this version.*follows the "
        r"parameters.*sweep=\"uniform\".*jax\.lax\.stop_gradient",
    ):
        jax.grad(objective)(0.4)


def test_the_parameter_kind_is_a_problem_source_leaf():
    from gfem._engine.sensitivity import is_parameter_leaf, rule_contracted

    kind = ("problem", ".sources[0].parameters['theta']")
    assert is_parameter_leaf(kind)
    assert rule_contracted("driven", kind)
    assert not is_parameter_leaf(("problem", ".sources[0].re"))
    assert not is_parameter_leaf(("problem", "._frequency"))
    assert not is_parameter_leaf(("nodes",))


def test_reciprocal_port_waves_take_the_parameters_too(cube):
    problem = gfem.Driven(F, excite=(), sources=_field(), source_fields=False)
    rule = engine.DrivenRule(cube, problem, OPTIONS)
    assert (
        rule.unsupported_input(("problem", ".sources[0].parameters['theta']")) is None
    )


def test_a_reader_refuses_the_parameters_of_a_jit_argument_too():
    # under jit the parameters are tracers although nothing is differentiated
    def read(theta):
        values = _incident.values(_field(theta), Background(gfem.Material()), POINTS, F)
        return jnp.abs(values).sum()

    with pytest.raises(gfem.NonDifferentiableError, match=r"has traced parameters"):
        jax.jit(read)(0.4)


# --- the file and the cache ---------------------------------------------------


def test_a_field_with_parameters_still_has_no_file_form(tmp_path):
    for context in (
        _codec.Context(tmp_path),
        _codec.Context(tmp_path, key=True),
    ):
        with pytest.raises(_codec.UnencodableError, match=r"IncidentField 'w'.*code"):
            _codec.Encoder(context).encode(_field())


def test_a_field_with_parameters_bypasses_the_cache_with_a_warning(cube, tmp_path):
    problem = gfem.Driven(F, excite=(), sources=_field())
    with pytest.warns(gfem.SolveCacheWarning, match=r"IncidentField 'w'"):
        gfem.solve(cube, problem, options=OPTIONS, cache=tmp_path / "c")
    assert not (tmp_path / "c").exists() or not any((tmp_path / "c").rglob("*.json"))
