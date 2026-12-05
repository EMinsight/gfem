"""The Bloch wave vector as a pytree leaf of `gfem.Driven`, behind a view field.

The leaf is a hidden float64 ``(3,)`` array; ``wave_vector`` stays the public
field and reads it, so that ``dataclasses.replace``, ``==`` and the job codec
see three floats. A traced vector flows through ``jax.jit`` and ``jax.vmap``
to the host solve, and the readers that build values from it (the diffraction
orders, ``Model.bloch_wave_vector``) are exact functions of it.
"""

import dataclasses
import math
import re
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import periodic_cases as pc
import pytest
from second_order_cases import slab_mesh, slab_model

import gfem
from gfem import _codec
from gfem import diffraction as dif
from gfem._solve_cache import solve_key
from gfem.problems import Driven

OPTS = gfem.SolverOptions(order=2, threads=1, linear_solver="direct")
#: Gate on the cross-route spread, relative to the largest entry of the reference
#: (S entries near zero would make an entrywise relative gate meaningless).
#: Two factorizations of one operator differ by about 1e-12 relative off MKL,
#: depending on the thread count; the solve is iteratively refined, so jit, vmap
#: and eager cross-solves stay at that level. The gate 1e-10 leaves a factor
#: 100 above it. (The spread over 1, 2 and 4 threads measured 0.0 at one thread,
#: so an absolute 1e-12 would have had no margin.)
CROSS = 1e-10


def assert_cross_close(actual, reference):
    """``max|actual - reference| <= CROSS * max|reference|``, reference nonzero."""
    actual, reference = np.asarray(actual), np.asarray(reference)
    scale = float(np.max(np.abs(reference)))
    assert scale > 0
    spread = float(np.max(np.abs(actual - reference)))
    assert spread <= CROSS * scale, f"spread {spread:g} > {CROSS:g} * {scale:g}"


F0 = pc.F1_FREQUENCY
TOP = "z_max"


@pytest.fixture(scope="module")
def c1(tmp_path_factory):
    return pc.c1(pc.c1_mesh(tmp_path_factory.mktemp("c1")))


@pytest.fixture(scope="module")
def f1(tmp_path_factory):
    return pc.f1(pc.f1_mesh(tmp_path_factory.mktemp("f1")))


# --- the leaf and its view ---------------------------------------------------------


def test_a_wave_vector_is_one_leaf_and_none_is_no_leaf():
    leaves = jax.tree.leaves(Driven(5e9, wave_vector=(1.0, 2.0, 0.0)))
    assert len(leaves) == 1
    assert leaves[0].shape == (3,)
    assert leaves[0].dtype == jnp.float64
    assert jax.tree.leaves(Driven(5e9)) == []


def test_the_view_gives_floats_when_concrete_and_the_array_when_traced():
    k = Driven(5e9, wave_vector=jnp.asarray([1.0, 2.0, 0.0])).wave_vector
    assert k == (1.0, 2.0, 0.0)
    assert all(type(c) is float for c in k)
    assert Driven(5e9).wave_vector is None
    seen = []

    def f(x):
        seen.append(Driven(5e9, wave_vector=jnp.stack([x, 0.0 * x, 0.0 * x])))
        return seen[-1].wave_vector[0]

    assert jax.grad(f)(3.0) == 1.0
    assert isinstance(seen[0].wave_vector, jax.core.Tracer)
    assert jax.jit(f)(3.0) == 3.0


def test_replace_keeps_the_vector_and_clears_it_on_request():
    d = Driven(5e9, wave_vector=(1.0, 2.0, 0.0))
    assert dataclasses.replace(d, keep_fields=True).wave_vector == (1.0, 2.0, 0.0)
    assert dataclasses.replace(d, wave_vector=None).wave_vector is None
    assert jax.tree.leaves(dataclasses.replace(d, wave_vector=None)) == []
    assert dataclasses.replace(d, wave_vector=(0.0, 1.0, 0.0)).wave_vector == (
        0.0,
        1.0,
        0.0,
    )


def test_equality_and_hash_read_the_public_vector():
    a = Driven(5e9, wave_vector=(1.0, 2.0, 0.0))
    b = Driven(5e9, wave_vector=jnp.asarray([1.0, 2.0, 0.0]))
    assert a == b
    assert hash(a) == hash(b)
    assert a != Driven(5e9, wave_vector=(1.0, 2.5, 0.0))
    assert "wave_vector=(1.0, 2.0, 0.0)" in repr(a)
    assert "_wave_vector" not in repr(a)


@pytest.mark.parametrize("bad", [(1.0, 2.0), (1.0, np.nan, 0.0), "x", 5.0])
def test_the_shape_and_the_finiteness_of_a_concrete_vector_are_checked(bad):
    with pytest.raises(ValueError, match=r"Driven\.wave_vector must be a 3-vector"):
        Driven(5e9, wave_vector=bad)


def test_a_complex_vector_is_refused_and_a_traced_one_is_checked_for_its_shape():
    with pytest.raises(ValueError, match=r"Driven\.wave_vector must be a 3-vector"):
        Driven(5e9, wave_vector=jnp.asarray([1.0, 0.0, 0.0]) + 0j)

    def f(x):
        Driven(5e9, wave_vector=jnp.stack([x, x]))
        return x

    with pytest.raises(ValueError, match=r"Driven\.wave_vector must be a 3-vector"):
        jax.jit(f)(1.0)


def test_the_encoding_and_the_solve_key_are_those_of_three_floats(c1):
    problem = Driven([5e9], wave_vector=(1.5, 0.0, -2.0), wave_vector_frequency=5e9)
    encoder = _codec.Encoder(_codec.Context(Path("/"), key=True))
    # the document gfem wrote before the vector became a leaf
    assert encoder.encode(problem) == {
        "$type": "Driven",
        "frequency": [5000000000.0],
        "excite": None,
        "sweep": "uniform",
        "keep_fields": False,
        "samples": None,
        "wave_vector": [1.5, 0.0, -2.0],
        "wave_vector_frequency": 5000000000.0,
    }
    same = Driven(
        [5e9],
        wave_vector=jnp.asarray([1.5, 0.0, -2.0]),
        wave_vector_frequency=5e9,
    )
    assert solve_key(c1, problem, OPTS)[0] == solve_key(c1, same, OPTS)[0]
    other = Driven([5e9], wave_vector=(1.5, 0.0, -2.5), wave_vector_frequency=5e9)
    assert solve_key(c1, problem, OPTS)[0] != solve_key(c1, other, OPTS)[0]


def test_a_job_written_with_a_vector_decodes_to_an_equal_problem(c1, tmp_path):
    problem = Driven([pc.C1_FREQUENCY], wave_vector=pc.C1_K)
    path = gfem.Job(c1, problem, OPTS).to_json(tmp_path / "job.json")
    back = gfem.Job.from_json(path).problem
    assert back == problem
    assert jax.tree.leaves(back)[0].shape == (3,)


# --- a traced vector through the host solve ------------------------------------------


def _s_c1(model, k):
    problem = Driven([pc.C1_FREQUENCY], wave_vector=k)
    return gfem.solve(model, problem, options=OPTS).s.values


def test_jit_and_vmap_over_a_bloch_vector_match_eager_on_c1(c1):
    eager = np.asarray(_s_c1(c1, pc.C1_K))
    half = (0.5 * pc.C1_K[0], 0.0, 0.0)
    jitted = np.asarray(jax.jit(lambda k: _s_c1(c1, k))(jnp.asarray(pc.C1_K)))
    assert_cross_close(jitted, eager)
    batch = jnp.asarray([pc.C1_K, half])
    mapped = np.asarray(jax.vmap(lambda k: _s_c1(c1, k))(batch))
    assert_cross_close(mapped[0], eager)
    assert_cross_close(mapped[1], np.asarray(_s_c1(c1, half)))


def test_a_traced_frequency_beside_a_traced_wave_vector_raises_by_name(c1):
    # the frequency's term is not derived under a Bloch expansion: the solve
    # refuses the pair while tracing, before any host work
    def objective(f, k):
        problem = Driven(f, wave_vector=k)
        return jnp.sum(jnp.abs(gfem.solve(c1, problem, options=OPTS).s.values) ** 2)

    with pytest.raises(gfem.NonDifferentiableError, match="Bloch wave_vector"):
        jax.grad(objective, argnums=(0, 1))(
            jnp.asarray(pc.C1_FREQUENCY), jnp.asarray(pc.C1_K)
        )


def _incidence(model, theta, phi):
    return model.bloch_wave_vector(TOP, F0, theta=theta, phi=phi)


def _s_f1(model, k):
    problem = Driven([F0, 1.1 * F0], wave_vector=k, wave_vector_frequency=F0)
    return gfem.solve(model, problem, options=OPTS).s.values


@pytest.mark.parametrize("phi", [0.0, pc.F1_PHI], ids=["oblique", "conical"])
def test_jit_over_a_floquet_vector_matches_eager_on_f1(f1, phi):
    k = _incidence(f1, pc.F1_THETA, phi)
    eager = np.asarray(_s_f1(f1, k))
    jitted = np.asarray(jax.jit(lambda v: _s_f1(f1, v))(jnp.asarray(k)))
    assert_cross_close(jitted, eager)


def test_vmap_over_two_floquet_vectors_matches_two_eager_solves(f1):
    ks = [_incidence(f1, pc.F1_THETA, 0.0), _incidence(f1, pc.F1_THETA, pc.F1_PHI)]
    mapped = np.asarray(jax.vmap(lambda v: _s_f1(f1, v))(jnp.asarray(ks)))
    for row, k in zip(mapped, ks, strict=True):
        assert_cross_close(row, np.asarray(_s_f1(f1, k)))


def test_the_diffraction_orders_follow_the_traced_vector(f1):
    th, ph = pc.F1_THETA, pc.F1_PHI

    def orders(theta):
        k = _incidence(f1, theta, ph)
        problem = Driven([F0], wave_vector=k, wave_vector_frequency=F0)
        return gfem.solve(f1, problem, options=OPTS).diffraction_orders["R_TE"]

    jitted, eager = jax.jit(orders)(th), orders(th)
    for name in ("wave_vector", "gamma", "theta", "phi"):
        np.testing.assert_allclose(
            getattr(jitted, name), getattr(eager, name), rtol=0, atol=1e-14 * 1e7
        )
    # the specular order of the incident wave leaves at the incidence angle
    np.testing.assert_allclose(eager.theta, [th], rtol=1e-14)
    np.testing.assert_allclose(eager.phi, [ph], rtol=1e-14)
    # gamma = i beta, beta = k0 cos(theta)
    k0 = 2 * math.pi * F0 / pc.C0
    np.testing.assert_allclose(eager.gamma, [1j * k0 * math.cos(th)], rtol=1e-12)


def test_the_traced_rows_are_exact_functions_of_the_vector_without_nan():
    from gfem import _floquet

    a1, a2 = np.array([4e-7, 0.0, 0.0]), np.array([0.0, 4e-7, 0.0])
    f = np.array([3 * F0])
    k = _floquet.wavenumber(f, 1.0, 1.0)
    orders = [(0, 0), (-1, 0), (1, 0), (2, 0)]

    def rows(kt, xp):
        return _floquet._rows(orders, f, k, kt, a1=a1, a2=a2, xp=xp)

    kt = np.array([[0.4 * k[0], 0.2 * k[0], 0.0]])
    # (0, 0) and (-1, 0) propagate; (1, 0) and (2, 0) are evanescent
    host, traced = rows(kt, np), rows(jnp.asarray(kt), jnp)
    for name in ("wave_vector", "gamma", "theta", "phi", "te", "tm"):
        np.testing.assert_allclose(
            getattr(traced, name), getattr(host, name), rtol=1e-14, atol=0
        )
    np.testing.assert_array_equal(traced.propagating, host.propagating)

    def kappa_x(x):
        return rows(jnp.stack([x, kt[0, 1], 0.0])[None], jnp).wave_vector[0, :, 0]

    # kappa = kt + m b: d kappa_x / d kt_x = 1 exactly
    np.testing.assert_array_equal(jax.jacfwd(kappa_x)(kt[0, 0]), np.ones(len(orders)))

    def beta(x):
        # |gamma| of the propagating orders: sqrt(k^2 - |kappa|^2)
        return rows(jnp.stack([x, kt[0, 1], 0.0])[None], jnp).gamma[0, :2, 0].imag

    kappa = np.asarray(host.wave_vector[0, :2])
    expected = -kappa[:, 0] / np.asarray(host.gamma[0, :2, 0].imag)
    # one square root of one sum: a few units in the last place
    np.testing.assert_allclose(jax.jacfwd(beta)(kt[0, 0]), expected, rtol=1e-13)
    # at normal incidence and on the evanescent order the derivatives are finite
    zero = jnp.zeros((1, 3))
    for value in (zero, jnp.asarray(kt)):
        grads = jax.jacfwd(
            lambda v: jnp.stack(
                [
                    rows(v, jnp).gamma.real,
                    rows(v, jnp).gamma.imag,
                    rows(v, jnp).theta,
                    rows(v, jnp).phi[..., None]
                    * jnp.ones(2),  # per order: both polarizations
                ]
            ).sum(axis=-1)
        )(value)
        assert np.isfinite(np.nan_to_num(np.asarray(grads), nan=0.0)).all()
        assert not np.isinf(np.asarray(grads)).any()


def test_efficiencies_run_under_jit_with_a_traced_vector(f1):
    k = _incidence(f1, pc.F1_THETA, pc.F1_PHI)

    def eff(v):
        problem = Driven([F0], wave_vector=v, wave_vector_frequency=F0)
        result = gfem.solve(f1, problem, options=OPTS)
        return dif.efficiencies(result, TOP, polarization="TE", model=f1).values

    assert_cross_close(jax.jit(eff)(jnp.asarray(k)), eff(jnp.asarray(k)))


@pytest.mark.filterwarnings("ignore::gfem.UnrequestedOrderWarning")
def test_an_incomplete_port_set_raises_at_run_time_under_jit(f1):
    partial = f1.replace(ports=[p for p in f1.ports if p.name != "T_TM"])

    def balance(v):
        problem = Driven([F0], wave_vector=v)
        result = gfem.solve(partial, problem, options=OPTS)
        return dif.power_balance(
            result, TOP, polarization="TE", model=partial
        ).absorptance

    message = (
        "power_balance: Diffraction order (0, 0) TM on 'z_min' at 299.792 THz "
        "propagates without a Floquet port"
    )
    with pytest.raises(jax.errors.JaxRuntimeError, match=re.escape(message)):
        jax.jit(balance)(jnp.zeros(3))


# --- Model.bloch_wave_vector under a traced angle ------------------------------------


def test_the_derivatives_of_the_incidence_vector_are_the_closed_form(f1):
    face = f1._face(TOP, "test")
    e1, e2, _ = face.frame
    k = 2 * math.pi * F0 / pc.C0 * math.sqrt(face.eps_r * face.mu_r)
    th, ph = 0.7, 0.4
    direction = math.cos(ph) * e1 + math.sin(ph) * e2
    along = -math.sin(ph) * e1 + math.cos(ph) * e2

    def vector(t, p):
        return f1.bloch_wave_vector(TOP, F0, theta=t, phi=p)

    # one expression of the angles: rounding only, a few units in the last place
    np.testing.assert_allclose(
        jax.jacfwd(vector, argnums=0)(th, ph),
        k * math.cos(th) * direction,
        rtol=1e-14,
        atol=0,
    )
    np.testing.assert_allclose(
        jax.jacfwd(vector, argnums=1)(th, ph),
        k * math.sin(th) * along,
        rtol=1e-14,
        atol=0,
    )
    np.testing.assert_allclose(
        vector(jnp.asarray(th), jnp.asarray(ph)), vector(th, ph), rtol=1e-14
    )


def test_a_traced_angle_returns_an_array_and_a_concrete_one_a_tuple(f1):
    assert isinstance(f1.bloch_wave_vector(TOP, F0, theta=0.3), tuple)

    def f(t):
        v = f1.bloch_wave_vector(TOP, F0, theta=t)
        assert v.shape == (3,)
        return v[0]

    jax.jit(f)(0.3)
    # the range check needs a value: an angle out of range is a concrete error
    with pytest.raises(ValueError, match=r"theta must be in \[-pi/2, pi/2\]"):
        f1.bloch_wave_vector(TOP, F0, theta=2.0)


# --- the refusals --------------------------------------------------------------------


def test_a_traced_vector_is_refused_with_a_polarization_source():
    mesh = slab_mesh(Path(pytest.importorskip("tempfile").mkdtemp()) / "cell.msh", 10)
    pump_model = slab_model(mesh, 2.2, chi2=True)
    pump = gfem.solve(
        pump_model,
        Driven([pc.F1_FREQUENCY * 0 + 3e14], excite="z_min TM", keep_fields=True),
        options=OPTS,
    )
    source = gfem.second_order_polarization(
        pump_model, gfem.Pump(pump, 3e14, incident_power=1.0)
    )
    model = slab_model(mesh, 2.2, chi2=False)

    def f(v):
        problem = Driven(source.frequency, excite=(), sources=source, wave_vector=v)
        return gfem.solve(model, problem, options=OPTS).s.values.real.sum()

    with pytest.raises(
        gfem.NonDifferentiableError,
        match=re.escape(
            "Driven: a PolarizationSource fixes the Bloch wave vector to its "
            "pumps' (sum of their vectors), so wave_vector cannot be traced by "
            "JAX here; pass that concrete vector."
        ),
    ):
        jax.jit(f)(jnp.zeros(3))


def test_a_traced_pump_vector_is_refused_by_the_second_order_source():
    mesh = slab_mesh(Path(pytest.importorskip("tempfile").mkdtemp()) / "cell.msh", 10)
    pump_model = slab_model(mesh, 2.2, chi2=True)

    def f(v):
        pump = gfem.solve(
            pump_model,
            Driven([3e14], excite="z_min TM", keep_fields=True, wave_vector=v),
            options=OPTS,
        )
        source = gfem.second_order_polarization(
            pump_model, gfem.Pump(pump, 3e14, incident_power=1.0)
        )
        return source.re.sum()

    with pytest.raises(
        gfem.NonDifferentiableError,
        match=re.escape(
            "second-order source: a pump's Bloch wave vector is traced by JAX; "
            "the generated field's Bloch problem needs a concrete one. Build "
            "the pump's Driven outside the transformed function."
        ),
    ):
        jax.jit(f)(jnp.asarray([2e6, 0.0, 0.0]))


def test_angle_sweep_refuses_a_traced_angle_with_the_driven_to_write(f1):
    def f(t):
        return dif.angle_sweep(f1, [F0], surface=TOP, theta=t, options=OPTS)

    with pytest.raises(
        gfem.NonDifferentiableError,
        match=re.escape(
            "angle_sweep: theta and phi must be fixed numbers. To differentiate "
            "with respect to an incidence angle, solve that incidence with "
            "gfem.Driven(frequency, wave_vector=model.bloch_wave_vector(surface, "
            "f_ref, theta=theta, phi=phi), wave_vector_frequency=f_ref)."
        ),
    ):
        jax.grad(lambda t: f(t)[0].s.values.real.sum())(0.3)


def test_floquet_ports_refuses_a_traced_vector(f1):
    def f(v):
        return len(dif.floquet_ports(f1, TOP, [F0], wave_vector=v))

    with pytest.raises(
        gfem.NonDifferentiableError,
        match=re.escape(
            "floquet_ports: the Floquet ports are part of the model, fixed while "
            "JAX differentiates; build them outside the transformed function at "
            "the nominal wave vector (away from a Rayleigh anomaly, a small "
            "change of angle keeps the same propagating orders)."
        ),
    ):
        jax.jit(f)(jnp.zeros(3))


def test_effective_medium_refuses_a_traced_vector(f1):
    def f(v):
        problem = Driven([F0, 1.1 * F0], wave_vector=v)
        result = gfem.solve(f1, problem, options=OPTS)
        return dif.effective_medium(result, TOP, "z_min", model=f1).eps_r

    with pytest.raises(
        gfem.NonDifferentiableError,
        match=re.escape(
            "effective_medium: the result's diffraction orders are traced by JAX "
            "(a traced wave vector, or the result entered jax.jit as an "
            "argument), so normal incidence cannot be checked; the retrieval is "
            "for normal incidence only."
        ),
    ):
        jax.jit(f)(jnp.zeros(3))


def test_propagating_orders_keeps_refusing_a_traced_vector(f1):
    def f(v):
        return len(f1.propagating_orders(TOP, F0, wave_vector=v))

    with pytest.raises(
        gfem.NonDifferentiableError,
        match=r"Model\.propagating_orders: wave_vector must be fixed numbers",
    ):
        jax.jit(f)(jnp.zeros(3))


# --- the gradient of a lumped-port cell -----------------------------------------------


def _weighted(s):
    """A real functional of S whose entries weigh differently."""
    w = jnp.asarray([[1.0, 0.4], [-0.6, 1.5]])
    return jnp.sum(w * jnp.abs(s) ** 2) + jnp.sum(jnp.real((0.3 - 0.7j) * s[..., 1, 0]))


def test_the_fixed_angle_gradient_is_the_scaled_sum_of_the_single_frequency_ones(c1):
    # A fixed-angle sweep's gradient in the reference vector is the sum over
    # its frequencies of the single-frequency gradients in the vector at that
    # frequency, k(f) = k f / f_ref, each scaled by f / f_ref (the chain
    # rule). Both sides run the same single-frequency solves, one operator
    # per frequency; they differ by the round-off of those factorizations and
    # of the order of the sums, a few units of 1e-16 relative: the gate is
    # 1e-11, as the solves are the same (their cross-thread spread, up to
    # 1e-12 on S, enters the gradient divided by the O(1) functional); the
    # measured difference on one thread is 6e-14.
    f_ref = pc.C1_FREQUENCY
    spread = (1.0, 1.15)
    frequencies = [s * f_ref for s in spread]
    kx = pc.C1_K[0]

    def vec(x):
        return jnp.stack([x, 0.0 * x, 0.0 * x])

    def sweep(x):
        problem = Driven(frequencies, wave_vector=vec(x), wave_vector_frequency=f_ref)
        return _weighted(gfem.solve(c1, problem, options=OPTS).s.values)

    def single(x, f):
        problem = Driven([f], wave_vector=vec(x))
        return _weighted(gfem.solve(c1, problem, options=OPTS).s.values)

    got = float(jax.grad(sweep)(jnp.asarray(kx)))
    want = sum(
        s * float(jax.grad(single)(jnp.asarray(s * kx), s * f_ref)) for s in spread
    )
    assert abs(got - want) <= 1e-11 * abs(want)
    assert got != 0.0


def _rule(model, problem):
    from gfem._engine.driven import DrivenRule

    return DrivenRule(model, problem, OPTS)


def test_the_wave_vector_is_refused_under_mpi_ranks(c1):
    from gfem._engine.sensitivity import WAVE_VECTOR_KIND

    rule = _rule(c1, Driven([pc.C1_FREQUENCY], wave_vector=pc.C1_K))
    assert rule.unsupported_input(WAVE_VECTOR_KIND) is None
    rule.comm = object()  # a stub: only whether there are ranks is read
    assert rule.unsupported_input(WAVE_VECTOR_KIND) == (
        "gradients with respect to the Bloch wave vector are not verified under "
        "MPI ranks in this version: the entry-wise derivative of the periodic "
        "expansion needs the Bloch phase template, which ranks do not build; "
        "wrap problem.wave_vector in jax.lax.stop_gradient"
    )


def test_the_wave_vector_differentiates_with_floquet_ports(f1):
    # the Floquet orders' terms are verified against differences in
    # tests/unit/test_floquet_gradients.py: no refusal stands here
    from gfem._engine.sensitivity import WAVE_VECTOR_KIND

    k = _incidence(f1, pc.F1_THETA, 0.0)
    assert (
        _rule(f1, Driven([F0], wave_vector=k)).unsupported_input(WAVE_VECTOR_KIND)
        is None
    )

    def objective(v):
        problem = Driven([F0], wave_vector=v)
        return _weighted(gfem.solve(f1, problem, options=OPTS).s.values[..., :2, :2])

    grad = jax.grad(objective)(jnp.asarray(k))
    assert np.isfinite(np.asarray(grad)).all()
    assert np.abs(np.asarray(grad)).max() > 0


def test_a_phase_template_that_fits_no_matrix_raises_instead_of_a_zero(c1, monkeypatch):
    from gfem._engine.driven import Expansion

    monkeypatch.setattr(Expansion, "lattice_vectors", property(lambda _: None))

    def objective(x):
        problem = Driven(
            [pc.C1_FREQUENCY], wave_vector=jnp.stack([x, 0.0 * x, 0.0 * x])
        )
        return _weighted(gfem.solve(c1, problem, options=OPTS).s.values)

    with pytest.raises(
        Exception,
        match=r"cannot be differentiated here: the periodic expansion's entries",
    ):
        jax.grad(objective)(jnp.asarray(pc.C1_K[0]))
