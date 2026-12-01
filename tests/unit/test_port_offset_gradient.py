r"""The derivative of a port's reference-plane offset, a factor of the result build.

A wave or Floquet port's de-embedding distance $\ell_k$ moves its reference
plane after the solve: S is multiplied on row $k$ and on column $k$ by
$e^{\gamma_k \ell_k}$ (and a Floquet order that is cut off reads 0). The solve
itself does not depend on $\ell_k$, so the derivative is the factor's alone:

.. math::

    \frac{\partial S_{ij}}{\partial \ell_k}
        = \gamma_k S_{ij} (\delta_{ik} + \delta_{jk}),

the two terms adding on the diagonal entry of the port (its S is shifted
twice). It needs no adjoint solve.

Closed form. Both sides of the identity come from one solve (the Jacobian of
S by reverse mode, row by row, and the S and $\gamma$ that the same call
returns), so the only difference is the rounding of the product
$\gamma_k S_{ij}$ and of the factor (about $10^{-16}$ relative to the
largest entry). The gate is $10^{-12}$ of the largest entry of the closed
form, a factor $10^4$ above that.
"""

import dataclasses

import jax
import jax.numpy as jnp
import numpy as np
import periodic_cases as pc
import pytest
import scipy.constants
from cascade_cases import (
    X_A,
    X_B,
    polarity_points,
    solve_step,
    step_meshes,
    step_models,
)
from gradient_cases import WAVE_OFFSETS, WAVE_PORTS, wave_line, wave_mesh

import gfem
from gfem import diffraction as dif

#: The closed form's gate, relative to its largest entry (see the module docstring).
CLOSED_FORM = 1e-12
FREQUENCIES = (20e9, 25e9)
OPTIONS = gfem.SolverOptions(order=2, linear_solver="direct")
ADAPTIVE = gfem.SolverOptions(order=2, linear_solver="direct", adaptive_tolerance=1e-4)
#: Reference planes (m) of the lossless line: nonzero, so the factor is not trivial.
LOSSLESS_PLANES = (0.2e-3, 0.1e-3)


# --- the closed form ----------------------------------------------------------


def driven(result, names):
    """``(S, {port: gamma})`` of a driven result at the planes of ``names``."""
    gammas = {n: result._plane_gamma(n) for n in names}
    return result.s, gammas


def jacobian(solve, planes, groups):
    r"""The Jacobian of Re and Im S by the planes, and the closed form it equals.

    ``solve(l)`` returns ``(s, gammas)`` for the vector of distances ``l``;
    ``groups[k]`` holds the ports that distance ``k`` moves (one port, or
    several that share a design value). Returns ``(jac, expected, gammas)``,
    both ``(2 n_f n_rows n_cols, len(groups))``, Re rows first.
    """
    seen = {}

    def f(l):
        s, gammas = solve(l)
        seen["ports"], seen["excited"] = s.ports, s.excited
        values = s.values
        stacked = jnp.concatenate([values.real.ravel(), values.imag.ravel()])
        return stacked, (values, gammas)

    out, pull, (values, gammas) = jax.vjp(f, jnp.asarray(planes), has_aux=True)
    rows = [np.asarray(pull(jnp.asarray(e))[0]) for e in np.eye(out.size)]
    jac = np.stack(rows)
    values = np.asarray(values)
    ports, excited = seen["ports"], seen["excited"]
    d = np.zeros((*values.shape, len(groups)), complex)
    for k, group in enumerate(groups):
        for name in group:
            g = np.asarray(gammas[name])[:, None, None]
            row = ports.index(name)
            d[:, row, :, k] += g[:, 0] * values[:, row, :]
            if name in excited:
                col = excited.index(name)
                d[:, :, col, k] += g[:, :, 0] * values[:, :, col]
    n = len(groups)
    expected = np.concatenate([d.real.reshape(-1, n), d.imag.reshape(-1, n)])
    return jac, expected, {n: np.asarray(g) for n, g in gammas.items()}


def assert_closed_form(jac, expected):
    assert np.isfinite(jac).all()
    scale = np.abs(expected).max()
    assert scale > 0
    assert np.abs(jac - expected).max() <= CLOSED_FORM * scale


@pytest.fixture(scope="module")
def wave(tmp_path_factory):
    return wave_mesh(tmp_path_factory.mktemp("wave"))


def wave_solver(mesh, case, problem, options=OPTIONS):
    def solve(l):
        model = wave_line(mesh, case).replace(
            ports=[
                gfem.WavePort("p1", "port1", offset=l[0]),
                gfem.WavePort("p2", "port2", offset=l[1]),
            ]
        )
        return driven(gfem.solve(model, problem, options=options), ("p1", "p2"))

    return solve


PLANES = {"lossless": LOSSLESS_PLANES, "lossy": WAVE_OFFSETS["lossy"]}


@pytest.mark.parametrize("case", ["lossless", "lossy"])
def test_3d_uniform_sweep_is_the_closed_form(wave, case):
    solve = wave_solver(wave, case, gfem.Driven(FREQUENCIES))
    jac, expected, gammas = jacobian(solve, PLANES[case], [("p1",), ("p2",)])
    assert_closed_form(jac, expected)
    # the lossy line's gamma has a real part (the factor also scales the modulus)
    assert (np.abs(gammas["p1"].real) > 1.0).all() == (case == "lossy")


def test_one_excited_port_shifts_its_column_only(wave):
    solve = wave_solver(wave, "lossy", gfem.Driven(FREQUENCIES, excite="p2"))
    jac, expected, _ = jacobian(solve, PLANES["lossy"], [("p1",), ("p2",)])
    assert_closed_form(jac, expected)


def test_adaptive_sweep_with_frozen_samples_is_the_closed_form(wave):
    grid = np.linspace(20e9, 25e9, 5)
    first = gfem.solve(
        wave_line(wave, "lossy"), gfem.Driven(grid, sweep="adaptive"), options=ADAPTIVE
    )
    problem = gfem.Driven(
        grid, sweep="adaptive", samples=first.sweep.sampled_frequencies
    )
    solve = wave_solver(wave, "lossy", problem, ADAPTIVE)
    jac, expected, _ = jacobian(solve, PLANES["lossy"], [("p1",), ("p2",)])
    assert_closed_form(jac, expected)


def test_2d_line_ports_are_the_closed_form():
    from pathlib import Path

    data = Path(__file__).parents[2] / "docs" / "tutorials" / "data"
    mesh = gfem.Mesh.from_gmsh(data / "line2d.msh", length_unit="mm")
    problem = gfem.Driven(5e9, polarization="Ez")

    def solve(l):
        model = gfem.Model(
            mesh,
            materials={"feed": gfem.Material(), "design": gfem.Material(eps_r=2.0)},
            ports=(
                gfem.WavePort("p1", "port1", offset=l[0]),
                gfem.WavePort("p2", "port2", offset=l[1]),
            ),
        )
        return driven(gfem.solve(model, problem, options=OPTIONS), ("p1", "p2"))

    jac, expected, _ = jacobian(solve, (1.5e-3, 0.5e-3), [("p1",), ("p2",)])
    assert_closed_form(jac, expected)


# --- Floquet ports --------------------------------------------------------------

#: A propagating and a cut-off order: the (-1, 0) orders of the air side are cut
#: off at 0.8 f0 and propagate at f0.
FLOQUET_ORDERS = ((0, 0), (-1, 0))


@pytest.fixture(scope="module")
def f2(tmp_path_factory):
    return pc.f2_mesh(tmp_path_factory.mktemp("f2"))


def test_floquet_orders_are_the_closed_form_and_a_cut_off_order_reads_zero(f2):
    ports = pc.f2_ports(FLOQUET_ORDERS)
    names = tuple(p.name for p in ports)
    problem = gfem.Driven(pc.FLOQUET_FREQUENCIES, excite=("R0,0_TE", "R0,0_TM"))

    def solve(l):
        moved = [dataclasses.replace(p, offset=l[k]) for k, p in enumerate(ports)]
        model = pc.f2(f2, ports=moved)
        return driven(gfem.solve(model, problem, options=OPTIONS), names)

    planes = np.linspace(0.05e-6, 0.2e-6, len(names))
    jac, expected, gammas = jacobian(solve, planes, [(n,) for n in names])
    assert_closed_form(jac, expected)
    # the cut-off order's gamma is masked, at the cut-off frequency only
    assert gammas["R-1,0_TE"][0] != 0
    assert gammas["R-1,0_TE"][1] == 0
    n_rows = len(names)
    n_cols = 2
    shape = (len(pc.FLOQUET_FREQUENCIES), n_rows, n_cols, len(names))
    derivative = jac.reshape(2, *shape)
    cut = names.index("R-1,0_TE")
    assert not derivative[:, 1, cut, :, cut].any()  # no NaN either: exact zeros
    assert np.abs(derivative[:, 0, cut, :, cut]).max() > 0


def test_floquet_ports_with_one_traced_gap_differentiate(f2):
    base = pc.f2(f2)
    excite = ("z_max (0, 0) TE", "z_max (0, 0) TM")

    def ports_at(gap):
        return [
            *dif.floquet_ports(base, "z_max", pc.FLOQUET_FREQUENCIES, offset=gap),
            *dif.floquet_ports(base, "z_min", pc.FLOQUET_FREQUENCIES, offset=gap),
        ]

    names = tuple(p.name for p in ports_at(0.0))
    problem = gfem.Driven(pc.FLOQUET_FREQUENCIES, excite=excite)

    def solve(l):
        model = base.replace(ports=ports_at(l[0]))
        return driven(gfem.solve(model, problem, options=OPTIONS), names)

    jac, expected, _ = jacobian(solve, (0.1e-6,), [names])
    assert_closed_form(jac, expected)


# --- a cascade's exposed ports --------------------------------------------------

STEP_MODES = 6
SECTION = 0.5e-6  # m, as in the gauge tests


def test_a_cascade_exposed_port_is_the_closed_form(tmp_path):
    meshes = step_meshes(tmp_path)
    ranks = range(1, STEP_MODES + 1)
    up = polarity_points(X_A, ranks)
    down = {m: (pt, "+z") for m, (pt, _) in polarity_points(X_B, ranks).items()}

    def moved(model, name, distance):
        return model.replace(
            ports=[
                dataclasses.replace(p, offset=distance) if p.name == name else p
                for p in model.ports
            ]
        )

    def solve(l):
        a, b = step_models(meshes, n=STEP_MODES, polarity=(up, down))
        first, second = solve_step((moved(a, "in", l[0]), moved(b, "out", l[1])))
        result = gfem.cascade([first, second], {"s": SECTION})
        gammas = {
            "in": first._plane_gamma("in"),
            "out": second._plane_gamma("out"),
        }
        return result.s, gammas

    jac, expected, _ = jacobian(solve, (0.1e-6, 0.2e-6), [("in",), ("out",)])
    assert_closed_form(jac, expected)


# --- the same gradient through a solve with the offset and through with_offsets --

#: The relative gap of the two gradients (two solves): $\max(10^{-13}, 10\times$
#: the thread spread $3.2\times10^{-15})$, measured in the docstring below.
SHIFT_GATE = 1e-13


def functional(values):
    """A real functional of every S entry, S ``(n_f, 2, 2)``."""
    weights = jnp.array([[1.0, 0.5], [2.0, -1.0]])
    return (
        jnp.sum(weights * jnp.abs(values) ** 2)
        + jnp.real((0.3 - 0.7j) * values[:, 1, 0]).sum()
    )


def _zero_planes(model):
    return model.replace(ports=[gfem.WavePort(p.name, p.surface) for p in model.ports])


def test_the_gradient_through_a_port_offset_is_the_one_through_with_offsets(wave):
    r"""Two solves, one at the planes and one at 0 shifted: gradients agree.

    The two gradients come from different solves (the first with the offsets
    de-embedded on the host, the second shifted by the traced factor on the
    zero-offset result), so they differ by the solves' rounding. Measured
    over 1, 2, 4 and 8 threads (one script, the lossy `wave_line` at both
    planes, order 2, direct solver), the gradient of either route moves by a
    relative $3.2\times10^{-15}$ at most (port 1: $-830.55003647029\ldots$
    from $\ldots2988$ to $\ldots3014$ over the thread counts, a change of
    $2.6\times10^{-12}$; port 2: $2.4\times10^{-12}$), so the gate is
    $\max(10^{-13}, 10 \times \mathrm{spread}) = 10^{-13}$. Within one thread
    count the two routes differ by $8\times10^{-16}$ at most.
    """
    model = wave_line(wave, "lossy")
    zero = gfem.solve(_zero_planes(model), gfem.Driven(FREQUENCIES), options=OPTIONS)
    l0 = jnp.asarray(WAVE_OFFSETS["lossy"])

    def direct(l):
        built = model.replace(
            ports=[
                gfem.WavePort("p1", "port1", offset=l[0]),
                gfem.WavePort("p2", "port2", offset=l[1]),
            ]
        )
        return functional(
            gfem.solve(built, gfem.Driven(FREQUENCIES), options=OPTIONS).s.values
        )

    def shifted(l):
        moved = zero.with_offsets({"p1": l[0], "p2": l[1]})
        return functional(moved.s.values)

    g_direct, g_shifted = jax.grad(direct)(l0), jax.grad(shifted)(l0)
    scale = np.abs(np.asarray(g_direct)).max()
    assert scale > 0
    assert np.abs(np.asarray(g_direct - g_shifted)).max() <= SHIFT_GATE * scale


# --- offsets closer than a repr's digits each de-embed at their own plane ----------

#: The second planes' relative move: below the 8 digits of a NumPy repr, so a
#: key on the ports' repr would not tell the two models apart.
NUDGE = 4e-9
#: Both solves share the couplings (bit-identical $\gamma$), but two solves of
#: one model in a row differ: measured on this line (one thread, order 2,
#: direct solver), the de-embedded S of two calls at the same planes moves by
#: $3.3\times10^{-14}$ relative to the largest entry, and at the two planes
#: here by $6.9\times10^{-14}$ after the factor is taken out. The gate
#: $10^{-11}$ is 150 times that spread and still 137 times below the signal,
#: the factor's own $|\gamma\delta| \approx 1.37\times10^{-9}$ (asserted
#: below at 50 times the gate).
NUDGE_GATE = 1e-11


def test_offsets_closer_than_a_repr_each_de_embed_at_their_own_plane(wave):
    r"""Under `jax.jit` the host reads 0-d arrays, whose repr keeps 8 digits.

    Two solves in a row at planes $\ell$ and $\ell' = \ell(1 + 4\times10^{-9})$
    give $S_{ij}(\ell') = S_{ij}(\ell)\,d_i d_j$ with
    $d_k = e^{\gamma_k(\ell'_k - \ell_k)}$, every port excited.
    """
    model = wave_line(wave, "lossy")

    @jax.jit
    def solve(l):
        built = model.replace(
            ports=[
                gfem.WavePort("p1", "port1", offset=l[0]),
                gfem.WavePort("p2", "port2", offset=l[1]),
            ]
        )
        s, gammas = driven(
            gfem.solve(built, gfem.Driven(FREQUENCIES), options=OPTIONS),
            ("p1", "p2"),
        )
        return s.values, jnp.stack([gammas["p1"], gammas["p2"]], axis=1)

    planes = np.asarray(WAVE_OFFSETS["lossy"])
    nudged = planes * (1 + NUDGE)
    s, gammas = (np.asarray(a) for a in solve(jnp.asarray(planes)))
    moved = np.asarray(solve(jnp.asarray(nudged))[0])
    d = np.exp(gammas * (nudged - planes))  # (n_f, port)
    expected = s * d[:, :, None] * d[:, None, :]
    scale = np.abs(expected).max()
    assert np.abs(expected - s).max() > 50 * NUDGE_GATE * scale
    assert np.abs(moved - expected).max() <= NUDGE_GATE * scale


# --- heating: the two plane shifts cancel -------------------------------------------

#: A drive fed at a plane moved by $\ell$ reaches the port surface as
#: $e^{-\gamma \ell}$ of the wave there, and the result's S is read at that
#: plane: on a lossless port ($\gamma$ imaginary) the two shifts are phases of
#: modulus 1 and the dissipated power does not depend on the plane. What is
#: left of the derivative is the rounding of $\mathrm{Re}\,\gamma$ (zero for
#: the analytic mode of a lossless feed, below $2^{-52}|\gamma|$ otherwise):
#: the gate is $10^{-12}|\gamma||Q|$.
HEATING_GATE = 1e-12


def _heated_line(mesh, planes):
    return (
        wave_line(mesh, "lossless")
        .with_material("core", gfem.Material(eps_r=3.0, tan_delta=0.05))
        .replace(
            ports=[
                gfem.WavePort("p1", "port1", offset=planes[0]),
                gfem.WavePort("p2", "port2", offset=planes[1]),
            ]
        )
    )


def test_the_heat_of_a_drive_does_not_depend_on_the_reference_plane(wave):
    from gfem.thermal import _tet_volumes, _triangle_areas

    frequency = FREQUENCIES[0]
    problem = gfem.Driven(frequency, keep_fields=True)

    def heat(planes, drive=None):
        model = _heated_line(wave, planes)
        result = gfem.solve(model, problem, options=OPTIONS)
        source = gfem.electromagnetic_heating(
            result,
            model=model,
            frequency=frequency,
            incident_power=drive or {"p1": 1e-3},
        )
        mesh = model.mesh
        return jnp.sum(source._density_on(mesh) * _tet_volumes(mesh)) + jnp.sum(
            source._face_density_on(mesh) * _triangle_areas(mesh)
        )

    planes = jnp.asarray(LOSSLESS_PLANES)
    value, gradient = jax.value_and_grad(heat)(planes)
    result = gfem.solve(_heated_line(wave, LOSSLESS_PLANES), problem, options=OPTIONS)
    gamma = float(np.abs(np.asarray(result.port_modes["p1"].gamma)).max())
    assert float(value) > 1e-6  # the core dissipates
    assert np.abs(np.asarray(gradient)).max() <= HEATING_GATE * gamma * float(value)
    # the path is live: two coherent ports interfere, and their relative phase
    # is the planes' difference
    both = {"p1": 1e-3, "p2": 1e-3}
    mixed, slope = jax.value_and_grad(lambda x: heat(x, both))(planes)
    assert np.abs(np.asarray(slope)).max() > 1e-3 * gamma * float(mixed)


def test_the_generated_power_does_not_depend_on_the_pump_reference_plane(tmp_path):
    from second_order_cases import FREQUENCY, D, slab_mesh, slab_model

    mesh = slab_mesh(tmp_path / "cell.msh", 10)
    tensor = np.zeros((3, 6))
    tensor[0, 0] = D
    chi2 = slab_model(mesh, 2.2, chi2=False).with_material(
        "slab", gfem.MaterialField(eps_r=2.2**2, second_order_nonlinear_tensor=tensor)
    )
    plain = slab_model(mesh, 2.2, chi2=False)

    def generated_power(plane):
        ports = [
            dataclasses.replace(p, offset=plane) if p.name == "z_min TM" else p
            for p in plain.ports
        ]
        pump = gfem.solve(
            plain.replace(ports=ports),
            gfem.Driven([FREQUENCY], excite="z_min TM", keep_fields=True),
            options=OPTIONS,
        )
        source = gfem.second_order_polarization(
            chi2, gfem.Pump(pump, FREQUENCY, incident_power=1.0)
        )
        generated = gfem.solve(
            plain,
            gfem.Driven(source.frequency, excite=(), sources=source),
            options=OPTIONS,
        )
        wave = generated.port_wave("z_max TM", source.name)[0]
        return jnp.stack([jnp.abs(wave) ** 2, jnp.angle(wave)])

    plane = 0.1e-6
    value, pull = jax.vjp(generated_power, plane)
    power_slope = float(pull(jnp.asarray([1.0, 0.0]))[0])
    phase_slope = float(pull(jnp.asarray([0.0, 1.0]))[0])
    gamma = 2.2 * 2 * np.pi * FREQUENCY / scipy.constants.c
    assert float(value[0]) > 0
    assert abs(power_slope) <= HEATING_GATE * gamma * float(value[0])
    # the path is live: the generated wave is quadratic in the pump, so its
    # phase turns by 2 Im(gamma) per metre of plane. The identity is exact for
    # the exact solves; the forward and the adjoint solves of one direct
    # factorization differ by round-off times the condition number of the
    # cell's matrix (below 1e6, 1e-10 in all), the bound used for the
    # identities of the neighbouring second-order gradient tests
    assert abs(phase_slope) == pytest.approx(2 * gamma, rel=1e-9)


# --- jit over the model -----------------------------------------------------------


def test_jit_over_a_model_with_traced_offsets_equals_eager(wave):
    problem = gfem.Driven(FREQUENCIES)
    model = wave_line(wave, "lossy")

    def objective(m):
        return functional(gfem.solve(m, problem, options=OPTIONS).s.values)

    # separate solves (eager and jitted assemble separately): a factorization's
    # last-bit differences, below 1e-9 relative (measured 1e-14)
    np.testing.assert_allclose(jax.jit(objective)(model), objective(model), rtol=1e-9)

    def of_planes(l):
        return objective(
            model.replace(
                ports=[
                    gfem.WavePort("p1", "port1", offset=l[0]),
                    gfem.WavePort("p2", "port2", offset=l[1]),
                ]
            )
        )

    l0 = jnp.asarray(WAVE_OFFSETS["lossy"])
    eager = jax.grad(of_planes)(l0)
    np.testing.assert_allclose(jax.jit(jax.grad(of_planes))(l0), eager, rtol=1e-9)
    assert float(WAVE_PORTS["lossy"]["lo"].tan_delta) > 0


# --- the refused paths -------------------------------------------------------------


def test_allow_evanescent_refuses_a_traced_offset():
    with pytest.raises(gfem.NonDifferentiableError, match="offset"):
        jax.grad(
            lambda l: (
                gfem.WavePort("p", "port1", offset=l, allow_evanescent=True).offset
            )
        )(1e-3)


def test_a_joined_cascade_plane_refuses_a_traced_offset():
    from cascade_cases import evanescent, random_block, section_ports

    rng = np.random.default_rng(0)
    names = section_ports("s", 1)
    gamma = {names[0]: evanescent(1)}
    a = random_block(rng, ["a", *names], gamma=gamma)
    b = random_block(rng, [*names, "b"], gamma=gamma)

    def objective(l):
        joined = dataclasses.replace(b, offsets=((names[0], l),))
        return jnp.abs(gfem.cascade([a, joined], {"s": 1e-6}).s.values[0, 0, 0])

    with pytest.raises(gfem.NonDifferentiableError, match="offset"):
        jax.grad(objective)(1e-6)


def test_two_distinct_traced_floquet_offsets_refuse_a_coherent_output(tmp_path):
    mesh = pc.f1_mesh(tmp_path)
    cell = pc.f1(mesh)
    problem = gfem.Driven([pc.F1_FREQUENCY])

    def objective(l):
        ports = [
            dataclasses.replace(p, offset=l[0] if p.name == "R_TM" else l[1])
            for p in pc.f1_ports()
        ]
        result = gfem.solve(cell.replace(ports=ports), problem, options=OPTIONS)
        return dif.efficiencies(result, "z_max", polarization="RCP", model=cell).values

    with pytest.raises(gfem.NonDifferentiableError, match="same offset object"):
        jax.jacrev(objective)(jnp.asarray([1e-7, 2e-7]))


def test_one_shared_traced_floquet_offset_passes_the_coherent_check(tmp_path):
    mesh = pc.f1_mesh(tmp_path)
    cell = pc.f1(mesh)
    problem = gfem.Driven([pc.F1_FREQUENCY])

    def objective(gap):
        ports = [dataclasses.replace(p, offset=gap) for p in pc.f1_ports()]
        result = gfem.solve(cell.replace(ports=ports), problem, options=OPTIONS)
        eff = dif.efficiencies(result, "z_max", polarization="RCP", model=cell)
        return jnp.sum(eff.values)

    # the power of every order is a modulus squared of a factor of modulus 1
    # (propagating orders, imaginary gamma): the gap does not move it. The
    # derivative is 2 Re(gamma) |S|^2 and gamma = sqrt(k^2 - k_t^2) is
    # imaginary to its own rounding, Re(gamma) <= 2^-52 |gamma| and
    # |gamma| <= k0, so the gate is 1e-12 k0 |value|, four decades above it
    k0 = 2 * np.pi * pc.F1_FREQUENCY / scipy.constants.c
    value, gradient = jax.value_and_grad(objective)(1e-7)
    assert np.isfinite(gradient)
    assert abs(gradient) <= 1e-12 * k0 * abs(value)


def test_the_effective_medium_refuses_a_traced_offset(tmp_path):
    mesh = pc.f1_mesh(tmp_path)
    cell = pc.f1(mesh, eps_sub=1.0)
    problem = gfem.Driven([pc.F1_FREQUENCY])

    def objective(gap):
        ports = [dataclasses.replace(p, offset=gap) for p in pc.f1_ports()]
        result = gfem.solve(cell.replace(ports=ports), problem, options=OPTIONS)
        em = dif.effective_medium(result, "z_max", "z_min", model=cell)
        return jnp.abs(em.permittivity).sum()

    with pytest.raises(gfem.NonDifferentiableError, match="offsets"):
        jax.grad(objective)(1e-7)


def test_a_cell_response_refuses_a_traced_offset(f2):
    def objective(gap):
        def make_cell(_p, _dp):
            model = pc.f2(f2)
            return model.replace(
                ports=[dataclasses.replace(q, offset=gap) for q in model.ports]
            )

        response = dif.cell_response(
            make_cell, [0.2, 0.3], frequency=[pc.F1_FREQUENCY], excite=("R0,0_TE",)
        )
        return jnp.abs(response.values).sum()

    with pytest.raises(gfem.NonDifferentiableError, match="traced"):
        jax.grad(objective)(1e-7)


def test_a_traced_offset_in_a_stored_response_is_refused():
    import importlib.util
    from pathlib import Path

    spec = importlib.util.spec_from_file_location(
        "cell_response_cases", Path(__file__).with_name("test_cell_response.py")
    )
    cases = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cases)
    _response = cases._response

    with pytest.raises(gfem.NonDifferentiableError, match="offsets"):
        jax.grad(lambda gap: jnp.abs(_response(offsets={"sub TM": gap}).values).sum())(
            3e-7
        )


def test_kerr_refuses_a_traced_offset():
    from pathlib import Path

    data = Path(__file__).parents[2] / "docs" / "tutorials" / "data"
    mesh = gfem.Mesh.from_gmsh(data / "line2d.msh", length_unit="mm")

    def objective(gap):
        model = gfem.Model(
            mesh,
            materials={
                "feed": gfem.Material(eps_r=1.0),
                "design": gfem.Material(eps_r=10.0, nonlinear_index=6e-3),
            },
            ports=(
                gfem.WavePort("p1", "port1", offset=gap),
                gfem.WavePort("p2", "port2"),
            ),
        )
        problem = gfem.KerrDriven(
            5e9, incident_power=[0.01], excite="p1", polarization="Ez"
        )
        return gfem.solve(model, problem, options=OPTIONS).s.values.sum().real

    with pytest.raises(gfem.NonDifferentiableError, match="traced offset"):
        jax.grad(objective)(1e-3)


def test_the_error_estimate_refuses_a_traced_offset(tmp_path):
    import refinement_cases as rc

    step = rc.step_model(tmp_path, 2)
    estimator = gfem.QuantityEstimator(s=("p2", "p1"))

    def objective(gap):
        model = gfem.Model(
            step.mesh,
            materials=step.materials,
            boundaries=step.boundaries,
            ports=[
                gfem.WavePort("p1", "port1", offset=gap),
                gfem.WavePort("p2", "port2"),
            ],
        )
        result = gfem.solve(
            model, gfem.Driven([3e9], keep_fields=True), options=OPTIONS
        )
        return gfem.error_estimate(result, estimator, model=model).value

    with pytest.raises(gfem.NonDifferentiableError, match="error_estimate cannot run"):
        jax.grad(objective)(1e-3)
