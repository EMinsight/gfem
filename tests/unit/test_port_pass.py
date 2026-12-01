r"""The driven port pass: its dense pullback, trace maps, gate and refusals."""

import math
import tempfile
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import scipy.constants
import scipy.sparse as sp
from anisotropy import turned
from gradient_cases import face_line, wave_line, wave_mesh

import gfem
from gfem._engine import port_pass
from gfem._engine.port_pass import FaceForms, ModeValues, RowInputs, pullback_row
from gfem._engine.wave_ports import FaceTrace

MU0 = scipy.constants.mu_0
N_T, N_FREE, WIDTH, SCALE, OMEGA = 11, 9, 3, 1e-3, 2 * math.pi * 12e9


def _forms(rng, excited, lead):
    tangential = np.arange(N_FREE) < 6
    tang_dof = rng.permutation(N_T)[:6]
    select = sp.csr_matrix((np.ones(6), (tang_dof, np.arange(6))), shape=(N_T, N_FREE))
    robin = rng.standard_normal((N_T, N_FREE)) + 1j * rng.standard_normal((N_T, N_FREE))
    robin[:, ~tangential] = 0.0
    coupling = rng.standard_normal((N_T, N_FREE)) + 1j * rng.standard_normal(
        (N_T, N_FREE)
    )
    return FaceForms(
        coupling=sp.csr_matrix(coupling + robin),
        robin=sp.csr_matrix(robin),
        select=select,
        tangential=tangential,
        scale=SCALE,
        lead=lead,
        excited=excited,
        free_t=tang_dof,
    )


def _random(rng, *shape):
    return rng.standard_normal(shape) + 1j * rng.standard_normal(shape)


def _psi(forms, modes, row):
    """The port terms' value ``Psi``, written out for the oracle."""
    tang, field, gam = forms.tangential, modes.field, modes.gamma
    a, u = row.adjoint, row.solution
    x = np.where(tang[:, None], field * gam, field)
    h = forms.coupling @ x
    e, s = forms.select @ field, forms.robin @ field
    r = h.T @ e
    pairing = -0.5j * forms.scale / (row.omega * MU0)
    path = ~np.isnan(modes.voltage)
    with np.errstate(invalid="ignore"):  # NaN voltages: the other branch
        kappa = np.where(
            path,
            modes.voltage / np.abs(modes.voltage) * np.sqrt(modes.phase.real),
            np.sqrt(pairing * np.diag(r) + 0j),
        )
    f = kappa[:, None] * np.linalg.solve(r, h.T) / forms.scale
    gam0 = gam[forms.lead]
    p = np.concatenate([h, gam0 * s], axis=1)
    n = len(gam)
    r_sym = 0.5 * (r + r.T)
    g = gam0 * (s.T @ e)
    pa, pu = p.T @ a, p.T @ u
    modal = np.sum(pa[:n] * np.linalg.solve(r_sym, pu[:n])) - np.sum(
        pa[n:] * np.linalg.solve(g, pu[n:])
    )
    robin = np.sum(a * (forms.robin @ forms.embed(u)))
    total = np.sum(row.weights * (f @ u)) - gam0 * robin - modal
    for k, col in enumerate(forms.excited):
        if col >= 0:
            total += a[:, col] @ (2 * forms.scale * h[:, k] / kappa[k])
    z = np.abs(modes.voltage) ** 2 * modes.phase / 2
    total += np.sum(row.gamma * gam)
    total += np.sum(np.where(path, row.impedance * z, 0.0))
    return total.real


def _case(seed, n_modes, excited, lead, with_path):
    rng = np.random.default_rng(seed)
    forms = _forms(rng, excited, lead)
    voltage = np.full(n_modes, complex(math.nan, math.nan))
    if with_path:
        voltage[0] = 0.3 + 0.2j
    modes = ModeValues(
        field=_random(rng, N_FREE, n_modes),
        gamma=_random(rng, n_modes) * 100,
        voltage=voltage,
        phase=np.exp(1j * rng.uniform(-0.6, 0.6, n_modes)),
    )
    row = RowInputs(
        omega=OMEGA,
        adjoint=_random(rng, N_T, WIDTH),
        solution=_random(rng, N_T, WIDTH),
        weights=_random(rng, n_modes, WIDTH),
        gamma=_random(rng, n_modes),
        impedance=_random(rng, n_modes) * with_path,
    )
    return forms, modes, row


def _derivatives(forms, modes, row, name, index):
    """The real derivatives ``(d/dx, d/dy)`` of ``Psi`` in one complex entry."""
    # The central difference errs by its truncation, h^2 |Psi'''| / 6, plus
    # the round-off of the two values of Psi over 2h. Psi reaches 1e4 here and
    # its value moves by a few ulps (1.8e-12 each) with the BLAS/LAPACK build's
    # summation order: k ulps give k * 1.8e-12 / h. At h = 1e-6 that is
    # k * 1.8e-6, past the check's abs tolerance of 1e-6 from k = 1 (one build
    # was 2.4e-6 off). At h = 5e-5 even k = 6 stays near 2e-7, a fifth of it,
    # while the truncation, which grows as h^2, stays under a tenth of the
    # check's tolerance on every entry of these cases.
    h = 5e-5
    out = []
    for step in (1.0, 1j):
        values = []
        for sign in (1, -1):
            shifted = getattr(modes, name).copy()
            shifted[index] += sign * h * step
            moved = ModeValues(**{**vars(modes), name: shifted})
            values.append(_psi(forms, moved, row))
        out.append((values[0] - values[1]) / (2 * h))
    return out


@pytest.mark.parametrize(
    ("n_modes", "excited", "lead", "with_path"),
    [(1, [0], 0, False), (2, [1, -1], 1, False), (2, [0, 2], 0, True)],
    ids=["lone", "shared", "shared-path"],
)
def test_the_pullback_of_the_port_terms_matches_finite_differences(
    n_modes, excited, lead, with_path
):
    forms, modes, row = _case(3, n_modes, excited, lead, with_path)
    bars = pullback_row(forms, modes, row)

    def check(name, bar, index):
        dx, dy = _derivatives(forms, modes, row, name, index)
        # dPsi = Re(bar d) = Re(bar) dx - Im(bar) dy
        assert bar.real == pytest.approx(dx, rel=2e-6, abs=1e-6)
        assert -bar.imag == pytest.approx(dy, rel=2e-6, abs=1e-6)

    for k in range(n_modes):
        check("gamma", bars.gamma[k], k)
    for index in ((0, 0), (5, n_modes - 1), (N_FREE - 1, 0)):
        check("field", bars.field[index], index)
    if with_path:
        check("voltage", bars.voltage[0], 0)
        check("phase", bars.phase[0], 0)
    else:
        assert not bars.voltage.any()
        assert not bars.phase.any()


def test_the_explicit_pairs_cover_the_coupling_and_the_robin_forms():
    forms, modes, row = _case(4, 2, [0, -1], 0, False)
    pairs = pullback_row(forms, modes, row).pairs
    names = [p.form for p in pairs]
    # per mode: both coupling forms on x and the Robin form on the field; the
    # Robin term of every column
    assert names.count("coupling_t") == 2 * 2 + WIDTH
    assert names.count("coupling_g") == 2
    assert not pullback_row(forms, modes, row, explicit=False).pairs


def test_a_gather_is_the_transpose_of_the_lift():
    rng = np.random.default_rng(0)
    n_dof, n_3d = 7, 12
    idx2 = np.array([0, 2, 3, 6])
    idx3 = np.array([5, 1, 8, 10])
    writers = np.ones(n_3d)
    writers[idx3[1]] = 2.0
    trace = FaceTrace(idx3, idx2, writers)
    r = _random(rng, n_dof, 3)
    v = _random(rng, n_3d, 3)
    # <lift(r), v> = <r, gather(v)> for every pair of columns
    lifted = trace.lift(r)
    gathered = trace.gather(v, n_dof)
    np.testing.assert_allclose(
        np.sum(lifted * v), np.sum(r * gathered), rtol=1e-14, atol=1e-14
    )


def _spy(monkeypatch):
    calls = []
    real = port_pass.pullback_row

    def counted(*args, **kwargs):
        calls.append(1)
        return real(*args, **kwargs)

    monkeypatch.setattr(port_pass, "pullback_row", counted)
    return calls


def _objective(model, problem, region):
    def objective(p):
        design = gfem.MaterialField(eps_r=p)
        moved = model.with_material(region, design)
        moved = moved.replace(mesh=jax.lax.stop_gradient(moved.mesh))
        result = gfem.solve(moved, problem)
        return jnp.sum(jnp.abs(result.s.values) ** 2) + jnp.sum(
            jnp.abs(result.port_modes["p1"].gamma)
        )

    return objective


@pytest.fixture(scope="module")
def line():
    return wave_line(wave_mesh(Path(tempfile.mkdtemp())), "lossy")


FREQUENCIES = (12e9, 24e9)


def test_a_design_away_from_the_faces_runs_no_port_pass(line, monkeypatch):
    calls = _spy(monkeypatch)
    problem = gfem.Driven(frequency=FREQUENCIES)
    core = jnp.full(len(line.mesh.elements("core")), 3.0)
    objective = _objective(line, problem, "core")
    grad = jax.grad(objective)(core)
    assert np.abs(np.asarray(grad)).max() > 0
    assert calls == []


def test_a_design_at_a_face_runs_one_pass_per_surface_and_frequency(line, monkeypatch):
    calls = _spy(monkeypatch)
    problem = gfem.Driven(frequency=FREQUENCIES)
    lo = jnp.full(len(line.mesh.elements("lo")), 4.0)
    grad = jax.grad(_objective(line, problem, "lo"))(lo)
    assert np.abs(np.asarray(grad)).max() > 0
    assert len(calls) == 2 * len(FREQUENCIES)  # two surfaces


def test_a_thermal_property_at_a_face_runs_no_pass(line, monkeypatch):
    calls = _spy(monkeypatch)
    problem = gfem.Driven(frequency=FREQUENCIES)
    n = len(line.mesh.elements("lo"))

    def objective(p):
        field = gfem.MaterialField(
            eps_r=jnp.full(n, 4.0), thermal_conductivity=p, tan_delta=jnp.full(n, 0.05)
        )
        moved = line.with_material("lo", field)
        moved = moved.replace(mesh=jax.lax.stop_gradient(moved.mesh))
        return jnp.sum(jnp.abs(gfem.solve(moved, problem).s.values))

    grad = jax.grad(objective)(jnp.full(n, 1.0))
    assert not np.asarray(grad).any()
    assert calls == []


def test_port_mode_gradients_are_exact_zeros_away_from_the_faces(line):
    problem = gfem.Driven(frequency=FREQUENCIES)
    core = jnp.full(len(line.mesh.elements("core")), 3.0)

    def objective(p):
        moved = line.with_material("core", gfem.MaterialField(eps_r=p))
        moved = moved.replace(mesh=jax.lax.stop_gradient(moved.mesh))
        modes = gfem.solve(moved, problem).port_modes
        return jnp.sum(jnp.abs(modes["p1"].gamma)) + jnp.sum(
            jnp.real(modes["p2"].gamma)
        )

    assert not np.asarray(jax.grad(objective)(core)).any()


def test_the_residual_of_a_port_mode_is_refused_beside_a_face_design(line):
    problem = gfem.Driven(frequency=FREQUENCIES)
    lo = jnp.full(len(line.mesh.elements("lo")), 4.0)
    core = jnp.full(len(line.mesh.elements("core")), 3.0)

    def objective(p, region):
        moved = line.with_material(region, gfem.MaterialField(eps_r=p))
        moved = moved.replace(mesh=jax.lax.stop_gradient(moved.mesh))
        return jnp.sum(gfem.solve(moved, problem).port_modes["p1"].residual)

    with pytest.raises(gfem.NonDifferentiableError, match=r"'residual'.*diagnostic"):
        jax.grad(lambda p: objective(p, "lo"))(lo)
    # away from the faces the residual is a constant: an exact zero
    assert not np.asarray(jax.grad(lambda p: objective(p, "core"))(core)).any()


@pytest.mark.parametrize(
    "kwargs",
    [
        {"wave_vector": (1.0, 0.0, 0.0)},
        {"wave_vector": (1.0, 0.0, 0.0), "wave_vector_frequency": 12e9},
    ],
    ids=["bloch", "fixed-angle"],
)
def test_a_bloch_problem_no_longer_refuses_a_port_face_input(line, kwargs):
    rule = _rule(line, gfem.Driven(frequency=FREQUENCIES))
    # the static answer reads the problem's wave vector: swap in a Bloch one
    # (the model has no periodic pair, which the rule's constructor checks)
    rule.problem = gfem.Driven(frequency=FREQUENCIES, **kwargs)
    assert rule.unsupported_input(("material", "lo", "eps_r")) is None
    assert rule.unsupported_input(("material", "core", "eps_r")) is None
    assert rule.unsupported_input(("law", "lo", "eps_inf")) is None


@pytest.mark.parametrize(
    "kind",
    [("material", "lo", "eps_r"), ("law", "lo", "eps_inf"), ("nodes",)],
    ids=["face material", "law", "nodes"],
)
def test_ranks_with_a_wave_vector_refuse_a_port_face_input(line, kind):
    rule = _rule(line, gfem.Driven(frequency=FREQUENCIES))
    rule.problem = gfem.Driven(frequency=FREQUENCIES, wave_vector=(1.0, 0.0, 0.0))
    assert rule.unsupported_input(kind) is None
    rule.comm = object()  # a stand-in for the communicator of an MPI run
    reason = rule.unsupported_input(kind)
    assert reason is not None
    assert "are not verified under MPI ranks with a Bloch wave vector" in reason
    assert "jax.lax.stop_gradient" in reason
    # a design away from every wave port face is not read by a port's mode
    assert rule.unsupported_input(("material", "core", "eps_r")) is None


def _rule(model, problem):
    from gfem._engine.driven import DrivenRule

    return DrivenRule(model, problem, gfem.SolverOptions(order=2))


def test_the_driven_rule_no_longer_refuses_a_port_face_input(line):
    rule = _rule(line, gfem.Driven(frequency=FREQUENCIES))
    for kind in (("material", "lo", "eps_r"), ("material", "core", "eps_r")):
        assert rule.unsupported_input(kind) is None
    assert rule.port_design.reading(("material", "lo", "eps_r")) == ("p1", "p2")
    assert rule.port_design.reading(("material", "core", "eps_r")) == ()
    assert rule.port_design.reads({("material", "lo", "eps_r")}, ["p1"])
    assert not rule.port_design.reads({("material", "core", "eps_r")}, ["p1"])


def test_the_adaptive_sweep_no_longer_refuses_a_port_face_input(line):
    rule = _rule(
        line,
        gfem.Driven(
            frequency=(10e9, 12e9, 14e9, 16e9), sweep="adaptive", samples=(10e9, 16e9)
        ),
    )
    for kind in (("material", "lo", "eps_r"), ("material", "core", "eps_r")):
        assert rule.unsupported_input(kind) is None


def test_the_face_variants_are_wave_line_models():
    mesh = wave_mesh(Path(tempfile.mkdtemp()))
    assert face_line(mesh, "face_path").ports[0].voltage_path is not None
    absorbing = face_line(mesh, "face_absorbing").boundaries
    assert any(isinstance(b, gfem.Absorbing) for b in absorbing)


def test_a_per_axis_material_beside_an_absorbing_edge_is_refused_statically():
    # the absorbing edge's admittance has no per-axis derivative: the design of
    # a field with axes on the port face is refused before any solve, one
    # without axes (or away from the face) is not
    mesh = wave_mesh(Path(tempfile.mkdtemp()))
    model = face_line(mesh, "face_absorbing")
    n = len(mesh.elements("lo"))
    axes = turned(0, 30.0)
    field = gfem.MaterialField(eps_r=np.full((n, 3), 4.0), axes=axes)
    rule = _rule(model.with_material("lo", field), gfem.Driven(frequency=(24e9, 30e9)))
    reason = rule.unsupported_input(("material", "lo", "eps_r"))
    assert reason is not None
    assert "per-axis material" in reason
    assert "stop_gradient" in reason
    assert rule.unsupported_input(("material", "core", "eps_r")) is None
    isotropic = model.with_material("lo", gfem.MaterialField(eps_r=np.full(n, 4.0)))
    rule = _rule(isotropic, gfem.Driven(frequency=(24e9, 30e9)))
    assert rule.unsupported_input(("material", "lo", "eps_r")) is None


def test_the_voltage_functional_on_the_free_dofs_reads_the_swept_voltage():
    from gfem._sweep.port_mode import _voltage_row, _voltage_rule, path_voltage

    mesh = wave_mesh(Path(tempfile.mkdtemp()))
    model = face_line(mesh, "face_path")
    path = np.asarray(model.ports[0].voltage_path)
    frequencies = (12e9, 24e9)
    mode = gfem.solve(model, gfem.PortMode("p1", frequencies))
    field = mode.e_field
    space, basis, coords = field._space, field._basis, field._coords
    voltage = path_voltage(space, basis, coords, path, "p1")
    functional = _voltage_row(space, _voltage_rule(space.section, path, "p1"))
    for row, v in enumerate(voltage):
        stored = basis[space.free] @ coords[row]
        assert functional @ stored == pytest.approx(v, rel=1e-12)


def test_a_bloch_wave_vector_runs_the_node_pass(line):
    # the port pass reads only the traces of the solution and of its adjoint,
    # which a wave vector does not change: the face nodes are inputs under one
    rule = _rule(line, gfem.Driven(frequency=FREQUENCIES))
    system, ports = rule.system(line)
    wanted = frozenset({("nodes",)})
    free = port_pass.PortPass(rule, line, system, ports, wanted)
    assert free.wants_nodes
    assert free.active
    rule.problem = gfem.Driven(frequency=FREQUENCIES, wave_vector=(1.0, 0.0, 0.0))
    bloch = port_pass.PortPass(rule, line, system, ports, wanted)
    assert bloch.wants_nodes
    assert bloch.active


def _face_psi(port_pass_, position, row, omega):
    r"""``Psi`` of surface ``position`` at ``omega``, its stored row's traces held.

    The modes are the exact pairs of the pencil at :math:`k_0(\omega)`, from
    the row's own sample by Newton steps, normalized against the sample's
    stored coordinates as the pass does.
    """
    from gfem._engine.port_mode import FullReduction
    from gfem._engine.port_mode_adjoint import polish
    from gfem._engine.port_mode_normalization import normalize_rows
    from gfem._engine.port_rows import sample_factor
    from gfem._sweep.port_mode import _branch_gamma, _wavenumbers

    face = port_pass_.faces[position]
    space, tang = face.space, face.forms.tangential
    frequency = row.omega / (2 * math.pi)
    factor = sample_factor(space, frequency)
    a, b = space.pencil.at(_wavenumbers(space.section, omega / (2 * math.pi))[0])
    n_modes = len(face.coupling.ports)
    field = np.zeros((len(space.free), n_modes), complex)
    gamma = np.zeros(n_modes, complex)
    voltage = np.full(n_modes, complex(math.nan, math.nan))
    phase = np.ones(n_modes, complex)
    for k, c in enumerate(face.coupling.ports):
        stored = c.sweep.basis[space.free] @ c.sweep.coords[0]
        gam = c.sweep.gamma[0] * space.section.scale
        x, lam = np.where(tang, gam * stored, stored), gam**2
        # Newton converges quadratically from a pair 1e-3 off in k0: four
        # steps reach the pair to round-off
        for _ in range(4):
            lam, x = polish(a, b, lam, x, factor=factor)
        gam = _branch_gamma(lam)
        norm = normalize_rows(
            FullReduction(space),
            space.mass,
            x[None, :],
            np.array([gam]),
            np.array([omega]),
            volts=port_pass_._volts(space, c),
            reference=stored,
        )
        field[:, k], gamma[k] = norm.z[0], gam
        voltage[k], phase[k] = norm.voltage[0], norm.phase[0]
    a_tr, u_tr = row.traces[position]
    inputs = RowInputs(
        omega=omega,
        adjoint=a_tr,
        solution=u_tr,
        weights=row.weights[face.index],
        gamma=row.gamma[face.index],
        impedance=row.impedance[face.index],
    )
    return _psi(face.forms, ModeValues(field, gamma, voltage, phase), inputs)


@pytest.mark.parametrize("variant", ["lossy", "face_path"])
def test_the_frequency_term_of_the_port_pass_matches_finite_differences(variant):
    # the pass's omega-bar of one row (random traces and cotangents, no 3D
    # solve) against a fourth-order difference of Psi in omega, the pencil,
    # the pairing and the power read at k0(omega). "face_path" adds p1's
    # voltage path: the pseudo-wave's normalization and Z_PV.
    from gfem._engine.port_rows import Row
    from gfem._engine.sensitivity import FREQUENCY_KIND

    mesh = wave_mesh(Path(tempfile.mkdtemp()))
    model = (
        face_line(mesh, variant) if variant == "face_path" else wave_line(mesh, variant)
    )
    f0 = 12e9
    rule = _rule(model, gfem.Driven(frequency=(f0,)))
    system, network = rule.system(model)
    pp = port_pass.PortPass(rule, model, system, network, frozenset({FREQUENCY_KIND}))
    assert len(pp.faces) == 2
    rng = np.random.default_rng(1)
    n_ports, width = len(rule.port_names), pp.width
    traces = [
        (_random(rng, f.space.n_t, width), _random(rng, f.space.n_t, width))
        for f in pp.faces
    ]
    omega = 2 * math.pi * f0
    row = Row(
        omega,
        traces,
        _random(rng, n_ports, width),
        _random(rng, n_ports),
        _random(rng, n_ports),
    )
    pp.rows[0] = row
    for position, face in enumerate(pp.faces):
        bar = pp._face(position, face)[3][0]
        for s in (1e-3, 5e-4):
            # Psi moves on the scale of omega itself (k0 and the pairing), so
            # the truncation at a relative step s is about s^4 / 30, 3e-14 at
            # s = 1e-3. Psi (some 40) carries ulps of round-off from the
            # Newton steps and the dense solves, 1e-14 each: over h = s omega
            # that is 1e-14 / (s |omega bar|) relative, near 1e-12 at
            # |omega bar| ~ 40 (measured 1e-13-4e-12 at both steps). The
            # gate of 1e-6 leaves six orders over both.
            h = s * omega
            values = [
                _face_psi(pp, position, row, omega + j * h) for j in (-2, -1, 1, 2)
            ]
            fd = (values[0] - 8 * values[1] + 8 * values[2] - values[3]) / (12 * h)
            assert bar == pytest.approx(fd, rel=1e-6)
