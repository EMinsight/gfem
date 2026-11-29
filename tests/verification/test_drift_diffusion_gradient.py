r"""Gradients through the converged drift-diffusion state, against differences.

`jax.grad` of a readout of a `gfem.DriftDiffusionResult` (a terminal charge or
current) and of a `gfem.plasma_dispersion_shift` of its carriers runs through
`gfem.solve` like every other rule: the doping, the bias, the material rows and
the mobility law reach the converged states through the implicit-function
theorem (one adjoint solve per bias point on the kept Jacobian factors).

The strip is the one-dimensional junction of `test_drift_diffusion.py`: one
element across, 1e17 / 1e17 cm^-3, 10 nm cells over the depletion region of
-2 V. Its terminal charge and current are checked against central differences;
the rib is the plasma-dispersion recipe's section with a Gaussian donor implant.

Differences are central, fourth order (`tests/finite_differences.py`) along the
one input, written as the factor $x$ of its nominal value, so a relative step
$h$ is the step of $x$ at $x = 1$ (the bias is its own variable, in V). A
readout's relative noise $\varepsilon_f$ (the converged state's rounding, as
the readout reads it) enters the difference as $\approx 1.5\,\varepsilon_f f / h$;
the truncation is $h^4 f^{(5)}/30$. Measured on this strip (rms of a quadratic
fit of nine solves 1e-6 apart): the Newton solve stops within one ulp of its
state (two more Newton steps move it by $3\times10^{-15}\,V_T$), so
$\varepsilon_f$ is $3\times10^{-14}$ for the charge at -2 V and
$2\times10^{-14}$ for the reverse current. The forward current alone reads
more, $2\times10^{-9}$ when the bias or the acceptor density moves: its
junction cut reads the hole flux $p\,B\,(e^{\Delta\varphi_p} - 1)$ across a
10 nm cell, where $\Delta\varphi_p \approx 10^{-6}$ (in $V_T$) against
$\varphi_p \approx 19$ (the anode's $V/V_T$), whose ulp $3.6\times10^{-15}$
is $4\times10^{-9}$ of the difference (a random two-ulp change of the state
moves the current by $1.4\times10^{-8}$). An input that leaves the hole
branch where it is, such as the electron mobility, does not move that
rounding and reads $3\times10^{-15}$. Each step below keeps both terms below a
tenth of the gate.
"""

import dataclasses

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import semiconductor_cases as cases
from finite_differences import RTOL, assert_gradient_matches, derivative

import gfem
from gfem._engine import cache
from gfem._engine import drift_diffusion as dd

DENSITY = 1e23  # 1e17 cm^-3 in m^-3
SILICON = gfem.materials.silicon_static(lifetimes=(1e-6, 1e-6))
ANODE = 0

# The depletion region of -2 V is 0.18 um per side at 1e17 / 1e17: 10 nm cells
# over +-0.3 um (the Debye length is 12.9 nm), 1 nm high so that the Debye check
# sees the cells' width, growing by 1.3 to 100 nm in the neutral regions.
HEIGHT = 0.001


@pytest.fixture(scope="module")
def strip(tmp_path_factory):
    outer = cases.graded([-0.3, 0.3], fine=0.01, coarse=0.1, ratio=1.3, lo=-1.0, hi=1.0)
    inner = np.linspace(-0.3, 0.3, 61)
    nodes = np.union1d(outer[(outer < -0.3) | (outer > 0.3)], inner)
    path = tmp_path_factory.mktemp("grad") / "strip.msh"
    cases.write_strip(path, nodes, [("p", -1, 0), ("n", 0, 1)], width=HEIGHT)
    return gfem.Mesh.from_gmsh_cross_section(str(path), "um")


def _model(strip, *, tau_n=None, mu_max_n=None, eps_r=None, extra=None):
    """Silicon in both regions; the given rows are traced `MaterialField` values.

    A `Material` is a constant, so a row `jax.grad` reaches goes through a
    `MaterialField` on the region, which carries every row the solve reads
    (``extra`` adds rows the solve does not read).
    """
    silicon = SILICON
    rows = {
        name: getattr(silicon, name)
        for name in (
            "eps_r",
            "intrinsic_carrier_density",
            "electron_lifetime",
            "hole_lifetime",
            "trap_level",
            "electron_auger_coefficient",
            "hole_auger_coefficient",
            "mobility",
        )
    }
    if tau_n is not None:
        rows["electron_lifetime"] = tau_n
    if eps_r is not None:
        rows["eps_r"] = eps_r
    if mu_max_n is not None:
        rows["mobility"] = dataclasses.replace(
            silicon.mobility, mu_max=(mu_max_n, silicon.mobility.mu_max[1])
        )
    model = gfem.Model(
        strip,
        materials={"p": silicon, "n": silicon},
        boundaries=[gfem.Ohmic("anode"), gfem.Ohmic("cathode")],
    )
    if any(v is not None for v in (tau_n, eps_r, mu_max_n)) or extra:
        for region in ("p", "n"):
            model = model.with_material(
                region, gfem.MaterialField(**rows, **(extra or {}))
            )
    return model


def _result(strip, bias, *, na=DENSITY, nd=DENSITY, **material):
    doping = [
        gfem.Doping.uniform("p", dopant="acceptor", density=na),
        gfem.Doping.uniform("n", dopant="donor", density=nd),
    ]
    problem = gfem.DriftDiffusion(doping, bias={"anode": bias})
    return gfem.solve(_model(strip, **material), problem)


#: The inputs, each as the factor ``x`` of its nominal value (so ``x = 1`` and a
#: step relative to the input is the step of ``x``), by name.
SCALES = {
    "na": ("na", DENSITY),
    "nd": ("nd", DENSITY),
    "tau_n": ("tau_n", SILICON.electron_lifetime),
    "mu_max_n": ("mu_max_n", SILICON.mobility.mu_max[0]),
    "eps_r": ("eps_r", SILICON.eps_r),
}


def _objective(strip, name, readout, bias):
    """``readout(result)`` as a function of the one input ``name``.

    ``bias`` is the bias table; for the input ``"bias"`` it is the voltage itself
    (one anode point).
    """

    def objective(x):
        if name == "bias":
            return readout(_result(strip, [x]))
        key, scale = SCALES[name]
        return readout(_result(strip, bias, **{key: x * scale}))

    return objective


#: The inputs, each as the factor ``x`` of its nominal value.
SCALES = {
    "na": ("na", DENSITY),
    "nd": ("nd", DENSITY),
    "tau_n": ("tau_n", SILICON.electron_lifetime),
    "mu_max_n": ("mu_max_n", SILICON.mobility.mu_max[0]),
    "eps_r": ("eps_r", SILICON.eps_r),
}


def _objective(strip, name, readout, bias):
    """``readout(result)`` as a function of the one input ``name``.

    ``bias`` is the bias table; for the input ``"bias"`` the input is the one
    anode voltage itself.
    """

    def objective(x):
        if name == "bias":
            return readout(_result(strip, [x]))
        key, scale = SCALES[name]
        return readout(_result(strip, bias, **{key: x * scale}))

    return objective


def charge(result):
    return result.charge[0, ANODE]


def current(result):
    return result.current[0, ANODE]


@pytest.fixture(scope="module", autouse=True)
def warm(strip):
    """Compile the host solve and the backward once, before the timed tests."""
    jax.grad(_objective(strip, "na", charge, [-2.0]))(1.0)


# --- the charge: depletion charge at -2 V --------------------------------------------


# The anode charge at -2 V is the junction's depletion charge, a smooth function
# of the doping, the bias and the permittivity: the shared gate (1e-6) holds
# with the step 1e-4 (the round-off $1.5\varepsilon_f/h$ is $5\times10^{-10}$ of the
# derivative, the truncation below $10^{-12}$; measured agreement 1e-9 or better).
@pytest.mark.parametrize("name", ["na", "nd", "bias", "eps_r"])
def test_the_anode_charge_gradient_matches_differences(strip, name):
    x0 = -2.0 if name == "bias" else 1.0
    assert_gradient_matches(
        _objective(strip, name, charge, [-2.0]),
        jnp.asarray(x0),
        [np.array(1.0)],
        step=1e-4,
    )


def _gated(objective, x0, step, *, floor=1e-6):
    """The gradient against the difference, within the current-style gate.

    $|g_\\mathrm{IFT} - g_\\mathrm{FD}| \\le 10^{-5}|g_\\mathrm{IFT}| +
    10^{-6}|f|/|\\theta|$ with $\\theta$ the input's own scale (1 for the factor
    $x$, 1 V for the bias): the floor is what a readout's round-off hides.
    """
    g = float(jax.grad(objective)(jnp.asarray(x0)))
    f = float(objective(x0))
    fd = derivative(objective, x0, 1.0, step)
    assert abs(g - fd) <= 1e-5 * abs(g) + floor * abs(f), (g, fd, f)
    return g, f


# At -2 V the anode charge does not depend on the lifetime or the mobility: the
# junction is empty of carriers (log-derivative about 3e-14, round-off of the
# solve). The gradient and the difference both sit under the floor
# $10^{-6}|f|$: the round-off $1.5\varepsilon_f f/h$ is $5\times10^{-10}|f|$ at 1e-4.
@pytest.mark.parametrize("name", ["tau_n", "mu_max_n"])
def test_the_anode_charge_does_not_read_the_lifetime_or_the_mobility(strip, name):
    g, f = _gated(_objective(strip, name, charge, [-2.0]), 1.0, 1e-4)
    assert abs(g) <= 1e-6 * abs(f)


# --- the currents ---------------------------------------------------------------------


# Forward current at 0.5 V, against the gate $10^{-5}|g| + 10^{-6}|f|$:
# - the bias: $d\log f/dV = 38$ makes the gate $3.9\times10^{-4} f$ per V, the
#   round-off $1.5\varepsilon_f f/h$ at 1e-4 V is $3\times10^{-5} f$ (0.08 of it),
#   the truncation $(h/V_T)^4 f/30$ is $10^{-11} f$; measured 0.06 of the gate;
# - the acceptor density: $|d\log f/d\log N_A| = 0.93$ makes the gate
#   $1.0\times10^{-5} f$, and $\varepsilon_f = 2.7\times10^{-9}$ puts the round-off at
#   $4\times10^{-9}/h$ of $f$: 0.04 of the gate at $h = 10^{-2}$ (measured 0.014),
#   5 at $10^{-4}$, so this step stays at 1e-2, where the truncation measures
#   $1.6\times10^{-7}$ of $g$;
# - the electron mobility: $\varepsilon_f = 3\times10^{-15}$ (see the module
#   docstring), so the round-off is $5\times10^{-11}$ of $f$ at 1e-4; measured
#   agreement $1.3\times10^{-10}$ of $g$.
# The lifetime is not checked here: $|d\log f/d\log\tau_n| = 10^{-3}$ is under
# the 1e-2 below which the gate's floor, not the gradient, bounds the check.
@pytest.mark.parametrize(
    ("name", "x0", "step"),
    [("bias", 0.5, 1e-4), ("na", 1.0, 1e-2), ("mu_max_n", 1.0, 1e-4)],
)
def test_the_forward_current_gradient_matches_differences(strip, name, x0, step):
    objective = _objective(strip, name, current, [0.5])
    g, f = _gated(objective, x0, step)
    assert abs(g * x0 / f) >= 1e-2


# Reverse current at -2 V, a generation current of 1e-21 A: $\varepsilon_f$ is
# $2\times10^{-14}$ and $|d\log f/dx| \ge 0.2$, so the round-off at h = 1e-4 is
# $4\times10^{-10} f$ against a gate of at least $3\times10^{-6} f$; the
# truncation of the depletion width's $x^{-1/2}$ grows as $h^4$ (19 gates at
# 1e-2, so $2\times10^{-7}$ of the gate at 1e-4). Measured: $3.9\times10^{-10}$
# of $g$ for the density, $1.3\times10^{-12}$ for the lifetime.
@pytest.mark.parametrize("name", ["na", "tau_n"])
def test_the_reverse_current_gradient_matches_differences(strip, name):
    objective = _objective(strip, name, current, [-2.0])
    g, f = _gated(objective, 1.0, 1e-4)
    assert abs(g / f) >= 1e-2


# --- the metal contacts: the Schottky current and the MOS gate charge -----------------

BARRIER = 0.7
WORK_FUNCTION = 4.6
BODY = 1e23
OXIDE = 0.01  # um


def _metal_model(tmp_path_factory, name):
    """A 1e16 cm^-3 n-type Schottky strip, or a p-type MOS strip (x = 1 inputs)."""
    path = tmp_path_factory.mktemp(name) / f"{name}.msh"
    if name == "schottky":
        nodes = cases.graded([0.0], fine=0.01, coarse=0.05, ratio=1.2, lo=0.0, hi=1.5)
        cases.write_strip(path, nodes, [("n", 0, 1.5)], width=HEIGHT)
    else:
        body = np.concatenate([np.linspace(0, 0.2, 21), np.geomspace(0.25, 0.5, 6)])
        nodes = np.concatenate([np.linspace(-OXIDE, 0, 6)[:-1], body])
        cases.write_strip(path, nodes, [("ox", -OXIDE, 0), ("p", 0, 0.5)], width=HEIGHT)
    return gfem.Mesh.from_gmsh_cross_section(str(path), "um")


@pytest.fixture(scope="module")
def schottky_strip(tmp_path_factory):
    mesh = _metal_model(tmp_path_factory, "schottky")
    jax.grad(lambda x: _schottky_current(mesh, x))(1.0)  # compile before timing
    return mesh


@pytest.fixture(scope="module")
def mos_strip(tmp_path_factory):
    mesh = _metal_model(tmp_path_factory, "mos")
    jax.grad(lambda x: _gate_charge(mesh, x))(1.0)  # compile before timing
    return mesh


def _schottky_current(mesh, x):
    model = gfem.Model(
        mesh,
        materials={"n": SILICON},
        boundaries=[gfem.Schottky("anode", barrier=x * BARRIER), gfem.Ohmic("cathode")],
    )
    doping = [gfem.Doping.uniform("n", dopant="donor", density=1e22)]
    result = gfem.solve(model, gfem.DriftDiffusion(doping, bias={"anode": [-0.5]}))
    return result.current[0, 0]


def _gate_charge(mesh, x):
    model = gfem.Model(
        mesh,
        materials={"ox": gfem.Material(eps_r=3.9), "p": SILICON},
        boundaries=[
            gfem.Gate("anode", work_function=x * WORK_FUNCTION),
            gfem.Ohmic("cathode"),
        ],
        excluded={"semiconductor": ["ox"]},
    )
    doping = [gfem.Doping.uniform("p", dopant="acceptor", density=BODY)]
    result = gfem.solve(model, gfem.DriftDiffusion(doping, bias={"anode": [0.5]}))
    return result.charge[0, 0]


# The reverse thermionic current at -0.5 V is $-I_s$ with $I_s \propto
# e^{-\phi_B/V_T}$: $d\log|f|/dx = -\phi_B/V_T = -27$ per unit of the factor $x$
# of the barrier, so the gate is $2.7\times10^{-4}|f|$ and at h = 1e-4 the
# truncation $(27h)^4/30$ is $2\times10^{-12}$ of $f$ and the round-off
# $1.5\varepsilon_f/h$ (with $\varepsilon_f \lesssim 10^{-13}$) $10^{-9}$ of it.
def test_the_schottky_current_gradient_matches_differences(schottky_strip):
    g, f = _gated(lambda x: _schottky_current(schottky_strip, x), 1.0, 1e-4)
    assert abs(g / f) >= 1.0


# The gate charge is $C_\mathrm{ox}$ times the gate voltage above flat band, flat
# band moving one for one with the work function: $dQ/dx = -\Phi_m C$ with $C$
# of the order of the oxide's capacitance, far above the floor
# $10^{-6}|f|$; the truncation is that of a smooth function at h = 1e-4.
def test_the_gate_charge_gradient_matches_differences(mos_strip):
    g, f = _gated(lambda x: _gate_charge(mos_strip, x), 1.0, 1e-4)
    assert abs(g / f) >= 1.0


# --- unread inputs, refusals, kept factors --------------------------------------------


@pytest.mark.parametrize("row", ["electron_affinity", "thermal_conductivity"])
def test_an_input_the_solve_does_not_read_has_an_exact_zero_gradient(strip, row):
    # an ohmic device reads no work-function offset, and no heat is solved
    def objective(x):
        model = _model(strip, extra={row: x * 4.05})
        doping = [
            gfem.Doping.uniform("p", dopant="acceptor", density=DENSITY),
            gfem.Doping.uniform("n", dopant="donor", density=DENSITY),
        ]
        result = gfem.solve(model, gfem.DriftDiffusion(doping, bias={"anode": [-1.0]}))
        return result.charge[0, ANODE] + result.current[0, ANODE]

    assert float(jax.grad(objective)(1.0)) == 0.0


def test_node_coordinates_are_refused_with_the_follow_up(strip):
    model = _model(strip)
    doping = [
        gfem.Doping.uniform("p", dopant="acceptor", density=DENSITY),
        gfem.Doping.uniform("n", dopant="donor", density=DENSITY),
    ]
    structure = jax.tree_util.tree_structure(model.mesh)

    def objective(nodes):
        moved = model.replace(mesh=jax.tree_util.tree_unflatten(structure, [nodes]))
        result = gfem.solve(moved, gfem.DriftDiffusion(doping, bias={"anode": [-1.0]}))
        return result.charge[0, ANODE]

    with pytest.raises(gfem.NonDifferentiableError, match="shape gradients"):
        jax.make_jaxpr(jax.grad(objective))(jnp.asarray(model.mesh.nodes))


def test_the_small_signal_matrices_are_not_differentiable_yet(strip):
    def objective(x):
        return _result(strip, [-1.0], na=x * DENSITY).capacitance[0, 0, 0]

    with pytest.raises(gfem.NonDifferentiableError, match="capacitance"):
        jax.make_jaxpr(jax.grad(objective))(1.0)


def test_a_zero_column_of_the_converged_jacobian_raises(strip, monkeypatch):
    # The backward factorizes the Jacobian at the converged state: a column
    # that is exactly zero there (an unknown that touches no equation) is
    # refused as the Newton solve refuses it, not factorized into a nonsense
    # adjoint.
    model = _model(strip)
    doping = [
        gfem.Doping.uniform("p", dopant="acceptor", density=DENSITY),
        gfem.Doping.uniform("n", dopant="donor", density=DENSITY),
    ]
    section = dd.section_of(model)
    resolved = dd.resolve(
        model,
        gfem.DriftDiffusion(doping, bias={"anode": [0.0]}),
        section,
        ("anode", "cathode"),
    )
    system = dd.System(section, resolved)
    solver = dd.Solver(system)
    u = np.zeros(system.n_dof)
    real = system.jacobian(u).tolil()
    free = int(np.flatnonzero(~solver.fixed)[0])
    real[:, free] = 0.0
    monkeypatch.setattr(system, "jacobian", lambda _u: real.tocsr())
    with pytest.raises(dd.DriftDiffusionConvergenceError, match="zero column"):
        dd._converged_factor(solver, u)


def test_a_plain_solve_keeps_no_factor_and_a_gradient_frees_its_factors(
    strip, monkeypatch
):
    made, freed = [], []
    real_factor, real_free = dd._converged_factor, dd._Factorization.free

    def factor(solver, u):
        handle = real_factor(solver, u)
        made.append(handle)
        return handle

    def free(self):
        freed.append(self)
        real_free(self)

    monkeypatch.setattr(dd, "_converged_factor", factor)
    monkeypatch.setattr(dd._Factorization, "free", free)
    # an earlier test's consumed entry would be freed below and miscount
    cache.ENTRIES.free_consumed()
    entries = len(cache.ENTRIES)
    _result(strip, [-1.0, -2.0])
    assert not made
    assert len(cache.ENTRIES) == entries

    def objective(x):
        return _result(strip, [-1.0, -2.0], na=x * DENSITY).charge[1, ANODE]

    jax.grad(objective)(1.0)
    cache.ENTRIES.free_consumed()
    # one factor per bias point, each freed once the pullback has consumed it
    assert len(made) == 2
    assert {id(h) for h in made} <= {id(h) for h in freed}
    assert len(cache.ENTRIES) == entries


# --- the rib: the plasma-dispersion shift in the implant ------------------------------

COARSE = {"band": 0.1e-6, "h_silicon": 0.07e-6, "h_outer": 0.4e-6}
IMPLANT = {"peak": 1e24, "depth": 0.1e-6, "straggle": 0.05e-6}


@pytest.fixture(scope="module")
def rib():
    mesh = cases.rib_mesh(0.05e-6, **COARSE)
    section = cases.rib_electrical(mesh), cases.rib_optical(mesh)
    # compile the solve and its pullback once, so each test times its own work
    jax.vjp(lambda x: _shift(section, peak=x), jnp.asarray(1.0))[1](jnp.ones(2))
    return section


def _shift(rib, **factors):
    """``(delta_n_eff, attenuation)`` at -2 V for the factors of the rib's inputs.

    Acceptors on the left of the junction, donors of density ``nd`` on the right,
    and a Gaussian donor implant (``peak``, ``depth``, ``straggle``) on the
    right, from the rib's top face.
    """
    electrical, optical = rib
    values = {**IMPLANT, "nd": cases.RIB_DOPING}
    values = {k: factors.get(k, 1.0) * v for k, v in values.items()}
    doping = [
        gfem.Doping.uniform(
            ["rib", "slab"],
            dopant="acceptor",
            density=cases.RIB_DOPING,
            window=((None, 0.0), None),
        ),
        gfem.Doping.uniform(
            ["rib", "slab"],
            dopant="donor",
            density=values["nd"],
            window=((0.0, None), None),
        ),
        gfem.Doping.implant(
            ["rib", "slab"],
            dopant="donor",
            peak=values["peak"],
            depth=values["depth"],
            straggle=values["straggle"],
            surface=0.22e-6,
            window=(0.0, None),
        ),
    ]
    result = gfem.solve(electrical, gfem.DriftDiffusion(doping, bias={"anode": [-2.0]}))
    shift = gfem.plasma_dispersion_shift(
        optical, result, port="wg", frequency=cases.FREQUENCY
    )
    return jnp.stack([shift.delta_n_eff[0], shift.attenuation[0]])


# One solve and its pullback per output: the gradient of each of the two shifts
# in an input against the central difference of the solved shifts. The doping
# enters through the carriers' densities. The step is h = 1e-4 of the factor: the
# state's relative error is at most 5e-15, so the round-off of the difference is
# 5e-15 / h = 5e-11 of the derivative, and the truncation, h^2 f'''/(6 f'), is
# measured at 2e-9; against the shared gate (1e-6) both leave a factor of 500.
@pytest.mark.filterwarnings("ignore::gfem.UnresolvedDebyeLengthWarning")
@pytest.mark.parametrize("name", ["peak", "depth", "straggle", "nd"])
def test_the_plasma_shift_gradient_matches_differences(rib, name):
    step = 1e-4
    shifts, pull = jax.vjp(lambda x: _shift(rib, **{name: x}), jnp.asarray(1.0))
    grads = [float(pull(jnp.eye(2)[k])[0]) for k in range(2)]
    below = np.asarray(_shift(rib, **{name: 1.0 - step}))
    above = np.asarray(_shift(rib, **{name: 1.0 + step}))
    fd = (above - below) / (2 * step)
    for k in range(2):
        assert abs(grads[k] - fd[k]) <= RTOL * abs(fd[k]), (name, k, grads, fd)
    assert np.all(np.abs(grads) > 0)
    assert np.all(np.isfinite(shifts))
