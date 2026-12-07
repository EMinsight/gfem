"""`gfem.electro_optic_shift`: the first-order Pockels shift of a wave port's mode.

An L-shaped lithium niobate channel (a core and a foot to one side) in
oxide on a small cross-section slab, between a top and a bottom electrode
surface: the static field has a vertical and a lateral part, and the full
3m tensor of the crystal acts through its diagonal and its off-diagonal
entries. The shift is first order in the potential from one mode solve, so
it is exactly linear in the potential and in the tensor; the re-solve
checks live in the verification tier.
"""

import dataclasses

import electro_optic_cases as eo
import jax
import jax.numpy as jnp
import numpy as np
import pytest
import scipy.constants
import thermal_cases as tc
from finite_differences import (
    assert_gradient_matches,
    assert_keeps_cells,
    unit_directions,
)
from strip2d import write_strip

import gfem
from gfem.mesh import Mesh

FREQUENCY = eo.FREQUENCY
N_OX = eo.N_OX
LN_OPTICAL, LN_STATIC = eo.LN_OPTICAL, eo.LN_STATIC
R22, R_LN, X_CUT = eo.R22, eo.R_LN, eo.X_CUT
#: A quarter turn about the guide: (x, y) -> (-y, x).
TURN = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
MAXH = 0.5
PLATES, GAP = eo.PLATES, eo.GAP


def _crystal(axes, eps, tensor=R_LN):
    return gfem.Material(eps_r=eps, axes=axes, electro_optic_tensor=tensor)


def _electrostatic(mesh, crystal_eps=LN_STATIC, axes=X_CUT, order=2):
    crystal = gfem.Material(eps_r=crystal_eps, axes=axes)
    regions = mesh._region_names().values()
    static = gfem.Model(
        mesh,
        materials={
            r: crystal if r in ("core", "foot") else gfem.Material(eps_r=3.9)
            for r in regions
        },
    )
    problem = gfem.Electrostatic(terminals={"t": ["top"]}, ground=["bottom"])
    options = gfem.SolverOptions(order=order, linear_solver="direct")
    return gfem.solve(static, problem, options=options)


def _potential(mesh, **kw):
    return _electrostatic(mesh, **kw).potential["t"]


def _uniform(mesh):
    """A potential with the exact uniform field -1/GAP along y: one medium."""
    return _potential(mesh, crystal_eps=3.9, order=1)


def _optical(mesh, crystal, **clad):
    return gfem.Model(
        mesh,
        materials={
            "clad": gfem.Material(eps_r=N_OX**2, **clad),
            "core": crystal,
            "foot": crystal,
        },
        ports=[gfem.WavePort("p", "front")],
    )


def _shift(model, potential, **kw):
    return gfem.electro_optic_shift(
        model, potential, port="p", frequency=FREQUENCY, **kw
    )


@pytest.fixture(scope="module")
def mesh(tmp_path_factory):
    path = tmp_path_factory.mktemp("electro_optic") / "lchannel.msh"
    return eo.l_core(path, MAXH, 0.15)


@pytest.fixture(scope="module")
def coarse(tmp_path_factory):
    """The same section, coarse: the gradient checks solve the mode many times."""
    path = tmp_path_factory.mktemp("electro_optic") / "coarse.msh"
    return eo.l_core(path, 1.2, 0.4)


@pytest.fixture(scope="module")
def electrostatic(mesh):
    return _electrostatic(mesh)


@pytest.fixture(scope="module")
def potential(electrostatic):
    return electrostatic.potential["t"]


@pytest.fixture(scope="module")
def uniform(mesh):
    return _uniform(mesh)


@pytest.fixture(scope="module")
def model(mesh):
    return _optical(mesh, _crystal(X_CUT, LN_OPTICAL))


@pytest.fixture(scope="module")
def shift(model, potential):
    return _shift(model, potential)


@pytest.fixture(scope="module")
def uniform_shift(model, uniform):
    return _shift(model, uniform)


def test_the_shift_is_exported_and_reports_per_volt(shift):
    assert gfem.electro_optic_shift is gfem.electro_optic.electro_optic_shift
    assert {"ElectroOpticShift", "electro_optic_shift"} <= set(gfem.__all__)
    assert isinstance(shift, gfem.ElectroOpticShift)
    assert (shift.port, shift.mode, shift.frequency) == ("p", 1, FREQUENCY)
    k0 = 2 * np.pi * FREQUENCY / scipy.constants.c
    np.testing.assert_allclose(
        shift.phase_per_length_per_volt, k0 * shift.delta_n_eff_per_volt, rtol=1e-15
    )
    wavelength = scipy.constants.c / FREQUENCY
    np.testing.assert_allclose(
        shift.v_pi_l, wavelength / (2 * abs(shift.delta_n_eff_per_volt)), rtol=1e-15
    )
    assert "/V" in repr(shift)
    assert "V m" in repr(shift)


def test_an_x_cut_and_a_z_cut_turned_a_quarter_agree(mesh, shift):
    # turning the section and the crystal together about the guide changes
    # nothing physical: an x-cut film under a vertical field is a z-cut film
    # under a lateral one
    turned = Mesh(np.asarray(mesh.nodes) @ TURN.T, mesh._topology)
    axes = tuple(map(tuple, np.asarray(X_CUT) @ TURN.T))
    model = _optical(turned, _crystal(axes, LN_OPTICAL))
    rotated = _shift(model, _potential(turned, axes=axes))
    np.testing.assert_allclose(rotated.n_eff, shift.n_eff, rtol=1e-10)
    np.testing.assert_allclose(
        rotated.delta_n_eff_per_volt, shift.delta_n_eff_per_volt, rtol=1e-10
    )


def test_r22_acts_only_where_the_mode_has_no_weight(model, uniform, uniform_shift):
    # x-cut under a vertical field: r22 couples the field (crystal x) into
    # the crystal (x, y) entry, transverse-normal in the section, where the
    # lossless mode's real weight vanishes (E_n in quadrature with E_t)
    r22 = np.zeros((6, 3))
    r22[0, 1], r22[1, 1], r22[5, 0] = -R22, R22, -R22
    alone = _shift(_optical(model.mesh, _crystal(X_CUT, LN_OPTICAL, r22)), uniform)
    share = abs(alone.delta_n_eff_per_volt / uniform_shift.delta_n_eff_per_volt)
    assert share < 1e-12


def test_a_uniform_field_is_read_exactly_on_another_mesh(
    tmp_path, model, uniform_shift
):
    # the plates' exact linear potential, on a mesh of the outline alone
    rects = [(-3.0, -2.0, 3.0, 2.6, "clad", 0.7)]
    other = _uniform(tc.section(tmp_path / "plates.msh", rects, 0.7, PLATES))
    across = _shift(model, other)
    np.testing.assert_allclose(
        across.delta_n_eff_per_volt, uniform_shift.delta_n_eff_per_volt, rtol=1e-10
    )


def test_an_isotropic_change_is_the_thermo_optic_shift(mesh, uniform):
    # r with r_xx,y = r_yy,y = r_zz,y = a: in E = (0, -1/GAP, 0) an isotropic
    # medium of index n sees delta eps = n^4 a / GAP, i.e. delta n = n^3 a / (2 GAP),
    # which the thermo-optic shift gives for a unit rise and dn/dT = delta n
    n, a = 2.2, 20e-12
    r = np.zeros((6, 3))
    r[0, 1] = r[1, 1] = r[2, 1] = a
    crystal = gfem.Material(
        eps_r=n**2,
        electro_optic_tensor=r,
        thermo_optic_coefficient=n**3 * a / (2 * GAP),
    )
    model = _optical(mesh, crystal)
    electro = _shift(model, uniform)
    one = dataclasses.replace(
        uniform,
        coefficients=jnp.ones_like(uniform.coefficients),
        quantity="T",
        unit="K",
    )
    thermo = gfem.thermo_optic_shift(model, one, port="p", frequency=FREQUENCY)
    np.testing.assert_allclose(
        electro.delta_n_eff_per_volt, thermo.delta_n_eff, rtol=1e-10
    )


def test_the_shift_is_linear_in_the_tensor_and_the_drive(model, potential):
    # Euler: a function linear in r and in the potential's coefficients
    # equals the sum of each input times its derivative
    def shift(r, c):
        crystal = {
            region: gfem.MaterialField(
                eps_r=jnp.asarray(LN_OPTICAL),
                axes=X_CUT,
                electro_optic_tensor=r,
                region=region,
            )
            for region in ("core", "foot")
        }
        optical = model.replace(materials={**model.materials, **crystal})
        drive = dataclasses.replace(potential, coefficients=c)
        return _shift(optical, drive).delta_n_eff_per_volt

    r, c = jnp.asarray(R_LN), potential.coefficients
    value, (dr, dc) = jax.value_and_grad(shift, argnums=(0, 1))(r, c)
    np.testing.assert_allclose(jnp.sum(r * dr), value, rtol=1e-12)
    np.testing.assert_allclose(jnp.sum(c * dc), value, rtol=1e-12)


def test_the_tensor_gradient_matches_finite_differences(coarse):
    model = _optical(coarse, _crystal(X_CUT, LN_OPTICAL))
    potential = _potential(coarse)

    def shift(r):
        crystal = gfem.MaterialField(
            eps_r=jnp.asarray(LN_OPTICAL), axes=X_CUT, electro_optic_tensor=r
        )
        optical = model.replace(materials={**model.materials, "core": crystal})
        return _shift(optical, potential).delta_n_eff_per_volt

    r = jnp.asarray(R_LN)
    directions = unit_directions(np.random.default_rng(0), r.shape, 2)
    assert_gradient_matches(shift, r, directions, step=1e-11)


def test_the_static_permittivity_gradient_matches_finite_differences(coarse):
    # the crystal's three principal values on its axes and the oxide's value
    # of the electrostatic model reach the shift through the potential only
    model = _optical(coarse, _crystal(X_CUT, LN_OPTICAL))
    problem = gfem.Electrostatic(terminals={"t": ["top"]}, ground=["bottom"])
    options = gfem.SolverOptions(order=2, linear_solver="direct")

    def shift(p):
        crystal = gfem.MaterialField(eps_r=p[:3], axes=X_CUT)
        static = gfem.Model(
            coarse,
            materials={
                "core": crystal,
                "foot": crystal,
                "clad": gfem.MaterialField(eps_r=p[3]),
            },
        )
        es = gfem.solve(static, problem, options=options)
        return _shift(model, es.potential["t"]).delta_n_eff_per_volt

    p = jnp.asarray((*LN_STATIC, 3.9))
    directions = unit_directions(np.random.default_rng(1), p.shape, 2)
    assert_gradient_matches(shift, p, directions, step=1e-1)


@pytest.mark.parametrize(
    ("name", "value"), [("eps_r", LN_OPTICAL), ("mu_r", (1.0, 1.0, 1.0))]
)
def test_the_optical_eps_and_mu_of_the_crystal_match_finite_differences(
    coarse, name, value
):
    # the mode, the weights and the tensor's principal values all move with the
    # input. The crystal's two guided polarizations are nearly degenerate, so the
    # response is stiff and the fourth-order difference is truncation-limited
    # (error ~ h^4 J^(5)/30). Measured here: eps_r 2e-2 at h = 1e-2 and 3e-6
    # at 1e-3; mu_r 4e-5 at 3e-4, 5e-7 at 1e-4 and 4e-9 at 3e-5 (the factor 3^4
    # per step). At h = 3e-4 (eps_r) and 3e-5 (mu_r) the truncation is <= 4e-9,
    # and the round-off 1.5 delta |J| / (h |J' d|) ~ 1.5e-15 / 3e-5 = 5e-11
    # (delta = 1e-15 of one mode solve): both under the 1e-6 gate
    potential = _potential(coarse)

    def shift(x):
        given = {"eps_r": jnp.asarray(LN_OPTICAL)} | {name: x}
        crystal = gfem.MaterialField(
            **given, axes=X_CUT, electro_optic_tensor=jnp.asarray(R_LN)
        )
        optical = _optical(coarse, crystal)
        return _shift(optical, potential).delta_n_eff_per_volt

    x = jnp.asarray(value)
    directions = unit_directions(np.random.default_rng(4), x.shape, 2)
    assert_gradient_matches(
        shift, x, directions, step=3e-4 if name == "eps_r" else 3e-5
    )


def test_a_per_element_optical_eps_of_the_core_matches_finite_differences(coarse):
    potential = _potential(coarse)
    n = len(coarse.elements("core"))
    ramp = np.linspace(-1.0, 1.0, n)[:, None]
    base = jnp.asarray(LN_OPTICAL * (1 + 0.02 * ramp))

    def shift(eps):
        core = gfem.MaterialField(
            eps_r=eps, axes=X_CUT, electro_optic_tensor=jnp.asarray(R_LN)
        )
        optical = _optical(coarse, _crystal(X_CUT, LN_OPTICAL))
        optical = optical.replace(materials={**optical.materials, "core": core})
        return _shift(optical, potential).delta_n_eff_per_volt

    # a unit direction over n elements of three values moves each by
    # h / sqrt(3 n). Measured: the fourth-order difference is off by 1e-5 at
    # h = 5e-2 and 1e-8 at 1e-2 (error ~ h^4, truncation-limited); the round-off
    # 1.5 delta |J| / (h |J' d|) ~ 1.5e-15 * 1e1 / 1e-2 = 2e-12 (delta = 1e-15
    # of one mode solve): both under the 1e-6 gate at h = 1e-2
    directions = unit_directions(np.random.default_rng(5), base.shape, 2)
    assert_gradient_matches(shift, base, directions, step=1e-2)


def test_a_solved_mode_serves_the_shift_and_differentiates_inside(coarse):
    potential = _potential(coarse)
    model = _optical(coarse, _crystal(X_CUT, LN_OPTICAL))
    mode = gfem.solve(model, gfem.PortMode("p", FREQUENCY))
    by_number = _shift(model, potential)
    again = gfem.electro_optic_shift(model, potential, mode=mode)
    # two solves of one problem: eigensolver tolerance 1e-10 over a mode gap of
    # order one and the threaded factorization's 1e-12 scatter; gate 1e-9
    np.testing.assert_allclose(
        again.delta_n_eff_per_volt, by_number.delta_n_eff_per_volt, rtol=1e-9
    )

    def shift(eps, reuse):
        crystal = gfem.MaterialField(
            eps_r=eps, axes=X_CUT, electro_optic_tensor=jnp.asarray(R_LN)
        )
        optical = _optical(coarse, crystal)
        if not reuse:
            return _shift(optical, potential).delta_n_eff_per_volt
        found = gfem.solve(optical, gfem.PortMode("p", FREQUENCY))
        return gfem.electro_optic_shift(
            optical, potential, mode=found
        ).delta_n_eff_per_volt

    eps = jnp.asarray(LN_OPTICAL)
    # the same operations in the same order, one solve each: the scatter above
    np.testing.assert_allclose(
        jax.grad(shift)(eps, True), jax.grad(shift)(eps, False), rtol=1e-9
    )
    with pytest.raises(gfem.NonDifferentiableError, match=r"inside the function"):
        jax.grad(
            lambda e: (
                gfem.electro_optic_shift(
                    _optical(
                        coarse,
                        gfem.MaterialField(
                            eps_r=e, axes=X_CUT, electro_optic_tensor=jnp.asarray(R_LN)
                        ),
                    ),
                    potential,
                    mode=mode,
                ).delta_n_eff_per_volt
            )
        )(eps)
    with pytest.raises(ValueError, match=r"frequency.*mode result's"):
        gfem.electro_optic_shift(
            model, potential, mode=mode, frequency=1.01 * FREQUENCY
        )
    with pytest.raises(TypeError, match="port is needed"):
        gfem.electro_optic_shift(model, potential, frequency=FREQUENCY)


# --- refusals --------------------------------------------------------------------


@pytest.mark.parametrize(
    "pick",
    [
        lambda es: es.potential,
        lambda es: es,
        lambda es: dataclasses.replace(es.potential["t"], quantity="T", unit="K"),
    ],
    ids=["mapping", "result", "temperature"],
)
def test_anything_but_one_terminals_potential_raises(model, electrostatic, pick):
    with pytest.raises(TypeError, match=r"pick one\s+terminal"):
        _shift(model, pick(electrostatic))


def test_a_field_that_is_no_potential_names_what_is_taken(model, potential):
    temperature = dataclasses.replace(potential, quantity="T", unit="K")
    with pytest.raises(TypeError, match=r"a potential in volts \(quantity 'V' on h1"):
        _shift(model, temperature)


def test_a_model_that_is_no_model_raises(potential):
    with pytest.raises(TypeError, match=r"electro_optic_shift needs a gfem\.Model"):
        _shift("model", potential)


def test_a_section_without_a_tensor_raises_naming_the_port(mesh, potential):
    model = _optical(mesh, gfem.Material(eps_r=LN_OPTICAL, axes=X_CUT))
    with pytest.raises(ValueError, match=r"wave port 'p'.*electro_optic_tensor"):
        _shift(model, potential)


@pytest.mark.parametrize(
    "loss",
    [{"tan_delta": 1e-3}, {"conductivity": 1.0}],
    ids=["tan_delta", "conductivity"],
)
def test_a_lossy_crystal_region_gives_a_complex_shift(mesh, potential, loss):
    # the coupling region may be lossy: the shift and the index are complex
    crystal = gfem.Material(
        eps_r=LN_OPTICAL, axes=X_CUT, electro_optic_tensor=R_LN, **loss
    )
    lossy = _shift(_optical(mesh, crystal), potential)
    assert np.iscomplexobj(np.asarray(lossy.delta_n_eff_per_volt))
    assert np.asarray(lossy.n_eff).imag < 0


def test_crystal_axes_tilted_at_the_port_raise(mesh, potential):
    # the extraordinary axis turned from lateral toward the guide
    c, s = np.cos(0.3), np.sin(0.3)
    tilted = ((0.0, 1.0, 0.0), (-s, 0.0, c), (c, 0.0, s))
    model = _optical(mesh, _crystal(tilted, LN_OPTICAL))
    with pytest.raises(ValueError, match="principal axis along the port normal"):
        _shift(model, potential)


def test_a_model_or_potential_on_a_2d_mesh_raises(tmp_path, model, potential):
    flat = gfem.Mesh.from_gmsh(write_strip(tmp_path / "strip.msh"), length_unit="um")
    flat_model = gfem.Model(flat, materials={k: gfem.Material() for k in "abc"})
    flat_potential = gfem.Field(
        coefficients=jnp.zeros(len(flat.nodes)),
        mesh=flat,
        quantity="V",
        unit="V",
        space="h1",
        order=1,
        support=("a", "b", "c"),
    )
    for call in (
        lambda: _shift(flat_model, potential),
        lambda: _shift(model, flat_potential),
    ):
        with pytest.raises(NotImplementedError, match=r"electro_optic_shift.*2D mesh"):
            call()


def test_under_ranks_node_and_point_gradients_are_unsupported_with_the_field_at_reason(
    potential,
):
    from gfem import _probe
    from gfem._engine.electro_optic import StaticFieldKernel

    class Comm:  # a stand-in: the kernel only checks that there is one
        rank = 0
        size = 3

    def kernel(comm):
        return StaticFieldKernel(
            potential.mesh._topology,
            _probe.layout(potential),
            np.zeros((1, 3)),
            np.ones(1),
            comm=comm,
        )

    ranked = kernel(Comm())
    for name in ("nodes", "points"):
        assert ranked.unsupported(name) == _probe._RANKS
        assert kernel(None).unsupported(name) is None
    assert ranked.unsupported("coefficients") is None


def test_a_crystal_outside_the_potential_raises_naming_the_point(tmp_path, model):
    # a static model of the core's surroundings only: the foot reaches past it
    rects = [(-1.0, -2.0, 1.0, 2.6, "clad", None), (-0.5, 0.0, 0.5, 0.6, "core", 0.15)]
    window = tc.section(tmp_path / "window.msh", rects, MAXH, PLATES)
    with pytest.raises(ValueError, match=r"wave port 'p'.*Point \(.*outside the mesh"):
        _shift(model, _potential(window))


def test_a_crystal_outside_the_potential_s_support_raises_naming_the_region(
    model, potential
):
    # the same mesh, the crystal left out of the support: probe's message
    clad_only = dataclasses.replace(potential, support=("clad",))
    with pytest.raises(
        ValueError, match=r"Point \(.*\) m lies in volume region '(core|foot)'"
    ):
        _shift(model, clad_only)


def test_a_sequence_of_frequencies_or_an_unknown_port_raises(model, potential):
    with pytest.raises(ValueError, match="one frequency"):
        gfem.electro_optic_shift(
            model, potential, port="p", frequency=[FREQUENCY, 2 * FREQUENCY]
        )
    with pytest.raises(ValueError, match="no port named 'q'"):
        gfem.electro_optic_shift(model, potential, port="q", frequency=FREQUENCY)


@pytest.mark.parametrize("name", ["tan_delta", "conductivity"])
def test_a_traced_loss_of_the_crystal_differentiates(mesh, potential, name):
    # the crystal carries the coupling: its loss enters the permittivity change
    # and the mode, so the imaginary part of the shift responds to it; the
    # values against finite differences are checked by the gradient test below
    def shift(x):
        crystal = gfem.MaterialField(
            eps_r=jnp.asarray(LN_OPTICAL),
            axes=X_CUT,
            electro_optic_tensor=jnp.asarray(R_LN),
            **{name: x},
        )
        return _shift(_optical(mesh, crystal), potential).delta_n_eff_per_volt.imag

    g = jax.grad(shift)(jnp.zeros(3))
    assert np.all(np.isfinite(g))
    # relative size: the loss moves eps by eps_r (tan_delta) or
    # 1 / (omega eps_0) (conductivity), a share of the index (eps_r ~ 4.6);
    # the lossless shift's size times that share is the scale. Measured
    # |g| / scale: 6.4 (tan_delta) and 6.4 (conductivity); the gate is a tenth
    # of 1, far above the round-off of a vanishing derivative
    crystal0 = gfem.MaterialField(
        eps_r=jnp.asarray(LN_OPTICAL),
        axes=X_CUT,
        electro_optic_tensor=jnp.asarray(R_LN),
    )
    s0 = np.max(
        np.abs(
            np.asarray(_shift(_optical(mesh, crystal0), potential).delta_n_eff_per_volt)
        )
    )
    share = (
        1.0
        if name == "tan_delta"
        else 1 / (2 * np.pi * FREQUENCY * scipy.constants.epsilon_0 * 4.6)
    )
    assert np.max(np.abs(g)) > 0.1 * share * s0


def _in_plane_direction(mesh, seed):
    """A random unit direction of the node array that moves nodes in x and y."""
    d = np.random.default_rng(seed).standard_normal(np.shape(mesh.nodes))
    d[:, 2] = 0.0
    return d / np.linalg.norm(d)


@pytest.mark.parametrize("held", [False, True], ids=["one-array", "optical-only"])
def test_the_optical_node_coordinates_match_finite_differences(coarse, held):
    # One node array moves the optical mesh and (one-array) the static mesh
    # the potential is solved on, inside the function; or (optical-only) the
    # potential is held and only the optical mesh, and so the points the static
    # field is read at, move inside the held mesh's tetrahedra. The mode, its
    # weights and the points all differentiate.
    # Step: the nodes move by h / sqrt(2 N) = 6e-11 m each at h = 1e-9 (the
    # unit direction spreads over N = 156 nodes), 1e-4 of the smallest edge.
    # Truncation h^4 J^(5)/30 and round-off 1.5 delta/(h |J'|) with delta of
    # one mode solve plus one threaded factorization (1e-12) bound the error
    # near 3e-10 + 1e-12 / (1e-9 * 0.5) = 2e-9 (measured 5e-10 one-array,
    # 4e-10 optical-only, 2e-8 at h = 3e-9), under the 1e-6 gate.
    topo = coarse._topology
    x0 = jnp.asarray(coarse.nodes)
    d = _in_plane_direction(coarse, 6)
    held_potential = _potential(coarse)
    problem = gfem.Electrostatic(terminals={"t": ["top"]}, ground=["bottom"])
    options = gfem.SolverOptions(order=2, linear_solver="direct")
    crystal = gfem.Material(eps_r=LN_STATIC, axes=X_CUT)
    optical = _optical(coarse, _crystal(X_CUT, LN_OPTICAL))

    def shift(nodes):
        moved = Mesh(nodes, topo)
        if held:
            potential = held_potential
        else:
            static = gfem.Model(
                moved,
                materials={
                    r: crystal if r in ("core", "foot") else gfem.Material(eps_r=3.9)
                    for r in coarse._region_names().values()
                },
            )
            potential = gfem.solve(static, problem, options=options).potential["t"]
        return _shift(optical.replace(mesh=moved), potential).delta_n_eff_per_volt

    step = 1e-9
    if held:

        def centroids(nodes):
            corners = np.asarray(nodes)[np.asarray(coarse.tetrahedra)]
            return corners.mean(axis=1)

        assert_keeps_cells(held_potential, centroids, x0, d, step)
    assert_gradient_matches(shift, x0, [d], step=step)


def test_a_traced_node_array_of_the_optical_model_reads_the_static_field_by_location(
    coarse,
):
    # the same topology and a traced array: not "the same mesh", so the points
    # are located and the shift is finite and differentiable
    potential = _potential(coarse)
    optical = _optical(coarse, _crystal(X_CUT, LN_OPTICAL))

    def shift(nodes):
        moved = Mesh(nodes, coarse._topology)
        return _shift(optical.replace(mesh=moved), potential).delta_n_eff_per_volt

    x0 = jnp.asarray(coarse.nodes)
    value, grad = jax.value_and_grad(shift)(x0)
    # the shift of the unmoved optical mesh, by the same-mesh element mean
    np.testing.assert_allclose(
        value, _shift(optical, potential).delta_n_eff_per_volt, rtol=1e-9
    )
    assert np.all(np.isfinite(grad))
    assert np.any(np.asarray(grad) != 0)


def test_a_traced_crystal_outside_the_potential_raises_naming_the_port(tmp_path, model):
    # as the concrete model's: the owner prefix and the point, not a bare
    # error from inside the kernel
    rects = [(-1.0, -2.0, 1.0, 2.6, "clad", None), (-0.5, 0.0, 0.5, 0.6, "core", 0.15)]
    window = tc.section(tmp_path / "window.msh", rects, MAXH, PLATES)
    potential = _potential(window)
    topo = model.mesh._topology

    def delta(nodes):
        moved = model.replace(mesh=Mesh(nodes, topo))
        return _shift(moved, potential).delta_n_eff_per_volt

    with pytest.raises(ValueError, match=r"wave port 'p'.*Point \(.*outside the mesh"):
        jax.grad(delta)(jnp.asarray(model.mesh.nodes))


# --- a lossy section ---------------------------------------------------------------

#: A lossy cladding (loss tangent 0.05: the mode's attenuation is some 1e-2 of
#: its index, well above the solver's round-off and far from a leaky mode).
LOSS = 0.05


def _uniform_eps(mesh, d, **clad):
    """The section with ``d`` added to each principal permittivity of the crystal."""
    return _optical(mesh, _crystal(X_CUT, tuple(np.array(LN_OPTICAL) + d)), **clad)


def test_a_lossless_section_stays_real(shift):
    assert np.isrealobj(np.asarray(shift.n_eff))
    assert np.isrealobj(np.asarray(shift.delta_n_eff_per_volt))
    assert np.isrealobj(np.asarray(shift.phase_per_length_per_volt))
    assert "j" not in repr(shift)


def test_a_lossy_cladding_makes_the_shift_and_the_index_complex(mesh, potential):
    model = _uniform_eps(mesh, 0.0, tan_delta=LOSS)
    lossy = _shift(model, potential)
    assert np.iscomplexobj(np.asarray(lossy.n_eff))
    assert np.iscomplexobj(np.asarray(lossy.delta_n_eff_per_volt))
    assert np.iscomplexobj(np.asarray(lossy.phase_per_length_per_volt))
    # e^{+i omega t}: a lossy mode decays, Im n_eff < 0
    assert np.asarray(lossy.n_eff).imag < 0
    # the length uses the real part, and the repr prints the complex values
    assert float(lossy.v_pi_l) > 0
    assert "j" in repr(lossy)


def test_a_lossy_shift_equals_the_two_solve_central_difference(mesh):
    # A uniform permittivity change d on the crystal region: the shift's
    # sum of W_t : d I over the crystal triangles is d n_eff / d d, the central
    # difference of two full mode solves at eps +- h. Truncation h^2 |n'''| / 6,
    # round-off delta |n| / h with delta ~ 1e-12 (separate solves differ by
    # that across thread counts). Measured |FD - shift| / |shift| at
    # h = 1e-2, 3e-3, 1e-3:
    # 1.0e-5, 9.2e-7, 1.0e-7 (the h^2 law: |n'''| ~ 0.1, truncation
    # 2e-8 absolute at h = 1e-3); the round-off 1.5 delta |n| / h is 4e-9.
    # The real part (0.2) is gated at 1e-6 relative; the imaginary part
    # (7e-3, derivative far below its natural size) at the absolute
    # allowance truncation + round-off = 2e-8 + 4e-9, rounded up to 3e-8.

    from gfem._optical_shift import _mode_weights, _region_rows, _section, _wave_port

    k0 = 2 * np.pi * FREQUENCY / scipy.constants.c

    def n_eff(d):
        model = _uniform_eps(mesh, d, tan_delta=LOSS)
        result = gfem.solve(model, gfem.PortMode("p", FREQUENCY))
        return complex(np.asarray(result.gamma)[0] / (1j * k0))

    model = _uniform_eps(mesh, 0.0, tan_delta=LOSS)
    faces, tets = _section(model, _wave_port(model, "p"))
    rows = np.concatenate(
        [at for name, at in _region_rows(mesh, tets).items() if name != "clad"]
    )
    _, _, weights, _ = _mode_weights(
        model, "p", FREQUENCY, None, faces, tensor=True, lossy=True
    )
    predicted = np.asarray(weights)[rows].trace(axis1=1, axis2=2).sum()
    h = 1e-3
    difference = (n_eff(h) - n_eff(-h)) / (2 * h)
    assert abs(predicted.imag) > 1e-3 * abs(predicted.real)
    np.testing.assert_allclose(difference.real, predicted.real, rtol=1e-6)
    np.testing.assert_allclose(difference.imag, predicted.imag, rtol=0, atol=3e-8)


#: The crystal's loss tangent in the lossy-coupling-region checks.
CRYSTAL_TAN = 0.01


def _diagonal_tensor():
    """The 3m tensor with its shear rows zeroed: the change is diagonal in the frame."""
    diagonal = eo.tensor_3m()
    diagonal[3:] = 0.0
    return diagonal


def test_a_lossy_crystal_shift_equals_the_two_solve_central_difference(mesh, potential):
    # The crystal (loss tangent 0.01, complex eps~_k = eps_k (1 - i tan) along the
    # axes) with the diagonal rows of the tensor: the change is diagonal in the
    # crystal frame, -eps~_k^2 sum_j r_kj E_j per volt, a complex principal-value
    # change per element. Two full solves with the crystal's principal values
    # eps~ +- h change (n_eff holomorphic in eps~) give the shift per volt as
    # their central difference; the change per volt is 1e-4, h in volts. The
    # imaginary part of eps~ is 0.2, far from a gain medium. Truncation
    # h^2 |n'''| / 6, round-off delta |n| / h (delta ~ 1e-12 across separate
    # solves). Measured relative error of the shift (4.8e-7 per volt) at
    # h = 20, 10, 5 V: 1.0e-7, 2.6e-8, 6.4e-9 (the h^2 law: truncation). At
    # h = 10 V the round-off bound delta |n| / h = 1.9e-13 absolute
    # (|n~_eff| = 1.88) dominates the truncation (1.2e-14 absolute on the real
    # part, 6.6e-16 on the imaginary one): both parts are gated at 2 x
    # truncation + round-off = 2.1e-13, rounded up to 2.5e-13 absolute.
    from gfem.electro_optic import _static_field

    k0 = 2 * np.pi * FREQUENCY / scipy.constants.c
    diagonal = _diagonal_tensor()
    crystal = gfem.Material(
        eps_r=LN_OPTICAL,
        axes=X_CUT,
        tan_delta=CRYSTAL_TAN,
        electro_optic_tensor=diagonal,
    )
    predicted = complex(_shift(_optical(mesh, crystal), potential).delta_n_eff_per_volt)
    eps = np.asarray(LN_OPTICAL) * (1 - 1j * CRYSTAL_TAN)
    change = {}
    for region in ("core", "foot"):
        field = np.asarray(
            _static_field(potential, mesh, mesh.elements(region), "test")
        )
        change[region] = -(eps**2) * ((field @ np.asarray(X_CUT).T) @ diagonal[:3].T)

    def n_eff(volts):
        core, foot = (
            gfem.MaterialField(eps_r=eps + volts * change[r], axes=X_CUT)
            for r in ("core", "foot")
        )
        model = _optical(mesh, crystal)
        model = model.replace(materials={**model.materials, "core": core, "foot": foot})
        result = gfem.solve(model, gfem.PortMode("p", FREQUENCY))
        return complex(np.asarray(result.gamma)[0] / (1j * k0))

    h = 10.0
    difference = (n_eff(h) - n_eff(-h)) / (2 * h)
    assert abs(predicted.imag) > 1e-3 * abs(predicted.real)
    np.testing.assert_allclose(difference.real, predicted.real, rtol=0, atol=2.5e-13)
    np.testing.assert_allclose(difference.imag, predicted.imag, rtol=0, atol=2.5e-13)


def test_the_unconjugated_weights_reduce_to_the_lossless_ones(model):
    # On a lossless section E_t is in phase and E_n in quadrature, so the
    # backward mode is the conjugate and N = 1 W: the same weights up to the
    # round-off of the pairing's sparse sums and of the complex product, a few
    # ulp (1e-15) times the number of terms of a sum (~1e3); the gate is 1e-10
    # of the largest weight (measured 4e-16).
    from gfem._optical_shift import _mode_weights, _section, _wave_port

    faces, _ = _section(model, _wave_port(model, "p"))
    result = gfem.solve(model, gfem.PortMode("p", FREQUENCY))
    args = (model, "p", FREQUENCY, result, faces)
    today = np.asarray(_mode_weights(*args, tensor=True)[2])
    forced = np.asarray(_mode_weights(*args, tensor=True, _unconjugated=True)[2])
    scale = np.abs(today).max()
    assert np.abs(forced.real - today).max() < 1e-10 * scale
    assert np.abs(forced.imag).max() < 1e-10 * scale


def test_the_lossless_branch_is_unchanged_by_the_helper(model):
    from gfem._optical_shift import _mode_weights, _section, _wave_port

    faces, _ = _section(model, _wave_port(model, "p"))
    result = gfem.solve(model, gfem.PortMode("p", FREQUENCY))
    a = _mode_weights(model, "p", FREQUENCY, result, faces, tensor=True)
    b = _mode_weights(model, "p", FREQUENCY, result, faces, tensor=True, lossy=False)
    # the same operations on the same inputs
    np.testing.assert_array_equal(np.asarray(a[2]), np.asarray(b[2]))


def _lossy_shift(coarse, clad, crystal=None):
    optical = _optical(coarse, crystal or _crystal(X_CUT, LN_OPTICAL))
    optical = optical.replace(materials={**optical.materials, "clad": clad})
    return _shift(optical, _potential(coarse)).delta_n_eff_per_volt


@pytest.mark.parametrize("part", [jnp.real, jnp.imag], ids=["re", "im"])
def test_a_lossy_shift_gradient_matches_finite_differences(coarse, part):
    # Gradients of Re and Im of the shift in the crystal's principal
    # permittivities (a lossless region), in the cladding's loss tangent and in
    # the imaginary part of its permittivity (the lossy region). Fourth-order
    # differences: truncation h^4 J^(5)/30, round-off 1.5 delta |J| / h with
    # delta ~ 1e-12 of one mode solve.
    def of_eps(p):
        crystal = gfem.MaterialField(
            eps_r=p, axes=X_CUT, electro_optic_tensor=jnp.asarray(R_LN)
        )
        clad = gfem.Material(eps_r=N_OX**2, tan_delta=LOSS)
        return part(_lossy_shift(coarse, clad, crystal))

    def of_tan(x):
        return part(
            _lossy_shift(
                coarse, gfem.MaterialField(eps_r=jnp.asarray(N_OX**2), tan_delta=x)
            )
        )

    def of_imag(x):
        return part(_lossy_shift(coarse, gfem.MaterialField(eps_r=N_OX**2 - 1j * x)))

    eps = jnp.asarray(LN_OPTICAL)
    rng = np.random.default_rng(11)
    assert_gradient_matches(of_eps, eps, unit_directions(rng, eps.shape, 2), step=3e-4)
    # Im of the shift in the loss tangent is far from linear (a second-order
    # loss effect): the fourth-order difference is truncation-limited, 6e-2
    # off at h = 1e-2 and 4.4e-6 at h = 1e-3, the h^4 law. h = 5e-4 brings the
    # truncation to ~3e-7; the round-off 1.5 delta |J| / (h |J'|) of the
    # separate solves (delta ~ 1e-12) stays below the default gate there. Re
    # is of natural size and keeps h = 1e-3.
    step = 5e-4 if part is jnp.imag else 1e-3
    assert_gradient_matches(of_tan, jnp.asarray(LOSS), [np.asarray(1.0)], step=step)
    assert_gradient_matches(of_imag, jnp.asarray(0.1), [np.asarray(1.0)], step=1e-3)


@pytest.mark.parametrize("part", [jnp.real, jnp.imag], ids=["re", "im"])
def test_a_lossy_coupling_region_gradient_matches_finite_differences(coarse, part):
    # Gradients of Re and Im of the shift in the crystal's own loss: its loss
    # tangent (one value along each principal axis) and the imaginary part of
    # its principal permittivities, the region that carries the tensor. The
    # shift reads eps~ in -eps~ eta eps~ and the mode's weights, both
    # traced. Fourth-order differences: truncation h^4 J^(5)/30, round-off
    # 1.5 delta |J| / h with delta ~ 1e-12 of one mode solve and |J| the
    # complex shift (4.7e-6 per volt at tan 0.05, 1.5e-6 at Im eps 0.1), in
    # each part. Relative to the derivative at h = 1e-3 that is 1.4e-7 (Re in
    # tan, 5.3e-8), 1.8e-9 (Re in Im eps, 1.2e-6), 8e-10 (Im in tan, 8.5e-6)
    # and 1.3e-10 (Im in Im eps, 1.7e-5). Measured relative error at h = 2e-3,
    # 1e-3, 5e-4 (the h^4 law, a factor 16 per halving): Re in tan 5.8e-7,
    # 3.6e-8, 3.5e-9; Re in Im eps 4.6e-6, 2.9e-7, 1.8e-8; Im in tan 6.3e-9,
    # 4.0e-10, 2.6e-11; Im in Im eps 1.6e-6, 9.9e-8, 6.2e-9. At h = 1e-3,
    # 2 x truncation + round-off is at most 5.7e-7 (Re in Im eps), under the
    # 1e-6 gate.
    def of_tan(x):
        crystal = gfem.MaterialField(
            eps_r=jnp.asarray(LN_OPTICAL),
            axes=X_CUT,
            tan_delta=jnp.full(3, x),
            electro_optic_tensor=jnp.asarray(R_LN),
        )
        return part(_lossy_shift(coarse, gfem.Material(eps_r=N_OX**2), crystal))

    def of_imag(x):
        crystal = gfem.MaterialField(
            eps_r=jnp.asarray(LN_OPTICAL) - 1j * x * jnp.asarray([1.0, 1.0, 2.0]),
            axes=X_CUT,
            electro_optic_tensor=jnp.asarray(R_LN),
        )
        return part(_lossy_shift(coarse, gfem.Material(eps_r=N_OX**2), crystal))

    assert_gradient_matches(of_tan, jnp.asarray(LOSS), [np.asarray(1.0)], step=1e-3)
    assert_gradient_matches(of_imag, jnp.asarray(0.1), [np.asarray(1.0)], step=1e-3)


def test_traced_nodes_on_a_lossy_section_raise(coarse):
    potential = _potential(coarse)
    clad = gfem.Material(eps_r=N_OX**2, tan_delta=LOSS)
    optical = _optical(coarse, _crystal(X_CUT, LN_OPTICAL))
    optical = optical.replace(materials={**optical.materials, "clad": clad})

    def shift(nodes):
        moved = optical.replace(mesh=Mesh(nodes, coarse._topology))
        return jnp.real(_shift(moved, potential).delta_n_eff_per_volt)

    with pytest.raises(
        gfem.NonDifferentiableError,
        match=r"lossy section.*not available.*stop_gradient",
    ):
        jax.grad(shift)(jnp.asarray(coarse.nodes))
