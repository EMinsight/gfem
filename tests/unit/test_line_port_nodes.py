r"""Node coordinates of a line port's mode and of the overlaps on it.

A 2D `gfem.PortMode` differentiates the node coordinates along the line (its
segments stretch), for Ez and Hz; the Ez overlaps (Kerr, free carriers, Raman,
the coupling tensor) follow. The references are fourth-order central
differences over concrete moved-node solves, along a motion of every node of
the mesh that widens the core.

Error budget, as for the planar port: the truncation of the stencil is
:math:`\le 32(h/\ell)^4` of the figure's scale, with :math:`\ell` the shortest
segment of the line and :math:`h` the largest displacement of a node, here
:math:`10^{-3}\ell`: :math:`3\times10^{-11}`. The solves carry noise of
:math:`10^{-12}`, which the difference divides by :math:`h/\ell`:
:math:`10^{-9}`. The gate is a relative :math:`10^{-6}`, three decades above
both. Nodes off the line are compared exactly (they are structural zeros).
"""

import jax
import jax.numpy as jnp
import line_port_cases as lpc
import numpy as np
import pytest
import raman_cases as rc
import scipy.constants as sc
from slab2d import write_slab

import gfem
from gfem.errors import NonDifferentiableError

OPTIONS = gfem.SolverOptions(order=3, port_mode_tolerance=1e-12)
GATE = 1e-6


def _widening(nodes, centre, width):
    r"""A motion of every node along :math:`y` that is zero far from ``centre``.

    :math:`(y - c)\,e^{-((y-c)/w)^2}`, in metres, with the largest node
    displacement 1 m: a core's edges at :math:`c \pm a` move apart (or
    together) with the sign of the step.
    """
    nodes = np.asarray(nodes, float)
    s = nodes[:, 1] - centre
    profile = s * np.exp(-((s / width) ** 2))
    out = np.zeros_like(nodes)
    out[:, 1] = profile / np.abs(profile).max()
    return out


def _edge(mode):
    """The shortest segment of the mode's line, metres."""
    section = (
        mode.e_field._space.section if mode.e_field else mode.h_field._space.section
    )
    return float(np.min(np.diff(np.sort(section.points)))) * section.scale


def _directional(figures, make, nodes0, v, h):
    """The adjoint and fourth-order difference derivatives along ``v``.

    ``figures(model)`` is a vector of real figures; ``make(nodes)`` the model.
    """
    jac = jax.jacrev(lambda n: figures(make(n)))(jnp.asarray(nodes0))
    got = np.tensordot(np.asarray(jac), v, axes=([-2, -1], [0, 1]))
    f = [
        np.asarray(figures(make(jnp.asarray(nodes0 + t * h * v))))
        for t in (2, 1, -1, -2)
    ]
    return got, (-f[0] + 8 * f[1] - 8 * f[2] + f[3]) / (12 * h)


# --- the mode of a layered guide ---------------------------------------------------

POINTS = np.array([[0.0, 0.3e-3], [0.0, 1.2e-3], [0.0, 1.7e-3], [0.0, 3.1e-3]])


@pytest.fixture(scope="module")
def guide_mesh(tmp_path_factory):
    path = lpc.write_guide(tmp_path_factory.mktemp("guide") / "guide.msh")
    return gfem.Mesh.from_gmsh(path, length_unit="mm")


def _guide(mesh, nodes):
    model = lpc.guide(mesh.with_nodes(nodes), 6.0, 6.0, tan_delta=0.05)
    return model


def _mode(model, polarization):
    problem = gfem.PortMode("p1", [lpc.FREQUENCY], polarization=polarization)
    return gfem.solve(model, problem, options=OPTIONS)


@pytest.mark.parametrize("polarization", ["Ez", "Hz"])
def test_the_mode_of_a_line_differentiates_the_nodes_along_the_line(
    guide_mesh, polarization
):
    nodes0 = np.asarray(guide_mesh.nodes, float)
    # the core is 1 mm < y < 2 mm: its edges move apart
    v = _widening(nodes0, 1.5e-3, 1.2e-3)
    h = 1e-3 * _edge(_mode(_guide(guide_mesh, nodes0), polarization))

    def figures(model):
        mode = _mode(model, polarization)
        field = mode.e_field if polarization == "Ez" else mode.h_field
        return jnp.stack(
            [
                jnp.real(mode.gamma[0]) * 1e-3,
                jnp.imag(mode.gamma[0]) * 1e-3,
                # a phase-invariant reading, which the node derivative needs
                jnp.sum(jnp.abs(field.at(POINTS)) ** 2),
            ]
        )

    got, fd = _directional(figures, lambda n: _guide(guide_mesh, n), nodes0, v, h)
    assert got == pytest.approx(fd, rel=GATE, abs=0)


@pytest.mark.parametrize("polarization", ["Ez", "Hz"])
def test_the_node_gradient_is_zero_off_the_line_and_along_it(guide_mesh, polarization):
    nodes0 = jnp.asarray(guide_mesh.nodes)

    def objective(nodes):
        mode = _mode(_guide(guide_mesh, nodes), polarization)
        field = mode.e_field if polarization == "Ez" else mode.h_field
        return jnp.imag(mode.gamma[0]) + jnp.sum(jnp.abs(field.at(POINTS)) ** 2) * 1e-6

    grad = np.asarray(jax.grad(objective)(nodes0))
    on = np.isclose(np.asarray(nodes0)[:, 0], 0.0)
    # structural zeros: the section reads only the nodes of port1 (x = 0)
    assert np.array_equal(grad[~on], np.zeros((int((~on).sum()), 2)))
    # the line runs along y: only the tangential projection enters
    assert np.abs(grad[on, 0]).max() <= 1e-12 * np.linalg.norm(grad)
    assert np.abs(grad[on, 1]).max() > 0


# --- Ez overlaps on a 220 nm slab --------------------------------------------------

F_S = sc.c / 1.55e-6
PUMP = rc.F_S + 13.2e12


@pytest.fixture(scope="module")
def slab_mesh(tmp_path_factory):
    path = write_slab(
        tmp_path_factory.mktemp("slab") / "slab.msh",
        thick=0.22,
        clear=1.0,
        h_core=0.055,
        h_clad=0.2,
    )
    return gfem.Mesh.from_gmsh(path, length_unit="um")


def _slab(mesh, nodes, *, tensor=None, **extra):
    core = gfem.Material(
        eps_r=3.476**2,
        nonlinear_index=6e-18,
        two_photon_absorption=5e-12,
        raman_spectrum=rc.flat_spectrum(
            6e-14, symmetry="isotropic", perpendicular=3.6e-15
        ),
        second_order_nonlinear_tensor=tensor,
        **extra,
    )
    return gfem.Model(
        mesh.with_nodes(nodes),
        materials={"core": core, "clad": gfem.Material(eps_r=1.444**2)},
        ports=[gfem.WavePort("p1", "port1", pec_edges=("outer",))],
    )


def _slab_modes(model, frequencies, polarization="Ez"):
    problem = gfem.PortMode("p1", frequencies, polarization=polarization)
    return gfem.solve(model, problem, options=OPTIONS)


def _slab_motion(mesh):
    """The core-widening motion (the core is 0.22 um thick), and the step."""
    nodes0 = np.asarray(mesh.nodes, float)
    v = _widening(nodes0, 0.0, 0.3e-6)
    h = 1e-3 * _edge(_slab_modes(_slab(mesh, nodes0), [F_S]))
    return nodes0, v, h


@pytest.mark.parametrize("polarization", ["Ez", "Hz"])
def test_the_kerr_and_free_carrier_overlaps_follow_the_moving_line(
    slab_mesh, polarization
):
    nodes0, v, h = _slab_motion(slab_mesh)

    def figures(model):
        mode = _slab_modes(model, [F_S], polarization)
        g = gfem.kerr_nonlinearity(model, mode).gamma_nl[0]
        fc = gfem.free_carriers(model, mode)
        return jnp.stack(
            [jnp.real(g), jnp.imag(g), fc.overlap[0], fc.area, fc.generation[0]]
        )

    got, fd = _directional(figures, lambda n: _slab(slab_mesh, n), nodes0, v, h)
    assert got == pytest.approx(fd, rel=GATE, abs=0)


@pytest.mark.parametrize("polarization", ["Ez", "Hz"])
def test_the_raman_gain_follows_the_moving_line(slab_mesh, polarization):
    nodes0, v, h = _slab_motion(slab_mesh)

    def figures(model):
        mode = _slab_modes(model, [PUMP, rc.F_S], polarization)
        # the Stokes gain of the first wave on the second (nonzero: the two
        # waves' fields are nearly parallel, so the isotropic part counts)
        return gfem.raman_gain(model, mode).gain[1, 0][None]

    got, fd = _directional(figures, lambda n: _slab(slab_mesh, n), nodes0, v, h)
    assert got == pytest.approx(fd, rel=GATE, abs=0)


@pytest.mark.parametrize("polarization", ["Ez", "Hz"])
def test_the_coupling_tensor_follows_the_moving_line(slab_mesh, polarization):
    nodes0, v, h = _slab_motion(slab_mesh)
    grid = [F_S, 1.02 * F_S]

    def figures(model):
        mode = _slab_modes(model, grid, polarization)
        g = gfem.kerr_coupling(model, mode).gamma_nl
        # moduli: the rows' phases carry no node derivative
        return jnp.stack([jnp.sum(jnp.abs(g) ** 2), jnp.abs(g[0, 1, 1, 0]) ** 2])

    got, fd = _directional(figures, lambda n: _slab(slab_mesh, n), nodes0, v, h)
    assert got == pytest.approx(fd, rel=GATE, abs=0)


# --- a rigid rotation of an Hz line -----------------------------------------------


def _turn(phi):
    """The rotation by ``phi`` about :math:`z`, ``(3, 3)``."""
    c, s = np.cos(phi), np.sin(phi)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def _crystal(mesh, nodes, axes):
    """The slab with a cubic Kerr and Raman core along ``axes`` (or isotropic)."""
    kwargs = {} if axes is None else {"nonlinear_anisotropy": 2.5, "axes": axes}
    symmetry = "isotropic" if axes is None else "cubic"
    core = gfem.Material(
        eps_r=3.476**2,
        nonlinear_index=6e-18,
        raman_spectrum=rc.flat_spectrum(6e-14, symmetry=symmetry),
        **kwargs,
    )
    return gfem.Model(
        mesh.with_nodes(nodes),
        materials={"core": core, "clad": gfem.Material(eps_r=1.444**2)},
        ports=[gfem.WavePort("p1", "port1", pec_edges=("outer",))],
    )


def _crystal_figures(model, modes):
    g = gfem.kerr_nonlinearity(model, modes[0]).gamma_nl[0]
    return jnp.stack([jnp.real(g), gfem.raman_gain(model, modes).gain[1, 0]])


def _hz_waves(model):
    return [
        _slab_modes(model, [f], "Hz")
        for f in (PUMP, rc.F_S)  # one result per wave: the gain reads both
    ]


# the crystal's axes turned 20 degrees about z: off the 0 and 45 degree
# extrema of the cubic terms, where their derivative in the angle vanishes
AXES = _turn(np.deg2rad(20.0))


@pytest.mark.parametrize("axes", [None, AXES], ids=["isotropic", "crystal"])
def test_a_rigid_rotation_of_an_hz_line_turns_its_field_with_the_crystal(
    slab_mesh, axes
):
    r"""A rotation of the mesh by :math:`\varphi` rotates the mode's field.

    The overlap then reads :math:`R_\varphi E` against the crystal axes
    :math:`A`, which is :math:`E` against :math:`R_{-\varphi}A`: the node
    derivative along the rotation is minus the derivative in the angle of the
    axes, with the mode held. Isotropic terms do not see the turn: their
    derivative along the rotation vanishes, the stretch being of second order.
    """
    # the mesh tilted by 30 degrees: the line's nodes have both components,
    # so the rotation moves each of them along the line and across it
    nodes0 = np.asarray(slab_mesh.nodes, float) @ _turn(np.deg2rad(30.0))[:2, :2].T
    # z x X, m per radian
    v = np.stack([-nodes0[:, 1], nodes0[:, 0]], axis=1)

    def objective(nodes):
        model = _crystal(slab_mesh, nodes, axes)
        return _crystal_figures(model, _hz_waves(model))

    jac = np.asarray(jax.jacrev(objective)(jnp.asarray(nodes0)))
    got = np.tensordot(jac, v, axes=([-2, -1], [0, 1]))
    if axes is None:
        # the per-node terms of the rotation cancel down to the rounding of
        # the adjoint's sums (1e-16 per term over ~1e2 nodes) and the eigen
        # backward error (1e-12): gate 1e-10 of the sum of their moduli
        scale = np.tensordot(np.abs(jac), np.abs(v), axes=([-2, -1], [0, 1]))
        assert np.all(scale > 0)
        assert np.all(np.abs(got) <= 1e-10 * scale)
        return
    model0 = _crystal(slab_mesh, nodes0, axes)
    waves = _hz_waves(model0)

    def turned(phi):
        rows = axes @ _turn(phi).T  # each axis rotated by phi
        return np.asarray(_crystal_figures(_crystal(slab_mesh, nodes0, rows), waves))

    # FD4 in the angle with the mode held: the figures are quartic in cos and
    # sin, so f^(5) <= 4^5 |f|; at h = 1e-3 rad the truncation is
    # 4^5 h^4 / 30 = 3e-11 of |f| and the rounding 1e-16 / h = 1e-13
    h = 1e-3
    f = [turned(t * h) for t in (2, 1, -1, -2)]
    reference = -(-f[0] + 8 * f[1] - 8 * f[2] + f[3]) / (12 * h)
    assert np.all(np.abs(reference) > 1e-3 * np.abs(f[1]))  # off the extrema
    # the adjoint holds the eigen backward error of 1e-12 relative, the
    # reference 3e-11: gate 1e-8
    assert got == pytest.approx(reference, rel=1e-8, abs=0)


# --- what still refuses ------------------------------------------------------------


def _traced(mesh, build):
    """``jax.grad`` of ``build(nodes)`` over the mesh's nodes."""
    return jax.grad(build)(jnp.asarray(mesh.nodes))


def test_the_hz_mode_itself_differentiates_the_nodes(slab_mesh):
    nodes0, v, h = _slab_motion(slab_mesh)

    def figures(model):
        mode = gfem.solve(
            model, gfem.PortMode("p1", [F_S], polarization="Hz"), options=OPTIONS
        )
        return jnp.stack([jnp.imag(mode.gamma[0]) * 1e-6])

    got, fd = _directional(figures, lambda n: _slab(slab_mesh, n), nodes0, v, h)
    assert got == pytest.approx(fd, rel=GATE, abs=0)


def test_second_order_overlaps_refuse_traced_line_nodes(slab_mesh):
    d = np.zeros((3, 6))
    d[2, 2] = 25e-12
    for owner in ("three_wave_coupling", "second_harmonic"):

        def objective(nodes, owner=owner):
            model = _slab(slab_mesh, nodes, tensor=d)
            pump = _slab_modes(model, [F_S])
            harm = _slab_modes(model, [2 * F_S])
            if owner == "second_harmonic":
                return jnp.real(gfem.second_harmonic(model, pump, harm).kappa[0])
            return jnp.real(
                gfem.three_wave_coupling(model, [pump, harm]).kappa[0, 0, 0]
            )

        with pytest.raises(NonDifferentiableError, match=owner):
            _traced(slab_mesh, objective)


def test_a_staged_line_overlap_refuses_jit(slab_mesh):
    nodes0 = jnp.asarray(slab_mesh.nodes)
    mode = _slab_modes(_slab(slab_mesh, nodes0), [F_S])

    @jax.jit
    def staged(nodes):
        model = _slab(slab_mesh, nodes)
        return jnp.real(gfem.kerr_nonlinearity(model, mode).gamma_nl[0])

    with pytest.raises(TypeError, match=r"jax\.jit"):
        staged(nodes0)


def _grid_guide(mesh, nodes, region):
    from gfem import design

    grid = design.LayerGrid(mesh, region, pitch=0.5e-3)
    pixels = jnp.full(grid.shape, 0.5)
    field = gfem.MaterialField.interpolate(
        grid.to_elements(pixels),
        gfem.Material(eps_r=6.0),
        gfem.Material(eps_r=8.0),
        scheme="linear",
    )
    base = lpc.guide(mesh.with_nodes(nodes), 6.0, 6.0)
    return base.replace(materials=base.materials | {region: field})


@pytest.mark.filterwarnings("ignore:LayerGrid:UserWarning")
def test_a_layer_grid_beside_the_line_refuses_and_one_away_from_it_does_not(
    guide_mesh,
):
    def gamma(region):
        def objective(nodes):
            mode = _mode(_grid_guide(guide_mesh, nodes, region), "Ez")
            return jnp.imag(mode.gamma[0])

        return objective

    nodes0 = jnp.asarray(guide_mesh.nodes)
    # core1 touches port1: its pixels are sampled at points that move
    with pytest.raises(NonDifferentiableError, match=r"layer grid of 'core1'"):
        jax.grad(gamma("core1"))(nodes0)
    # core2 does not: the mode never reads it
    grad = np.asarray(jax.grad(gamma("core2"))(nodes0))
    assert np.isfinite(grad).all()
    assert np.abs(grad).max() > 0


def test_a_symmetry_plane_cutting_the_line_refuses(tmp_path):
    path = write_slab(
        tmp_path / "half.msh", 0.4, 0.4, h_core=0.2, h_clad=0.2, half=True
    )
    mesh = gfem.Mesh.from_gmsh(path, length_unit="um")

    def objective(nodes):
        model = gfem.Model(
            mesh.with_nodes(nodes),
            materials={"core": gfem.Material(eps_r=4.0), "clad": gfem.Material()},
            boundaries=(gfem.Absorbing("outer"),),
            ports=(gfem.WavePort("p1", "port1"), gfem.WavePort("p2", "port2")),
            symmetry_planes=gfem.SymmetryPlane("y", "PEC", position=0.0),
        )
        mode = gfem.solve(
            model, gfem.PortMode("p1", [3e14], polarization="Ez"), options=OPTIONS
        )
        return jnp.imag(mode.gamma[0])

    with pytest.raises(
        NonDifferentiableError, match=r"symmetry planes.*symmetry_planes out"
    ):
        jax.grad(objective)(jnp.asarray(mesh.nodes))
