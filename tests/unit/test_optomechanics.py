r"""`gfem.optomechanical_overlap`: the optomechanical overlap of a displacement.

The optical section is a layered slab (a 0.6 um film of index 3.48 between
oxide, layers along y, side walls ``left`` and ``right``); the displacement is an
exact field on a native 2D mesh of the same extent, built by
`optomechanics_cases.displacement` (the test helper of this file: an analytic
field on a 2D mesh as a `gfem.FieldMap`). The film's dilation
:math:`u = (0, y - y_c, 0)` has a closed form from the exact slab dispersion: it
moves the two interfaces, :math:`\delta n_\mathrm{MB} = d\,\partial
n_\mathrm{eff}/\partial d`, and strains the film by :math:`S_{yy} = 1`,
:math:`\delta n_\mathrm{PE} = \sum_i \partial n_\mathrm{eff}/\partial
\varepsilon_{ii}\,\Delta\varepsilon_{ii}`, :math:`\Delta\varepsilon_{ii} =
-n^4 p_{iy}`. PEC side walls keep the TE mode the 1D slab's; natural walls leave
the TM mode (the second mode of that section, the first being a hybrid with
:math:`x` structure) the 1D slab's.
"""

import dataclasses

import electro_optic_cases as eo
import finite_differences as fd
import jax
import jax.numpy as jnp
import numpy as np
import optomechanics_cases as oc
import pytest
import scipy.constants

import gfem
from gfem._field import FieldMap

D = oc.FILM * 1e-6
EPS = oc.N_FILM**2
P = oc.cubic_p()
FREQUENCY = eo.FREQUENCY
#: The slab mesh's edge-length factors of the closed-form checks (film edge
#: 0.08 factor um) and the rough one of the identities and refusals.
COARSE, FINE, ROUGH = 2.0, 1.0, 3.0


def _film(**kw):
    return gfem.Material(eps_r=EPS, photoelastic_tensor=P, **kw)


def _overlap(model, u, **kw):
    return gfem.optomechanical_overlap(model, u, port="p", frequency=FREQUENCY, **kw)


@pytest.fixture(scope="module")
def mechanical(tmp_path_factory):
    return oc.mechanical_mesh(tmp_path_factory.mktemp("om") / "mechanical.msh")


@pytest.fixture(scope="module")
def slabs(tmp_path_factory):
    """The slab meshes by edge factor, built on first use."""
    path = tmp_path_factory.mktemp("om_slab")
    made = {}

    def get(factor):
        if factor not in made:
            made[factor] = oc.slab(path / f"slab{factor}.msh", factor)
        return made[factor]

    return get


@pytest.fixture(scope="module")
def dilation(mechanical):
    """The dilation :math:`u_y = y - y_c` of the film about its middle, film only."""
    return oc.displacement(
        mechanical,
        ("film",),
        gradients=[(0, 0), (0, 1), (0, 0)],
        offsets=(0.0, -D / 2, 0.0),
    )


@pytest.fixture(scope="module")
def rough(slabs):
    return slabs(ROUGH)


# --- closed form ---------------------------------------------------------------------

#: Polarization -> (which mode of the section, the film's strained permittivity
#: components with the photoelastic constant that acts on S_yy = 1, whether the
#: side walls are PEC).
_POLARIZATIONS = {
    "TE": (1, ((0, oc.P12),), True),
    "TM": (2, ((1, oc.P11), (2, oc.P12)), False),
}
#: Gates of the errors (a relative error of the overlap's parts, an absolute one
#: of n_eff), per polarization and edge factor: 3x the errors measured on this
#: mesh pair. The meshes come from netgen at test time, so another netgen or
#: platform can place the nodes differently at the same edge lengths; the errors
#: fall as ~h^3 (the ratios of the next test), so a mesh whose effective edge is
#: sqrt(2) longer has 2^1.5 = 2.8x the error and still passes, while a mesh a
#: whole level coarser (~10x) fails. The convergence test below is the check that
#: holds whatever the mesher. Measured, factor 2 then 1: TE n_eff 4.6e-4, 3.1e-5;
#: moving boundary 1.3e-2, 1.3e-3; photoelastic 5.7e-4, 3.9e-5. TM n_eff 5.0e-5,
#: 4.4e-6; moving boundary 2.6e-3, 2.7e-4; photoelastic 1.6e-4, 1.2e-5.
_GATES = {
    ("TE", COARSE): {"n_eff": 1.4e-3, "moving_boundary": 4e-2, "photoelastic": 1.7e-3},
    ("TE", FINE): {"n_eff": 1e-4, "moving_boundary": 4e-3, "photoelastic": 1.2e-4},
    ("TM", COARSE): {"n_eff": 1.5e-4, "moving_boundary": 8e-3, "photoelastic": 5e-4},
    ("TM", FINE): {"n_eff": 1.4e-5, "moving_boundary": 8e-4, "photoelastic": 3.6e-5},
}


def _exact(polarization):
    eps = (EPS,) * 3
    _, strained, _ = _POLARIZATIONS[polarization]
    return {
        "n_eff": oc.slab_n_eff(eps, D, polarization),
        "moving_boundary": D * oc.thickness_derivative(eps, D, polarization),
        "photoelastic": sum(
            oc.eps_derivative(eps, D, polarization, axis) * (-(EPS**2) * p)
            for axis, p in strained
        ),
    }


@pytest.fixture(scope="module")
def measured(slabs, dilation):
    """The overlaps of the film dilation on the closed-form meshes, by (pol, factor)."""
    made = {}

    def get(polarization, factor):
        key = polarization, factor
        if key not in made:
            mode, _, pec = _POLARIZATIONS[polarization]
            model = oc.model(slabs(factor), _film(), pec=pec)
            made[key] = _overlap(model, dilation, mode=mode)
        return made[key]

    return get


def _errors(got, polarization):
    exact = _exact(polarization)
    return {
        "n_eff": abs(float(got.n_eff) - exact["n_eff"]),
        "moving_boundary": abs(got.moving_boundary / exact["moving_boundary"] - 1),
        "photoelastic": abs(got.photoelastic / exact["photoelastic"] - 1),
    }


@pytest.mark.parametrize("factor", [COARSE, FINE], ids=["coarse", "fine"])
@pytest.mark.parametrize("polarization", ["TE", "TM"])
def test_the_film_dilation_matches_the_slab_closed_form(measured, polarization, factor):
    # The film (index 3.48, 0.6 um) dilated about its middle: d -> d (1 + alpha),
    # the oxide fixed, and S_yy = alpha. First order in alpha at the fixed
    # frequency, so dn/dalpha = d dn/dd + sum_i dn/d(eps_ii) (-n^4 p_iy). The
    # closed form is the exact dispersion (a root of the transcendental
    # equation), differentiated by fourth-order central differences (truncation
    # ~1e-12, round-off ~1e-13); the gap is the mode's discretization. Gates
    # are 3x the measured errors of `_GATES`.
    got = measured(polarization, factor)
    gate = _GATES[polarization, factor]
    for name, error in _errors(got, polarization).items():
        assert error < gate[name], (polarization, factor, name, error)
    # the parts add, and both are real for a real displacement
    np.testing.assert_allclose(got.total, got.moving_boundary + got.photoelastic)
    assert abs(got.moving_boundary.imag) < 1e-12 * abs(got.moving_boundary)
    assert abs(got.photoelastic.imag) < 1e-12 * abs(got.photoelastic)
    assert got.mode == _POLARIZATIONS[polarization][0]


@pytest.mark.parametrize("polarization", ["TE", "TM"])
def test_halving_the_edge_length_cuts_every_error_at_least_fivefold(
    measured, polarization
):
    # Measured ratios (factor 2 over factor 1): TE 15 (n_eff), 9.8 (moving
    # boundary), 15 (photoelastic); TM 11, 9.6, 13. The mesh-limited errors
    # fall as a power of the edge, ~h^3 here; the gate is about half the
    # smallest measured ratio.
    coarse = _errors(measured(polarization, COARSE), polarization)
    fine = _errors(measured(polarization, FINE), polarization)
    for name in coarse:
        assert coarse[name] / fine[name] > 5, (polarization, name)


# --- identities ----------------------------------------------------------------------


def test_the_moving_boundary_part_equals_the_gradient_through_the_node_map(
    slabs, dilation
):
    # The public pattern: jax.grad of n_eff through mesh.with_nodes(nodes + a W),
    # W the film's dilation written on every node from the analytic field (the
    # nodes with y in the film, front and back alike), not through FieldMap
    # sampling. Same solve and same adjoint, contracted in another order (the
    # chain through `with_nodes` against one gradient dotted with W), so the two
    # differ by round-off of sums of ~1e3 terms: measured 1e-16 relative on one
    # thread; the gate 1e-10 covers the eigen-solve's thread-order noise (6e-14
    # relative on 8 threads) with margin.
    mesh = slabs(COARSE)
    model = oc.model(mesh, _film())
    nodes = np.asarray(mesh.nodes)
    y = nodes[:, 1]
    in_film = np.abs(y - D / 2) <= D / 2 + 1e-12
    w = np.zeros_like(nodes)
    w[in_film, 1] = y[in_film] - D / 2

    def n_eff(a):
        moved = model.replace(mesh=mesh.with_nodes(jnp.asarray(nodes + a * w)))
        out = gfem.solve(moved, gfem.PortMode("p", FREQUENCY))
        return jnp.real(out.n_eff[0])

    expected = float(jax.grad(n_eff)(0.0))
    got = _overlap(model, dilation).moving_boundary
    np.testing.assert_allclose(got.real, expected, rtol=1e-10, atol=0)
    assert abs(got.imag) < 1e-12 * abs(got.real)


def _everywhere(mechanical):
    """:math:`u = (x, y, 0)` on every region: the whole section scales, walls too."""
    return oc.displacement(
        mechanical, ("below", "film", "above"), gradients=[(1, 0), (0, 1), (0, 0)]
    )


def test_a_dilation_of_the_whole_nondispersive_section_gives_n_g_minus_n_eff(slabs):
    # u = (x, y, 0) everywhere scales the section about the origin, the walls
    # included: the discrete problem on the scaled mesh at omega is the problem
    # on the original at omega (1 + alpha), so d n_eff / d alpha = omega d n_eff /
    # d omega = n_g - n_eff for a section of constant permittivities, with n_g
    # the exact derivative of the discrete gamma. The overlap refuses to move the
    # walls (next test), so the node gradient it contracts is read here and
    # dotted with u on every node of the section. Holds to the two derivatives'
    # round-off (a shape adjoint and a frequency derivative), measured 6e-15
    # relative; the gate 1e-10 is the thread-order noise of the eigen-solve (6e-14)
    # with margin.
    from gfem import optomechanics

    model = oc.model(slabs(COARSE), gfem.Material(eps_r=EPS))
    grad, n_eff, n_g, _ = optomechanics._node_gradient(model, "p", FREQUENCY, None)
    # the gradient is zero off the port's section, so every node can take u
    moving_boundary = np.sum(grad[:, :2] * np.asarray(model.mesh.nodes)[:, :2])
    np.testing.assert_allclose(
        moving_boundary, float(n_g) - float(n_eff), rtol=1e-10, atol=0
    )


def test_a_displacement_that_moves_the_outer_walls_raises_naming_the_node(
    rough, mechanical
):
    # the side and bottom walls are the optical domain's truncation: moving them
    # changes the mode, so the whole-section dilation is refused by name, and so
    # is the film's motion across the side walls it meets
    with pytest.raises(ValueError, match=r"moves node \(.*across the section's outer"):
        _overlap(oc.model(rough, _film()), _everywhere(mechanical))
    across = oc.displacement(
        mechanical, ("film",), gradients=[(0, 0)] * 3, offsets=(1e-9, 0.0, 0.0)
    )
    with pytest.raises(ValueError, match="truncation of the optical domain"):
        _overlap(oc.model(rough, _film()), across)


def _linear(u, v, a, b):
    """``a u + b v`` of two displacements on the same mesh (complex scalars)."""
    return FieldMap(
        {
            c: dataclasses.replace(
                u[c], coefficients=a * u[c].coefficients + b * v[c].coefficients
            )
            for c in "xyz"
        },
        label="component",
    )


def test_the_overlap_is_linear_in_the_displacement(rough, mechanical, dilation):
    # A second displacement with in-plane motion and shear strain on the film
    # (the dilation's support, so the coefficients add); complex weights. Every
    # step is linear in the coefficients, so the sides differ by round-off only
    # (measured 8e-16 relative); the gate 1e-10 is the eigen-solve's thread-order
    # noise (6e-14 relative) with margin. No u_x: the film meets the side walls,
    # which an affine u_x would move.
    other = oc.displacement(
        mechanical,
        ("film",),
        gradients=[(0.0, 0.0), (-0.4, 0.5), (1.0, 0.2)],
        offsets=(0.0, -2e-9, 3e-9),
    )
    model = oc.model(rough, _film())
    a, b = 0.7 - 0.2j, -1.3 + 0.9j
    first, second = _overlap(model, dilation), _overlap(model, other)
    both = _overlap(model, _linear(dilation, other, a, b))
    for name in ("moving_boundary", "photoelastic"):
        want = a * getattr(first, name) + b * getattr(second, name)
        np.testing.assert_allclose(getattr(both, name), want, rtol=1e-10, atol=0)
        assert abs(getattr(second, name)) > 0


def _below(mechanical):
    r"""The cladding below lifted, :math:`u_y = 10^{-3}(y + c)` (m), still at its wall.

    It is zero on the bottom wall :math:`y = -c` and lifts the interface
    :math:`y = 0` by 1.2 nm.
    """
    return oc.displacement(
        mechanical,
        ("below",),
        gradients=[(0, 0), (0, 1e-3), (0, 0)],
        offsets=(0.0, 1e-3 * oc.CLAD * 1e-6, 0.0),
    )


def test_a_displacement_of_the_cladding_alone_moves_the_boundary_and_strains_nothing(
    rough, mechanical
):
    # the cladding below lifted: no strain in the film, and only the interface
    # nodes at y = 0 of the film are in the support (the support's boundary
    # counts), which move the lower interface
    got = _overlap(oc.model(rough, gfem.Material(eps_r=EPS)), _below(mechanical))
    assert got.photoelastic == 0
    assert got.moving_boundary != 0


# --- a curved interface on two meshes ------------------------------------------------

#: The elliptic rod's edge length in the optical slab and in the air (um), and the
#: two edge lengths of its own mechanical mesh (um), on either side of the slab's.
ROD_H, ROD_AIR, ROD_MECHANICAL = 0.06, 0.2, (0.09, 0.045)
#: Gates of the rod's relative gap, coarse and fine mechanical mesh: 3x the
#: measured 5.3e-3 and 1.3e-3. The gap falls as h^2 (ratio 4.2 here, 5.2 for the
#: next halving), so a mesher that makes the mechanical edge sqrt(2) longer at the
#: same maxh doubles it and still passes; the sampling that loses the off-polygon
#: nodes gave 0.97 at both edge lengths.
ROD_GATES = (1.6e-2, 4e-3)


@pytest.fixture(scope="module")
def rod(tmp_path_factory):
    """The rod's optical model, its conforming mechanical mesh and a directory."""
    path = tmp_path_factory.mktemp("rod")
    slab, conforming = oc.rod_meshes(path, ROD_H, ROD_AIR)
    return oc.rod_optical(slab), conforming, path


def _rod_dilation(mesh):
    """:math:`u = (x, y, 0)` on the rod: every point of its boundary moves out."""
    return oc.displacement(mesh, ("rod",), gradients=[(1, 0), (0, 1), (0, 0)])


def test_a_curved_interface_on_its_own_mechanical_mesh_moves_as_on_a_conforming_one(
    rod,
):
    # The rod's boundary vertices lie on the ellipse in both meshes, so each
    # mesh's boundary is the polygon through its own vertices: a slab interface
    # node that is not a vertex of the mechanical mesh lies outside its polygon by
    # up to the chord's sagitta. Such a node still moves, by the displacement at
    # the nearest point of the mechanical boundary. The reference is the
    # conforming mesh (the slab's own rod triangles), where every interface node
    # is a mechanical vertex and reads the exact field.
    from gfem import optomechanics

    model, conforming, path = rod
    reference = _overlap(model, _rod_dilation(conforming)).moving_boundary
    gaps = []
    for h in ROD_MECHANICAL:
        mechanical = _rod_dilation(oc.rod_mechanical(path / f"rod{h}.msh", h))
        got = _overlap(model, mechanical).moving_boundary
        gaps.append(abs(got / reference - 1))
        # every node of the rod's interface moves, and no other node of the air
        setup = optomechanics._setup(
            model, "p", FREQUENCY, optomechanics._OVERLAP, mechanical
        )
        xy = setup.nodes_xy[setup.section.nodes]
        moved, _ = optomechanics._sampled_nodes(mechanical, xy, setup.section.interface)
        on_rod = oc.on_rod(xy)
        assert moved[setup.section.interface].all()
        assert not moved[~on_rod & ~setup.section.interface].any()
    assert gaps[0] < ROD_GATES[0], gaps
    assert gaps[1] < ROD_GATES[1], gaps
    # the gap falls with the mechanical edge (measured ratio 4.2 for h^2; at
    # least the first power here)
    assert gaps[0] / gaps[1] > 2, gaps


# --- gradients -----------------------------------------------------------------------


def _field_model(mesh, p):
    return oc.model(
        mesh,
        gfem.MaterialField(eps_r=jnp.asarray(EPS), photoelastic_tensor=jnp.asarray(p)),
    )


def _objective(total):
    """``|total|^2``: real, and it reads both parts of the complex overlap."""
    return jnp.abs(total) ** 2


def test_the_photoelastic_tensor_gradient_matches_finite_differences(rough, dilation):
    # The overlap is affine in the tensor (the moving-boundary part has none), so
    # the objective is quadratic in the perturbation and the fourth-order
    # difference has no truncation (J^(5) = 0); what is left is the mode solve's
    # round-off, 6e-14 relative, carried as 1.5 * 6e-14 / h. The perturbation
    # 0.03 q moves p by ~30% of p12 and the objective by order 1 over h = 1, so
    # the round-off sits at ~1e-13 against the gate of 1e-6 (measured 2e-16).
    rng = np.random.default_rng(3)

    def objective(q):
        model = _field_model(rough, P + 0.03 * q)
        return _objective(_overlap(model, dilation).total)

    q0 = jnp.zeros((6, 6))
    (d,) = fd.unit_directions(rng, (6, 6), 1)
    grad = jax.grad(objective)(q0)
    assert float(jnp.abs(grad).max()) > 0
    fd.assert_gradient_matches(objective, q0, [d], step=1.0, grad=grad)


def test_the_gradient_in_the_displacement_matches_finite_differences(rough, dilation):
    # The displacement's coefficients are inputs of the overlap (the mechanical
    # solve's output). The overlap is linear in them, |total|^2 quadratic: no
    # truncation in the fourth-order difference; the round-off is the mode
    # solve's, as above (measured 2e-15), h = 1 against a perturbation of 5e-8
    # of the coefficients. The noise leaves u_x alone: the film meets the side
    # walls, which a u_x there would move (refused).
    rng = np.random.default_rng(8)
    base = {c: dilation[c].coefficients for c in "xyz"}
    model = oc.model(rough, _film())
    noise = {c: jnp.asarray(rng.standard_normal(len(base[c]))) for c in "xyz"}
    noise["x"] = jnp.zeros_like(noise["x"])

    def objective(t):
        u = FieldMap(
            {
                c: dataclasses.replace(
                    dilation[c], coefficients=base[c] + 0.05 * t * noise[c] * 1e-6
                )
                for c in "xyz"
            },
            label="component",
        )
        return _objective(_overlap(model, u).total)

    t0 = jnp.zeros(())
    grad = jax.grad(objective)(t0)
    assert abs(float(grad)) > 0
    fd.assert_gradient_matches(objective, t0, [jnp.ones(())], step=1.0, grad=grad)


def test_the_forward_under_grad_equals_the_plain_forward(rough, dilation):
    # the same solves and sums, traced or not: only the order of the floating-point
    # sums differs (the eigen-solve's thread noise is 6e-14 relative)
    def objective(q):
        return _objective(_overlap(_field_model(rough, P + 0.03 * q), dilation).total)

    q = jnp.asarray(np.random.default_rng(4).standard_normal((6, 6)))
    value = jax.value_and_grad(objective)(q)[0]
    # two separate solves of one problem: the threaded factorization's bits
    # scatter ~1e-12 (off MKL) with the thread count; gate 1e-9, the convention
    # for two solves
    np.testing.assert_allclose(value, objective(q), rtol=1e-9, atol=0)


def test_a_traced_optical_permittivity_raises_with_the_stop_gradient_advice(
    rough, dilation
):
    def f(eps):
        film = gfem.MaterialField(eps_r=eps, photoelastic_tensor=jnp.asarray(P))
        return jnp.real(_overlap(oc.model(rough, film), dilation).total)

    with pytest.raises(gfem.NonDifferentiableError, match="optomechanical overlap"):
        jax.grad(f)(jnp.asarray(EPS))


def test_the_overlap_under_jit_equals_the_eager_one_with_a_staged_tensor(
    rough, dilation
):
    # The photoelastic tensor is staged with dataclasses.replace on a MaterialField
    # built outside the jitted function (a MaterialField built inside would stage
    # its eps_r, which the optical mode needs as a number). Same operations traced
    # or not; XLA may fuse or reorder the staged sums and the optical solves
    # repeat with the mode solve's round-off (6e-14 relative), so rtol = 1e-12
    # (the measured differences are below 1e-15).
    field = gfem.MaterialField(
        eps_r=jnp.asarray(EPS), photoelastic_tensor=jnp.asarray(P)
    )
    optical = oc.model(rough, field)

    def f(q):
        film = dataclasses.replace(field, photoelastic_tensor=jnp.asarray(P) + 0.03 * q)
        model = optical.replace(materials={**optical.materials, "film": film})
        return _objective(_overlap(model, dilation).total)

    q = jnp.asarray(np.random.default_rng(4).standard_normal((6, 6)))
    # two separate solves of one problem: the threaded factorization's bits
    # scatter ~1e-12 (off MKL) with the thread count; gate 1e-9, the convention
    # for two solves
    np.testing.assert_allclose(jax.jit(f)(q), f(q), rtol=1e-9, atol=0)
    grad = jax.grad(f)(q)
    assert float(jnp.abs(grad).max()) > 0
    # the gradient is compared at the scale of its largest entry: the entries
    # that cancel in the sums have no relative accuracy
    np.testing.assert_allclose(
        jax.jit(jax.grad(f))(q), grad, rtol=0, atol=1e-12 * float(jnp.abs(grad).max())
    )


def test_the_displacement_of_an_overlap_is_staged_under_jit(rough, dilation):
    model = oc.model(rough, _film())
    base = {c: dilation[c].coefficients for c in "xyz"}

    def f(t):
        u = FieldMap(
            {
                c: dataclasses.replace(dilation[c], coefficients=t * base[c])
                for c in "xyz"
            },
            label="component",
        )
        return _objective(_overlap(model, u).total)

    t = jnp.asarray(1.0)
    # two separate solves of one problem: the threaded factorization's bits
    # scatter ~1e-12 (off MKL) with the thread count; gate 1e-9, the convention
    # for two solves
    np.testing.assert_allclose(jax.jit(f)(t), f(t), rtol=1e-9, atol=0)
    # quadratic in t: the gradient is twice the value, a closed form of the check
    np.testing.assert_allclose(jax.jit(jax.grad(f))(t), 2 * f(t), rtol=1e-10, atol=0)


def test_a_displacement_across_the_outer_wall_raises_at_run_time_under_jit(
    rough, mechanical
):
    # the identity callback raises when the compiled function runs, under jit and
    # under jit(grad) (the runtime wraps the error of the grad's case)
    model = oc.model(rough, _film())
    across = oc.displacement(
        mechanical, ("film",), gradients=[(0, 0)] * 3, offsets=(1e-9, 0.0, 0.0)
    )

    def f(t):
        u = FieldMap(
            {
                c: dataclasses.replace(
                    across[c], coefficients=t * across[c].coefficients
                )
                for c in "xyz"
            },
            label="component",
        )
        return _objective(_overlap(model, u).total)

    t = jnp.asarray(1.0)
    for fn in (jax.jit(f), jax.jit(jax.grad(f))):
        with pytest.raises(
            (ValueError, RuntimeError), match="truncation of the optical domain"
        ):
            jax.block_until_ready(fn(t))


def test_the_optical_node_coordinates_raise_under_grad(rough, dilation):
    def f(nodes):
        moved = gfem.mesh.Mesh(nodes, rough._topology)
        return jnp.real(_overlap(oc.model(moved, _film()), dilation).total)

    with pytest.raises(
        gfem.NonDifferentiableError, match=r"node coordinates.*stop_gradient"
    ):
        jax.grad(f)(jnp.asarray(rough.nodes))


# --- the result ----------------------------------------------------------------------


def test_the_overlap_is_exported_a_pytree_and_has_a_readable_repr(rough, dilation):
    got = _overlap(oc.model(rough, _film()), dilation)
    assert isinstance(got, gfem.OptomechanicalOverlap)
    assert got.port == "p"
    assert got.frequency == FREQUENCY
    leaves, tree = jax.tree_util.tree_flatten(got)
    assert len(leaves) == 4
    again = jax.tree_util.tree_unflatten(tree, leaves)
    assert again.port == "p"
    assert again.total == got.total
    assert float(got.n_g) > float(got.n_eff) > eo.N_OX
    text = repr(got)
    assert text.startswith("OptomechanicalOverlap(port 'p', mode 1")
    assert "moving_boundary" in text


# --- refusals ------------------------------------------------------------------------


def test_a_model_that_is_no_model_or_a_displacement_that_is_no_field_map_raises(
    rough, dilation
):
    model = oc.model(rough, _film())
    with pytest.raises(TypeError, match=r"optomechanical_overlap needs a gfem\.Model"):
        _overlap(dilation, dilation)
    for bad in (None, dilation["x"], 3.0):
        with pytest.raises(TypeError, match=r"takes a displacement gfem\.FieldMap"):
            _overlap(model, bad)


def test_a_displacement_without_a_component_or_on_a_3d_mesh_raises(rough, dilation):
    model = oc.model(rough, _film())
    short = FieldMap({c: dilation[c] for c in "xy"}, label="component")
    with pytest.raises(ValueError, match=r"needs 'x', 'y' and 'z'"):
        _overlap(model, short)
    bad = dataclasses.replace(dilation["x"], mesh=rough)
    solid = FieldMap({**dict(dilation), "x": bad}, label="component")
    with pytest.raises(ValueError, match="no cross-section to overlap"):
        _overlap(model, solid)


def test_an_axial_wavenumber_between_the_windows_raises(rough, dilation):
    """q = beta is neither a forward (q ~ 0) nor a backward (q ~ 2 beta) pair."""
    model = oc.model(rough, _film())
    beta = (
        2 * np.pi * FREQUENCY * oc.slab_n_eff((EPS,) * 3, D, "TE") / scipy.constants.c
    )
    guided = FieldMap(dict(dilation), label="component", wavenumber=beta)
    with pytest.raises(
        ValueError, match=r"intermodal.*expected q = 0 \(forward\) or q = "
    ):
        _overlap(model, guided)


def test_a_model_on_a_2d_mesh_raises(mechanical, dilation):
    flat = gfem.Model(
        mechanical, materials={r: gfem.Material() for r in ("below", "film", "above")}
    )
    with pytest.raises(NotImplementedError, match=r"optomechanical_overlap.*2D mesh"):
        _overlap(flat, dilation)


def test_a_port_that_is_not_a_wave_port_or_a_sequence_of_frequencies_raises(
    rough, dilation
):
    model = oc.model(rough, _film())
    with pytest.raises(ValueError, match="no port named 'q'"):
        gfem.optomechanical_overlap(model, dilation, port="q", frequency=FREQUENCY)
    with pytest.raises(ValueError, match="one frequency"):
        gfem.optomechanical_overlap(
            model, dilation, port="p", frequency=[FREQUENCY, 2 * FREQUENCY]
        )


#: A lossy oxide cladding: loss tangent 0.05 puts the mode's attenuation some
#: 1e-2 of its index, far above the solver's round-off and far from a leaky mode.
LOSS = 0.05


def _lossy_model(rough):
    return oc.model(rough, _film(), tan_delta=LOSS)


def test_a_lossy_cladding_gives_a_complex_index_and_complex_parts(rough, dilation):
    got = _overlap(_lossy_model(rough), dilation)
    plain = _overlap(oc.model(rough, _film()), dilation)
    assert np.isrealobj(np.asarray(plain.n_eff))
    # e^{+i omega t}: a lossy mode decays
    assert np.iscomplexobj(np.asarray(got.n_eff))
    assert complex(np.asarray(got.n_eff)).imag < 0
    # n_g stays the real group index
    assert np.isrealobj(np.asarray(got.n_g))
    assert abs(got.moving_boundary.imag) > 1e-6 * abs(got.moving_boundary.real)
    assert abs(got.photoelastic.imag) > 1e-6 * abs(got.photoelastic.real)
    assert not np.allclose(got.moving_boundary, plain.moving_boundary, rtol=1e-3)
    np.testing.assert_allclose(
        got.total, got.moving_boundary + got.photoelastic, rtol=1e-15
    )


def _central(n_eff, h):
    """The complex central difference of ``n_eff(t)`` at 0, step ``h``."""
    return (n_eff(h) - n_eff(-h)) / (2 * h)


def _solved_n_eff(model):
    out = gfem.solve(model, gfem.PortMode("p", FREQUENCY))
    return complex(np.asarray(out.n_eff)[0])


def _film_dilation(mesh):
    """The film's dilation u_y = y - D/2 on the optical nodes (front and back
    faces alike); the cladding's nodes do not move."""
    nodes = np.asarray(mesh.nodes)
    y = nodes[:, 1]
    in_film = np.abs(y - D / 2) <= D / 2 + 1e-12
    w = np.zeros_like(nodes)
    w[in_film, 1] = y[in_film] - D / 2
    return nodes, w


def _assert_truncation(errors, steps, gates, ratio=("real", "imag")):
    """The error at the smaller step is under ``gates`` and the errors of the
    ``ratio`` parts follow the h^2 law of truncation (a ratio of (h1/h2)^2
    within 25%): an error that did not scale would be a wrong value, not a
    finite step."""
    big, small = steps
    for part in ("real", "imag"):
        e1, e2 = (abs(getattr(errors[h], part)) for h in (big, small))
        assert e2 < gates[part], (part, errors)
        if part in ratio:
            assert 0.75 < e1 / e2 / (big / small) ** 2 < 1.25, (part, errors)


def test_the_lossy_moving_boundary_equals_the_two_solve_central_difference(
    rough, dilation
):
    # MB = d n~_eff / d alpha of the nodes moved by alpha u (the film's
    # dilation), against the complex central difference of two full mode solves
    # at +-h u. Truncation h^2 |f'''| / 6 with f(alpha) = n~_eff of a film
    # thickness D (1 + alpha): f varies on the scale alpha ~ 1, so |f'''| ~
    # |f'| and the error is ~ h^2 |MB| / 6; round-off 1.5 delta |n| / h with
    # delta ~ 1e-12 (separate solves) and a complex eigenvalue's phase is
    # arbitrary, so both parts carry that absolute round-off.
    model = _lossy_model(rough)
    nodes, w = _film_dilation(rough)

    def n_eff(a):
        moved = model.replace(mesh=rough.with_nodes(jnp.asarray(nodes + a * w)))
        return _solved_n_eff(moved)

    got = complex(np.asarray(_overlap(model, dilation).moving_boundary))
    # Measured at h = 1e-2, 3e-3: real error 3.4e-5, 3.1e-6 (|MB| = 0.256),
    # imaginary error 2.6e-7, 2.3e-8 (Im MB = 1.0e-3): the h^2 law (ratio 11.1,
    # truncation); the round-off bound 1.5e-12 * 3.3 / 3e-3 = 1.7e-9 is far
    # below. Gates: 2x the truncation measured at 3e-3 plus that bound, rounded up.
    errors = {h: _central(n_eff, h) - got for h in (1e-2, 3e-3)}
    _assert_truncation(errors, (1e-2, 3e-3), {"real": 7e-6, "imag": 5e-8})
    assert abs(got.imag) > 1e-3 * abs(got.real)


def test_the_lossy_photoelastic_part_equals_the_two_solve_central_difference(
    rough, dilation
):
    # The film's strain S_yy = alpha changes its permittivity by
    # Delta eps_ii = -n^4 p_iy alpha (diagonal on the cubic axes), so the PE part
    # is d n~_eff / dt of two full mode solves at eps = eps_0 +- t Delta eps.
    model = _lossy_model(rough)
    got = complex(np.asarray(_overlap(model, dilation).photoelastic))
    d = -(EPS**2) * np.array([oc.P12, oc.P11, oc.P12])

    def run(t):
        def n_eff(s):
            film = gfem.Material(eps_r=tuple(EPS + s * d))
            return _solved_n_eff(oc.model(rough, film, tan_delta=LOSS))

        return _central(n_eff, t) - got

    # Steps where truncation dominates the round-off of two separate
    # factorizations (delta ~ 1e-12 relative across thread counts and MKL:
    # 1e-12 * 3.3 / 3e-3 = 1.1e-9 at the smaller step). Measured at t = 1e-2,
    # 3e-3: real error 1.6e-7, 1.4e-8 (|PE| = 0.365; ratio 11.1, the t^2 law),
    # imaginary error 2.1e-9, 1.8e-10 (Im PE = 1.4e-4). Gates at 3e-3: 2x the
    # truncation plus the round-off bound, 3e-8 (real) and 1.5e-9 (imaginary).
    # The imaginary truncation is below that round-off bound, so only the real
    # part carries the t^2 ratio assertion.
    errors = {t: run(t) for t in (1e-2, 3e-3)}
    _assert_truncation(
        errors, (1e-2, 3e-3), {"real": 3e-8, "imag": 1.5e-9}, ratio=("real",)
    )
    assert abs(got.imag) > 1e-4 * abs(got.real)


def test_the_lossy_overlap_is_linear_in_the_displacement(rough, dilation):
    # linear and never conjugated: a displacement times a complex number scales
    # the overlap by the same number (every step is linear in the coefficients;
    # round-off of sums, gate 1e-10 as for the lossless test)
    model = _lossy_model(rough)
    a = 0.6 - 0.8j
    first = _overlap(model, dilation)
    scaled = _overlap(model, _linear(dilation, dilation, a, 0))
    for name in ("moving_boundary", "photoelastic"):
        np.testing.assert_allclose(
            getattr(scaled, name), a * getattr(first, name), rtol=1e-10, atol=0
        )


def test_a_lossy_section_without_a_tensor_gives_the_moving_boundary_alone(
    rough, dilation
):
    got = _overlap(oc.model(rough, gfem.Material(eps_r=EPS), tan_delta=LOSS), dilation)
    assert got.photoelastic == 0
    # measured Im / Re = 4.0e-3 at tan_delta 0.05; the gate is a tenth of it
    assert abs(got.moving_boundary.imag) > 4e-4 * abs(got.moving_boundary.real)


def test_a_backward_pair_on_a_lossy_section_raises(rough, mechanical):
    model = _lossy_model(rough)

    def u(q):
        return oc.displacement(
            mechanical,
            ("film",),
            gradients=[(0, 0), (0, 1), (0, 0)],
            offsets=(0.0, -D / 2, 0.0),
            wavenumber=q,
        )

    forward = _overlap(model, u(0.0), mode=2)
    beta = 2 * np.pi * FREQUENCY * complex(np.asarray(forward.n_eff)).real
    beta /= scipy.constants.c
    with pytest.raises(NotImplementedError, match=r"backward pair.*lossless section"):
        _overlap(model, u(2 * beta), mode=2)


def test_the_lossy_backward_refusal_comes_before_the_two_pullbacks(
    rough, mechanical, monkeypatch
):
    # the refusal classifies the pair from the primal index, so none of the
    # node gradient's backward passes runs; a forward pair runs both
    pulls = []
    real_vjp = jax.vjp

    def counting_vjp(fun, *args, has_aux=False, **kwargs):
        if not (has_aux and fun.__name__ == "parts"):
            return real_vjp(fun, *args, has_aux=has_aux, **kwargs)
        primal, pull, aux = real_vjp(fun, *args, has_aux=True, **kwargs)

        def counted(cotangent):
            pulls.append(1)
            return pull(cotangent)

        return primal, counted, aux

    monkeypatch.setattr(jax, "vjp", counting_vjp)
    model = _lossy_model(rough)

    def u(q):
        return oc.displacement(
            mechanical,
            ("film",),
            gradients=[(0, 0), (0, 1), (0, 0)],
            offsets=(0.0, -D / 2, 0.0),
            wavenumber=q,
        )

    forward = _overlap(model, u(0.0), mode=2)
    assert len(pulls) == 2
    beta = 2 * np.pi * FREQUENCY * complex(np.asarray(forward.n_eff)).real
    beta /= scipy.constants.c
    pulls.clear()
    with pytest.raises(NotImplementedError, match=r"backward pair.*lossless section"):
        _overlap(model, u(2 * beta), mode=2)
    assert not pulls


#: The film's loss tangent in the lossy-coupling-region check.
FILM_TAN = 0.01


@pytest.mark.parametrize(
    "loss",
    [{"tan_delta": 1e-3}, {"conductivity": 1.0}],
    ids=["tan_delta", "conductivity"],
)
def test_a_lossy_film_with_a_tensor_gives_a_complex_overlap(rough, dilation, loss):
    # the coupling region may be lossy: its permittivity change reads eps~
    got = _overlap(oc.model(rough, _film(**loss)), dilation)
    assert np.iscomplexobj(np.asarray(got.photoelastic))
    assert np.asarray(got.n_eff).imag < 0


def test_the_lossy_film_photoelastic_part_equals_the_two_solve_central_difference(
    rough, dilation
):
    # The lossy film (eps~ = eps (1 - i tan), tan = 0.01) with strain S_yy =
    # alpha changes its permittivity by Delta eps_ii = -eps~^2 p_iy alpha
    # (diagonal on the cubic axes, complex, written out here from eps~), so
    # the PE part is d n~_eff / dt of two full mode solves at eps~ +- t Delta
    # eps (n_eff is holomorphic in eps~; |t Delta eps| << |Im eps~|, no gain
    # medium).
    model = oc.model(rough, _film(tan_delta=FILM_TAN))
    got = complex(np.asarray(_overlap(model, dilation).photoelastic))
    eps = EPS * (1 - 1j * FILM_TAN)
    d = -(eps**2) * np.array([oc.P12, oc.P11, oc.P12])

    def run(t):
        def n_eff(s):
            film = gfem.MaterialField(eps_r=eps + s * d, axes=np.eye(3))
            return _solved_n_eff(oc.model(rough, film))

        return _central(n_eff, t) - got

    # Steps where truncation dominates the round-off of two separate
    # factorizations (delta ~ 1e-12 relative across thread counts and BLAS,
    # |n~_eff| = 3.3: delta |n| / t = 1.1e-9 at the smaller step, 3.3e-10 at
    # the larger). Measured at t = 1e-2, 3e-3: real error 1.6e-7, 1.4e-8
    # (|PE| = 0.365; ratio 11.1, the t^2 law, 13x the round-off bound at
    # 3e-3), imaginary error 5.1e-9, 4.7e-10 (Im PE = 5.5e-3). Gates at 3e-3:
    # 2x the truncation plus the round-off bound, 3e-8 (real) and 2.1e-9
    # (imaginary). The imaginary truncation at 3e-3 is below that round-off
    # bound, so only the real part carries the t^2 ratio assertion.
    errors = {t: run(t) for t in (1e-2, 3e-3)}
    _assert_truncation(
        errors, (1e-2, 3e-3), {"real": 3e-8, "imag": 2.1e-9}, ratio=("real",)
    )
    assert abs(got.imag) > 1e-3 * abs(got.real)


def _translated(u, shift):
    """``u`` on its mesh translated by ``shift`` m along x."""
    mesh = u["x"].mesh
    moved = mesh.with_nodes(np.asarray(mesh.nodes) + np.array([shift, 0.0]))
    return FieldMap(
        {c: dataclasses.replace(u[c], mesh=moved) for c in "xyz"}, label="component"
    )


def test_neither_a_photoelastic_tensor_nor_a_node_in_the_support_raises_naming_the_port(
    rough, dilation
):
    # the film's displacement moved 1 mm away from the section: no node of the
    # section is in its support, and the model has no photoelastic tensor
    away = _translated(dilation, 1e-3)
    plain = oc.model(rough, gfem.Material(eps_r=EPS))
    with pytest.raises(
        ValueError,
        match=r"optomechanical_overlap: no element of wave port 'p'.*photoelastic",
    ):
        _overlap(plain, away)


def test_an_element_with_a_tensor_outside_the_support_raises_naming_the_region(
    rough, mechanical
):
    below = _below(mechanical)
    with pytest.raises(
        ValueError, match=r"wave port 'p'.*reading the strain.*region 'film'"
    ):
        _overlap(oc.model(rough, _film()), below)
    # and one off the mechanical mesh altogether
    with pytest.raises(ValueError, match=r"reading the strain.*outside the mesh"):
        _overlap(oc.model(rough, _film()), _translated(below, 1e-3))


def test_a_port_section_off_the_plane_z_const_raises_before_the_mode_solve(
    rough, dilation
):
    # the guide along x: the "left" face is normal to x
    oxide = gfem.Material(eps_r=eo.N_OX**2)
    sideways = gfem.Model(
        rough,
        materials={"below": oxide, "film": _film(), "above": oxide},
        boundaries=[gfem.PEC("front")],
        ports=[gfem.WavePort("p", "left")],
    )
    with pytest.raises(ValueError, match=r"optomechanical_overlap.*plane z = const"):
        _overlap(sideways, dilation)
