"""Driven and electrostatic solves, energies and gradients on a dispersive crystal.

`eps_r` is three principal values (laws or numbers) along `axes`. The mass
piece holds the per-axis eps_inf tensor, and each law entry is its own
susceptibility piece with the coefficient mask times a_k a_k^T. The electric
energy weighs each axis with its own entry's Brillouin weight. The line is a
3 x 2 x 1 mm parallel-plate line with lumped ports at both ends; its 1 mm
"core" (x in [1, 2]) holds the crystal.
"""

import dataclasses

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import structured_meshes as sm
from finite_differences import assert_gradient_matches

import gfem
from gfem._engine import dispersion

GHZ = 1e9
OPTIONS = gfem.SolverOptions(linear_solver="direct")
FREQUENCY = 7 * GHZ


def _rotation(about_z, about_y):
    """Rows a_k of Rz(about_z) Ry(about_y): right-handed, all axes oblique."""
    cz, sz, cy, sy = np.cos(about_z), np.sin(about_z), np.cos(about_y), np.sin(about_y)
    rz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]])
    ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
    return tuple(tuple(float(x) for x in row) for row in (rz @ ry).T)


AXES = _rotation(0.5, 0.6)


def _lorentz(eps_inf, delta_eps, resonance, damping):
    return gfem.PermittivityLaw(
        eps_inf=eps_inf,
        terms=[
            gfem.Lorentz(
                delta_eps=delta_eps,
                resonance_frequency=resonance,
                damping=damping,
            )
        ],
    )


# lossless Sellmeier-like laws (a Lorentz pole without damping, far above 7 GHz)
SELLMEIER = (
    _lorentz(2.0, 1.2, 15 * GHZ, 0.0),
    _lorentz(2.4, 0.8, 20 * GHZ, 0.0),
    _lorentz(3.1, 1.6, 11 * GHZ, 0.0),
)
LOSSY = _lorentz(2.5, 2.0, 9 * GHZ, 1.5 * GHZ)


@pytest.fixture(scope="module")
def mesh(tmp_path_factory):
    path = tmp_path_factory.mktemp("line") / "line.msh"
    sm.write_msh22(path, sm.strip_line(3.0, 2.0, 1.0, (3, 1, 1), core=(1.0, 2.0)))
    return gfem.Mesh.from_gmsh(path, length_unit="mm")


def _model(mesh, core, host=4.0):
    return gfem.Model(
        mesh,
        materials={"dielectric": gfem.Material(eps_r=host), "core": core},
        boundaries=[gfem.PEC("bottom"), gfem.PEC("top")],
        ports=[
            gfem.LumpedPort("p1", "port1", "+z"),
            gfem.LumpedPort("p2", "port2", "+z"),
        ],
    )


def _solve(model, **kwargs):
    problem = gfem.Driven(frequency=[FREQUENCY], **kwargs)
    return gfem.solve(model, problem, options=OPTIONS)


def _s(model):
    return np.asarray(_solve(model).s.values)


# --- driven: the frozen tensor ------------------------------------------------------


def test_a_lossless_law_tuple_solves_as_the_frozen_tensor_at_that_frequency(mesh):
    frozen = tuple(float(np.real(complex(law(FREQUENCY)))) for law in SELLMEIER)
    got = _s(_model(mesh, gfem.Material(eps_r=SELLMEIER, axes=AXES)))
    want = _s(_model(mesh, gfem.Material(eps_r=frozen, axes=AXES, name="frozen")))
    assert np.max(np.abs(want)) > 0.01
    # the mass (eps_inf) and the susceptibility pieces sum to law_k(f) with a
    # few ulp of error (2e-16 relative each); the direct solve of this small
    # system amplifies it by its condition number, ~1e1 to 1e2 here (measured
    # 3e-15); the gate 1e-12 is the one of the scalar-law driven tests
    assert np.max(np.abs(got - want)) < 1e-12


def test_equal_lossy_laws_on_oblique_axes_solve_as_the_scalar_law(mesh):
    scalar = _s(_model(mesh, gfem.Material(eps_r=LOSSY)))
    tensor = _s(_model(mesh, gfem.Material(eps_r=(LOSSY, LOSSY, LOSSY), axes=AXES)))
    # the three projectors sum to the identity to ~2e-16, then as above
    # (measured 1.6e-15)
    assert np.max(np.abs(tensor - scalar)) < 1e-12


def test_a_number_entry_is_a_constant_principal_value(mesh):
    law = SELLMEIER[2]
    frozen = (2.7, 3.3, float(np.real(complex(law(FREQUENCY)))))
    got = _s(_model(mesh, gfem.Material(eps_r=(2.7, 3.3, law), axes=AXES)))
    want = _s(_model(mesh, gfem.Material(eps_r=frozen, axes=AXES, name="frozen")))
    assert np.max(np.abs(got - want)) < 1e-12


# --- the engine's per-axis pieces ---------------------------------------------------


def test_the_law_regions_are_one_entry_per_axis_holding_a_law(mesh):
    model = _model(mesh, gfem.Material(eps_r=(SELLMEIER[0], 9.0, LOSSY), axes=AXES))
    regions = dispersion.law_regions(model)
    assert [lr.key for lr in regions] == [("core", 0), ("core", 2)]
    assert [lr.axis for lr in regions] == [0, 2]
    for lr in regions:
        a = np.asarray(AXES[lr.axis])
        np.testing.assert_allclose(lr.projector, np.outer(a, a), atol=0)
    scalar = _model(mesh, gfem.Material(eps_r=LOSSY))
    (only,) = dispersion.law_regions(scalar)
    assert only.key == ("core", None)
    assert only.axis is None
    assert only.projector is None


def test_the_mass_and_eps_at_hold_the_per_axis_tensors(mesh):
    material = gfem.Material(eps_r=(SELLMEIER[0], 9.0, LOSSY), axes=AXES)
    model = _model(mesh, material)
    core = mesh.elements("core")
    a = np.asarray(AXES)
    omega = 2 * np.pi * FREQUENCY
    values = np.array(
        [
            complex(material.eps_r[0](FREQUENCY)),
            9.0,
            complex(material.eps_r[2](FREQUENCY)),
        ]
    )
    want = np.einsum("k,ki,kj->ij", values, a, a)
    mass = dispersion.high_frequency_eps(model)
    eps_inf = np.array([SELLMEIER[0].eps_inf, 9.0, LOSSY.eps_inf])
    np.testing.assert_allclose(
        mass[core[0]], np.einsum("k,ki,kj->ij", eps_inf, a, a), rtol=1e-14
    )
    np.testing.assert_allclose(
        dispersion.eps_at(model, omega)[core[0]], want, rtol=1e-13, atol=1e-13
    )


# --- gradients ------------------------------------------------------------------------


def _objective(mesh, make):
    def objective(p):
        result = _solve(_model(mesh, make(p)))
        return jnp.sum(jnp.abs(result.s.values[:, 1, 0]) ** 2)

    return objective


def _replace_law(law, **fields):
    return dataclasses.replace(law, **fields)


def test_gradients_reach_each_axis_s_law_parameters(mesh):
    laws = (SELLMEIER[0], LOSSY, SELLMEIER[2])

    def with_eps_inf(p):
        entries = list(laws)
        entries[1] = _replace_law(LOSSY, eps_inf=p)
        return gfem.Material(eps_r=tuple(entries), axes=AXES)

    def with_resonance(p):
        term = dataclasses.replace(LOSSY.terms[0], resonance_frequency=p)
        entries = list(laws)
        entries[1] = _replace_law(LOSSY, terms=[term])
        return gfem.Material(eps_r=tuple(entries), axes=AXES)

    # the objective is smooth in eps_inf on a scale of ~1 (the fourth-order
    # truncation h^4 J'''''/30 stays below 1e-8 for h = 1e-2), and in the
    # resonance on a scale of its linewidth, 1.5 GHz (h = 0.03 GHz)
    one = [np.ones(())]
    assert_gradient_matches(_objective(mesh, with_eps_inf), 2.5, one, step=1e-2)
    assert_gradient_matches(
        _objective(mesh, with_resonance), 9 * GHZ, one, step=0.03 * GHZ
    )


def test_the_gradient_pytree_has_an_entry_for_each_law_entry(mesh):
    laws = (SELLMEIER[0], 9.0, LOSSY)
    model = _model(mesh, gfem.Material(eps_r=laws, axes=AXES))

    def objective(m):
        return jnp.sum(jnp.abs(_solve(m).s.values[:, 1, 0]) ** 2)

    grads = jax.grad(objective)(model)
    material = grads.materials["core"]
    assert material.eps_r[1] == 9.0
    for k in (0, 2):
        assert np.isfinite(float(material.eps_r[k].eps_inf))
        assert np.isfinite(float(material.eps_r[k].terms[0].delta_eps))
        assert abs(float(material.eps_r[k].eps_inf)) > 0
    # the two axes carry their own values
    assert float(material.eps_r[0].eps_inf) != float(material.eps_r[2].eps_inf)


def _face_move(mesh, x):
    """1 mm along +x on the nodes of the grid plane at ``x`` mm, 0 elsewhere.

    The core's faces are grid planes: moving one resizes the crystal, a
    first-order change of the answer. (The strip has no node inside, so a
    move that keeps every outer face put moves no node at all.)
    """
    nodes = np.asarray(mesh.nodes, float)
    face = np.isclose(nodes[:, 0], x * 1e-3, rtol=0, atol=1e-12)
    assert face.sum() == 4
    return jnp.asarray(np.where(face[:, None], np.array([1e-3, 0.0, 0.0]), 0.0))


def _moved(mesh, shift, t):
    treedef = jax.tree_util.tree_structure(mesh)
    return jax.tree_util.tree_unflatten(treedef, [jnp.asarray(mesh.nodes) + t * shift])


def test_the_node_gradient_of_a_law_tuple_model_matches_differences(mesh):
    # the core's face at x = 2 mm moves by t mm: the crystal widens
    shift = _face_move(mesh, 2.0)
    model0 = _model(mesh, gfem.Material(eps_r=(SELLMEIER[0], LOSSY, 9.0), axes=AXES))

    def objective(t):
        result = _solve(model0.replace(mesh=_moved(mesh, shift, t)))
        return jnp.sum(jnp.abs(result.s.values[:, 1, 0]) ** 2)

    j0 = float(objective(0.0))
    grad = float(jax.grad(objective)(0.0))
    step = 2e-2
    # |S21|^2 is of order 1 (0.84) with a slope of 0.052 per mm of widening.
    # Round-off: separate direct solves differ by up to ~1e-12 relative
    # (thread counts, summation order), so a difference holds up to
    # 1.5e-12 |J| / h of noise, 6e-11 at h = 0.02: the gradient must stand
    # far above it, or the check below compares noise with noise
    noise = 1.5e-12 * abs(j0) / step
    assert abs(grad) > 1e6 * noise
    # truncation h^4 J'''''/30, measured relative to the gradient: 9.8e-7 at
    # h = 0.1, 6.0e-8 at 0.05, 1.5e-9 at 0.02 (the h^4 law); at h = 0.02 it
    # and the round-off (1.2e-9 relative) sit near 1e-9, far below the 1e-6
    # gate
    assert_gradient_matches(objective, 0.0, [np.ones(())], step=step)


# --- electric energy ------------------------------------------------------------------


def _field(model):
    problem = gfem.Driven(frequency=[FREQUENCY], excite="p1", keep_fields=True)
    return gfem.solve(model, problem, options=OPTIONS).e_field(FREQUENCY)


def _tilted():
    """Rows of Rz(0.5) Ry(0.6) Rx(0.7): each axis has a z part of 0.5 or more.

    The line's field is mostly along z, and `AXES`' second axis lies in the
    xy plane: the energy along it is ~1e-5 of the others' (measured), so it
    would check nothing.
    """
    rx = np.array(
        [[1, 0, 0], [0, np.cos(0.7), -np.sin(0.7)], [0, np.sin(0.7), np.cos(0.7)]]
    )
    m = np.asarray(_rotation(0.5, 0.6)).T @ rx
    return tuple(tuple(float(x) for x in row) for row in m.T)


TILTED = _tilted()


@pytest.fixture(scope="module")
def field(mesh):
    """A field of the line, read below in models that differ in the core only."""
    return _field(_model(mesh, gfem.Material(eps_r=LOSSY)))


def _energy(field, mesh, core):
    return gfem.electric_energy(field, model=_model(mesh, core))


def _brillouin(law):
    r"""Re d(omega eps)/d omega of a lossless one-pole law at `FREQUENCY`, by hand.

    :math:`\varepsilon = \varepsilon_\infty + \Delta f_0^2 / (f_0^2 - f^2)` and
    :math:`f \varepsilon' = 2 \Delta f^2 f_0^2 / (f_0^2 - f^2)^2`.
    """
    (term,) = law.terms
    assert term.damping == 0
    f, f0, delta = FREQUENCY, term.resonance_frequency, term.delta_eps
    gap = f0**2 - f**2
    return law.eps_inf + delta * f0**2 / gap + 2 * delta * f**2 * f0**2 / gap**2


def _axis_energies(field, mesh):
    """The core's |a_k . E|^2 energies, from constant crystals along `TILTED`.

    The energy is linear in the principal values: raising axis k from 1 to 2
    adds that axis's energy.
    """
    one = float(_energy(field, mesh, gfem.Material(eps_r=1.0))["core"])
    out = []
    for k in range(3):
        values = [1.0, 1.0, 1.0]
        values[k] = 2.0
        core = gfem.Material(eps_r=tuple(values), axes=TILTED, name=f"axis {k}")
        out.append(float(_energy(field, mesh, core)["core"]) - one)
    return np.array(out)


def test_the_energy_of_equal_laws_on_oblique_axes_is_the_scalar_law_s(mesh, field):
    scalar = _energy(field, mesh, gfem.Material(eps_r=LOSSY))
    tensor = _energy(
        field, mesh, gfem.Material(eps_r=(LOSSY, LOSSY, LOSSY), axes=TILTED)
    )
    assert float(scalar["core"]) > 0
    # Round-off of one region's energy: its tetrahedra (6 in the core, 12
    # around) of ~15 quadrature points each sum positive terms, ~(15 + n)
    # eps = 5e-15 relative; the three projectors sum to the identity to a few
    # eps. The gate 1e-13 is 20x that (measured 4.4e-16 core, 0 dielectric,
    # whose scalar and tensor coefficients are different float operations)
    np.testing.assert_allclose(tensor["core"], scalar["core"], rtol=1e-13)
    np.testing.assert_allclose(tensor["dielectric"], scalar["dielectric"], rtol=1e-13)


def test_the_energy_of_a_crystal_sums_each_axis_s_brillouin_weight(mesh, field):
    entries = (SELLMEIER[0], 9.0, SELLMEIER[2])
    got = _energy(field, mesh, gfem.Material(eps_r=entries, axes=TILTED))
    axes = _axis_energies(field, mesh)
    weights = np.array([_brillouin(SELLMEIER[0]), 9.0, _brillouin(SELLMEIER[2])])
    # distinct weights: one factor of the eps_inf tensor cannot give this sum
    assert np.ptp(weights) > 1
    # each axis energy (0.28 to 0.40 of the eps = 1 energy) is a difference
    # of two energies 4.5x it at most, each 5e-15 relative off (above): ~5e-14
    # each, ~1e-13 in the weighted sum; the gate 1e-12 is 10x that (measured
    # 6.7e-16). The dielectric as in the test above
    np.testing.assert_allclose(got["core"], weights @ axes, rtol=1e-12)
    plain = _energy(field, mesh, gfem.Material(eps_r=1.0))
    np.testing.assert_allclose(got["dielectric"], plain["dielectric"], rtol=1e-13)


def test_the_energy_gradient_reaches_each_axis_s_law(mesh, field):
    model = _model(mesh, gfem.Material(eps_r=(SELLMEIER[0], 9.0, LOSSY), axes=TILTED))
    grads = jax.grad(lambda m: gfem.electric_energy(field, model=m)["core"])(model)
    entries = grads.materials["core"].eps_r
    axes = _axis_energies(field, mesh)
    # Re d(omega eps)/d omega moves one for one with eps_inf: the derivative
    # is the axis's energy, up to the round-off of _axis_energies'
    # differences (5e-14, above; measured 6.7e-16)
    np.testing.assert_allclose(float(entries[0].eps_inf), axes[0], rtol=1e-12)
    np.testing.assert_allclose(float(entries[2].eps_inf), axes[2], rtol=1e-12)


def test_the_crystal_energy_is_quadratic_in_the_field(mesh, field):
    model = _model(mesh, gfem.Material(eps_r=(SELLMEIER[0], 9.0, LOSSY), axes=TILTED))

    def energy(scale):
        scaled = dataclasses.replace(field, coefficients=scale * field.coefficients)
        return gfem.electric_energy(scaled, model=model)["core"]

    # an exact identity of the field cotangent: the cotangent applies each
    # part's form (a matrix-free product) where the energy integrates element
    # by element, two float paths each ~5e-15 relative off (above)
    np.testing.assert_allclose(
        float(jax.grad(energy)(1.0)), 2 * float(energy(1.0)), rtol=1e-12
    )


def test_the_node_gradient_of_a_crystal_s_energy_matches_differences(mesh):
    shift = _face_move(mesh, 2.0)
    model0 = _model(mesh, gfem.Material(eps_r=(SELLMEIER[0], LOSSY, 9.0), axes=TILTED))
    scale = float(gfem.electric_energy(_field(model0), model=model0)["core"])

    def objective(t):
        model = model0.replace(mesh=_moved(mesh, shift, t))
        return gfem.electric_energy(_field(model), model=model)["core"] / scale

    grad = float(jax.grad(objective)(0.0))
    step = 2e-2
    # the core's energy over its value at t = 0: order 1, slope 0.84. Noise
    # 1.5e-12 / h as in the S-parameter node test above. Truncation,
    # measured relative to the gradient: 1.8e-6 at h = 0.1, 1.2e-7 at 0.05,
    # 3.0e-9 at 0.02 (the h^4 law), far below the 1e-6 gate at h = 0.02
    assert abs(grad) > 1e6 * 1.5e-12 / step
    assert_gradient_matches(objective, 0.0, [np.ones(())], step=step)


# --- electrostatic -------------------------------------------------------------------


def _plate(tmp_path_factory):
    path = tmp_path_factory.mktemp("plate") / "plate.msh"
    sm.write_msh22(
        path, sm.plate(4.0, 3.0, (("oxide", 0.5), ("nitride", 0.25)), (2, 2, 1))
    )
    return gfem.Mesh.from_gmsh(path, length_unit="mm")


def test_electrostatic_reads_each_axis_at_zero_frequency(tmp_path_factory):
    plate = _plate(tmp_path_factory)
    laws = (
        _lorentz(2.0, 1.7, 37 * GHZ, 2 * GHZ),
        gfem.PermittivityLaw(
            eps_inf=2.3, terms=[gfem.Debye(delta_eps=0.9, relaxation_frequency=3 * GHZ)]
        ),
        8.0,
    )
    frozen = tuple(
        float(np.real(complex(e(0.0)))) if hasattr(e, "terms") else e for e in laws
    )
    problem = gfem.Electrostatic(terminals={"top": "top"}, ground="bottom")

    def model(eps_r):
        return gfem.Model(
            plate,
            materials={
                "oxide": gfem.Material(eps_r=3.9),
                "nitride": gfem.Material(eps_r=eps_r, axes=AXES),
            },
        )

    got = gfem.solve(model(laws), problem, options=OPTIONS)
    want = gfem.solve(model(frozen), problem, options=OPTIONS)
    # the same tensor up to the principal_tensor sum, the same assembly
    np.testing.assert_allclose(got.capacitance, want.capacitance, rtol=1e-13)
    assert float(got.capacitance[0, 0]) > 0


def test_electrostatic_refuses_a_drude_entry_naming_the_axis(tmp_path_factory):
    plate = _plate(tmp_path_factory)
    drude = gfem.PermittivityLaw(
        eps_inf=1.0,
        terms=[gfem.Drude(plasma_frequency=2e15, damping=1e13)],
    )
    model = gfem.Model(
        plate,
        materials={
            "oxide": gfem.Material(eps_r=3.9),
            "nitride": gfem.Material(eps_r=(2.0, drude, 3.0), name="wire"),
        },
    )
    problem = gfem.Electrostatic(terminals={"top": "top"}, ground="bottom")
    with pytest.raises(ValueError, match=r"'wire'.*axis 1.*Drude"):
        gfem.solve(model, problem, options=OPTIONS)


# --- checks -------------------------------------------------------------------------


def test_the_fitted_range_warning_names_the_region_and_axis(mesh):
    narrow = dataclasses.replace(LOSSY, frequency_range=(1 * GHZ, 2 * GHZ))
    material = gfem.Material(eps_r=(SELLMEIER[0], narrow, 3.0), axes=AXES)
    with pytest.warns(gfem.FittedRangeWarning, match=r"region 'core'.*axis 1"):
        _solve(_model(mesh, material))


def test_an_absorbing_face_on_the_region_raises(mesh):
    model = gfem.Model(
        mesh,
        materials={
            "dielectric": gfem.Material(eps_r=4.0),
            "core": gfem.Material(eps_r=SELLMEIER, axes=AXES),
        },
        boundaries=[gfem.PEC("bottom"), gfem.Absorbing("side")],
        ports=[
            gfem.LumpedPort("p1", "port1", "+z"),
            gfem.LumpedPort("p2", "port2", "+z"),
        ],
    )
    with pytest.raises(ValueError, match=r"Absorbing.*region 'core'.*per principal"):
        _solve(model)
