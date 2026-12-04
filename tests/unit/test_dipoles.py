"""Point dipoles: their columns, emitted power and position refusals.

Coarse boxes (order 2, h = lambda/4) in a perfectly matched layer: the
emitted power is within a few percent of the bulk power there; the
closed-form gates at 3 % live in tests/verification/test_dipoles.py.
"""

from types import SimpleNamespace

import eigen_cases as ec
import free_space_cases as fsc
import numpy as np
import pml_cases
import pytest

import gfem
from gfem._engine.dipoles import PointLoads
from gfem._engine.source_columns import SourceColumns

ORDER2 = gfem.SolverOptions(order=2, linear_solver="direct")


@pytest.fixture(scope="module")
def box(tmp_path_factory):
    return gfem.Mesh.from_gmsh(
        fsc.dipole_box(tmp_path_factory.mktemp("dipole") / "box.msh")
    )


def _vacuum(mesh, **kwargs):
    return gfem.Model(
        mesh,
        materials={"air": gfem.Material(), "pml": gfem.Material()},
        pml=gfem.PML("pml"),
        **kwargs,
    )


#: A generic point inside the cube, off every face of the grid, m.
INSIDE = np.array([0.47, 0.53, 0.56]) * fsc.UM


def test_an_electric_dipole_in_vacuum_emits_its_bulk_power(box):
    p = np.array([0.0, 0.0, 1e-30])
    dipole = gfem.ElectricDipole("d", position=INSIDE, moment=p)
    result = gfem.solve(
        _vacuum(box), gfem.Driven(fsc.F0, sources=dipole), options=ORDER2
    )
    (power,) = np.asarray(result.emitted_power["d"])
    assert power / fsc.bulk_power(fsc.OMEGA0, p) == pytest.approx(1.0, abs=0.08)


# --- where a dipole may sit ---------------------------------------------------------


def _split_volume(c):
    if not ((c > 0) & (c < 1)).all():
        return "pml"
    return "air" if c[0] < 0.5 else "right"


def _split_surface(c):
    eps = 1e-9
    if abs(c[0] - 0.5) < eps and ((c > 0) & (c < 1)).all():
        # a pad off the layer (a lumped port keeps clear of it), its ring
        return "mid" if ((c[1:] > 0.25) & (c[1:] < 0.75)).all() else "ring"
    return ""


@pytest.fixture(scope="module")
def split(tmp_path_factory):
    """The box with its cube split at x = 0.5 um into "air" and "right"."""
    path = fsc.dipole_box(
        tmp_path_factory.mktemp("split") / "split.msh",
        cells=4,
        volume=_split_volume,
        surface=_split_surface,
    )
    return gfem.Mesh.from_gmsh(path)


def _split_model(mesh, right=None, **kwargs):
    materials = {"air": gfem.Material(), "pml": gfem.Material()}
    materials["right"] = gfem.Material() if right is None else right
    return gfem.Model(mesh, materials=materials, pml=gfem.PML("pml"), **kwargs)


def _at(*point, cls=gfem.ElectricDipole):
    return cls("d", position=np.array(point) * fsc.UM, moment=(0, 0, 1))


def _solve(model, dipole):
    return gfem.solve(model, gfem.Driven(fsc.F0, sources=dipole), options=ORDER2)


LOSSY_LAW = gfem.PermittivityLaw(
    terms=[gfem.Drude(plasma_frequency=1e14, damping=1e13)]
)
MID = (0.5, 0.53, 0.56)
RIGHT = (0.73, 0.53, 0.56)


@pytest.mark.parametrize(
    ("right", "point", "match"),
    [
        (gfem.Material(eps_r=2.0), MID, "interface between regions 'air', 'right'"),
        (gfem.Material(tan_delta=1e-2), RIGHT, "region 'right', which has a loss"),
        (gfem.Material(conductivity=1.0), RIGHT, "region 'right', which has a loss"),
        (
            gfem.Material(
                eps_r=gfem.PermittivityLaw(
                    terms=[gfem.Drude(plasma_frequency=1e14, damping=1e13)]
                )
            ),
            RIGHT,
            "a lossy permittivity law",
        ),
        (gfem.Material(eps_r=(1.0, 2.0, 3.0)), RIGHT, "anisotropic"),
        (None, (-0.2, 0.53, 0.56), "perfectly matched layer region 'pml'"),
        (None, (3.0, 0.5, 0.5), r"cannot be placed: Point .* outside the mesh"),
    ],
)
def test_a_dipole_refuses_a_position_without_a_bulk_power(split, right, point, match):
    with pytest.raises(ValueError, match=f"ElectricDipole 'd'.*{match}"):
        _solve(_split_model(split, right), _at(*point))


def test_a_dipole_refuses_a_material_field(split):
    model = _split_model(split)
    field = gfem.MaterialField.uniform("right", gfem.Material(eps_r=2.0))
    with pytest.raises(ValueError, match="'right', whose material is a MaterialField"):
        _solve(model.with_material("right", field), _at(*RIGHT))


def test_a_dipole_refuses_an_excluded_volume(split):
    model = _split_model(split, excluded=["right"])
    with pytest.raises(ValueError, match="not in an excluded or conductor volume"):
        _solve(model, _at(*RIGHT))


@pytest.mark.parametrize(
    ("boundary", "match"),
    [
        (gfem.PEC("mid"), "PEC face 'mid'"),
        (gfem.PMC("mid"), "PMC face 'mid'"),
        (gfem.Impedance("mid", resistance=50.0), "Impedance face 'mid'"),
    ],
)
def test_a_dipole_refuses_a_boundary_or_sheet_face(split, boundary, match):
    model = _split_model(split, boundaries=[boundary])
    with pytest.raises(ValueError, match=f"lies on the {match}.*Move it off the face"):
        _solve(model, _at(*MID))


def test_a_dipole_refuses_a_port_face(split):
    port = gfem.LumpedPort("p1", "mid", "+z", resistance=50.0)
    model = _split_model(split, ports=[port])
    with pytest.raises(ValueError, match="lumped port face 'p1'"):
        _solve(model, _at(*MID))


def test_a_dipole_refuses_the_boundary_of_the_solve_domain(split):
    # the right half excluded: x = 0.5 bounds the solve domain
    model = _split_model(split, excluded=["right"])
    with pytest.raises(ValueError, match="boundary of the solve domain"):
        _solve(model, _at(*MID))


def test_a_dipole_on_a_face_inside_one_material_is_accepted(split):
    # "mid" separates two regions of equal materials and carries no condition
    result = _solve(_split_model(split), _at(*MID))
    assert np.asarray(result.emitted_power["d"])[0] > 0


def test_a_real_permittivity_law_is_accepted(split):
    law = gfem.PermittivityLaw(
        eps_inf=2.0,
        terms=[gfem.Lorentz(delta_eps=1.0, resonance_frequency=3 * fsc.F0, damping=0)],
    )
    result = _solve(_split_model(split, gfem.Material(eps_r=law)), _at(*RIGHT))
    assert np.asarray(result.emitted_power["d"])[0] > 0


def test_a_magnetic_dipole_refuses_like_an_electric_one(split):
    with pytest.raises(ValueError, match=r"MagneticDipole 'd'.*'pml'"):
        _solve(_split_model(split), _at(-0.2, 0.5, 0.5, cls=gfem.MagneticDipole))


# --- beside ports: port waves and the power split -----------------------------------


@pytest.fixture(scope="module")
def line(tmp_path_factory):
    """The layer's TEM line (wave port at z = 0) with a lossy slab in its air."""
    path = pml_cases.slab_line(tmp_path_factory.mktemp("line") / "line.msh")
    mesh = gfem.Mesh.from_gmsh(path)
    return gfem.Model(
        mesh,
        materials={
            "air": gfem.Material(),
            "pml": gfem.Material(),
            "slab": gfem.Material(eps_r=2.0, tan_delta=0.1),
        },
        boundaries=[gfem.PEC("pec")],
        ports=[gfem.WavePort("p1", "port")],
        pml=gfem.PML("pml"),
    )


#: Along the line's E (y), between the port and the slab, off the grid's faces.
LINE_DIPOLE = gfem.ElectricDipole(
    "d", position=np.array([0.07, 0.13, 0.24]) * fsc.UM, moment=(0, 1e-28, 0)
)


def _line_solve(model, **kwargs):
    problem = gfem.Driven(fsc.F0, keep_fields=True, **kwargs)
    return gfem.solve(model, problem, options=ORDER2)


def test_a_port_and_a_dipole_on_one_factorization_equal_their_own_solves(line):
    both = _line_solve(line, sources=LINE_DIPOLE)
    port = _line_solve(line)
    dipole = _line_solve(line, excite=(), sources=LINE_DIPOLE)
    np.testing.assert_allclose(both.s.values, port.s.values, rtol=1e-12, atol=1e-14)
    np.testing.assert_allclose(both.port_waves, dipole.port_waves, rtol=1e-10)
    np.testing.assert_allclose(
        both.emitted_power["d"], dipole.emitted_power["d"], rtol=1e-10
    )
    np.testing.assert_allclose(
        both.e_field(fsc.F0, "d").coefficients,
        dipole.e_field(fsc.F0).coefficients,
        rtol=1e-10,
        atol=1e-12 * np.abs(dipole.e_field(fsc.F0).coefficients).max(),
    )
    assert dipole.s.values.shape == (1, 1, 0)
    assert both.port_waves.shape == (1, 1, 1)


def test_the_emitted_power_splits_into_ports_layer_and_losses(line):
    result = _line_solve(line, excite=(), sources=LINE_DIPOLE)
    field = result.e_field(fsc.F0)
    emitted = float(result.emitted_power["d"][0])
    guided = float(np.abs(result.port_wave("p1", "d")[0]) ** 2)
    absorbed = -float(gfem.power_flow(field, "slab", model=line))
    radiated = -float(gfem.power_flow(field, "pml", model=line))
    # what the port's Robin term takes: the power into the first element layer
    port = -float(gfem.power_flow(field, lambda c: c[:, 2] < 0.1 * fsc.UM, model=line))
    assert min(guided, absorbed, radiated) > 1e-3 * emitted
    # the discrete balance holds to round-off (measured 1e-15)
    assert (port + absorbed + radiated) / emitted == pytest.approx(1, rel=1e-8)
    # The lone TEM mode's Robin term absorbs every tangential field on the port
    # face, also the evanescent higher-order modes the dipole drives there, which
    # the modal amplitude does not count: guided falls short of what the port
    # takes by their power, a fraction of order exp(-2 kappa z) at the dipole's
    # height z, with kappa^2 = (pi / b)^2 - k0^2 for the first cut-off mode of the
    # b-wide section. Measured 7.3e-4 = 0.73 exp(-2 kappa z) here (1.1 and 0.9
    # times exp(-2 kappa z) with the dipole 0.1 um nearer or farther).
    k0 = 2 * np.pi / fsc.WAVELENGTH
    kappa = np.sqrt((np.pi / min(pml_cases.LINE_SECTION)) ** 2 - k0**2)
    height = float(np.asarray(LINE_DIPOLE.position)[2]) / fsc.UM
    assert 0 < 1 - guided / port < np.exp(-2 * kappa * height)


def test_power_flow_refuses_a_side_whose_element_layer_holds_a_dipole(line):
    # the slab's outside layer is z in [0.4, 0.5] um: the load enters the residual
    near = gfem.ElectricDipole(
        "d", position=np.array([0.07, 0.13, 0.45]) * fsc.UM, moment=(0, 1e-28, 0)
    )
    field = _line_solve(line, excite=(), sources=near).e_field(fsc.F0)
    with pytest.raises(ValueError, match="outside this side holds the dipole 'd'"):
        gfem.power_flow(field, "slab", model=line)
    # a side holding it whole counts its emission
    assert float(gfem.power_flow(field, "pml", model=line)) < 0


def test_the_adaptive_sweep_gives_the_dipole_outputs_of_the_uniform_one(line):
    band = tuple(np.linspace(0.9, 1.1, 9) * fsc.F0)

    def solve(sweep):
        problem = gfem.Driven(band, excite=(), sources=LINE_DIPOLE, sweep=sweep)
        return gfem.solve(line, problem, options=ORDER2)

    adaptive, uniform = solve("adaptive"), solve("uniform")
    np.testing.assert_allclose(
        adaptive.emitted_power["d"], uniform.emitted_power["d"], rtol=1e-5
    )
    np.testing.assert_allclose(adaptive.port_waves, uniform.port_waves, rtol=1e-5)


def test_a_port_free_dipole_solves_on_the_adaptive_sweep(box):
    band = tuple(np.linspace(0.95, 1.05, 5) * fsc.F0)
    dipole = gfem.ElectricDipole("d", position=INSIDE, moment=(0, 0, 1e-30))
    problem = gfem.Driven(band, sources=dipole, sweep="adaptive")
    result = gfem.solve(_vacuum(box), problem, options=ORDER2)
    assert result.port_waves is None
    ratio = np.asarray(result.emitted_power["d"]) / [
        fsc.bulk_power(2 * np.pi * f, np.array([0, 0, 1e-30])) for f in band
    ]
    np.testing.assert_allclose(ratio, 1.0, atol=0.08)


# --- the Purcell factor -------------------------------------------------------------


def test_the_purcell_factor_divides_by_the_bulk_power_in_the_local_material(split):
    # in "right" (eps_r = 4): P0 grows with n = 2, so the factor stays near 1
    model = _split_model(split, gfem.Material(eps_r=4.0))
    p = np.array([0.0, 0.0, 1e-30])
    dipole = gfem.ElectricDipole("d", position=np.array(RIGHT) * fsc.UM, moment=p)
    result = _solve(model, dipole)
    factor = gfem.purcell_factor(result, "d", model=model)
    bulk = fsc.bulk_power(fsc.OMEGA0, p, eps_r=4.0)
    np.testing.assert_allclose(factor, result.emitted_power["d"] / bulk, rtol=1e-8)
    assert factor.shape == (1,)


def test_the_magnetic_purcell_factor_reads_eps_r(split):
    model = _split_model(split, gfem.Material(eps_r=4.0))
    m = np.array([0.0, 1e-22, 0.0])
    dipole = gfem.MagneticDipole("m", position=np.array(RIGHT) * fsc.UM, moment=m)
    result = _solve(model, dipole)
    bulk = fsc.bulk_power(fsc.OMEGA0, m, magnetic=True, eps_r=4.0)
    np.testing.assert_allclose(
        gfem.purcell_factor(result, "m", model=model),
        result.emitted_power["m"] / bulk,
        rtol=1e-8,
    )


def test_the_purcell_factor_of_a_real_law_reads_its_value_at_each_frequency(split):
    law = gfem.PermittivityLaw(
        eps_inf=2.0,
        terms=[gfem.Lorentz(delta_eps=1.0, resonance_frequency=3 * fsc.F0, damping=0)],
    )
    model = _split_model(split, gfem.Material(eps_r=law))
    p = np.array([0.0, 0.0, 1e-30])
    dipole = gfem.ElectricDipole("d", position=np.array(RIGHT) * fsc.UM, moment=p)
    result = _solve(model, dipole)
    eps = float(np.real(law(fsc.F0)))
    bulk = fsc.bulk_power(fsc.OMEGA0, p, eps_r=eps)
    np.testing.assert_allclose(
        gfem.purcell_factor(result, "d", model=model),
        result.emitted_power["d"] / bulk,
        rtol=1e-8,
    )


def test_the_purcell_factor_needs_a_dipole(line):
    result = _line_solve(line, sources=LINE_DIPOLE)
    with pytest.raises(KeyError, match="'p1' is not a point dipole of the result"):
        gfem.purcell_factor(result, "p1", model=line)
    with pytest.raises(KeyError, match="'x' is not a point dipole"):
        gfem.purcell_factor(result, "x", model=line)


def test_the_purcell_factor_refuses_an_incident_field(line):
    wave = gfem.PlaneWave("x", theta=0.0, polarization="TM")
    s = gfem.NetworkParameters(
        values=np.zeros((1, 1, 0), complex),
        z_ref=np.full((1, 1), 50.0),
        frequency=(fsc.F0,),
        ports=("p1",),
        excited=(),
    )
    result = gfem.DrivenResult(s, sources={"x": wave})
    with pytest.raises(ValueError, match="'x' is a PlaneWave column"):
        gfem.purcell_factor(result, "x", model=line)


def test_a_magnetic_dipole_power_differentiates_by_the_nodes_of_its_element(box):
    import jax
    import jax.numpy as jnp
    from finite_differences import assert_gradient_matches

    from gfem._engine.probe import locate
    from gfem._probe import layout

    model = _vacuum(box)
    dipole = gfem.MagneticDipole("m", position=INSIDE, moment=(0, 1e-22, 1e-22))
    structure = jax.tree_util.tree_structure(box)

    def power(nodes):
        moved = model.replace(mesh=jax.tree_util.tree_unflatten(structure, [nodes]))
        result = gfem.solve(moved, gfem.Driven(fsc.F0, sources=dipole), options=ORDER2)
        return result.emitted_power["m"][0]

    # a displacement of the dipole's own four vertices: the node term of the
    # load and the operator's both act, and nothing else moves
    field = gfem.solve(
        model, gfem.Driven(fsc.F0, sources=dipole, keep_fields=True), options=ORDER2
    ).e_field(fsc.F0)
    located = locate(box, layout(field), INSIDE[None, :])
    vertices = np.asarray(box.tetrahedra)[located.tetrahedra[0]]
    direction = np.zeros(np.shape(box.nodes))
    direction[vertices] = np.random.default_rng(5).standard_normal((4, 3))
    direction /= np.linalg.norm(direction)
    # step 1e-9 m against the element size ~ 0.1 um: the fourth-order
    # truncation is ~(h/L)^4 / 30 ~ 1e-11 relative, and the solves' round-off
    # ~1.5e-15 / h per unit direction stays under 1e-6 relative of a
    # derivative of order P / L; both are below the 1e-6 gate
    assert_gradient_matches(power, jnp.asarray(box.nodes), [direction], step=1e-9)


def test_a_saved_dipole_field_keeps_its_dipole(line, tmp_path):
    near = gfem.ElectricDipole(
        "d", position=np.array([0.07, 0.13, 0.45]) * fsc.UM, moment=(0, 1e-28, 0)
    )
    problem = gfem.Driven(fsc.F0, excite=(), sources=near, keep_fields=True)
    result = gfem.Job(line, problem, ORDER2).run(tmp_path / "dipole")
    loaded = gfem.load_result(tmp_path / "dipole")
    field = loaded.e_field(fsc.F0)
    hash(field._point_sources)  # a static leaf: hashable as saved
    with pytest.raises(ValueError, match="holds the dipole 'd'"):
        gfem.power_flow(field, "slab", model=line)
    np.testing.assert_array_equal(loaded.emitted_power["d"], result.emitted_power["d"])


# --- port waves alone: Driven(source_fields=False) ----------------------------------


def test_source_fields_false_refuses_an_adaptive_incident_field():
    wave = gfem.PlaneWave("w", theta=0.2, phi=0.1, polarization="TM")
    dipole = gfem.ElectricDipole("d", position=INSIDE, moment=(0, 0, 1e-30))
    grid = (fsc.F0, 1.1 * fsc.F0, 1.2 * fsc.F0)
    with pytest.raises(NotImplementedError, match=r"sweep='uniform'.*'w'|'w'.*uniform"):
        gfem.Driven(grid, sources=[dipole, wave], sweep="adaptive", source_fields=False)
    # a uniform sweep takes both
    gfem.Driven(grid, sources=[dipole, wave], source_fields=False)


def _capacitive_line(tmp_path):
    mesh = ec.line_mesh(tmp_path, (20, 1, 1))
    return ec.line(
        mesh,
        ports=[
            gfem.LumpedPort("p1", "port1", "+z", capacitance=1e-12),
            gfem.LumpedPort("p2", "port2", "+z", capacitance=1e-12),
        ],
    )


@pytest.mark.parametrize("ported", ["none", "capacitive"])
def test_source_fields_false_needs_a_port_with_a_defined_wave(box, tmp_path, ported):
    if ported == "none":
        model, position = _vacuum(box), INSIDE
        pattern = r"model has no port"
    else:
        model, position = _capacitive_line(tmp_path), (3e-3, 1e-3, 0.5e-3)
        pattern = r"no port of the model has a defined wave"
    dipole = gfem.ElectricDipole("d", position=position, moment=(0, 0, 1e-15))
    problem = gfem.Driven(5e9, excite=(), sources=dipole, source_fields=False)
    with pytest.raises(ValueError, match=pattern):
        gfem.solve(model, problem, options=ORDER2)


def test_source_fields_false_without_an_excited_port_refuses_keep_fields():
    dipole = gfem.ElectricDipole("d", position=INSIDE, moment=(0, 0, 1e-30))
    for keep in (True, [fsc.F0]):
        with pytest.raises(ValueError, match=r"excite=\(\).*keep_fields"):
            gfem.Driven(
                fsc.F0,
                excite=(),
                sources=dipole,
                keep_fields=keep,
                source_fields=False,
            )


def test_a_dipole_without_its_field_refuses_purcell_e_field_and_far_field(line):
    result = _line_solve(line, sources=LINE_DIPOLE, source_fields=False)
    assert result.emitted_power == {}
    with pytest.raises(KeyError):
        result.emitted_power["d"]
    with pytest.raises(ValueError, match=r"source_fields=False"):
        gfem.purcell_factor(result, "d", model=line)
    with pytest.raises(ValueError, match=r"source_fields=False"):
        result.e_field(fsc.F0, "d")
    with pytest.raises(ValueError, match=r"source_fields=False"):
        gfem.far_field(result, "d", model=line, theta=0.0, phi=0.0)


class _Loads(PointLoads):
    """Point loads of two fixed columns, 1 and 2 W per unit of power scale."""

    def rhs(self, omega):
        return np.array([[1.0, 2.0], [3.0, 4.0j], [5.0, 6.0]])

    def coefficients(self, omega):
        return np.array([2.0, 3.0j])

    def power_scale(self, omega):
        return 0.5


def test_a_polarization_source_before_the_dipoles_does_not_shift_their_power_cotangent():
    # emitters in source order: a polarization source (0), dipole (1), current (2),
    # a polarization source (3); the point loads own columns 1 and 2 only, so the
    # cotangent on `emitted_power` (four entries) is sliced to entries 1 and 2
    loads = object.__new__(_Loads)
    polarized = SimpleNamespace(emitted_power=lambda omega, x: x)
    columns = SourceColumns(
        ("p", "d", "c", "q"), 3, [([0, 3], polarized), ([1, 2], loads)]
    )
    cotangent = np.array([10.0, 1.0, 2.0, 30.0])
    np.testing.assert_array_equal(columns.dipole_cotangent(cotangent), [1.0, 2.0])
    # the load is i conj(b) times the scaled cotangent; the products are reordered, so
    # they agree to a few roundings of 1.1e-16 each: 1e-14 relative
    b, scale = loads.rhs(1.0), loads.power_scale(1.0)
    got = columns.power_loads(1.0, cotangent)
    np.testing.assert_allclose(
        got[:, [1, 2]],
        1j * np.conj(b) * np.array([1.0, 2.0]) * scale,
        rtol=1e-14,
        atol=0,
    )
    assert not got[:, [0, 3]].any()
    projected = np.array([[1.0, 2.0], [0.5, -1.0]])
    reduced = columns.reduced_power_loads(1.0, projected, cotangent)
    expected = (
        1j
        * np.conj(projected)
        * (np.conj(loads.coefficients(1.0)) * np.array([1.0, 2.0]) * scale)
    )
    np.testing.assert_allclose(reduced[:, [1, 2]], expected, rtol=1e-14, atol=0)
    assert not reduced[:, [0, 3]].any()
