"""What an eigenmode problem on Floquet faces refuses, and the words it says it in.

An eigenmode reads each face's half-space as one homogeneous lossless isotropic
medium (a closed form at complex wavenumbers): any other medium, a model that
also has a wave port, a target on an order's Wood anomaly, the solvers with
no Floquet port path, and a design on the half-space's material are refused
before any solve.
"""

import types

import periodic_cases as pc
import pytest
import scipy.constants as const

import gfem
from gfem._eigen.rule import EigenmodeRule, _check_supported

UM = pc.UM
OPTIONS = gfem.SolverOptions(order=1, linear_solver="direct")
LAW = gfem.PermittivityLaw(
    eps_inf=1.0,
    terms=[gfem.Lorentz(delta_eps=1.0, resonance_frequency=1e15, damping=0.0)],
)


@pytest.fixture(scope="module")
def mesh(tmp_path_factory):
    return pc.f1_mesh(tmp_path_factory.mktemp("f1"))


def _model(mesh, sub=None, background=None):
    return gfem.Model(
        mesh,
        materials={
            "sub": gfem.Material() if sub is None else sub,
            "slab": gfem.Material(eps_r=4.0),
            "air": gfem.Material(),
        },
        boundaries=[
            gfem.Periodic(("x_min", "x_max")),
            gfem.Periodic(("y_min", "y_max")),
        ],
        ports=pc.f1_ports(),
        background=background,
    )


def _problem(target=pc.F1_FREQUENCY):
    return gfem.Eigenmode(target=target, n_modes=1)


@pytest.mark.parametrize(
    ("kind", "sub", "background"),
    [
        (
            "layered",
            None,
            gfem.Background(
                [gfem.Material(eps_r=2.25), gfem.Material()], interfaces=[-0.2 * UM]
            ),
        ),
        ("absorbing", gfem.Material(eps_r=2.0, tan_delta=0.01), None),
        ("anisotropic", gfem.Material(eps_r=(2.0, 2.0, 3.0)), None),
        ("dispersive", gfem.Material(eps_r=LAW), None),
    ],
)
def test_a_half_space_that_is_not_a_plain_dielectric_is_refused(
    mesh, kind, sub, background
):
    with pytest.raises(NotImplementedError) as caught:
        EigenmodeRule(_model(mesh, sub, background), _problem(), OPTIONS)
    assert str(caught.value) == (
        f"Eigenmode: Floquet face 'z_min' looks into a {kind} half-space; "
        "eigenmodes read a homogeneous lossless isotropic one. Solve it with "
        "Driven and fit the pole."
    )


def test_a_floquet_port_beside_a_wave_port_is_refused():
    model = types.SimpleNamespace(
        ports=[
            gfem.FloquetPort("R", "z_max", polarization="TE"),
            gfem.WavePort("W", "x_min"),
        ]
    )
    with pytest.raises(NotImplementedError) as caught:
        _check_supported(model)  # ty: ignore[invalid-argument-type]
    assert str(caught.value) == (
        "Eigenmode: the model has Floquet ports and wave ports ('W'); eigenmodes "
        "take one kind of port in this version of gfem. Solve it with Driven and "
        "fit the pole."
    )


@pytest.mark.parametrize(
    ("options", "text"),
    [
        (
            gfem.SolverOptions(device="cuda"),
            (
                "the GPU solver (device='cuda', cuDSS) has no Floquet port path "
                "in this version of gfem: use device='cpu'."
            ),
        ),
        (
            gfem.SolverOptions(linear_solver="petsc"),
            (
                "linear_solver='petsc' has no Floquet port path in this version "
                "of gfem: use linear_solver='direct' or 'bddc_gmres'."
            ),
        ),
    ],
    ids=["cuda", "petsc"],
)
def test_a_solver_with_no_floquet_path_is_refused(mesh, options, text):
    with pytest.raises(NotImplementedError) as caught:
        EigenmodeRule(_model(mesh), _problem(), options)
    assert str(caught.value) == (
        "Eigenmode: the model has Floquet ports ('R_TE', 'R_TM', 'T_TE', 'T_TM'), "
        f"and {text}"
    )


def test_a_target_on_a_wood_anomaly_is_refused(mesh):
    # the (+-1, 0) orders graze the face where kappa = 2 pi / a equals k0 (air)
    grazing = const.c / (pc.F1_A * UM)
    model = _model(mesh)
    with pytest.raises(
        ValueError, match=r"sits on the Wood anomaly of Floquet"
    ) as caught:
        gfem.solve(model, _problem(grazing), options=OPTIONS)
    message = str(caught.value)
    assert "on face 'z_" in message
    assert message.endswith(
        "where it grazes the face); move the target or the wave vector."
    )


def test_the_half_space_material_is_not_a_design(mesh):
    rule = EigenmodeRule(_model(mesh), _problem(), OPTIONS)
    assert rule.unsupported_input(("material", "sub", "eps_r")) == (
        "Eigenmode: the Floquet term reads the half-space region 'sub' behind "
        "Floquet face 'z_min'; hold it fixed"
    )
    assert rule.unsupported_input(("material", "slab", "eps_r")) is None
    # the face at the other end looks into 'air'
    assert rule.unsupported_input(("material", "air", "eps_r")) is not None
