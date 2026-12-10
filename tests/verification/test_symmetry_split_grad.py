r"""Gradients through a split solve against the full mirrored device.

The loss is the transmission $|S[p1{\sim}z, p1]|^2$ of a plate cut at its middle
by a "both" plane, as a function of the block's relative permittivity (scaled by
one number, the design variable). The meshed port is imaged by the plane, so no
plane cuts a port surface and no sector borrows a port coefficient. The full
device is the same plate meshed by mirroring the half cell by cell, and its
port ``p2`` is the image.

Tolerances. A gradient is one more solve with the transposed operator of each
sector: the split and the full gradient are two operation sequences on the same
discrete problem, so they differ by $\kappa\epsilon$ of about $10^{-12}$ per
solve (the measured value is in the assertion message), and $10^{-7}$ leaves
five orders. The central difference of step $h$ has truncation error
$h^2 |f'''| / 6$ and round-off error $\epsilon_s |f| / h$, where $\epsilon_s$ is
the relative accuracy of one solve ($\kappa\epsilon$, measured below as the
scatter of the split and the full values); their sum is smallest at
$h^* = (3 \epsilon_s |f| / |f'''|)^{1/3}$. Measured: $f = 0.998$,
$f' = -0.01518$, $|f'''| = 7.4\times10^{-4}$, split minus full gradient
$9\times10^{-16}$, so with $\epsilon_s = 10^{-12}$ $h^* = 1.6\times10^{-3}$, and
``STEP`` $= 4\times10^{-3}$ gives truncation $2\times10^{-9}$ ($1.3\times10^{-7}$
of $|f'|$) and round-off $2.5\times10^{-10}$ ($1.6\times10^{-8}$ of $|f'|$),
both far below $10^{-5}$.
"""

import dataclasses

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from symmetry_cases import (
    D,
    F,
    L,
    W,
    plate_materials,
    plate_mesh,
    split_plate_model,
)

import gfem

OPTIONS = gfem.SolverOptions(order=1, linear_solver="direct")
BOTH_X = gfem.SymmetryPlane("x", "both")
BOTH_Z = gfem.SymmetryPlane("z", "both", position=L / 2)
POLARITY_POINT = (-0.137 * W, 0.41 * D)
#: Split against full gradients: two operation sequences, kappa * eps ~ 1e-12
#: per solve, so 1e-7 is five orders above round-off (measured below).
GRAD_RTOL = 1e-7
#: Central difference step on the scale factor, near h* (module docstring).
STEP = 4e-3
#: FD against the adjoint gradient. Truncation h^2 |f'''| / 6 and round-off
#: eps_s |f| / h are both far below 1e-5 |f'|, see the test's message.
FD_RTOL = 1e-5


def _ports(z):
    name = "p1" if z == 0.0 else "p2"
    surface = "port1" if z == 0.0 else "port2"
    return gfem.WavePort(
        name,
        surface,
        polarity=((POLARITY_POINT[0], POLARITY_POINT[1], z), "+y"),
    )


def _model(mesh, planes, ports):
    return gfem.Model(
        mesh,
        materials=plate_materials(),
        boundaries=[gfem.PEC("plates")],
        ports=ports,
        symmetry_planes=planes,
    )


def _loss(model):
    field = gfem.MaterialField.uniform("block", gfem.Material(eps_r=6.0))

    def loss(scale):
        # the block's permittivity is a design field scaled by one number
        eps = scale * jnp.asarray(field.eps_r)
        m = model.with_material("block", dataclasses.replace(field, eps_r=eps))
        m = m.replace(mesh=jax.lax.stop_gradient(m.mesh))
        result = gfem.solve(m, gfem.Driven(F[:1]), options=OPTIONS)
        return jnp.abs(result.s.values[0, 1, 0]) ** 2

    return loss


@pytest.fixture(scope="module")
def plates(tmp_path_factory):
    folder = tmp_path_factory.mktemp("grad")
    full = plate_mesh(folder / "full.msh", mirror_z=True)
    half = plate_mesh(folder / "half.msh", half_z=True)
    return {
        "full": _loss(_model(full, (), [_ports(0.0), _ports(L)])),
        "split": _loss(_model(half, (BOTH_Z,), [_ports(0.0)])),
    }


def test_v12_the_split_gradient_is_the_full_devices_and_the_finite_difference(plates):
    one = jnp.asarray(1.0)
    full_value, full_slope = jax.value_and_grad(plates["full"])(one)
    value, slope = jax.value_and_grad(plates["split"])(one)
    assert abs(float(full_slope)) > 1e-6  # the block moves the transmission
    np.testing.assert_allclose(float(value), float(full_value), rtol=1e-8)
    np.testing.assert_allclose(
        float(slope),
        float(full_slope),
        rtol=GRAD_RTOL,
        err_msg=(
            "split vs full gradient: relative discrepancy "
            f"{abs(float(slope) - float(full_slope)) / abs(float(full_slope)):.2e}"
        ),
    )
    f = plates["split"]
    h = STEP
    values = {k: float(f(one + k * h)) for k in (-2, -1, 1, 2)}
    fd = (values[1] - values[-1]) / (2 * h)
    # |f'''| from the second central stencil of the third difference
    third = (values[2] - 2 * values[1] + 2 * values[-1] - values[-2]) / (2 * h**3)
    truncation = h**2 * abs(third) / 6
    roundoff = 1e-12 * abs(float(value)) / h
    print(  # noqa: T201
        f"V12: f={float(value):.6g} f'={float(slope):.6g} fd={fd:.6g} "
        f"|f'''|~{abs(third):.3g} truncation={truncation:.2e} "
        f"roundoff={roundoff:.2e} split-full="
        f"{abs(float(slope) - float(full_slope)):.2e}"
    )
    np.testing.assert_allclose(
        fd,
        float(slope),
        rtol=FD_RTOL,
        err_msg=(
            f"finite difference: |fd - grad| / |grad| = "
            f"{abs(fd - float(slope)) / abs(float(slope)):.2e}, truncation "
            f"bound {truncation:.2e}, round-off bound {roundoff:.2e}"
        ),
    )


def test_a_gradient_through_a_borrowed_port_coefficient_is_refused(tmp_path):
    # the x plane cuts the end ports, so the sector that does not hold their
    # lead mode borrows its propagation constant: a traced permittivity would
    # change it with no gradient following
    half = plate_mesh(tmp_path / "half.msh", half_x=True, side=True)
    model = split_plate_model(half, (BOTH_X,), side=True)
    with pytest.raises(NotImplementedError, match="borrowed port coefficient"):
        jax.grad(_loss(model))(jnp.asarray(1.0))


def test_a_traced_model_with_a_cut_port_is_refused_under_jit_before_any_host_value(
    tmp_path,
):
    half = plate_mesh(tmp_path / "half.msh", half_x=True, side=True)
    model = split_plate_model(half, (BOTH_X,), side=True)
    with pytest.raises(NotImplementedError, match="borrowed port coefficient"):
        jax.jit(_loss(model))(jnp.asarray(1.0))
