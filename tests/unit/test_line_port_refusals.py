r"""What a bent line port refuses: a layer grid beside the line.

The bent line's form carries the bend metric at the nodes, but a layer grid's
density is read per quadrature point of the unbent line, so the region is
refused by name instead of read with the wrong metric.
"""

import bend_cases as bc
import jax.numpy as jnp
import pytest

import gfem
from gfem import design


@pytest.mark.filterwarnings("ignore:LayerGrid:UserWarning")
def test_a_layer_grid_beside_a_bent_line_is_refused_by_name(tmp_path):
    model = bc.line_port_model(tmp_path / "wr90.msh", bc.WR90_A)
    grid = design.LayerGrid(model.mesh, "left", pitch=bc.WR90_A * 1e-3 / 4)
    field = gfem.MaterialField.interpolate(
        grid.to_elements(jnp.full(grid.shape, 0.5)),
        gfem.Material(eps_r=2.0),
        gfem.Material(eps_r=4.0),
        scheme="linear",
    )
    model = model.replace(materials=model.materials | {"left": field})
    problem = gfem.PortMode(
        "p1",
        (bc.WR90_F,),
        bend=bc.line_port_bend(30.0, bc.WR90_A),
        polarization="Ez",
    )
    with pytest.raises(
        NotImplementedError, match=r"region 'left' beside the bent line port"
    ):
        gfem.solve(model, problem, options=gfem.SolverOptions(order=3, threads=1))
