"""The stand-in cell builders of the recipe figures against the test cases they copy.

``tools/recipe_stand_ins.py`` writes the periodic cells a recipe page reads
(``bragg_cell``, ``grating_cell``, ``slab_cell``) as copies of the meshes of
``tests/periodic_cases.py`` (C3, F2, F1), with the page's own region names. The copies
carry their own constants; this keeps them from drifting: same nodes, same
tetrahedra, same regions up to the renaming (a groove is air, the substrate and the
air above a slab are ``below`` and ``above``).
"""

from pathlib import Path

import numpy as np
import periodic_cases as pc
import pytest
import recipe_stand_ins as ri

# The geometry is the same operations on the same numbers, so the nodes are equal
# bitwise: no tolerance. (A tolerance would let a changed cell size of 1e-12 pass.)

# builder, its mesh's length unit, the test case's mesh, and the test case's region
# names as the builder calls them
CASES = {
    "bragg": (
        ri.bragg_cell,
        "mm",
        pc.c3_mesh,
        {"low": "low", "high": "high"},
    ),
    "grating": (
        ri.grating_cell,
        "um",
        lambda path: pc.f2_mesh(path, pc.F2_FINE_CELLS),
        {"sub": "substrate", "ridge": "ridge", "groove": "air", "air": "air"},
    ),
    "slab": (
        ri.slab_cell,
        "um",
        lambda path: pc.f1_mesh(path, pc.F1_FINE_CELLS),
        {"sub": "below", "slab": "slab", "air": "above"},
    ),
}


def _read(path, unit):
    import gfem

    return gfem.Mesh.from_gmsh(next(Path(path).glob("*.msh")), length_unit=unit)


@pytest.mark.parametrize("case", sorted(CASES))
def test_a_stand_in_cell_is_the_test_cases_mesh_with_the_pages_names(case, tmp_path):
    build, unit, original, names = CASES[case]
    (tmp_path / "builder").mkdir()
    (tmp_path / "case").mkdir()
    build(tmp_path / "builder")
    copy = _read(tmp_path / "builder", unit)
    source = original(tmp_path / "case")
    assert copy.imported_nodes.shape == source.imported_nodes.shape
    assert np.array_equal(copy.imported_nodes, source.imported_nodes)
    assert np.array_equal(copy.volume_elements, source.volume_elements)
    for new in sorted(set(names.values())):
        old = [o for o, n in names.items() if n == new]  # several may become one
        merged = np.concatenate([source.elements(o) for o in old])
        assert np.array_equal(np.sort(merged), np.sort(copy.elements(new))), (
            f"{case}: regions {old} -> {new}"
        )
