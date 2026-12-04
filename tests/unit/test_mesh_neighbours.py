"""Face matching in the mesh import, checked against a dictionary-of-faces oracle."""

from pathlib import Path

import numpy as np
import pytest
from scipy.spatial import Delaunay

from gfem.mesh import _TET_FACES, _TRI_EDGES, _segment_neighbours, _triangle_neighbours

PATH = Path("m.msh")


def _expected(points, cells, local, facets):
    """Per facet: the cell on its negative side and on its positive side, by a dict."""
    owners = {}
    for c, cell in enumerate(cells):
        for k, side in enumerate(local):
            owners.setdefault(frozenset(cell[side].tolist()), []).append((c, cell[k]))
    out = np.full((len(facets), 2), -1, dtype=np.int64)
    for i, f in enumerate(facets):
        a = points[f[0]]
        if len(f) == 3:
            normal = np.cross(points[f[1]] - a, points[f[2]] - a)
        else:
            t = points[f[1]] - a
            normal = np.array([t[1], -t[0]])
        for c, opposite in owners.get(frozenset(f.tolist()), []):
            out[i, int(normal @ (points[opposite] - a) > 0)] = c
    return out


def _facets(cells, local, rng):
    sides = np.unique(
        np.sort(cells[:, local].reshape(-1, local.shape[1]), axis=1), axis=0
    )
    pick = sides[rng.random(len(sides)) < 0.5]
    pick = np.concatenate([pick, pick[:3, ::-1]])  # duplicates, reversed
    pick = rng.permuted(pick, axis=1)  # either orientation
    return pick[rng.permutation(len(pick))]


@pytest.mark.parametrize("seed", range(5))
def test_each_triangle_finds_the_tetrahedra_behind_and_in_front(seed):
    rng = np.random.default_rng(seed)
    points = rng.random((200, 3))
    tets = rng.permuted(Delaunay(points).simplices, axis=1)
    tris = _facets(tets, _TET_FACES, rng)
    np.testing.assert_array_equal(
        _triangle_neighbours(points, tets, tris, PATH),
        _expected(points, tets, _TET_FACES, tris),
    )


@pytest.mark.parametrize("seed", range(5))
def test_each_segment_finds_the_triangles_on_its_left_and_right(seed):
    rng = np.random.default_rng(seed)
    points = rng.random((200, 2))
    tris = rng.permuted(Delaunay(points).simplices, axis=1)
    lines = _facets(tris, _TRI_EDGES, rng)
    np.testing.assert_array_equal(
        _segment_neighbours(points, tris, lines, PATH),
        _expected(points, tris, _TRI_EDGES, lines),
    )


POINTS = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1], [0, 0, -1.0]])
TETS = np.array([[0, 1, 2, 3], [0, 2, 1, 4]])


def test_no_triangles_gives_an_empty_table():
    nb = _triangle_neighbours(POINTS, TETS, np.empty((0, 3), np.int64), PATH)
    assert nb.shape == (0, 2)
    assert nb.dtype == np.int64


@pytest.mark.parametrize(
    ("tets", "tris", "message"),
    [
        (TETS, [[1, 3, 4]], "surface triangle 0 is not a face of any tetrahedron"),
        (np.empty((0, 4), np.int64), [[0, 1, 2]], "surface triangle 0 is not a face"),
        ([*TETS, TETS[0]], [[0, 1, 3]], "shared by more than two tetrahedra"),
        ([[0, 1, 2, 3], [0, 2, 1, 3]], [[0, 1, 2]], "overlap on the same side"),
    ],
)
def test_a_nonconforming_surface_raises_naming_the_file(tets, tris, message):
    with pytest.raises(ValueError, match=rf"^m\.msh: .*{message}"):
        _triangle_neighbours(POINTS, np.asarray(tets), np.asarray(tris), PATH)
