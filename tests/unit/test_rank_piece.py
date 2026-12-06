"""A rank's piece of a field: columns padded to one shape on all ranks."""

import numpy as np

from gfem._engine.fields import rank_piece
from gfem._field_kernels import padded_piece


def test_one_process_returns_the_columns_and_never_asks_the_width():
    columns = np.arange(6.0).reshape(3, 2)

    def width():
        raise AssertionError("the width is a collective under ranks only")

    assert rank_piece(columns, width, None) is columns


def test_under_ranks_zero_rows_pad_the_columns_to_the_width():
    columns = np.array([[1 + 2j, 3], [4, 5j]])
    piece = rank_piece(columns, lambda: 4, object())
    want = np.array([[1 + 2j, 3], [4, 5j], [0, 0], [0, 0]])
    assert piece.dtype == complex
    np.testing.assert_array_equal(piece, want)


def test_a_real_piece_keeps_the_dtype_asked():
    piece = rank_piece(np.ones((1, 2)), lambda: 3, object(), dtype=float)
    assert piece.dtype == float
    np.testing.assert_array_equal(piece, [[1, 1], [0, 0], [0, 0]])


def test_padded_piece_puts_the_gradient_first_and_zeros_after():
    grad = np.array([1 + 2j, 3.0, -4j])
    piece = padded_piece(grad, (5,))
    np.testing.assert_array_equal(piece[:3], grad)
    # structural zeros: the padding is never written
    assert not piece[3:].any()


def test_padded_piece_is_complex_at_the_shape_asked():
    piece = padded_piece(np.array([1.0, 2.0]), (4,))
    assert piece.dtype == complex
    assert piece.shape == (4,)
