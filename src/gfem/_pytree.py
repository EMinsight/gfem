"""Pytree registration for gfem's frozen physics values."""

from __future__ import annotations

import dataclasses
import inspect
from collections.abc import Mapping
from typing import Any

import jax
import numpy as np

from gfem._checks import is_traced


def readonly(a: np.ndarray) -> np.ndarray:
    """A read-only C-contiguous copy of ``a`` (a frozen value's array)."""
    out = np.array(a, order="C")
    out.flags.writeable = False
    return out


def _freeze(v):
    """A hashable, equality-comparable key of a static value (arrays by content)."""
    if isinstance(v, np.ndarray):
        return ("array", v.shape, v.dtype.str, v.tobytes())
    if isinstance(v, Mapping):
        return ("mapping", tuple((k, _freeze(x)) for k, x in v.items()))
    if isinstance(v, tuple | list):
        return (type(v).__name__, tuple(_freeze(x) for x in v))
    if dataclasses.is_dataclass(v) and not isinstance(v, type):
        return (
            "dataclass",
            type(v),
            tuple((f.name, _freeze(getattr(v, f.name))) for f in dataclasses.fields(v)),
        )
    return v


class _Static:
    """A static value with a content hash and equality, whatever its type.

    JAX compares and hashes the static part of a pytree (the cache key of
    ``jit``, the structure check of ``tree.map``); NumPy arrays and dicts
    would raise there, so they travel inside this wrapper and come back
    unchanged on unflatten.
    """

    __slots__ = ("key", "value")

    def __init__(self, value):
        self.value = value
        self.key = _freeze(value)

    def __hash__(self) -> int:
        try:
            return hash(self.key)
        except TypeError:
            return id(self.value)

    def __eq__(self, other) -> bool:
        if not isinstance(other, _Static):
            return NotImplemented
        if self.value is other.value:
            return True
        try:
            return bool(self.key == other.key)
        except (TypeError, ValueError):
            return False


def _wrap(v):
    if isinstance(v, np.ndarray | Mapping):
        return _Static(v)
    if isinstance(v, tuple) and any(isinstance(x, np.ndarray | Mapping) for x in v):
        return _Static(v)
    return v


def _unwrap(v):
    return v.value if isinstance(v, _Static) else v


def register_fields[T](
    cls: type[T], children: tuple[str, ...], *, host_static: tuple[str, ...] = ()
) -> type[T]:
    """Register a frozen dataclass as a pytree.

    The ``children`` fields are subtrees (array leaves, ``None`` for absent
    values, nested gfem pytrees), keyed by attribute name; every other field
    is static and must be hashable, except a field whose class attribute is a
    ``property`` (a view of a child, which flattens through the child).
    Unflattening bypasses ``__init__``, so validation runs once, when the user
    builds the object, never on the placeholder leaves JAX passes around.

    A child named in ``host_static`` is static when it holds a NumPy array
    (a value that was concrete when the object was built) and a leaf
    otherwise (a value traced at construction): an object built from numbers
    keeps them concrete inside `jax.jit`, as `NamedValues` keeps a host zero.
    """
    names = tuple(f.name for f in dataclasses.fields(cls))  # ty: ignore[invalid-argument-type]
    # a field the class reads through a property (a view of a child) is neither
    statics = tuple(
        n
        for n in names
        if n not in children
        and not isinstance(inspect.getattr_static(cls, n, None), property)
    )

    def split(obj):
        kids, held = [], []
        for n in children:
            v = getattr(obj, n)
            if n in host_static and isinstance(v, np.ndarray):
                held.append(_Static(v))
                continue
            kids.append((n, v))
            if n in host_static:
                held.append(None)
        aux = tuple(_wrap(getattr(obj, n)) for n in statics)
        return kids, (*aux, tuple(held)) if host_static else aux

    def flatten_with_keys(obj):
        kids, aux = split(obj)
        return tuple((jax.tree_util.GetAttrKey(n), v) for n, v in kids), aux

    def flatten(obj):
        kids, aux = split(obj)
        return tuple(v for _, v in kids), aux

    def unflatten(aux, kids):
        obj = object.__new__(cls)
        held = iter(aux[-1] if host_static else ())
        values = iter(kids)
        for n in children:
            static = next(held) if n in host_static else None
            value = next(values) if static is None else static.value
            object.__setattr__(obj, n, value)
        for n, v in zip(statics, aux[: len(statics)], strict=True):
            object.__setattr__(obj, n, _unwrap(v))
        return obj

    jax.tree_util.register_pytree_with_keys(cls, flatten_with_keys, unflatten, flatten)
    return cls


def float_view(obj: Any, name: str, *, batched: bool = False) -> Any:
    """The array ``obj.<name>`` read as a tuple of floats when it is concrete.

    The array of a frequency grid is a leaf (JAX may trace it), but host code
    reads the grid as a tuple of floats: a concrete 1D array is given as that
    tuple, kept on ``obj`` for this very array since host loops read it often.
    With ``batched``, a concrete 2D array whose rows are one grid (the grid
    `jax.vmap` broadcast over a batch) is given as that grid's tuple. A traced
    array, ``None``, a placeholder leaf of a tree operation and any other
    shape are given as they are.
    """
    leaf = getattr(obj, name)
    if leaf is None or is_traced(leaf):
        return leaf
    held = obj.__dict__.get(f"{name}_tuple")
    if held is not None and held[0] is leaf:
        return held[1]
    try:
        a = np.asarray(leaf, dtype=float)
    except (TypeError, ValueError):
        return leaf
    if batched and a.ndim == 2 and len(a) and bool((a == a[0]).all()):
        a = a[0]
    if a.ndim != 1:
        return leaf
    out = tuple(float(x) for x in a)
    object.__setattr__(obj, f"{name}_tuple", (leaf, out))
    return out


class NamedValues(tuple):
    """A tuple of ``(name, value)`` pairs: the names are static, the values leaves.

    It compares and unpacks as the plain tuple of pairs (``dict(pairs)``), so
    code that reads labels and numbers sees no difference, while JAX
    transformations see the values (a traced distance) and never the names.
    A value that is a host zero (a port at its own plane) is static too, not a
    leaf: a result that enters `jax.jit` keeps its zero offsets concrete, so
    the check that two ports share one plane still reads them.
    """

    __slots__ = ()

    @classmethod
    def of(cls, pairs: Any) -> NamedValues:
        """The pairs of a mapping or of an iterable, a host float where concrete.

        A traced or batched value (a leaf of a transformation) is kept whole;
        a concrete scalar becomes a Python float.
        """
        items = dict(pairs).items()
        return cls(
            (str(name), v if is_traced(v) or np.ndim(v) else float(v))
            for name, v in items
        )


def _is_host_zero(v: Any) -> bool:
    return isinstance(v, float) and v == 0.0


def _named_flatten(pairs: NamedValues):
    leaves = tuple(v for _, v in pairs if not _is_host_zero(v))
    return leaves, tuple((n, _is_host_zero(v)) for n, v in pairs)


def _named_unflatten(aux: tuple[tuple[str, bool], ...], values) -> NamedValues:
    it = iter(values)
    return NamedValues((n, 0.0 if zero else next(it)) for n, zero in aux)


jax.tree_util.register_pytree_node(NamedValues, _named_flatten, _named_unflatten)
