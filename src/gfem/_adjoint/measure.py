"""`measure_vjp`: the JAX ``custom_vjp`` around host-kernel measurements.

A measurement that needs finite-element evaluation of a field (a point
probe, a surface integral) runs on the host, like a solve, but needs no
solve: its backward pass is the transpose of its forward kernel. This
module gives such a kernel the same JAX semantics as `gfem.solve`:

- **Inputs** are named arrays (the field coefficients, the mesh node
  coordinates, the probe points, ...). ``symbolic_zeros=True`` tells the
  forward which inputs are perturbed.
- **At trace time** a perturbed input the kernel does not read gets an exact
  zero; a perturbed input it reads but cannot differentiate raises
  `gfem.NonDifferentiableError` with the kernel's reason.
  ``jax.lax.stop_gradient`` is the opt-out.
- **Residuals** are the input values; the backward re-enters the kernel with
  them (kernels cache what their forward built).

Host calls go through ``jax.pure_callback(..., vmap_method="sequential")``.

A kernel provides ``output_specs`` (name -> ``jax.ShapeDtypeStruct``),
``role(name)`` (``"read"`` / ``"unread"``), ``unsupported(name)`` (``None``
or the reason the input cannot be differentiated), ``forward(values)`` and
``backward(values, cotangents, wanted)`` (gradients of the ``wanted``
inputs, by name), all on NumPy values, and ``describe(name)`` for errors.
A kernel whose input is differentiable for some outputs only may add
``check_backward(wanted, live)``, which raises at trace time, from the
inputs to differentiate and the outputs with a cotangent.

A kernel whose host call raises a gfem error that the user must read as it is
(a check on values that are traced until the host call) sets ``surface_errors =
True``: JAX wraps an exception of a host callback in its runtime error, so the
wrapper keeps the original and raises it in place of the runtime error, where
the callback runs while the caller's frame is live (`jax.grad` and `jax.vjp`
without `jax.jit`; under `jax.jit` the runtime error reaches the caller with
the original message).

A kernel may name a ``comm``, the communicator of a field it reads; it is then a
collective host call, and ``pieces`` names its inputs that are a rank's own.
Each such input has one shape on all ranks, so that every rank runs each callback.
"""

from __future__ import annotations

import contextlib
import functools
import weakref
from collections.abc import Generator, Mapping
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
from jax.custom_derivatives import SymbolicZero

from gfem import _mpi
from gfem._checks import is_traced
from gfem.errors import NonDifferentiableError

__all__ = ["measure", "measure_vjp"]


def measure(kernel: Any, inputs: Mapping[str, Any]) -> dict[str, jax.Array]:
    """Run ``kernel`` on ``inputs``: directly, or through `measure_vjp`.

    With no JAX tracer among the inputs the kernel runs at once, so host
    errors reach the caller as they are.
    """
    if is_traced(dict(inputs)):
        return measure_vjp(kernel, inputs)
    values = {k: np.asarray(v) for k, v in inputs.items()}
    outputs = _forward(kernel, values)
    specs = kernel.output_specs
    return {
        n: jnp.asarray(np.asarray(outputs[n], dtype=s.dtype).reshape(s.shape))
        for n, s in specs.items()
    }


def measure_vjp(kernel: Any, inputs: Mapping[str, Any]) -> dict[str, jax.Array]:
    """``kernel`` as a differentiable JAX function of ``inputs``."""
    names = tuple(inputs)
    specs = kernel.output_specs
    out_names = tuple(specs)
    out_specs = tuple(specs[n] for n in out_names)
    state: dict[str, Any] = {}

    def host_forward(*values: Any) -> tuple:
        with _kept(kernel, state):
            outputs = _forward(
                kernel, {n: np.asarray(v) for n, v in zip(names, values, strict=True)}
            )
        return tuple(
            np.asarray(outputs[n], dtype=s.dtype).reshape(s.shape)
            for n, s in zip(out_names, out_specs, strict=True)
        )

    def call_forward(values: list) -> tuple:
        with _surfaced(state):
            return jax.pure_callback(
                host_forward, out_specs, *values, vmap_method="sequential"
            )

    @jax.custom_vjp
    def primal(leaves: list) -> tuple:
        return call_forward(leaves)

    def fwd(leaves: list) -> tuple:
        wanted = []
        for i, (name, x) in enumerate(zip(names, leaves, strict=True)):
            if not x.perturbed or kernel.role(name) == "unread":
                continue
            reason = kernel.unsupported(name)
            if reason is not None:
                raise NonDifferentiableError(
                    f"gfem cannot differentiate {kernel.name} with respect to "
                    f"{kernel.describe(name)}: {reason}. Differentiate with "
                    "respect to other inputs, or wrap this one in "
                    "jax.lax.stop_gradient to use its value without its "
                    "derivative."
                )
            wanted.append(i)
        state["wanted"] = tuple(wanted)
        values = [x.value for x in leaves]
        return call_forward(values), values

    def bwd(values: list, cotangents: tuple) -> tuple:
        wanted = state["wanted"]
        live = [
            (n, ct)
            for n, ct in zip(out_names, cotangents, strict=True)
            if not isinstance(ct, SymbolicZero)
        ]
        grads: list[Any] = [jnp.zeros_like(v) for v in values]
        check = getattr(kernel, "check_backward", None)
        if check is not None and live and wanted:
            check(tuple(names[i] for i in wanted), tuple(n for n, _ in live))
        if live and wanted:
            with _surfaced(state):
                computed = jax.pure_callback(
                    functools.partial(
                        _host_backward,
                        kernel=kernel,
                        names=names,
                        wanted=wanted,
                        live=tuple(n for n, _ in live),
                        state=state,
                    ),
                    tuple(
                        jax.ShapeDtypeStruct(values[i].shape, values[i].dtype)
                        for i in wanted
                    ),
                    *values,
                    *(ct for _, ct in live),
                    vmap_method="sequential",
                )
            for i, g in zip(wanted, computed, strict=True):
                grads[i] = g
        return (grads,)

    primal.defvjp(fwd, bwd, symbolic_zeros=True)
    outputs = primal([jnp.asarray(inputs[n]) for n in names])
    return dict(zip(out_names, outputs, strict=True))


@contextlib.contextmanager
def _kept(kernel: Any, state: dict[str, Any]) -> Generator[None]:
    """On the host: keep the exception of a ``surface_errors`` kernel's call."""
    try:
        yield
    except Exception as error:
        if getattr(kernel, "surface_errors", False):
            state["error"] = error
        raise


@contextlib.contextmanager
def _surfaced(state: dict[str, Any]) -> Generator[None]:
    """Raise the exception the host kept in place of JAX's wrapper of it."""
    state.pop("error", None)
    try:
        yield
    except Exception:
        error = state.pop("error", None)
        if error is None:
            raise
        raise error from None


def _forward(kernel: Any, values: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """``kernel.forward``, as a collective call under the kernel's communicator."""
    from gfem._engine import cache

    comm = getattr(kernel, "comm", None)
    with _mpi.section(comm):
        _mpi.check_call(
            comm, f"the forward of {kernel.name}", _replicated(kernel, values)
        )
        with cache.collecting() as meshes:
            out = kernel.forward(values)
        _remember(kernel, meshes)
        return out


def _remember(kernel: Any, meshes: list[tuple]) -> None:
    """Keep the NGSolve meshes the kernel's last build looked up, weakly.

    A kernel keeps the finite-element state of its last design (flux, fields,
    forms) across calls and rebuilds it when the design changes. That state
    lives on the NGSolve meshes the build looked up, and a backward that reads
    it must integrate on those same meshes: a mesh looked up again after the
    discretization cache evicted it is a rebuilt copy, and mixing the two
    evaluates one on the other by point search, which is wrong on boundary
    elements.

    A call that finds the state cached (another coefficient set at the same
    design: ``lax.map``, ``scan``, a sequential ``vmap``) looks nothing up, so
    only a call that looked something up replaces the kept meshes: they are
    those of the state in the kernel's cache. They are held by weak reference,
    because the state's operators hold their meshes: the kept set then lives
    exactly as long as that state and adds no memory to what the kernel
    already keeps, however many designs a jitted loop runs. A kernel that
    keeps no state keeps nothing, and its backward rebuilds all of it from one
    lookup.
    """
    if meshes:
        kernel.__dict__["_state_meshes"] = tuple(
            (key, weakref.ref(built), weakref.ref(topology))
            for key, built, topology in meshes
        )


def _alive(kernel: Any) -> tuple:
    """The ``(key, EngineMesh, topology)`` the kernel's state still lives on."""
    out = []
    for key, built, topology in kernel.__dict__.get("_state_meshes", ()):
        b, t = built(), topology()
        if b is not None and t is not None:
            out.append((key, b, t))
    return tuple(out)


def _replicated(kernel: Any, values: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """What the ranks must hold alike: each input, or a rank's piece's shape."""
    return {
        n: np.asarray(v.shape) if n in kernel.pieces else v for n, v in values.items()
    }


def _host_backward(
    *args: Any,
    kernel: Any,
    names: tuple[str, ...],
    wanted: tuple[int, ...],
    live: tuple[str, ...],
    state: dict[str, Any] | None = None,
) -> tuple:
    """The kernel's pullback on the host.

    ``state`` is the forward's shared dict, where a ``surface_errors`` kernel's
    exception is kept for `_surfaced`; a direct call, outside a JAX callback,
    passes none and gets the exception as it is.
    """
    if state is None:
        return _backward(args, kernel, names, wanted, live)
    with _kept(kernel, state):
        return _backward(args, kernel, names, wanted, live)


def _backward(
    args: tuple,
    kernel: Any,
    names: tuple[str, ...],
    wanted: tuple[int, ...],
    live: tuple[str, ...],
) -> tuple:
    values = {n: np.asarray(v) for n, v in zip(names, args[: len(names)], strict=True)}
    cts = {n: np.asarray(c) for n, c in zip(live, args[len(names) :], strict=True)}
    comm = getattr(kernel, "comm", None)
    with _mpi.section(comm):
        cotangent = {f"the cotangent of {n}": c for n, c in cts.items()}
        _mpi.check_call(
            comm,
            f"the backward of {kernel.name}",
            _replicated(kernel, values) | cotangent,
        )
        from gfem._engine import cache

        # a backward that finds no state rebuilds it, and keeps its meshes
        with cache.pinned(_alive(kernel)), cache.collecting() as built:
            grads = kernel.backward(values, cts, tuple(names[i] for i in wanted))
        _remember(kernel, built)
    out = []
    for i in wanted:
        leaf = values[names[i]]
        g = np.asarray(grads[names[i]]).reshape(leaf.shape)
        if not np.iscomplexobj(leaf):
            g = np.real(g)
        out.append(np.asarray(g, dtype=leaf.dtype))
    return tuple(out)
