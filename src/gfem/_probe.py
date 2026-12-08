r"""Field values at points: the host kernel behind `Field.at` and measurements.

`field_at` is `gfem.Field.at`; `evaluate` gives the values of coefficient
vectors at fixed points (gfem tetrahedra and barycentric coordinates), the
JAX entry point that measurements integrating fields on surfaces build on.
Both run `gfem._engine.probe` behind gfem's gradient wrapper
(`gfem._adjoint.measure`): differentiable in the field coefficients, and on one
process also in the mesh nodes and, for `field_at`, the physical points:

- an H1 field, read at fixed physical points (`field_at`), on a 2D or 3D mesh;
- an H(curl) or H(div) field on a straight 3D mesh, read at fixed physical
  points (`field_at`) or at fixed tetrahedra and barycentric coordinates
  (`evaluate`): the element under the point moves with the nodes and the
  covariant (H(curl)) or contravariant (H(div)) Piola map transports the
  value, and a fixed physical point adds the convective term
  (`_vector_node_cotangent`).

Every other node or point perturbation raises `gfem.NonDifferentiableError`
with its reason: ranks, curved meshes, vector fields of a 2D mesh, L2 fields,
H1 reads at fixed elements, and the nodes of a field whose coefficients are
frozen (a member of an adaptive sweep).

Under ranks a field's coefficients are a rank's piece, and each of these
calls is collective.
"""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

import jax
import jax.numpy as jnp
import numpy as np

from gfem import _mpi, _symmetry
from gfem._adjoint.measure import measure
from gfem._checks import is_traced
from gfem.mesh import Mesh

if TYPE_CHECKING:
    from gfem._field import Field

__all__ = ["COMPONENTS", "engine", "evaluate", "field_at", "gradient_at", "layout"]

NODES_REASON = (
    "moving the mesh nodes moves the elements a measurement integrates or "
    "evaluates on, and this version has no shape gradient for measurements"
)
_RANKS = (
    "under ranks a field is a piece of the whole and its reading by node "
    "coordinates or points is not differentiated across ranks"
)
_CURVED = (
    "the mesh is curved: the exact derivative of a vector field's reading by the "
    "nodes needs the velocity of the mid-edge nodes, which this version does not "
    "have (a straight mesh does)"
)
_TWO_D = (
    "vector fields (H(curl), H(div)) of a 2D mesh are not differentiated by "
    "node coordinates or points; only an H1 field is"
)
_L2 = "an L2 field has no node or point derivative in this version"
_H1_LAGRANGIAN = (
    "an H1 field read at fixed elements and barycentric coordinates has no node "
    "derivative here: read it at fixed physical points (Field.at) instead"
)
_REDUCED = (
    "the field comes from an adaptive sweep: its coefficients are formed from a "
    "frozen reduced basis, which holds no node derivative, so a gradient by the "
    'nodes would be silently wrong. Use sweep="uniform" for it'
)
_POINTS_LAGRANGIAN = (
    "the points of a reading at fixed elements are barycentric coordinates, not inputs"
)
#: Value components per field space.
COMPONENTS = {"h1": 1, "l2": 1, "hcurl": 3, "hdiv": 3}


def engine() -> Any:
    """The NGSolve point-evaluation module, imported on first use."""
    return importlib.import_module("gfem._engine.probe")


def layout(field: Field) -> Any:
    """The engine layout (support, exclusions, space, order) of ``field``."""
    return engine().Layout(
        support=tuple(field.support),
        excluded=tuple(field._excluded),  # noqa: SLF001
        space=field.space,
        order=field.order,
    )


class _PointKernel:
    """Field values at points: ``Phi c`` and its transpose."""

    name = "a field probe"
    #: A rank's own piece under ranks: the entry check reads its shape alone.
    pieces = frozenset({"coefficients"})

    def __init__(
        self,
        topology: Any,
        layout: Any,
        shape: tuple[int, ...],
        dtype: Any,
        located: Any = None,
        *,
        comm: Any = None,
        eulerian: bool = False,
        reduced: bool = False,
    ) -> None:
        self.topology = topology
        self.eulerian = eulerian
        #: The coefficients come from a frozen reduced basis (no node adjoint).
        self.reduced = reduced
        self.layout = layout
        self.located = located
        self.comm = comm
        self.output_specs = {"values": jax.ShapeDtypeStruct(shape, dtype)}

    def role(self, name: str) -> str:
        del name
        return "read"

    def unsupported(self, name: str) -> str | None:
        if name == "nodes":
            return self._node_reason()
        if name == "points":
            return self._points_reason()
        return None

    def describe(self, name: str) -> str:
        return {
            "nodes": "the mesh node coordinates (field.mesh.nodes)",
            "points": "the probe points",
        }.get(name, f"the field {name}")

    @property
    def _vector(self) -> bool:
        return self.layout.space in ("hcurl", "hdiv")

    def _node_reason(self) -> str | None:
        r"""Why the reading has no node derivative, or ``None``.

        Physical points (`Field.at`) of an H1 field on a 2D or 3D mesh: the
        reading at a fixed point changes as the element under it moves (see
        `_node_cotangent`). An H(curl) or H(div) field on a straight 3D mesh
        also does at fixed elements, by the Piola transport alone (see
        `_vector_node_cotangent`). Coefficients that do not follow the nodes
        (a member of an adaptive sweep) would return the transport alone, a
        silently wrong gradient, so they refuse.
        """
        space = self.layout.space
        if space == "l2":
            return _L2
        if self.comm is not None:
            return _RANKS
        if space == "h1":
            return None if self.eulerian else _H1_LAGRANGIAN
        if self.topology.dim != 3:
            return _TWO_D
        if self.topology.volume_midnodes is not None:
            return _CURVED
        return _REDUCED if self.reduced else None

    def _points_reason(self) -> str | None:
        """Why the reading has no derivative in the probe points, or ``None``.

        The coefficients and the mesh are held and the point moves inside its
        element: exact for any field the node rule reads, reduced ones included.
        """
        space = self.layout.space
        if space == "l2":
            return _L2
        if not self.eulerian:
            return _POINTS_LAGRANGIAN
        if self.comm is not None:
            return _RANKS
        if space != "h1" and self.topology.dim != 3:
            return _TWO_D
        return None

    def _probe(self, values: dict[str, np.ndarray]) -> Any:
        probe = engine()
        mesh = Mesh(values["nodes"], self.topology)
        located = self.located
        if located is None:
            located = probe.locate(mesh, self.layout, values["points"], self.comm)
        return probe.probe(mesh, self.layout, located, self.comm)

    def forward(self, values: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        return {"values": self._probe(values).values(values["coefficients"])}

    def backward(
        self,
        values: dict[str, np.ndarray],
        cotangents: dict[str, np.ndarray],
        wanted: tuple[str, ...],
    ) -> dict[str, np.ndarray]:
        if not set(wanted) <= {"coefficients", "nodes", "points"}:  # wrapper raised
            raise NotImplementedError(f"no field probe gradient for {wanted}")
        p = self._probe(values)
        ct = cotangents["values"]
        ct = ct.reshape(-1, p.n_points, ct.shape[-1])
        out = {}
        if "coefficients" in wanted:
            out["coefficients"] = p.transpose(ct).reshape(values["coefficients"].shape)
        if "nodes" in wanted:
            cotangent = _vector_node_cotangent if self._vector else _node_cotangent
            out["nodes"] = cotangent(self, p, values, ct)
        if "points" in wanted and self._vector:
            out["points"] = _vector_points_cotangent(p, values, ct).reshape(
                values["points"].shape
            )
        elif "points" in wanted:
            gradients = p
            if not isinstance(p, engine().GradientProbe):
                gradients = engine().GradientProbe(
                    Mesh(values["nodes"], self.topology), self.layout, p.located
                )
            out["points"] = (
                engine()
                .points_cotangent(
                    gradients,
                    values["coefficients"],
                    ct,
                    gradient=isinstance(self, _GradientKernel),
                )
                .reshape(values["points"].shape)
            )
        return out


def _node_cotangent(
    kernel: Any, p: Any, values: dict[str, np.ndarray], ct: np.ndarray
) -> np.ndarray:
    r"""The nodes' cotangent of a reading at fixed physical points (Eulerian).

    The coefficients stay with the material, so a node velocity :math:`U_a` moves
    the field under a fixed point by the P1 velocity :math:`u = \sum_a \lambda_a
    U_a`. For the value :math:`f(x_q)` this changes it by
    :math:`-u\cdot\nabla f`; for the gradient by :math:`\delta\partial_i f =
    -\partial_i u_k\,\partial_k f - u_j\,\partial_j\partial_i f`. With a
    cotangent :math:`\bar g` the corners :math:`a` of the triangle holding the
    point get

    .. math::

        \bar X_a \mathrel{+}= -\lambda_a\,\bar g\,\nabla f \quad\text{(value)},
        \qquad
        \bar X_a \mathrel{+}= -(\bar g\cdot\nabla\lambda_a)\,\nabla f
            - \lambda_a\,H\bar g \quad\text{(gradient)}.

    ``ct`` is ``(m, n_points, components)``; the result is real, the nodes' shape.
    """
    probe = engine()
    nodes = np.asarray(values["nodes"], float)
    c = np.atleast_2d(values["coefficients"])
    mesh = Mesh(nodes, kernel.topology)
    gradients = probe.GradientProbe(mesh, kernel.layout, p.located)
    gradient = isinstance(kernel, _GradientKernel)
    corners = np.asarray(kernel.topology.volume_elements)[p.located.tetrahedra]
    lam = p.located.barycentric
    v = nodes[corners]
    dim = nodes.shape[1]
    edges = np.stack([v[:, i] - v[:, dim] for i in range(dim)], axis=-1)
    head = np.linalg.inv(edges)  # rows: the gradients of the first dim coordinates
    grad_lam = np.concatenate([head, -head.sum(axis=1, keepdims=True)], axis=1)
    bar = np.zeros((p.n_points, dim + 1, dim), dtype=complex)
    for j in range(len(c)):
        grad_f = gradients.values(c[j])[0]
        g = ct[j]
        if gradient:
            hessian = gradients.hessians(c[j])
            bar += (
                -np.einsum("pai,pi->pa", grad_lam, g)[:, :, None] * grad_f[:, None, :]
            )
            bar += -lam[:, :, None] * np.einsum("pik,pi->pk", hessian, g)[:, None, :]
        else:
            bar += -lam[:, :, None] * (g[:, 0, None] * grad_f)[:, None, :]
    out = np.zeros_like(nodes)
    np.add.at(out, corners, bar.real)
    return out


def _grad_lambda(nodes: np.ndarray, corners: np.ndarray) -> np.ndarray:
    """``(n, 4, 3)`` gradients of the barycentric coordinates of tetrahedra."""
    v = nodes[corners]
    edges = np.stack([v[:, i] - v[:, 3] for i in range(3)], axis=-1)
    head = np.linalg.inv(edges)  # rows: the gradients of the first three
    return np.concatenate([head, -head.sum(axis=1, keepdims=True)], axis=1)


def _vector_node_cotangent(
    kernel: Any, p: Any, values: dict[str, np.ndarray], ct: np.ndarray
) -> np.ndarray:
    r"""The nodes' cotangent of an H(curl) or H(div) reading on a straight mesh.

    A node velocity :math:`U_a` moves a tetrahedron by the P1 field
    :math:`W=\sum_a\lambda_a U_a`, with constant :math:`\nabla W=\sum_a U_a\otimes
    \nabla\lambda_a`. The coefficients stay with the material, and the Piola
    map carries the reading with the element. At a fixed element and barycentric
    point (:math:`F` the field, :math:`(\nabla F)_{ik}=\partial_k F_i`):

    .. math::

        \delta E = -(\nabla W)^{\mathsf T}E \quad(\text{H(curl)}),
        \qquad
        \delta B = (\nabla W)B - (\nabla\!\cdot\! W)B \quad(\text{H(div)}).

    At a fixed physical point (`Field.at`) the point also crosses the field,
    which adds :math:`-(\nabla F)W`. With the cotangent :math:`\bar g` of the
    reading, corner :math:`a` of the element holding the point gets

    .. math::

        \bar X_a = -(\bar g\cdot\nabla\lambda_a)\,E
        \quad\text{or}\quad
        (\nabla\lambda_a\cdot B)\,\bar g-(\bar g\cdot B)\,\nabla\lambda_a,

    plus :math:`-\lambda_a(\nabla F)^{\mathsf T}\bar g` for a fixed physical point;
    the real part is returned, as for the H1 reading. ``ct`` is ``(m, n_points,
    3)``; the result is real, the nodes' shape.
    """
    nodes = np.asarray(values["nodes"], float)
    c = np.atleast_2d(values["coefficients"])
    corners = np.asarray(kernel.topology.volume_elements)[p.located.tetrahedra]
    lam = p.located.barycentric
    grad_lam = _grad_lambda(nodes, corners)
    hcurl = kernel.layout.space == "hcurl"
    bar = np.zeros((p.n_points, 4, 3), dtype=complex)
    for j in range(len(c)):
        value, gradient = p.jet(c[j])  # gradient[p, i, k] = d_k F_i
        g = ct[j]
        if hcurl:
            bar += -np.einsum("pai,pi->pa", grad_lam, g)[:, :, None] * value[:, None, :]
        else:
            bar += g[:, None, :] * np.einsum("pai,pi->pa", grad_lam, value)[:, :, None]
            bar += -np.einsum("pi,pi->p", g, value)[:, None, None] * grad_lam
        if kernel.eulerian:
            bar += -lam[:, :, None] * np.einsum("pik,pi->pk", gradient, g)[:, None, :]
    out = np.zeros_like(nodes)
    np.add.at(out, corners, bar.real)
    return out


def _vector_points_cotangent(
    p: Any, values: dict[str, np.ndarray], ct: np.ndarray
) -> np.ndarray:
    r"""The cotangent of the probe points of an H(curl) or H(div) reading.

    The coefficients and the mesh are held, so the reading :math:`F(x_p)` changes
    by :math:`(\nabla F)\,\delta x_p`: :math:`\bar x_p=\mathrm{Re}\sum_m(\nabla
    F_m)^{\mathsf T}\bar g_{mp}`, with :math:`(\nabla F)_{ik}=\partial_k F_i`.
    """
    c = np.atleast_2d(values["coefficients"])
    out = np.zeros((p.n_points, 3))
    for j in range(len(c)):
        out += np.einsum("pik,pi->pk", p.jet(c[j])[1], ct[j]).real
    return out


def evaluate(
    field_coefficients: jax.Array,
    mesh: Mesh,
    layout: Any,
    located: Any,
    comm: Any = None,
) -> jax.Array:
    """``(m, n_points, components)`` values of ``(m, ndof)`` coefficients.

    The points are fixed (gfem tetrahedra and barycentric coordinates); a
    JAX function of the coefficients and the node coordinates. Under ``comm`` it is
    collective, and the coefficients are a rank's piece.
    """
    c = jnp.asarray(field_coefficients)
    shape = (c.shape[0], len(located.tetrahedra), COMPONENTS[layout.space])
    kernel = _PointKernel(mesh._topology, layout, shape, c.dtype, located, comm=comm)  # noqa: SLF001
    return measure(kernel, {"coefficients": c, "nodes": mesh.nodes})["values"]


def field_at(field: Field, points: Any) -> jax.Array:
    """The values of ``field`` at ``points`` (see `gfem.Field.at`)."""
    single = np.ndim(points) == 1
    p = points if is_traced(points) else np.asarray(points, float)
    mesh = field.mesh
    dim = mesh.dim
    if dim == 2 and p.shape[-1:] == (3,):
        raise ValueError(
            "A 2D mesh lies in the (x, y) plane: pass (m, 2) points (or one "
            f"2-vector) in m, got shape {np.shape(points)}."
        )
    if p.shape[-1:] != (dim,) or p.ndim not in (1, 2):
        raise ValueError(
            f"points must be one {dim}-vector or an (n, {dim}) array in m, got "
            f"shape {np.shape(points)}."
        )
    p = p.reshape(-1, dim)
    where = layout(field)
    c = field.coefficients
    n_comp = COMPONENTS[field.space]
    comm = field._communicator  # noqa: SLF001
    carried = field._symmetry_planes  # noqa: SLF001
    signs = None
    if carried:
        # the full device's field: read the mirror image on the meshed side
        planes = tuple(plane for plane, _ in carried)
        p, image = _symmetry.fold(planes, tuple(side for _, side in carried), p)
        signs = _symmetry.image_signs(planes, image, field.quantity, vector=n_comp == 3)
    located = None
    if not is_traced((mesh.nodes, p)):
        with _mpi.section(comm):
            _mpi.check_call(comm, "Field.at", {"the points": np.asarray(p)})
            try:
                located = engine().locate(mesh, where, np.asarray(p), comm)
            except ValueError as error:
                if not carried:
                    raise
                raise ValueError(
                    f"{error} (The point is the mirror image, across the symmetry "
                    "planes, of the one read: the mesh holds one side of the "
                    "device.)"
                ) from error
    kernel = _PointKernel(
        mesh._topology,  # noqa: SLF001
        where,
        (p.shape[0], n_comp),
        c.dtype,
        located,
        comm=comm,
        eulerian=True,
        reduced=field._reduced,  # noqa: SLF001
    )
    inputs = {"coefficients": c, "nodes": mesh.nodes}
    if located is None:
        inputs["points"] = p
    values = measure(kernel, inputs)["values"]
    if n_comp == 1:
        values = values[:, 0]
    if signs is not None:
        values = values * signs
    return values[0] if single else values


class _GradientKernel(_PointKernel):
    """Gradients of a scalar H1 field at points: ``G c`` and its transpose."""

    name = "a field gradient probe"

    def _probe(self, values: dict[str, np.ndarray]) -> Any:
        probe = engine()
        mesh = Mesh(values["nodes"], self.topology)
        located = self.located
        if located is None:
            located = probe.locate(mesh, self.layout, values["points"], self.comm)
        return probe.GradientProbe(mesh, self.layout, located, self.comm)


def gradient_at(field: Field, points: Any) -> jax.Array:
    """The gradient of a scalar H1 ``field`` at ``points``, ``(n, dim)`` per metre.

    A JAX function of the coefficients, with the rules of `field_at`.
    """
    p = points if is_traced(points) else np.asarray(points, float)
    mesh = field.mesh
    dim = mesh.dim
    if p.shape[-1:] != (dim,) or p.ndim not in (1, 2):
        raise ValueError(
            f"points must be one {dim}-vector or an (n, {dim}) array in m, got "
            f"shape {np.shape(points)}."
        )
    p = p.reshape(-1, dim)
    where = layout(field)
    c = field.coefficients
    comm = field._communicator  # noqa: SLF001
    located = None
    if not is_traced((mesh.nodes, p)):
        with _mpi.section(comm):
            _mpi.check_call(comm, "gradient_at", {"the points": np.asarray(p)})
            located = engine().locate(mesh, where, np.asarray(p), comm)
    kernel = _GradientKernel(
        mesh._topology,  # noqa: SLF001
        where,
        (p.shape[0], dim),
        c.dtype,
        located,
        comm=comm,
        eulerian=True,
    )
    inputs = {"coefficients": c, "nodes": mesh.nodes}
    if located is None:
        inputs["points"] = p
    return measure(kernel, inputs)["values"]
