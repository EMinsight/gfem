"""`Field`: a solution quantity on the model's mesh, carried by a result."""

from __future__ import annotations

import dataclasses
import importlib
from collections.abc import Iterator, Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

import jax
import jax.numpy as jnp
import numpy as np

from gfem import _mpi, _symmetry
from gfem._checks import is_traced
from gfem._probe import field_at
from gfem._pytree import register_fields
from gfem.mesh import Mesh

if TYPE_CHECKING:
    import meshio

    from gfem._incident import IncidentPart
    from gfem._recovery import RecoveredField

__all__ = ["SPACES", "Field", "FieldMap", "ReducedFields"]

#: Finite-element spaces a `Field` can live on, by name: H1 (continuous
#: scalar), H(curl) (tangentially continuous vector), H(div) (normally
#: continuous vector) and L2 (discontinuous scalar).
SPACES = ("h1", "hcurl", "hdiv", "l2")


@dataclasses.dataclass(frozen=True, eq=False)
class Field:
    r"""A solution quantity on the model's mesh, as finite-element coefficients.

    Results carry their fields as `Field` objects, for example
    ``cap.potential["trace"]`` for an electrostatic terminal potential. A
    field knows what it is (``quantity``, ``unit``), how it is discretized
    (``space``, ``order``) and where it is defined (``support``); its values
    live in ``coefficients``. Write it to ParaView with `to_vtu`, or open it
    in a notebook with `to_pyvista`.

    Complex fields are phasors under the :math:`e^{+i\omega t}` time
    convention. A driven field is the peak phasor for 1 W time-averaged
    incident power at the excited port, every other port terminated in its
    reference impedance, so time-averaged densities carry a factor 1/2
    (:math:`w_e = \mathrm{Re}(E \cdot D^*) / 4`). An
    eigenmode field has an arbitrary normalization.

    On a model with symmetry planes (`gfem.SymmetryPlane`) the field is the
    full device's: the 1 W is incident on the full port, an eigenmode field
    stores 1 J in the full device, and `at` (and `gfem.sample`) read a point
    on the far side of a plane as the mirror image of the meshed side, with
    the sign of the plane's wall (the image of an electric field is odd
    across a PEC plane and even across a PMC plane, the magnetic flux density
    the reverse).

    `jax.grad` reaches a field's ``coefficients``, the mesh node coordinates
    and ``omega``; the rest is fixed.

    From a solve across ranks each of a field's methods is collective: every rank
    makes the same calls in the same order, and `at` gives each the same bits.

    Attributes:
        coefficients: The finite-element coefficients, shape ``(n_dofs,)``,
            float64 or complex128. Their order is the engine's for this mesh
            topology, support, space and order: read values through the
            field's methods, not by index. Across ranks they are this rank's
            piece, padded with zeros to the largest rank's size, so a function
            of them differs per rank.
        mesh: The mesh the field lives on (the model's mesh, as solved).
        quantity: What the field is: ``"V"`` (electric potential), ``"E"``
            (electric field), ``"B"`` (magnetic flux density), ``"Ez"`` or
            ``"Hz"`` (the component of E or H normal to the plane of a 2D
            mesh, a scalar), and later ``"H"``, ``"T"`` (temperature) or a
            loss density.
        unit: The SI unit of the field's values, e.g. ``"V"``, ``"V/m"``.
        space: The finite-element space, one of ``"h1"``, ``"hcurl"``,
            ``"hdiv"`` or ``"l2"``.
        order: The polynomial order of the space.
        support: The volume regions (a 2D mesh's areas) the field is defined
            on. Volume entities
            removed from the solve (the model's ``excluded=``) are outside the
            support even when they belong to a listed region.
        omega: The angular frequency in rad/s of a time-harmonic field
            (complex for an eigenmode), ``None`` for a static field.
    """

    coefficients: jax.Array
    mesh: Mesh
    quantity: str
    unit: str
    space: str
    order: int
    support: tuple[str, ...]
    omega: jax.Array | None = None
    _excluded: tuple[tuple[int, int], ...] = ()
    _comm: _mpi.StaticComm | None = None
    #: Formed from a `ReducedFields`; a point read refuses its node gradient.
    _reduced: bool = False
    #: The reference frequency (Hz) of the perfectly matched layer the field
    #: was solved with, so that readers of the operator stretch it as the
    #: solve did; ``None`` without a layer.
    _reference_frequency: float | None = None
    #: The Bloch wave vector (rad/m) the field was solved with, and the
    #: translations (m) of the periodic pairs of its model: what a
    #: second-order source reads to state the generated solve's vector;
    #: ``None`` and ``()`` without a Bloch vector or pairs. The vector is a
    #: float64 ``(3,)`` array, a child of the pytree: it follows a traced wave
    #: vector.
    _wave_vector: Any = None
    _lattice: tuple[tuple[float, float, float], ...] = ()
    #: A kept field of an incident-field column: what rebuilds its incident
    #: part (`gfem._incident.IncidentPart`); ``None`` for any other field.
    _incident: IncidentPart | None = None
    #: The point dipoles whose load solved this field, ``(name, position in
    #: m)`` each: a reader of the discrete equations' residual
    #: (`gfem.power_flow`) must keep its element layer off them.
    _point_sources: tuple[tuple[str, tuple[float, float, float]], ...] = ()
    #: The scattered part of an incident-field column (the kept field minus
    #: the incident part), which no measurement of the total field may read.
    _scattered: bool = False
    #: The model's symmetry planes, each with the side the mesh keeps
    #: (`gfem._symmetry.Sided`): the point readers reflect a point of the far
    #: side into the mesh and sign the value, so the field reads as the full
    #: device's. Static and hashable, not a pytree child.
    _symmetry_planes: tuple = ()

    def __post_init__(self) -> None:
        """Check the descriptor against the mesh."""
        if not isinstance(self.mesh, Mesh):
            raise TypeError(f"mesh must be a gfem.Mesh, got {type(self.mesh)}.")
        for name in ("quantity", "unit"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value:
                raise ValueError(f"Field {name} must be a non-empty string.")
        if self.space not in SPACES:
            raise ValueError(
                f"Unknown field space {self.space!r}; expected one of {SPACES}."
            )
        if not isinstance(self.order, int) or self.order < 0:
            raise ValueError(f"Field order must be an int >= 0, got {self.order!r}.")
        support = tuple(self.support)
        for region in support:
            if region not in self.mesh.volumes:
                raise ValueError(
                    f"Field support {region!r} is not a volume region of the mesh."
                )
        object.__setattr__(self, "support", support)
        _symmetry.check_quantity(self._symmetry_planes, self.quantity)
        coefficients = jnp.asarray(self.coefficients)
        if coefficients.ndim != 1:
            raise ValueError(
                "Field coefficients must be one-dimensional, got shape "
                f"{coefficients.shape}."
            )
        object.__setattr__(self, "coefficients", coefficients)
        if self.omega is not None:
            object.__setattr__(self, "omega", jnp.asarray(self.omega))
        if self._wave_vector is not None:
            object.__setattr__(
                self, "_wave_vector", jnp.asarray(self._wave_vector, jnp.float64)
            )

    @property
    def _communicator(self) -> Any:
        """The communicator of a piece across ranks; ``None`` on one process."""
        return None if self._comm is None else self._comm.comm

    @property
    def is_complex(self) -> bool:
        """Whether the coefficients are complex (a phasor)."""
        return jnp.iscomplexobj(self.coefficients)

    def b(self) -> Field:
        r"""The magnetic flux density of an electric field.

        :math:`B = \nabla \times E / (-i\omega)`. Exact on the discrete
        field: B lives in H(div) of one order lower. Differentiable with
        respect to the coefficients and ``omega``, and its readings (`at`)
        with respect to the mesh node coordinates and the points, as those of
        the electric field. A flux of point-sampled
        :math:`E \times B^* / \mu_0` carries a mesh-periodic bias;
        use `gfem.power_flow` for the power through a surface. Inside a
        perfectly matched layer (`gfem.PML`) it is the curl of the stretched
        field, not a physical flux density.

        Returns:
            A `Field` with quantity ``"B"`` in tesla.

        Raises:
            ValueError: The field is not an electric field (quantity
                ``"E"``), or it has no angular frequency.
        """
        if self.quantity != "E":
            raise ValueError(
                "b() is defined for electric fields (quantity 'E'); this field's "
                f"quantity is {self.quantity!r}."
            )
        if self.space != "hcurl":
            raise ValueError(
                f"b() needs an H(curl) electric field; this one is in {self.space!r}."
            )
        if self.omega is None:
            raise ValueError(
                "b() needs the angular frequency of a time-harmonic field; this "
                "electric field is static (omega is None)."
            )
        comm = self._communicator
        with _mpi.section(comm):
            shape = np.asarray(self.coefficients.shape)
            _mpi.check_call(comm, "Field.b", {"the shape of a piece": shape})
            rows, cols, values, size = _engine().curl_matrix(self)
        curl = jax.ops.segment_sum(
            values * self.coefficients[cols], rows, num_segments=size
        )
        return dataclasses.replace(
            self,
            coefficients=curl / (-1j * self.omega),
            quantity="B",
            unit="T",
            space="hdiv",
            order=max(self.order - 1, 0),
            _incident=None,
        )

    def e(self) -> Field:
        r"""The electric field of an electric potential.

        :math:`E = -\nabla V`, exact on the discrete field: :math:`E` lives in
        :math:`H(\mathrm{curl})` of the potential's order, which contains the
        gradients of its :math:`H^1` space. Read it with `at` or `gfem.sample`,
        which give NaN in the volumes the model excludes from the solve (inside
        metal). Differentiable with respect to the coefficients, and its
        readings (`at`) with respect to the mesh node coordinates and the
        points, as those of an :math:`H(\mathrm{curl})` field.

        Returns:
            A `Field` with quantity ``"E"`` in volts per metre, on the
            potential's support, with no angular frequency.

        Raises:
            ValueError: The field is not an electric potential (quantity
                ``"V"`` in H1).

        Examples:
            The static field of an electrostatic terminal at 1 V::

                potential = gfem.solve(model, drive).potential["signal"]
                e_s = potential.e().at(points)  # (n, 3), V/m
        """
        if self.quantity != "V" or self.space != "h1":
            raise ValueError(
                "e() is defined for electric potentials (quantity 'V' in H1); this "
                f"field is {self.quantity!r} in {self.space!r}."
            )
        comm = self._communicator
        with _mpi.section(comm):
            shape = np.asarray(self.coefficients.shape)
            _mpi.check_call(comm, "Field.e", {"the shape of a piece": shape})
            rows, cols, values, size = _engine().gradient_matrix(self)
        gradient = jax.ops.segment_sum(
            values * self.coefficients[cols], rows, num_segments=size
        )
        return dataclasses.replace(
            self,
            coefficients=-gradient,
            quantity="E",
            unit="V/m",
            space="hcurl",
            order=self.order,
            _incident=None,
        )

    def recovered(self) -> RecoveredField:
        r"""The field smoothed inside each volume region.

        The solved field :math:`F_h` of order :math:`p` is piecewise polynomial,
        with jumps between elements that are the discretization error (the
        tangential or normal continuity of an :math:`H(\mathrm{curl})` or
        :math:`H(\mathrm{div})` field leaves the other components free to
        jump). Each volume region of the support gets its own continuous
        polynomial space of order :math:`q = \max(p, 1)`, and each Cartesian
        component of :math:`F_h`, real and imaginary part, is projected into
        it by a global :math:`L^2` projection,

        .. math::

            \int_{\Omega_r} F^\ast\, v \,\mathrm{d}x
            = \int_{\Omega_r} F_h\, v \,\mathrm{d}x
            \quad\forall v \in H^1_q(\Omega_r).

        What survives: the jumps between regions, such as the normal electric
        field at a dielectric interface, where :math:`\varepsilon E_n` is
        continuous and :math:`E_n` is not, because no space spans two regions.
        What averages out: the jumps between elements of one region. Two
        regions of one material keep a jump of the size of the discretization
        error between them. At a singular corner (a metal edge) the true field
        diverges and the recovered one is softened locally, not corrected.
        Inside a perfectly matched layer (`gfem.PML`) the values are those of
        the stretched field, not physical ones.

        The result's ``error_indicator`` is
        :math:`\|F^\ast - F_h\|_{L^2} / \|F_h\|_{L^2}` over the support, all
        components together: an indicator, not a bound on the error of
        :math:`F_h`. Read the result with `RecoveredField.at`, or hand it to
        `gfem.sample`.

        Returns:
            A `RecoveredField` of order :math:`q`.

        Raises:
            TypeError: The field holds JAX tracers: recover outside
                `jax.jit`, `jax.grad` and `jax.vmap`.
            gfem.DistributedUnsupportedError: The field is a piece across ranks.

        Examples:
            Smooth the electric field of a solved potential::

                e_s = potential.e().recovered()
                values = e_s.at(points)  # (n, 3), V/m
                print(e_s.error_indicator)
        """
        self._check_concrete("recovered")
        if self._comm is not None:
            _mpi.refuse_feature("field_export")
        from gfem._recovery import recovered

        return recovered(self)

    def at(self, points: Any) -> jax.Array:
        r"""The field's values at points, in SI units.

        A JAX function of the coefficients: under `jax.grad` the gradient
        flows back into the solve that made the field (material-field
        gradients of a probed driven field, for example). Works under
        `jax.jit` and `jax.vmap`.

        The reading is also differentiable by the mesh node coordinates and by
        the points, on one process. The coefficients stay with the material
        while a fixed point sees the elements move under it, so the derivative
        by the nodes holds the transport of the value with its element (the
        covariant Piola map of an H(curl) field, the contravariant one of an
        H(div) field), and the convective term :math:`-(\nabla F)W` of the
        field :math:`F` crossing the point under the node velocity :math:`W`.
        This holds for an H1 field of a 2D or 3D mesh and for the electric
        field of a driven solve (and its `b`) on a 3D straight mesh, where the
        node coordinates reach the coefficients through the solve. Points on a
        face, or moved across one by the nodes, sit where the reading is not
        smooth: read at element interiors. Perturbing the points raises
        `gfem.NonDifferentiableError` for an L2 field, a vector field of a 2D
        mesh and under ranks; perturbing the nodes also raises for a curved
        mesh, and for the field of an adaptive sweep, whose coefficients are
        formed from a frozen reduced basis with no node derivative (its
        points stay differentiable).

        A point inside a tetrahedron gets that tetrahedron's value, the same on
        any number of ranks. A point on a face, to round-off, gets the value from
        one of the tetrahedra sharing it, in the field's support when one is;
        which one is fixed but not otherwise specified. A component that jumps
        there, such as the normal component of E at a material interface, has no
        single value, so to read one side offset the point into it. A point within
        a small tolerance outside the mesh (1e-4 of an element's size) is still
        accepted, and evaluates from the nearest element. Inside a perfectly
        matched layer (`gfem.PML`) the value is the stretched field's, not a
        physical one.

        On a 2D mesh, read tetrahedron as triangle and face as edge: the points
        lie in the :math:`(x, y)` plane and are given as :math:`(x, y)`.

        Args:
            points: One point ``(3,)`` or ``(n, 3)`` points, in metres; on a
                2D mesh ``(2,)`` or ``(n, 2)``.

        Returns:
            ``(n, 3)`` for a vector field (``E``, ``B``), ``(n,)`` for a
            scalar one (``V``, and a 2D mesh's ``Ez`` or ``Hz``); without the
            leading axis for one point. Complex for a phasor.

        Raises:
            ValueError: A point is outside the mesh, past that tolerance, or inside
                a volume where the field is not defined: outside its ``support``, or
                inside a volume the model excludes from the solve (inside metal).
                With points or node coordinates computed inside `jax.jit`, this
                surfaces as a ``jax.errors.JaxRuntimeError``, or as ``ValueError``
                from a jitted function that has already succeeded, with the
                same message. On a 2D mesh, also for points with a third
                coordinate: pass ``(n, 2)`` points.
        """
        from gfem import _objective

        recorder = _objective.recording()
        if recorder is not None:
            recorder.point(self)
        return field_at(self, points)

    def to_meshio(self, *, unfold: bool = True) -> meshio.Mesh:
        r"""The field sampled for visualization, as a `meshio.Mesh`.

        Every tetrahedron of the support is cut into ``order**3`` (at least
        one) sub-tetrahedra (on a 2D mesh, every triangle into ``order**2``
        sub-triangles, at z = 0), and the field is sampled at their vertices,
        separately per tetrahedron (so fields that jump across elements show
        their jumps). Coordinates are in metres and values in SI units. A
        real field is the point data ``quantity`` (e.g. ``"V"``); a complex
        one is ``"<quantity>_real"`` and ``"<quantity>_imag"``. The cell data
        ``region`` and ``entity`` give the gmsh physical and entity numbers of
        the parent tetrahedron; mask a perfectly matched layer's regions
        (`gfem.PML`) by ``region``, since the field there is not physical.

        Args:
            unfold: For a field of a model with symmetry planes
                (`gfem.SymmetryPlane`), append the :math:`2^n - 1` mirrored
                copies of the sub-elements so that the file shows the full
                device (reflected points, cells reordered to keep positive
                volumes, point data signed as the full device's field, ``region``
                and ``entity`` copied). The integer cell data ``image`` is the
                bitmask of the copy: bit :math:`i` is set when it is reflected
                across the :math:`i`-th plane in the order x, y, z, and 0 is the
                solved part. Nodes on a plane are duplicated, not merged, so the
                normal :math:`E` on a PMC plane shows its jump between the two
                sides (a discretization error: read the field off the plane).
                ``False`` keeps the solved part alone, without ``image``. No
                effect without planes.

        Raises:
            TypeError: The field holds JAX tracers: export concrete values,
                outside `jax.jit` / `jax.grad`.
            gfem.DistributedUnsupportedError: The field is a piece across ranks.
        """
        self._refuse_export()
        self._check_concrete("to_meshio")
        return _meshio_mesh(self._sampled(unfold))

    def to_vtu(self, path: str | Path, *, unfold: bool = True) -> None:
        """Write the field to a VTU file for ParaView (see `to_meshio`).

        Across ranks this is collective: rank 0 gathers the samples and writes the
        one file, the same as one process's but for round-off.

        Args:
            path: The file to write.
            unfold: As for `to_meshio`: append the mirrored copies across the
                model's symmetry planes.

        Raises:
            TypeError: The field holds JAX tracers: export concrete values,
                outside `jax.jit` / `jax.grad`.
            OSError: Rank 0 cannot write the file; on every rank.
        """
        comm = self._communicator
        if comm is None:
            self.to_meshio(unfold=unfold).write(Path(path), file_format="vtu")
            return
        self._check_concrete("to_vtu")
        with _mpi.section(comm):
            shape = np.asarray(self.coefficients.shape)
            _mpi.check_call(
                comm,
                "Field.to_vtu",
                {"the shape of a piece": shape, "the path": str(path)},
            )
            sampled = self._sampled(unfold)

            def write() -> dict[str, np.ndarray]:
                _meshio_mesh(sampled).write(Path(path), file_format="vtu")
                return {}

            _mpi.on_root(comm, write, results=(OSError, ValueError))

    def to_pyvista(self, *, unfold: bool = True) -> Any:
        """The field as a ``pyvista.UnstructuredGrid`` (see `to_meshio`).

        Needs the optional ``plot`` extra: ``pip install "gfem[plot]"``.

        Args:
            unfold: As for `to_meshio`: append the mirrored copies across the
                model's symmetry planes.

        Raises:
            gfem.DistributedUnsupportedError: The field is a piece across ranks.
        """
        self._refuse_export()
        try:
            pyvista = importlib.import_module("pyvista")
        except ImportError:
            raise ImportError(
                'to_pyvista needs pyvista: pip install "gfem[plot]".'
            ) from None
        return pyvista.from_meshio(self.to_meshio(unfold=unfold))

    def _sampled(self, unfold: bool, subdivisions: int | None = None) -> Any:
        """The engine's sample, with the images of the symmetry planes if ``unfold``.

        ``subdivisions`` is the number of cuts of each element edge (None: the
        exporter's rule).
        """
        sampled = _engine().sample(self, subdivisions)
        if not unfold:
            return sampled
        planes = _symmetry.sorted_planes(tuple(p for p, _ in self._symmetry_planes))
        return _symmetry.unfold_sample(sampled, planes, self.quantity)

    def _gathered(self) -> Field:
        """A piece as a one-process field: whole on rank 0, empty elsewhere.

        Collective. Its DOFs are in one process's numbering.
        """
        column = _engine().one_process_column(self)
        if column is None:
            column = np.zeros(0, self.coefficients.dtype)
        return dataclasses.replace(self, coefficients=column, _comm=None)

    def _refuse_export(self) -> None:
        if self._comm is not None:
            _mpi.refuse_feature("field_export")

    def _check_concrete(self, method: str) -> None:
        if is_traced(self):
            raise TypeError(
                f"Field.{method} needs concrete values and cannot run under "
                "jax.jit, jax.grad or jax.vmap; export the field outside the "
                "transformed function."
            )

    def __repr__(self) -> str:
        kind = "complex" if self.is_complex else "real"
        omega = "" if self.omega is None else ", time-harmonic"
        planes = "".join(
            f", {plane.wall} symmetry plane {plane.axis}={plane.position:g} m"
            for plane, _ in self._symmetry_planes
        )
        return (
            f"Field({self.quantity} in {self.unit}, {self.space} order "
            f"{self.order}, {kind}{omega}, {self.coefficients.shape[0]} "
            f"coefficients, support={list(self.support)}{planes})"
        )


register_fields(Field, ("coefficients", "mesh", "omega", "_wave_vector", "_incident"))


@dataclasses.dataclass(frozen=True, eq=False)
class ReducedFields(Sequence[Field]):
    r"""Fields stored as one shared basis and a short coordinate vector each.

    An adaptive frequency sweep keeps its fields this way: field ``k`` has
    the coefficients ``basis @ coordinates[k]``, formed when it is read, so
    the result holds one ``(n_dofs, n)`` real basis instead of one
    ``n_dofs`` complex vector per field. Indexing and iterating give
    ordinary `Field` objects; every field shares the descriptor below. The
    basis holds the total field: a field of an incident column carries its
    incident part, rebuilt from the source at the field's own frequency, so
    its incident and scattered parts read as on a uniform sweep.

    Under a JAX transformation a field is
    :math:`\operatorname{sg}(V c_k) + z_k`, with :math:`\operatorname{sg}`
    the stop-gradient and :math:`z_k = 0` a full-size zero output of the
    solve (the cotangent carrier): a measurement's cotangent on the field
    reaches the solve whole, which solves a full-size adjoint at the field's
    frequency. The gradient is then the full solve's, read with the reduced
    solution: exact at the sample frequencies and accurate to the sweep's
    field error between them. The carrier costs :math:`16 N` bytes per kept
    field while the transformation traces the solve, and a result returned
    out of `jax.jit` or `jax.vmap` holds it as zeros (a field read from it
    then ignores it, and a written result does not store it). A gradient that
    reaches ``basis`` or ``coordinates`` themselves raises
    `gfem.NonDifferentiableError` while `jax.grad` computes the gradient. With
    frozen samples (``Driven.samples``) the basis may end in zero columns:
    it is padded to a size known before the solve.

    Attributes:
        basis: The real basis, ``(n_dofs, n)``.
        coordinates: Complex coordinates, ``(n_fields, n)``.
        omega: Angular frequency of each field, rad/s, ``(n_fields,)``.
        mesh: As for `Field`.
        quantity: As for `Field`.
        unit: As for `Field`.
        space: As for `Field`.
        order: As for `Field`.
        support: As for `Field`.
    """

    basis: jax.Array
    coordinates: jax.Array
    omega: jax.Array
    mesh: Mesh
    quantity: str
    unit: str
    space: str
    order: int
    support: tuple[str, ...]
    _excluded: tuple[tuple[int, int], ...] = ()
    _reference_frequency: float | None = None
    _wave_vector: tuple[float, float, float] | None = None
    _lattice: tuple[tuple[float, float, float], ...] = ()
    #: Per field, the point dipoles whose load solved it (`Field`).
    _point_sources: tuple[tuple[tuple[str, tuple[float, float, float]], ...], ...] = ()
    #: Per field, its incident part (`Field`), or ``None`` for a field without
    #: one; ``()`` when no field has one. The part holds the source, so a
    #: field's incident and scattered parts are rebuilt exactly at its
    #: frequency, as on a uniform sweep.
    _incident: tuple[IncidentPart | None, ...] = ()
    #: The cotangent carrier ``(n_dofs, n_fields)``: zeros, present under a
    #: JAX transformation only (``()`` otherwise), added to each field's
    #: coefficients so its cotangent reaches the solve whole.
    _carrier: Any = ()
    #: The model's symmetry planes with their kept sides (`Field`).
    _symmetry_planes: tuple = ()

    def __post_init__(self) -> None:
        """Hold the arrays as JAX arrays with matching shapes."""
        _symmetry.check_quantity(self._symmetry_planes, self.quantity)
        basis = jnp.asarray(self.basis)
        coordinates = jnp.asarray(self.coordinates)
        omega = jnp.asarray(self.omega)
        shapes_match = (
            basis.ndim == coordinates.ndim == 2
            and coordinates.shape[1] == basis.shape[1]
            and omega.shape == coordinates.shape[:1]
        )
        if not shapes_match:
            raise ValueError(
                f"ReducedFields shapes do not match: basis {basis.shape}, "
                f"coordinates {coordinates.shape}, omega {omega.shape}."
            )
        object.__setattr__(self, "basis", basis)
        object.__setattr__(self, "coordinates", coordinates)
        object.__setattr__(self, "omega", omega)
        object.__setattr__(self, "support", tuple(self.support))

    def __len__(self) -> int:
        """The number of fields."""
        return self.coordinates.shape[0]

    def __getitem__(self, k: int) -> Field:  # ty: ignore[invalid-method-override]
        """Field ``k``, its coefficients formed from the basis."""
        if isinstance(k, bool) or not isinstance(k, int):
            raise TypeError(f"ReducedFields indices are ints, got {k!r}.")
        if not -len(self) <= k < len(self):
            raise IndexError(f"Field {k} of {len(self)}.")
        if not is_traced(self._carrier):  # no carrier to differentiate through
            coefficients = jax.lax.stop_gradient(self.basis) @ self.coordinates[k]
        else:
            # the field's gradient is the full-size adjoint's, through the carrier
            coefficients = (
                jax.lax.stop_gradient(self.basis @ self.coordinates[k])
                + self._carrier[:, k]
            )
        return Field(
            coefficients=coefficients,
            mesh=self.mesh,
            quantity=self.quantity,
            unit=self.unit,
            space=self.space,
            order=self.order,
            support=self.support,
            omega=self.omega[k],
            _excluded=self._excluded,
            _reduced=True,
            _reference_frequency=self._reference_frequency,
            _wave_vector=self._wave_vector,
            _lattice=self._lattice,
            _point_sources=self._point_sources[k] if self._point_sources else (),
            _incident=self._incident[k] if self._incident else None,
            _symmetry_planes=self._symmetry_planes,
        )

    def __iter__(self) -> Iterator[Field]:
        """The fields, in order."""
        return (self[k] for k in range(len(self)))

    def __repr__(self) -> str:
        return (
            f"ReducedFields({len(self)} {self.quantity} fields in {self.unit}, "
            f"basis of {self.basis.shape[1]} vectors over {self.basis.shape[0]} "
            f"coefficients, {self.space} order {self.order})"
        )


register_fields(
    ReducedFields,
    ("basis", "coordinates", "omega", "mesh", "_incident", "_carrier"),
)


class FieldMap(Mapping[str, Field]):
    r"""A read-only mapping of labels to fields, in a fixed order (a pytree).

    For example a result's terminal potentials, by terminal name.

    Attributes:
        wavenumber: The axial wavenumber :math:`q` (rad/m) of a displacement
            :math:`u(x, y)\,e^{-iqz}` of a 2D section, whose :math:`\partial_z`
            is :math:`-iq` (`gfem.strain` adds it); 0 for a field that does not
            vary along :math:`z`, and for a field of a 3D mesh.
    """

    def __init__(
        self,
        fields: Mapping[str, Field],
        *,
        label: str = "field",
        wavenumber: float = 0.0,
    ) -> None:
        """Map ``fields`` in their given order; ``label`` names a key in errors."""
        self._fields = dict(fields)
        self._label = label
        self._wavenumber = wavenumber

    @property
    def wavenumber(self) -> float:
        """The axial wavenumber :math:`q` in rad/m (read-only)."""
        return self._wavenumber

    def __eq__(self, other: object) -> bool:
        """Equal fields under equal labels at the same wavenumber."""
        if isinstance(other, FieldMap):
            return self._wavenumber == other._wavenumber and dict(self._fields) == dict(
                other._fields
            )
        return NotImplemented

    __hash__ = None  # type: ignore[assignment]  # a mutable-valued mapping

    def __getitem__(self, key: str) -> Field:
        """The field ``key``.

        Raises:
            KeyError: No such label; the message lists the known ones.
        """
        try:
            return self._fields[key]
        except KeyError:
            known = ", ".join(repr(k) for k in self._fields)
            raise KeyError(
                f"No {self._label} {key!r}; the known ones are {known}."
            ) from None

    def __iter__(self) -> Iterator[str]:
        """The labels, in order."""
        return iter(self._fields)

    def __len__(self) -> int:
        """The number of fields."""
        return len(self._fields)

    def __repr__(self) -> str:
        shown = f", wavenumber={self.wavenumber:g}" if self.wavenumber else ""
        return f"FieldMap({self._fields!r}{shown})"


def _flatten_map(m: FieldMap):
    keys = tuple(m)
    children = tuple((jax.tree_util.DictKey(k), m[k]) for k in keys)
    return children, (keys, m._label, m._wavenumber)  # noqa: SLF001


def _unflatten_map(aux, children) -> FieldMap:
    keys, label, wavenumber = aux
    return FieldMap(
        dict(zip(keys, children, strict=True)), label=label, wavenumber=wavenumber
    )


jax.tree_util.register_pytree_with_keys(FieldMap, _flatten_map, _unflatten_map)


def _meshio_mesh(sampled: Any) -> meshio.Mesh:
    """A `meshio.Mesh` of what `gfem._engine.fields.sample` returned."""
    import meshio

    points, cells, point_data, cell_data = sampled
    return meshio.Mesh(
        points,
        [("tetra" if cells.shape[1] == 4 else "triangle", cells)],
        point_data=point_data,
        cell_data={k: [v] for k, v in cell_data.items()},
    )


def _engine() -> Any:
    """The engine's field kernels, imported on first use (they load NGSolve)."""
    return importlib.import_module("gfem._engine.fields")
