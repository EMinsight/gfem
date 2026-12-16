"""The families of a differentiable input, and an input's role in a solve.

An input kind is a tuple whose first entry names its owner: ``"material"``,
``"law"``, ``"mu_law"``, ``"temperature_law"``, ``"boundary"``, ``"port"``,
``"nodes"``, ``"model"`` or ``"problem"``. A temperature law's parameter is
``("temperature_law", region, property, parameter)``. A few kinds are finer
than their owner and are families of their own: the specific family wins over
the owner, so a wave or Floquet port's offset is a ``"port offset"`` and not
a ``"port"``, a thermal boundary value is a ``"thermal value"`` and not a
``"boundary"``, and a background stack's planes are ``"background"`` and not
``"model"``. The families are disjoint.

A rule's ``role(kind)`` is then one `input_role` call: the families it leaves
unread, and for the material properties and the law parameters it reads, which
ones.
"""

from collections.abc import Container
from typing import Literal

from gfem._boundaries import THERMAL_KINDS

__all__ = [
    "BACKGROUND_GROUND_KIND",
    "BACKGROUND_INTERFACES_KIND",
    "input_family",
    "input_role",
    "is_background_kind",
    "is_port_offset",
    "is_thermal_value",
    "law_axis",
    "law_kind_key",
    "law_parameter",
]

#: The input kinds of a model's background stack planes.
BACKGROUND_INTERFACES_KIND = ("model", "background", "interfaces")
BACKGROUND_GROUND_KIND = ("model", "background", "ground")


def law_axis(kind: tuple) -> int | None:
    """The principal axis of a ``"law"`` kind of a tensor of laws, else ``None``.

    The kind of a law's parameter is ``("law", region, *parameter)``, and of
    a tensor of laws ``("law", region, ("axis", k), *parameter)``: the axis
    slot sits after the region, which stays ``kind[1]``.
    """
    slot = kind[2] if len(kind) > 2 else None
    if isinstance(slot, tuple) and slot[0] == "axis":
        return int(slot[1])
    return None


def law_parameter(kind: tuple) -> tuple:
    """The parameter of a ``"law"`` or ``"mu_law"`` kind.

    ``("eps_inf",)`` (``("mu_inf",)`` for a permeability law) or ``(index, name)``.
    """
    return tuple(kind[2:]) if law_axis(kind) is None else tuple(kind[3:])


def law_kind_key(kind: tuple) -> tuple[str, int | None] | str:
    """The key of a ``"law"`` or ``"mu_law"`` kind, as the law region gives it.

    ``(region, axis)``, as `LawRegion.key` gives it, for a permittivity law;
    the region, as `MuLawRegion.key` gives it, for a permeability law (a
    scalar law has no axis).
    """
    if kind[0] == "mu_law":
        return kind[1]
    return (kind[1], law_axis(kind))


def is_background_kind(kind: tuple) -> bool:
    """Whether input ``kind`` is a background stack's plane heights or ground."""
    return tuple(kind) in (BACKGROUND_INTERFACES_KIND, BACKGROUND_GROUND_KIND)


def is_port_offset(kind: tuple) -> bool:
    """Whether input ``kind`` is a wave or Floquet port's offset.

    The kind is ``("port", i, "offset")``.

    No rule reads it: the host de-embeds at its value, and the derivative is
    the result-build factor's (`gfem._adjoint.result_build.result_build_factor`),
    so every rule's role for it is ``"unread"``.
    """
    return kind[0] == "port" and len(kind) == 3 and kind[2] == "offset"


def is_thermal_value(kind: tuple) -> bool:
    """Whether input ``kind`` is a thermal boundary value (a temperature, an h...)."""
    return kind[0] == "boundary" and len(kind) == 3 and kind[2] in THERMAL_KINDS


def input_family(kind: tuple) -> str:
    """The family of input ``kind``.

    ``"background"`` (a background stack's planes), ``"port offset"`` (not a
    ``"port"``), ``"thermal value"`` (not a ``"boundary"``), else ``kind[0]``:
    ``"material"``, ``"law"``, ``"mu_law"``, ``"temperature_law"``,
    ``"boundary"``, ``"port"``, ``"nodes"``, ``"problem"``, or whatever other
    owner a kind names.
    """
    if is_background_kind(kind):
        return "background"
    if is_port_offset(kind):
        return "port offset"
    if is_thermal_value(kind):
        return "thermal value"
    return kind[0]


def input_role(
    kind: tuple,
    *,
    unread: frozenset[str] | set[str],
    properties: Container[str] | None = None,
    law_parameters: Container[str] | None = None,
) -> Literal["read", "unread"]:
    """``"read"`` if a solve depends on input ``kind``, else ``"unread"``.

    A kind whose `input_family` is in ``unread`` is not read. Of a
    ``"material"`` property, ``properties`` are the ones read (``None``: every
    property), and the same holds for a ``"temperature_law"`` parameter, which
    belongs to the property ``kind[2]``; of a ``"law"`` parameter
    (``kind[-1]``), ``law_parameters`` are (``None``: every parameter). Every
    other kind is read.
    """
    family = input_family(kind)
    if family in unread:
        return "unread"
    if family in ("material", "temperature_law") and properties is not None:
        return "read" if kind[2] in properties else "unread"
    if family == "law" and law_parameters is not None:
        return "read" if kind[-1] in law_parameters else "unread"
    return "read"
