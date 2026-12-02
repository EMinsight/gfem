"""The families of a differentiable input, and an input's role in a solve.

An input kind is a tuple whose first entry names its owner: ``"material"``,
``"law"``, ``"boundary"``, ``"port"``, ``"nodes"``, ``"model"`` or
``"problem"``. A few kinds are finer than their owner and are families of
their own: the specific family wins over the owner, so a wave or Floquet
port's offset is a ``"port offset"`` and not a ``"port"``, a thermal boundary
value is a ``"thermal value"`` and not a ``"boundary"``, and a background
stack's planes are ``"background"`` and not ``"model"``. The families are
disjoint.

A rule's ``role(kind)`` is then one `input_role` call: the families it leaves
unread, and for the material properties and the law parameters it reads, which
ones.
"""

from collections.abc import Container
from typing import Literal

from gfem._boundaries import THERMAL_VALUES

__all__ = [
    "BACKGROUND_GROUND_KIND",
    "BACKGROUND_INTERFACES_KIND",
    "input_family",
    "input_role",
    "is_background_kind",
    "is_port_offset",
    "is_thermal_value",
]

#: The input kinds of a model's background stack planes.
BACKGROUND_INTERFACES_KIND = ("model", "background", "interfaces")
BACKGROUND_GROUND_KIND = ("model", "background", "ground")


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
    return kind[0] == "boundary" and len(kind) == 3 and kind[2] in THERMAL_VALUES


def input_family(kind: tuple) -> str:
    """The family of input ``kind``.

    ``"background"`` (a background stack's planes), ``"port offset"`` (not a
    ``"port"``), ``"thermal value"`` (not a ``"boundary"``), else ``kind[0]``:
    ``"material"``, ``"law"``, ``"boundary"``, ``"port"``, ``"nodes"``,
    ``"problem"``, or whatever other owner a kind names.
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
    property); of a ``"law"`` parameter (``kind[-1]``), ``law_parameters`` are
    (``None``: every parameter). Every other kind is read.
    """
    family = input_family(kind)
    if family in unread:
        return "unread"
    if family == "material" and properties is not None:
        return "read" if kind[2] in properties else "unread"
    if family == "law" and law_parameters is not None:
        return "read" if kind[-1] in law_parameters else "unread"
    return "read"
