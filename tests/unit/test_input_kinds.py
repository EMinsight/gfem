"""The input families and the one role function every rule's ``role`` calls."""

import pytest

from gfem._boundaries import THERMAL_VALUES
from gfem._eigen import rule as eigen_rule
from gfem._engine import (
    dc_conduction,
    driven,
    electrostatic,
    kerr_driven,
    mechanical_eigen,
    piezoelectric,
    thermal,
)
from gfem._engine.input_kinds import (
    BACKGROUND_GROUND_KIND,
    BACKGROUND_INTERFACES_KIND,
    input_family,
    input_role,
)
from gfem._engine.sensitivity import BEND_AT_KIND, FREQUENCY_KIND
from gfem._sweep import port_mode

FAMILY_CASES = [
    (BACKGROUND_INTERFACES_KIND, "background"),
    (BACKGROUND_GROUND_KIND, "background"),
    (("model", "other"), "model"),
    (("material", "m", "eps_r"), "material"),
    (("law", "m", "eps_inf"), "law"),
    (("law", "m", 0, "omega_p"), "law"),
    (("boundary", 0, "resistance"), "boundary"),
    (("boundary", 0, "fill", "fill"), "boundary"),
    (("boundary", 0), "boundary"),
    (("port", 0, "inductance"), "port"),
    (("port", 0, "x", "y"), "port"),
    (("port", 0), "port"),
    (("port", 0, "offset"), "port offset"),
    (("nodes",), "nodes"),
    (("problem", ".density"), "problem"),
    (("something else", 1), "something else"),
]


@pytest.mark.parametrize(("kind", "family"), FAMILY_CASES)
def test_input_family(kind, family):
    assert input_family(kind) == family
    assert input_family(list(kind)) == family


@pytest.mark.parametrize("value", THERMAL_VALUES)
def test_a_thermal_boundary_value_is_not_a_boundary(value):
    assert input_family(("boundary", 3, value)) == "thermal value"


def test_a_port_offset_is_not_a_port():
    assert input_family(("port", 1, "offset")) == "port offset"
    assert input_family(("port", 1, "inductance")) == "port"


def test_role_of_an_unread_family_wins_over_the_property_lists():
    unread = frozenset({"material"})
    assert (
        input_role(("material", "m", "eps_r"), unread=unread, properties={"eps_r"})
        == "unread"
    )


def test_role_of_a_material_property():
    kind = ("material", "m", "eps_r")
    assert input_role(kind, unread=frozenset()) == "read"
    assert input_role(kind, unread=frozenset(), properties={"eps_r"}) == "read"
    assert input_role(kind, unread=frozenset(), properties={"mu_r"}) == "unread"
    assert input_role(kind, unread=frozenset(), properties=set()) == "unread"


def test_role_of_a_law_parameter_reads_the_last_entry():
    unread = frozenset()
    assert input_role(("law", "m", "eps_inf"), unread=unread) == "read"
    for kind in (("law", "m", "eps_inf"), ("law", "m", 2, "eps_inf")):
        assert input_role(kind, unread=unread, law_parameters={"eps_inf"}) == "read"
        assert input_role(kind, unread=unread, law_parameters={"gamma"}) == "unread"


def test_role_of_any_other_family_is_read_unless_listed():
    kind = ("nodes",)
    assert input_role(kind, unread=frozenset()) == "read"
    assert input_role(kind, unread={"nodes"}) == "unread"
    assert input_role(("weird", 0), unread=frozenset({"nodes"})) == "read"


def _roles(unread, reads=frozenset({"eps_r"}), **extra):
    kinds = {
        "background": BACKGROUND_INTERFACES_KIND,
        "port offset": ("port", 0, "offset"),
        "thermal value": ("boundary", 0, "temperature"),
        "boundary": ("boundary", 0, "resistance"),
        "port": ("port", 0, "inductance"),
        "law": ("law", "m", 0, "eps_inf"),
        "material read": ("material", "m", "eps_r"),
        "material unread": ("material", "m", "other"),
        "nodes": ("nodes",),
        "problem": ("problem", ".density"),
        "frequency": FREQUENCY_KIND,
    }
    return {
        name: input_role(kind, unread=unread, properties=reads, **extra)
        for name, kind in kinds.items()
    }


def test_electrostatic_rule_table():
    got = _roles(electrostatic._UNREAD, law_parameters=electrostatic._STATIC_PARAMETERS)
    assert got == {
        "background": "unread",
        "port offset": "unread",
        "thermal value": "unread",
        "boundary": "unread",
        "port": "unread",
        "law": "read",
        "material read": "read",
        "material unread": "unread",
        "nodes": "read",
        "problem": "read",
        "frequency": "read",
    }


def test_electrostatic_reads_the_static_law_parameters():
    unread = electrostatic._UNREAD
    params = electrostatic._STATIC_PARAMETERS
    for name in params:
        kind = ("law", "m", name)
        assert input_role(kind, unread=unread, law_parameters=params) == "read"
    kind = ("law", "m", 0, "omega_p")
    assert input_role(kind, unread=unread, law_parameters=params) == "unread"


def test_driven_rule_table_with_and_without_incident_columns():
    without = _roles(driven._UNREAD_NO_INCIDENT)
    with_incident = _roles(driven._UNREAD)
    assert without["background"] == "unread"
    assert with_incident["background"] == "read"
    for table in (without, with_incident):
        assert table["port offset"] == "unread"
        assert table["thermal value"] == "unread"
        assert table["boundary"] == "read"
        assert table["port"] == "read"
        assert table["law"] == "read"
        assert table["material read"] == "read"
        assert table["material unread"] == "unread"
        assert table["nodes"] == "read"
    assert {k: v for k, v in without.items() if k != "background"} == {
        k: v for k, v in with_incident.items() if k != "background"
    }


def test_thermal_rule_table_reads_the_thermal_values_only():
    got = _roles(thermal._UNREAD)
    assert got["thermal value"] == "read"
    assert got["background"] == "unread"
    assert got["port offset"] == "unread"
    for name in ("law", "boundary", "port", "material unread"):
        assert got[name] == "unread"
    for name in ("material read", "nodes", "problem"):
        assert got[name] == "read"


def test_dc_conduction_rule_table():
    got = _roles(dc_conduction._UNREAD)
    for name in (
        "background",
        "port offset",
        "thermal value",
        "law",
        "boundary",
        "port",
        "material unread",
    ):
        assert got[name] == "unread"
    for name in ("material read", "nodes", "problem"):
        assert got[name] == "read"


@pytest.mark.parametrize("module", [piezoelectric, mechanical_eigen])
def test_piezoelectric_and_mechanical_rule_table_reads_the_law(module):
    got = _roles(module._UNREAD)
    for name in (
        "background",
        "port offset",
        "thermal value",
        "boundary",
        "port",
        "material unread",
    ):
        assert got[name] == "unread"
    for name in ("law", "material read", "nodes", "problem"):
        assert got[name] == "read"


def test_kerr_rule_table_reads_everything_but_the_offset_and_the_stack():
    got = _roles(kerr_driven._UNREAD, reads=None)
    assert got.pop("background") == "unread"
    assert got.pop("port offset") == "unread"
    assert set(got.values()) == {"read"}


@pytest.mark.parametrize("module", [port_mode, eigen_rule])
def test_port_mode_and_eigen_rule_tables(module):
    got = _roles(module._UNREAD)
    for name in ("background", "port offset", "thermal value", "material unread"):
        assert got[name] == "unread"
    for name in ("boundary", "port", "law", "material read", "nodes", "problem"):
        assert got[name] == "read"


def test_the_bend_anchor_is_a_problem_kind_that_port_mode_refuses_itself():
    assert input_family(BEND_AT_KIND) == "problem"
    assert input_role(BEND_AT_KIND, unread=port_mode._UNREAD) == "read"
