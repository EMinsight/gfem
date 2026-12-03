"""The generic JSON + .npz codec behind job.json / result.json."""

import dataclasses
import inspect
import json
import math
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from gfem import _codec


@dataclasses.dataclass(frozen=True)
class Toy:
    values: jax.Array
    table: dict
    label: str = "x"
    extra: float = 1.0


_codec.register(Toy, tag="_TestToy")
CONTEXT = _codec.Context(Path())


def _round_trip(value):
    enc = _codec.Encoder(CONTEXT)
    doc = json.loads(json.dumps(enc.encode(value), allow_nan=False))
    return doc, enc.arrays, _codec.Decoder(CONTEXT, enc.arrays).decode(doc)


def test_a_registered_dataclass_round_trips_with_arrays_by_path():
    toy = Toy(
        values=jnp.arange(3.0) + 1j,
        table={"a": np.ones(2), "$odd": (math.nan, -math.inf, 2 + 3j, None, True)},
        label="y",
    )
    doc, arrays, back = _round_trip(toy)
    assert set(arrays) == {".values", ".table['a']"}
    assert doc["$type"] == "_TestToy"
    assert isinstance(back.values, jax.Array)
    assert back.values.dtype == jnp.complex128
    np.testing.assert_array_equal(back.values, toy.values)
    assert isinstance(back.table["a"], np.ndarray)
    nan, inf, z, none, true = back.table["$odd"]
    assert math.isnan(nan)
    assert inf == -math.inf
    assert (z, none, true) == (2 + 3j, None, True)
    assert back.label == "y"


def test_arguments_missing_from_an_older_file_take_their_defaults():
    doc, arrays, _ = _round_trip(Toy(values=jnp.ones(1), table={}, extra=5.0))
    del doc["extra"]
    assert _codec.Decoder(CONTEXT, arrays).decode(doc).extra == 1.0


def test_unregistered_values_are_refused():
    with pytest.raises(TypeError, match="object is not a serializable"):
        _codec.Encoder(CONTEXT).encode(object())


def test_tags_are_unique():
    with pytest.raises(ValueError, match="already taken"):
        _codec.register(dataclasses.make_dataclass("Other", ["a"]), tag="_TestToy")


def test_a_reader_of_its_own_declares_the_keys_it_takes():
    cls = dataclasses.make_dataclass("_TestOwnReader", ["a"])
    with pytest.raises(TypeError, match="names"):
        _codec.register(cls, from_args=lambda args, _: cls(args["a"]))
    assert cls not in _codec._BY_TYPE


def test_an_unknown_key_is_refused_without_a_file_name():
    cls = dataclasses.make_dataclass("_TestKeyed", ["a", ("b", int, 0)])
    _codec.register(cls)
    decoder = _codec.Decoder(CONTEXT, {})
    assert decoder.decode({"$type": "_TestKeyed", "a": 1}) == cls(1)
    with pytest.raises(ValueError, match=r"^_TestKeyed has no 'c' in this gfem"):
        decoder.decode({"$type": "_TestKeyed", "a": 1, "c": 2})


def test_lumped_values_round_trip_as_plain_numbers():
    import gfem.job  # noqa: F401 - registers the gfem classes
    from gfem import Impedance, LumpedPort

    port = LumpedPort("p1", "s", "+z", resistance=50.0, inductance=2e-9)
    sheet = Impedance("a", resistance=1e3, capacitance=1e-15)
    doc, arrays, back = _round_trip((port, sheet))
    assert arrays == {}
    assert doc[0]["inductance"] == 2e-9
    assert back == (port, sheet)


def test_an_eigenmode_result_keeps_its_wave_port_s_coupling_q_in_model_order():
    import gfem.job  # registers the gfem classes

    result = gfem.EigenmodeResult(
        omega=jnp.array([1e10 + 1e6j, 2e10 + 3e6j]),
        error=jnp.array([1e-12, 2e-12]),
        q_port={"wave": jnp.array([4e3, math.inf]), "lumped": jnp.array([5e3, 6e3])},
    )
    _, _, back = _round_trip(result)
    assert list(back.q_port) == ["wave", "lumped"]
    for name, values in result.q_port.items():
        np.testing.assert_array_equal(back.q_port[name], values)


def test_an_eigenmode_result_keeps_its_requested_power_share_and_loads_without_it():
    import gfem.job  # registers the gfem classes

    result = gfem.EigenmodeResult(
        omega=jnp.array([1e10 + 1e6j, 2e10 + 3e6j]),
        error=jnp.array([1e-12, 2e-12]),
        requested_power_share={"b": jnp.array([0.97, math.nan]), "a": jnp.ones(2)},
    )
    doc, arrays, back = _round_trip(result)
    assert list(back.requested_power_share) == ["b", "a"]
    for name, values in result.requested_power_share.items():
        np.testing.assert_array_equal(back.requested_power_share[name], values)
    # a file written before the field existed reads through its default
    del doc["requested_power_share"]
    old = _codec.Decoder(CONTEXT, arrays).decode(doc)
    assert old.requested_power_share == {}


# --- fields omitted at their default ----------------------------------------------


@dataclasses.dataclass(frozen=True)
class _Omit:
    arr: object = None
    seq: tuple = ()
    table: dict = dataclasses.field(default_factory=dict)
    flag: bool = False
    label: str = "auto"
    kept: float = 2.0


def _omit_codec(**omitted):
    # a fresh tag per registration: the codec table is global
    cls = dataclasses.make_dataclass(
        "_OmitCls", [(f.name, object, f) for f in dataclasses.fields(_Omit)]
    )
    _codec.register(cls, tag=f"_TestOmit{len(_codec._BY_TAG)}", omitted=omitted)
    return cls


def _encoded(value):
    return _codec.Encoder(CONTEXT).encode(value)


def test_omitted_arguments_are_left_out_at_their_default_and_kept_in_order():
    cls = _omit_codec(arr=None, seq=(), table={}, flag=False, label="auto", kept=2.0)
    doc = _encoded(cls())
    assert list(doc) == ["$type"]
    doc = _encoded(
        cls(arr=np.ones(2), seq=(1,), table={"a": 1}, flag=True, label="x", kept=3.0)
    )
    assert list(doc)[1:] == ["arr", "seq", "table", "flag", "label", "kept"]
    # equal to the default but not by the field's own rule: still written
    assert list(_encoded(cls(kept=2.0, label="x"))) == ["$type", "label"]


def test_an_array_is_never_compared_with_a_none_default():
    cls = _omit_codec(arr=None)
    # an array whose truth value would raise is written, not compared
    doc = _encoded(cls(arr=np.zeros(3)))
    assert "arr" in doc
    assert "arr" not in _encoded(cls(arr=None))


def test_an_empty_tuple_or_dict_is_omitted_and_a_filled_one_is_not():
    cls = _omit_codec(seq=(), table={})
    assert {"seq", "table"}.isdisjoint(_encoded(cls(seq=(), table={})))
    assert "seq" in _encoded(cls(seq=(0,)))
    assert "table" in _encoded(cls(table={"a": 0}))
    # an empty array has no length to compare with a default: it is empty
    assert "seq" not in _encoded(cls(seq=np.zeros(0)))


def test_any_other_default_is_omitted_by_equality():
    cls = _omit_codec(flag=False, label="auto", kept=2.0)
    assert {"flag", "label", "kept"}.isdisjoint(
        _encoded(cls(flag=False, label="auto", kept=2))
    )
    assert "flag" in _encoded(cls(flag=True))


def test_an_omitted_name_outside_the_arguments_is_refused():
    @dataclasses.dataclass(frozen=True)
    class Stray:
        a: int = 0

    with pytest.raises(TypeError, match="'b'"):
        _codec.register(Stray, tag="_TestStray", omitted={"b": None})
    assert "_TestStray" not in _codec._BY_TAG


def test_an_omitted_argument_a_to_args_does_not_write_is_ignored():
    @dataclasses.dataclass(frozen=True)
    class Partial:
        a: int = 0
        b: int = 0

    _codec.register(
        Partial,
        tag="_TestPartial",
        to_args=lambda p, _: {"a": p.a},
        omitted={"b": 0},
    )
    assert _encoded(Partial(b=1)) == {"$type": "_TestPartial", "a": 0}


def test_a_field_added_later_and_omitted_keeps_the_encoding_and_the_sidecar_key():
    @dataclasses.dataclass(frozen=True)
    class V1:
        values: jax.Array
        label: str = "x"

    @dataclasses.dataclass(frozen=True)
    class V2:
        values: jax.Array
        label: str = "x"
        extra: jax.Array | None = None

    _codec.register(V1, tag="_TestV1")
    # V2 is the same class a gfem later: tag and arguments of v1, plus one
    _codec.register(V2, tag="_TestV2", omitted={"extra": None})
    values = jnp.arange(3.0)

    def text(value):
        enc = _codec.Encoder(CONTEXT)
        return json.dumps(enc.encode(value)).replace("_TestV2", "_TestV1"), enc.arrays

    t1, a1 = text(V1(values))
    t2, a2 = text(V2(values))
    assert t1 == t2
    assert set(a1) == set(a2) == {".values"}
    t3, a3 = text(V2(values, extra=jnp.ones(2)))
    assert '"extra": {"$array": ".extra"}' in t3
    assert set(a3) == {".values", ".extra"}


def _gfem_registrations():
    import gfem  # noqa: F401  (registers every class)

    return [c for c in _codec._BY_TYPE.values() if c.omitted]


# a PortModeField's polarization is its mode space's, not a constructor argument
_NOT_A_PARAMETER = object()


def _constructor_default(cls, name):
    """What the constructor gives ``name`` when it is left out."""
    if dataclasses.is_dataclass(cls):
        field = next((f for f in dataclasses.fields(cls) if f.name == name), None)
        if field is not None and field.default is not dataclasses.MISSING:
            return field.default
        if field is not None and field.default_factory is not dataclasses.MISSING:
            return field.default_factory()
    # a class with its own __init__ (Background) or none (Model): the signature
    parameter = inspect.signature(cls).parameters.get(name)
    if parameter is None:
        return _NOT_A_PARAMETER
    assert parameter.default is not inspect.Parameter.empty, (cls.__name__, name)
    return parameter.default


def test_every_gfem_omitted_default_is_the_constructors_default():
    registrations = _gfem_registrations()
    assert registrations
    for codec in registrations:
        for name, default in codec.omitted:
            actual = _constructor_default(codec.cls, name)
            if actual is _NOT_A_PARAMETER:
                assert codec.cls.__name__ == "PortModeField"
                continue
            assert _codec._unset(actual, default), (codec.cls.__name__, name)
