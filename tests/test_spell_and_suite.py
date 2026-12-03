from __future__ import annotations

import json
import math
import random
from typing import Any

import pytest

from grammar_conformance import spell
from grammar_conformance.suite import compatible

# --- compatibility: every example in validation/README.md "Test Case Compatibility" ---------

@pytest.mark.parametrize(
    "spec, yes, no",
    [
        (None, [3, 4, 7, 2019, 2020], []),
        ("7", [7, 2019, 2020], [3, 4, 6]),
        ("<=2019", [3, 7, 2019], [2020]),
        ("6,<=2019", [6, 7, 2019], [4, 2020]),
        ("=2020", [2020], [7, 2019]),
        ("=3,7,<=2020", [3, 7, 2019, 2020], [4, 6]),
        ("<=3,7", [3, 7, 2020], [4, 6]),
    ],
)
def test_compatibility_examples(spec: str | None, yes: list[int], no: list[int]) -> None:
    for release in yes:
        assert compatible(spec, release), (spec, release)
    for release in no:
        assert not compatible(spec, release), (spec, release)


# --- spellings never change the value ------------------------------------------------------

def _same(a: Any, b: Any) -> bool:
    """JSON value equality as JSON Schema defines it (1 == 1.0; bool is not a number)."""
    if isinstance(a, bool) or isinstance(b, bool):
        return a is b
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return a == b
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(_same(x, y) for x, y in zip(a, b))
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(_same(a[k], b[k]) for k in a)
    return bool(a == b) and type(a) is type(b)


ALPHABET = ["a", "Z", "/", '"', "\\", "\n", "\x00", "\x1f", "é", "€", "\U0001f600", "\U00010000", " "]


def _random_value(rng: random.Random, depth: int = 0) -> Any:
    kind = rng.randrange(8 if depth < 3 else 5)
    if kind == 0:
        return None
    if kind == 1:
        return rng.random() < 0.5
    if kind == 2:
        return rng.choice([0, 1, -1, 7, 2**53 + 1, -(10**30)])
    if kind == 3:
        return rng.choice([0.5, -2.25, 1.0, 1e300, 5e-324, -0.0, 3.0])
    if kind == 4:
        return "".join(rng.choice(ALPHABET) for _ in range(rng.randrange(6)))
    if kind == 5:
        return [_random_value(rng, depth + 1) for _ in range(rng.randrange(4))]
    return {"".join(rng.choice(ALPHABET) for _ in range(rng.randrange(1, 4))): _random_value(rng, depth + 1) for _ in range(rng.randrange(4))}


@pytest.mark.parametrize("seed", range(300))
def test_every_spelling_parses_back_to_the_same_value(seed: int) -> None:
    rng = random.Random(seed)
    value = _random_value(rng)
    for order in spell.ORDERS.values():
        for style in [spell.Style(), *spell.VARIANTS.values()]:
            text = spell.write(value, style, order, None)
            assert _same(json.loads(text), value), (style, text)


def test_plain_spelling_matches_json_dumps() -> None:
    value = {"b": [1, 2.5, None, True], "a": "x/é"}
    assert spell.write(value) == json.dumps(value, separators=(",", ":"), ensure_ascii=False)


def test_escapes_are_exact() -> None:
    assert spell.write_string("a/b", spell.Style(escape_solidus=True)) == '"a\\/b"'
    assert spell.write_string("\U0001f600", spell.Style(escape_non_ascii=True)) == '"\\ud83d\\ude00"'
    assert spell.write_string("A", spell.Style(escape_all=True)) == '"\\u0041"'
    assert spell.write_string("k", spell.Style(escape_all=True), is_key=True) == '"k"'
    assert spell.write_string("k", spell.Style(escape_all=True, escape_keys=True), is_key=True) == '"\\u006b"'


def test_number_forms() -> None:
    assert spell.write_number(3, spell.Style(int_as_decimal=True)) == "3.0"
    assert spell.write_number(3, spell.Style(int_as_exponent=True)) == "3e0"
    assert spell.write_number(3.0, spell.Style(integral_float_as_int=True)) == "3"
    assert spell.write_number(0, spell.Style(zero_as_negative=True)) == "-0"
    with pytest.raises(ValueError):
        spell.write_number(math.nan, spell.Style())


def test_schema_order_follows_properties_then_rest() -> None:
    schema = {"properties": {"b": {}, "a": {"properties": {"y": {}, "x": {}}}}}
    value = {"z": 1, "a": {"x": 1, "y": 2}, "b": 0}
    assert spell.write(value, order=spell.schema_order, schema=schema) == '{"b":0,"a":{"y":2,"x":1},"z":1}'


def test_variants_skip_axes_that_change_nothing() -> None:
    base = spell.write(True)
    assert list(spell.variant_spellings(True, None, spell.data_order, base)) == []
