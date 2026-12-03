"""Write one JSON value many ways.

RFC 8259 lets the same value be spelled differently: member order, whitespace, string
escapes, and number forms (1, 1.0, 1e0 are the same number; JSON Schema 2020-12 counts
1.0 as an integer). A grammar that rejects one spelling of a valid value blocks output
the schema allows. A grammar that accepts one spelling of an invalid value lets a model
emit output the schema forbids.

The writer here is deliberately separate from json.dumps so every choice is explicit.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from typing import Any

KeyOrder = Callable[[dict[str, Any], Any], list[str]]

SAFE_INTEGER = 2**53


@dataclass(frozen=True)
class Style:
    """How to write a value. Each field is one axis; the default is compact and plain."""

    item_sep: str = ","
    key_sep: str = ":"
    indent: int | None = None
    escape_solidus: bool = False  # "/" as "\/"
    escape_non_ascii: bool = False  # every non-ASCII char as \uXXXX (surrogate pairs above BMP)
    escape_all: bool = False  # every char of every string as \uXXXX
    escape_keys: bool = False  # apply escape_all to member names too
    int_as_decimal: bool = False  # 3 -> 3.0
    int_as_exponent: bool = False  # 3 -> 3e0
    integral_float_as_int: bool = False  # 3.0 -> 3
    zero_as_negative: bool = False  # 0 -> -0


def _u(code_unit: int) -> str:
    return f"\\u{code_unit:04x}"


def _escape_char(ch: str) -> str:
    cp = ord(ch)
    if cp <= 0xFFFF:
        return _u(cp)
    cp -= 0x10000
    return _u(0xD800 + (cp >> 10)) + _u(0xDC00 + (cp & 0x3FF))


_SHORT = {'"': '\\"', "\\": "\\\\", "\b": "\\b", "\f": "\\f", "\n": "\\n", "\r": "\\r", "\t": "\\t"}


def write_string(text: str, style: Style, *, is_key: bool = False) -> str:
    escape_everything = style.escape_all and (style.escape_keys if is_key else True)
    out = ['"']
    for ch in text:
        if escape_everything:
            out.append(_escape_char(ch))
        elif ch in _SHORT:
            out.append(_SHORT[ch])
        elif ord(ch) < 0x20:
            out.append(_u(ord(ch)))
        elif ch == "/" and style.escape_solidus:
            out.append("\\/")
        elif ord(ch) > 0x7E and style.escape_non_ascii:
            out.append(_escape_char(ch))
        else:
            out.append(ch)
    out.append('"')
    return "".join(out)


def write_number(value: float, style: Style) -> str:
    if isinstance(value, bool):  # pragma: no cover - callers route bools first
        raise TypeError("bool is not a number here")
    if isinstance(value, int):
        if abs(value) > SAFE_INTEGER:
            # "9007199254740993.0" is read as a double by most parsers and loses the value
            # (RFC 8259 section 6), so beyond 2**53 only the plain form is the same value.
            return str(value)
        if value == 0 and style.zero_as_negative:
            return "-0"
        if style.int_as_exponent:
            return f"{value}e0"
        if style.int_as_decimal:
            return f"{value}.0"
        return str(value)
    if not math.isfinite(value):
        raise ValueError("JSON has no NaN or Infinity")
    if value.is_integer() and style.integral_float_as_int:
        return str(int(value))
    return repr(value)


def data_order(obj: dict[str, Any], _schema: Any) -> list[str]:
    return list(obj)


def sorted_order(obj: dict[str, Any], _schema: Any) -> list[str]:
    return sorted(obj)


def schema_order(obj: dict[str, Any], schema: Any) -> list[str]:
    """Members named in the schema's `properties` first, in that order, then the rest."""
    props = schema.get("properties") if isinstance(schema, dict) else None
    named = [k for k in props if k in obj] if isinstance(props, dict) else []
    return named + [k for k in obj if k not in named]


def _child_schema(schema: Any, key: str | int) -> Any:
    if not isinstance(schema, dict):
        return None
    if isinstance(key, str):
        props = schema.get("properties")
        if isinstance(props, dict) and key in props:
            return props[key]
        extra = schema.get("additionalProperties")
        return extra if isinstance(extra, dict) else None
    prefix = schema.get("prefixItems")
    if isinstance(prefix, list) and key < len(prefix):
        return prefix[key]
    items = schema.get("items")
    return items if isinstance(items, dict) else None


def write(value: Any, style: Style = Style(), order: KeyOrder = data_order, schema: Any = None) -> str:
    return _write(value, style, order, schema, 0)


def _write(value: Any, style: Style, order: KeyOrder, schema: Any, depth: int) -> str:
    if value is None:
        return "null"
    if value is True:
        return "true"
    if value is False:
        return "false"
    if isinstance(value, (int, float)):
        return write_number(value, style)
    if isinstance(value, str):
        return write_string(value, style)
    if isinstance(value, list):
        parts = [_write(v, style, order, _child_schema(schema, i), depth + 1) for i, v in enumerate(value)]
        return _container("[", "]", parts, style, depth)
    if isinstance(value, dict):
        parts = [
            write_string(k, style, is_key=True)
            + style.key_sep
            + _write(value[k], style, order, _child_schema(schema, k), depth + 1)
            for k in order(value, schema)
        ]
        return _container("{", "}", parts, style, depth)
    raise TypeError(f"not a JSON value: {type(value).__name__}")


def _container(open_: str, close: str, parts: list[str], style: Style, depth: int) -> str:
    if not parts:
        return open_ + close
    if style.indent is None:
        return open_ + style.item_sep.join(parts) + close
    pad = "\n" + " " * (style.indent * (depth + 1))
    end = "\n" + " " * (style.indent * depth)
    return open_ + pad + ("," + pad).join(parts) + end + close


ORDERS: dict[str, KeyOrder] = {"data": data_order, "schema": schema_order, "sorted": sorted_order}

# Spelling axes. Each one changes the bytes and never the value.
VARIANTS: dict[str, Style] = {
    "space": Style(item_sep=", ", key_sep=": "),
    "indent": Style(indent=2, key_sep=": "),
    "solidus": Style(escape_solidus=True),
    "non_ascii_escaped": Style(escape_non_ascii=True),
    "all_escaped": Style(escape_all=True),
    "keys_escaped": Style(escape_all=True, escape_keys=True),
    "int_decimal": Style(int_as_decimal=True),
    "int_exponent": Style(int_as_exponent=True),
    "float_integral_as_int": Style(integral_float_as_int=True),
    "negative_zero": Style(zero_as_negative=True),
}

WHITESPACE_AXES = frozenset({"space", "indent"})


def base_spellings(value: Any, schema: Any) -> dict[str, str]:
    """Compact spellings under each member order, duplicates removed (first name wins)."""
    seen: dict[str, str] = {}
    for name, order in ORDERS.items():
        text = write(value, Style(), order, schema)
        if text not in seen.values():
            seen[name] = text
    return seen


def variant_spellings(value: Any, schema: Any, order: KeyOrder, base: str) -> Iterable[tuple[str, str]]:
    """Each axis that actually changes the bytes of `base`."""
    for name, style in VARIANTS.items():
        text = write(value, style, order, schema)
        if text != base:
            yield name, text
