"""Adapter checks: the answer for a string must not depend on what was checked before it."""

from __future__ import annotations

import pytest

from grammar_conformance.engines import Engine, all_engines

SCHEMA = {"type": "object", "properties": {"a": {"type": "integer"}}, "required": ["a"]}
TEXTS = [b'"x"', b'{"a":1}', b"{", b'{"a":"no"}', b'{"a":2}', b"", b'{"a":3}']
EXPECTED = [False, True, False, False, True, False, True]


@pytest.mark.parametrize("engine", all_engines(), ids=lambda e: e.name)
def test_verdicts_are_independent_of_history(engine: Engine) -> None:
    compiled = engine.compile(SCHEMA)
    assert [compiled.accepts(t) for t in TEXTS] == EXPECTED
    # the same strings in reverse order, on the same compiled object
    assert [compiled.accepts(t) for t in reversed(TEXTS)] == list(reversed(EXPECTED))


@pytest.mark.parametrize("engine", all_engines(), ids=lambda e: e.name)
def test_invalid_utf8_is_rejected(engine: Engine) -> None:
    compiled = engine.compile({"type": "string"})
    assert compiled.accepts(b'"ok"')
    assert not compiled.accepts(b'"\xff"')
