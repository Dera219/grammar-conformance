"""The mask checker must catch a mask that disagrees with the byte path (it is not vacuous)."""

from __future__ import annotations

import random
from typing import Any

import numpy as np
import pytest

from grammar_conformance.mask import LlgSession, Vocab, XgrSession, check_string

MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
SCHEMA = {"type": "object", "properties": {"n": {"type": "integer"}}, "required": ["n"]}
TEXT = '{"n":12}'


@pytest.fixture(scope="module")
def vocab() -> Vocab:
    try:
        return Vocab.load(MODEL)
    except Exception as exc:  # offline machine
        pytest.skip(f"tokenizer unavailable: {exc}")


class Corrupt:
    """Wraps a real session; at the first step with an alternative to the canonical token,
    flips one allowed token off and one forbidden token on."""

    def __init__(self, inner: Any, vocab: Vocab) -> None:
        self.inner, self.vocab, self.step = inner, vocab, 0
        self.flipped_off = -1
        self.flipped_on = -1

    def mask(self) -> np.ndarray:
        m = self.inner.mask().copy()
        toks = self.vocab.encode(TEXT)
        if self.flipped_off < 0 and self.step < len(toks):
            allowed = [int(t) for t in np.flatnonzero(m) if int(t) != toks[self.step] and self.vocab.token_bytes[int(t)]]
            if not allowed:
                return m
            forbidden = [int(t) for t in np.flatnonzero(~m) if self.vocab.token_bytes[int(t)]]
            self.flipped_off, self.flipped_on = allowed[0], forbidden[0]
            m[self.flipped_off] = False
            m[self.flipped_on] = True
        return m

    def advance(self, token: int) -> bool:
        self.step += 1
        return bool(self.inner.advance(token))

    def byte_viable(self, extra: bytes) -> bool:
        return bool(self.inner.byte_viable(extra))

    def byte_accepts_with_eos(self) -> bool:
        return bool(self.inner.byte_accepts_with_eos())


@pytest.mark.parametrize("make", [LlgSession, XgrSession], ids=["llguidance", "xgrammar"])
def test_real_sessions_are_consistent_on_a_simple_schema(vocab: Vocab, make: Any) -> None:
    assert check_string("e", make(vocab, SCHEMA), vocab, "t", TEXT, random.Random(0)) == []


def test_known_xgrammar_defect_is_found(vocab: Vocab) -> None:
    """Positive control on a real defect: with a root `$ref: "#"`, xgrammar's mask forbids the
    canonical `}}` token at `{"x":{` although accept_token takes it
    (reports/xgrammar_recursive_root_mask.py). If this starts failing, the defect is fixed."""
    schema = {"type": "object", "properties": {"x": {"$ref": "#"}}}
    text = '{"x":{}}'
    reports = check_string("xgrammar", XgrSession(vocab, schema), vocab, "t", text, random.Random(0))
    blocked = [(r.kind, r.token_bytes) for r in reports]
    assert ("canonical_blocked", "}}") in blocked
    # the same language through a non-root rule is fine
    defs = {"$defs": {"n": {"type": "object", "properties": {"x": {"$ref": "#/$defs/n"}}}}, "$ref": "#/$defs/n"}
    assert check_string("xgrammar", XgrSession(vocab, defs), vocab, "t", text, random.Random(0)) == []


@pytest.mark.parametrize("make", [LlgSession, XgrSession], ids=["llguidance", "xgrammar"])
def test_a_corrupted_mask_is_caught(vocab: Vocab, make: Any) -> None:
    corrupt = Corrupt(make(vocab, SCHEMA), vocab)
    # a sample larger than the vocabulary makes the checker probe every token
    reports = check_string("e", corrupt, vocab, "t", TEXT, random.Random(0), sample=200_000)
    assert corrupt.flipped_off >= 0
    kinds = {(r.kind, r.token) for r in reports}
    assert ("mask_blocks", corrupt.flipped_off) in kinds
    assert ("mask_leaks", corrupt.flipped_on) in kinds
