"""Token-mask consistency: does an engine's token mask agree with its own byte grammar?

At decode time an engine computes, for the current prefix, a mask over the real
tokenizer's vocabulary. The mask is meant to allow exactly the tokens whose bytes keep
the output a viable prefix of the grammar. This module checks that claim against the
same engine's byte-level matcher, which is the slow, simple path:

  mask_blocks   mask forbids token t, but prefix + bytes(t) is viable byte by byte
                (the model is blocked from a legal continuation)
  mask_leaks    mask allows token t, but prefix + bytes(t) is rejected byte by byte
                (the model can be steered into output the grammar forbids)
  canonical_blocked
                the tokenizer's own (canonical) tokenization of a valid output hits a
                masked token, or EOS is masked at the end of a complete output

Both sides come from the same engine and the same compiled schema, so a disagreement is
a defect in that engine whatever one thinks of its JSON Schema semantics.
Token bytes come from llguidance's tokenizer bridge (LLTokenizer.decode_bytes), which
handles byte-level BPE; special tokens are excluded.
"""

from __future__ import annotations

import json
import random
from dataclasses import dataclass, field
from typing import Any, Protocol

import numpy as np

from .engines import _ByteTokenizer


@dataclass(frozen=True)
class Vocab:
    name: str
    hf: Any  # transformers tokenizer
    llg: Any  # llguidance.LLTokenizer built from it
    token_bytes: list[bytes | None]  # None for special tokens
    eos: int
    size: int

    @staticmethod
    def load(model: str) -> Vocab:
        import llguidance.hf
        from transformers import AutoTokenizer

        hf: Any = AutoTokenizer.from_pretrained(model)
        llg = llguidance.hf.from_tokenizer(hf)
        size = int(llg.vocab_size)
        token_bytes: list[bytes | None] = []
        for t in range(size):
            token_bytes.append(None if llg.is_special_token(t) else bytes(llg.decode_bytes([t])))
        return Vocab(model, hf, llg, token_bytes, int(hf.eos_token_id), size)

    def encode(self, text: str) -> list[int]:
        return list(self.hf.encode(text, add_special_tokens=False))


class Session(Protocol):
    """One decoding run over a real vocabulary, plus the engine's byte path at the same prefix."""

    def mask(self) -> np.ndarray: ...  # bool[vocab]

    def advance(self, token: int) -> bool: ...

    def byte_viable(self, extra: bytes) -> bool: ...  # prefix-so-far + extra viable?

    def byte_accepts_with_eos(self) -> bool: ...  # prefix-so-far is a complete output?


# --------------------------------------------------------------------------------------------
# llguidance
# --------------------------------------------------------------------------------------------

_BYTE_TOK: Any = None


def _byte_tok() -> Any:
    global _BYTE_TOK
    if _BYTE_TOK is None:
        import llguidance

        _BYTE_TOK = llguidance.LLTokenizer(llguidance.TokenizerWrapper(_ByteTokenizer()))
    return _BYTE_TOK


class LlgSession:
    def __init__(self, vocab: Vocab, schema: Any) -> None:
        import llguidance
        import llguidance.numpy as lnp

        grammar = llguidance.grammar_from("json_schema", json.dumps(schema))
        self.vocab = vocab
        self.lnp = lnp
        self.m = llguidance.LLMatcher(vocab.llg, grammar, log_level=0)
        self.b = llguidance.LLMatcher(_byte_tok(), grammar, log_level=0)
        if self.m.is_error() or self.b.is_error():
            raise ValueError(self.m.get_error() or self.b.get_error())
        self.bitmask = lnp.allocate_token_bitmask(1, vocab.size)

    def mask(self) -> np.ndarray:
        self.lnp.fill_next_token_bitmask(self.m, self.bitmask, 0)
        return _unpack(self.bitmask[0], self.vocab.size)

    def advance(self, token: int) -> bool:
        ok = bool(self.m.consume_token(token)) and not self.m.is_error()
        data = self.vocab.token_bytes[token]
        if ok and data:
            self.b.consume_tokens(list(data))
        return ok and not self.b.is_error()

    def byte_viable(self, extra: bytes) -> bool:
        probe = self.b.deep_copy()
        probe.consume_tokens(list(extra))
        return not probe.is_error()

    def byte_accepts_with_eos(self) -> bool:
        return bool(self.b.is_accepting())


# --------------------------------------------------------------------------------------------
# xgrammar
# --------------------------------------------------------------------------------------------

_XGR_INFO: dict[str, Any] = {}


def _xgr_info(vocab: Vocab) -> Any:
    import xgrammar

    if vocab.name not in _XGR_INFO:
        _XGR_INFO[vocab.name] = xgrammar.TokenizerInfo.from_huggingface(vocab.hf, vocab_size=vocab.size)
    return _XGR_INFO[vocab.name]


class XgrSession:
    def __init__(self, vocab: Vocab, schema: Any, any_order: bool = False) -> None:
        import xgrammar

        info = _xgr_info(vocab)
        compiler = xgrammar.GrammarCompiler(info, max_threads=4)
        cg = compiler.compile_json_schema(json.dumps(schema), strict_mode=False, any_order=any_order)
        self.vocab = vocab
        self.m = xgrammar.GrammarMatcher(cg, terminate_without_stop_token=False)
        self.bitmask = xgrammar.allocate_token_bitmask(1, vocab.size)
        self.xgr = xgrammar
        self.prefix = b""

    def mask(self) -> np.ndarray:
        self.xgr.reset_token_bitmask(self.bitmask)
        self.m.fill_next_token_bitmask(self.bitmask)
        return _unpack(self.bitmask[0].numpy(), self.vocab.size)

    def advance(self, token: int) -> bool:
        ok = bool(self.m.accept_token(token))
        if ok:
            self.prefix += self.vocab.token_bytes[token] or b""
        return ok

    def byte_viable(self, extra: bytes) -> bool:
        probe = self.m.fork()
        return bool(probe.accept_string(extra))

    def byte_accepts_with_eos(self) -> bool:
        probe = self.m.fork()
        return bool(probe.accept_token(self.vocab.eos)) or bool(probe.is_terminated())


def _unpack(words: Any, size: int) -> np.ndarray:
    arr = np.asarray(words).astype(np.uint32)
    bits = np.unpackbits(arr.view(np.uint8), bitorder="little")
    return bits[:size].astype(bool)


@dataclass
class MaskReport:
    engine: str
    test: str
    text: str
    kind: str
    step: int = -1
    prefix: str = ""
    token: int = -1
    token_bytes: str = ""
    extra: dict[str, Any] = field(default_factory=dict)


def check_string(engine: str, session: Session, vocab: Vocab, test: str, text: str,
                 rng: random.Random, sample: int = 256) -> list[MaskReport]:
    """Walk the canonical tokenization of `text`, comparing mask and byte path at each step."""
    toks = vocab.encode(text)
    reports: list[MaskReport] = []
    candidates = [t for t, b in enumerate(vocab.token_bytes) if b]
    prefix = b""
    for step, tok in enumerate(toks + [vocab.eos]):
        mask = session.mask()
        is_end = step == len(toks)
        if is_end:
            if session.byte_accepts_with_eos() and not mask[vocab.eos]:
                reports.append(MaskReport(engine, test, text, "canonical_blocked", step, prefix.decode("utf-8", "replace"), vocab.eos, "<eos>"))
            break
        allowed = np.flatnonzero(mask)
        allowed_set = [int(t) for t in allowed if vocab.token_bytes[int(t)]]
        probe = set(rng.sample(candidates, min(sample, len(candidates))))
        probe |= set(allowed_set if len(allowed_set) <= sample else rng.sample(allowed_set, sample))
        probe.add(tok)
        for t in sorted(probe):
            data = vocab.token_bytes[t]
            assert data is not None
            viable = session.byte_viable(data)
            if bool(mask[t]) and not viable:
                reports.append(MaskReport(engine, test, text, "mask_leaks", step, prefix.decode("utf-8", "replace"), t, data.decode("utf-8", "replace")))
            elif viable and not bool(mask[t]):
                reports.append(MaskReport(engine, test, text, "mask_blocks", step, prefix.decode("utf-8", "replace"), t, data.decode("utf-8", "replace")))
        if not mask[tok]:
            reports.append(MaskReport(engine, test, text, "canonical_blocked", step, prefix.decode("utf-8", "replace"), tok, (vocab.token_bytes[tok] or b"").decode("utf-8", "replace")))
            break
        if not session.advance(tok):
            reports.append(MaskReport(engine, test, text, "canonical_blocked", step, prefix.decode("utf-8", "replace"), tok, "advance failed"))
            break
        prefix += vocab.token_bytes[tok] or b""
    return reports
