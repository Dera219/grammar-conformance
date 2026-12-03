"""Byte-level adapters for structured-output grammar engines.

Each adapter compiles a JSON Schema into the engine's grammar and answers one question:
does the engine's grammar accept this exact byte string as a complete output?
That is what decides whether a constrained model can emit it.

Every engine sees the same bytes. Tokenizers are bypassed with a one-byte-per-token
vocabulary, so a result never depends on how a real tokenizer happens to split text.
"""

from __future__ import annotations

import importlib.metadata
import json
from dataclasses import dataclass
from typing import Any, ClassVar, Protocol


class Unsupported(Exception):
    """The engine refused to compile the schema (it says so, rather than guessing)."""


class Compiled(Protocol):
    def accepts(self, text: bytes) -> bool: ...


class Engine(Protocol):
    @property
    def name(self) -> str: ...

    @property
    def settings(self) -> str: ...

    def version(self) -> str: ...

    def compile(self, schema: Any) -> Compiled: ...


def _dist_version(dist: str) -> str:
    return importlib.metadata.version(dist)


# --------------------------------------------------------------------------------------------
# xgrammar (mlc-ai): default backend of vLLM and SGLang
# --------------------------------------------------------------------------------------------


@dataclass
class _XgrCompiled:
    grammar: Any

    def accepts(self, text: bytes) -> bool:
        import xgrammar.testing

        try:
            decoded = text.decode("utf-8")
        except UnicodeDecodeError:
            return False
        return bool(xgrammar.testing._is_grammar_accept_string(self.grammar, decoded))


@dataclass
class XGrammar:
    """strict_mode=False so the grammar follows the schema's own additionalProperties.

    strict_mode=True (the library default) forbids undeclared properties by design; that
    is a documented narrowing, not a conformance question, so it is not tested here.
    """

    any_order: bool = False

    @property
    def name(self) -> str:
        return "xgrammar-any-order" if self.any_order else "xgrammar"

    @property
    def settings(self) -> str:
        return f"strict_mode=False, any_whitespace=True, any_order={self.any_order}"

    def version(self) -> str:
        return _dist_version("xgrammar")

    def compile(self, schema: Any) -> Compiled:
        import xgrammar

        try:
            grammar = xgrammar.Grammar.from_json_schema(
                json.dumps(schema), strict_mode=False, any_order=self.any_order
            )
        except Exception as exc:  # the library raises several types; any refusal counts
            raise Unsupported(f"{type(exc).__name__}: {exc}") from exc
        return _XgrCompiled(grammar)


# --------------------------------------------------------------------------------------------
# llguidance (guidance-ai / Microsoft): llama.cpp, vLLM, SGLang backends
# --------------------------------------------------------------------------------------------


class _ByteTokenizer:
    """256 single-byte tokens plus EOS, in the shape llguidance.TokenizerWrapper reads."""

    eos_token_id: ClassVar[int] = 256
    bos_token_id: ClassVar[None] = None
    tokens: ClassVar[list[bytes]] = [bytes([i]) for i in range(256)] + [b"<eos>"]
    special_token_ids: ClassVar[list[int]] = [256]

    def __call__(self, text: bytes | str) -> list[int]:
        return list(text if isinstance(text, bytes) else text.encode("utf-8"))


_LLG_TOKENIZER: Any = None


def _llg_tokenizer() -> Any:
    global _LLG_TOKENIZER
    if _LLG_TOKENIZER is None:
        import llguidance

        _LLG_TOKENIZER = llguidance.LLTokenizer(llguidance.TokenizerWrapper(_ByteTokenizer()))
    return _LLG_TOKENIZER


@dataclass
class _LlgCompiled:
    """A pristine matcher per schema; each string runs on a deep copy of it.

    Building a matcher compiles the grammar, so it is built once. reset() is not used:
    in llguidance 1.9.1 it does not clear an error state, so after one rejected string
    every later string would read as rejected.
    """

    matcher: Any
    warnings: list[str]

    def accepts(self, text: bytes) -> bool:
        m = self.matcher.deep_copy()
        m.consume_tokens(list(text))
        return (not m.is_error()) and bool(m.is_accepting())


@dataclass
class LLGuidance:
    name: str = "llguidance"
    settings: str = "defaults (grammar_from('json_schema', ...))"

    def version(self) -> str:
        return _dist_version("llguidance")

    def compile(self, schema: Any) -> Compiled:
        import llguidance

        grammar = llguidance.grammar_from("json_schema", json.dumps(schema))
        # Returns (is_error, messages): the messages are the errors when is_error is true.
        is_error, messages = llguidance.LLMatcher.validate_grammar_with_warnings(
            grammar, _llg_tokenizer()
        )
        warnings = list(messages)
        if is_error:
            raise Unsupported("; ".join(str(m) for m in messages) or "validate_grammar failed")
        matcher = llguidance.LLMatcher(_llg_tokenizer(), grammar, log_level=0)
        if matcher.is_error():
            raise Unsupported(str(matcher.get_error()))
        return _LlgCompiled(matcher, [str(w) for w in warnings])


# --------------------------------------------------------------------------------------------
# outlines-core (dottxt): regex built from the schema, compiled to a token index
# --------------------------------------------------------------------------------------------

_OC_VOCAB: Any = None


def _oc_vocab() -> Any:
    global _OC_VOCAB
    if _OC_VOCAB is None:
        import outlines_core

        _OC_VOCAB = outlines_core.Vocabulary(256, {bytes([i]): [i] for i in range(256)})
    return _OC_VOCAB


@dataclass
class _OcCompiled:
    index: Any

    def accepts(self, text: bytes) -> bool:
        state = self.index.get_initial_state()
        for byte in text:
            state = self.index.get_next_state(state, byte)
            if state is None:
                return False
        return bool(self.index.is_final_state(state))


@dataclass
class OutlinesCore:
    name: str = "outlines-core"
    settings: str = "build_regex_from_schema defaults (whitespace pattern default)"

    def version(self) -> str:
        return _dist_version("outlines-core")

    def compile(self, schema: Any) -> Compiled:
        import outlines_core

        try:
            regex = outlines_core.json_schema.build_regex_from_schema(json.dumps(schema))
            index = outlines_core.Index(regex, _oc_vocab())
        except Exception as exc:
            raise Unsupported(f"{type(exc).__name__}: {exc}") from exc
        return _OcCompiled(index)


def all_engines() -> list[Engine]:
    return [XGrammar(), XGrammar(any_order=True), LLGuidance(), OutlinesCore()]
