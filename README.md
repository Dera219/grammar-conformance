# grammar-conformance

Differential conformance testing of structured-output grammar engines (the libraries that constrain an LLM's output to a JSON Schema) against JSON Schema itself.

Engines covered: [xgrammar](https://github.com/mlc-ai/xgrammar) (default and `any_order`), [llguidance](https://github.com/guidance-ai/llguidance) and [outlines-core](https://github.com/dottxt-ai/outlines-core).

## What it checks

For every draft 2020-12 test in the official [JSON-Schema-Test-Suite](https://github.com/json-schema-org/JSON-Schema-Test-Suite), each engine compiles the schema, and the harness asks whether the grammar accepts the instance as a complete output. Engines are fed raw bytes through a one-byte-per-token vocabulary, so tokenizers play no part in the result.

Each instance is written several ways that RFC 8259 treats as the same value: member order, whitespace, string escapes (`\/`, `\uXXXX`, escaped member names) and number forms (`1`, `1.0`, `1e0`, `-0`). The outcomes are:

| outcome | meaning |
|---|---|
| `false_accept` | the grammar accepts an invalid instance in some spelling, so a constrained model could emit output the schema forbids |
| `false_reject` | the grammar rejects a valid instance in every member order tried |
| `spelling_reject` | a valid instance passes in plain form but fails in another legal spelling |
| `unsupported` / `timeout` | the engine refused the schema, or took longer than the limit to compile it |

The oracle is python-jsonschema (Draft 2020-12). For the suite's `format-*.json` files, the suite's own verdict is the oracle, because python-jsonschema's format checkers are looser than the suite. The oracle also re-checks every respelling, so a writer bug cannot change a value without being caught.

## Token-mask consistency

The byte-level run cannot see bugs in an engine's token mask, which is the part that runs during decoding. `grammar_conformance.maskrun` loads a real tokenizer (Qwen2.5 by default) and walks the canonical tokenization of every valid instance that the engine accepts byte by byte. At each step it compares the engine's bitmask with the same engine's byte path over the canonical token plus a random sample of the vocabulary:

| outcome | meaning |
|---|---|
| `mask_blocks` | the mask forbids a token whose bytes the engine itself accepts |
| `mask_leaks` | the mask allows a token whose bytes the engine itself rejects |
| `canonical_blocked` | the tokenizer's own tokenization of a valid output hits a masked token, or EOS is masked at the end |

Both sides come from one engine and one compiled schema, so a disagreement is a defect whatever the engine's JSON Schema semantics. `reports/` holds minimal reproductions of what it found.

## Findings

- **xgrammar: the token mask forbids a valid token when the root rule refers to itself** ([mlc-ai/xgrammar#1127](https://github.com/mlc-ai/xgrammar/issues/1127)). With a root `"$ref": "#"`, the mask leaves out `}}` after `{"x":{` although `accept_token` takes it. The cause is the adaptive token mask cache, which treats every position in the root rule as the end of the output. Found by the token-mask layer on 0.2.9 and main (bd24341c). Reproductions are in [`reports/`](reports/), and the root-cause analysis with a tested patch is in [`reports/xgrammar-1127-comment-cause.md`](reports/xgrammar-1127-comment-cause.md).
- The byte-level disagreements on the test suite that I checked were already reported upstream, for example escaped member names ([llguidance#418](https://github.com/guidance-ai/llguidance/issues/418), [xgrammar#1074](https://github.com/mlc-ai/xgrammar/issues/1074)), `enum`/`const` strings matched by spelling ([xgrammar#1112](https://github.com/mlc-ai/xgrammar/issues/1112)) and numbers matched by spelling rather than value ([xgrammar#1120](https://github.com/mlc-ai/xgrammar/issues/1120)).

## Run

```bash
uv venv -p 3.12 .venv && uv pip install -p .venv/bin/python -e ".[engines,dev]"
git clone --depth 1 https://github.com/json-schema-org/JSON-Schema-Test-Suite vendor/JSON-Schema-Test-Suite
.venv/bin/python -m grammar_conformance.run --timeout 20
.venv/bin/python -m grammar_conformance.maskrun   # token-mask layer, ~40 min on a laptop
.venv/bin/python -m pytest -q
```

Results go to `results/results.json`, with engine versions, settings and the suite commit. The findings above used suite commit e2a68a15.

## Notes on reading results

- Documented narrowings are not defects. For example, llguidance fixes property order and disables `\uXXXX` for printable characters by default, and outlines-core disallows undeclared properties.
- A `false_reject` only removes legal spellings. A `false_accept` lets a model emit output that breaks the schema, which is worse.
- Before reporting anything upstream, check it against the engine's main branch, not only the latest release.

MIT licensed.
