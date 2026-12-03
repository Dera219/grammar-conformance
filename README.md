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

## Run

```bash
uv venv -p 3.12 .venv && uv pip install -p .venv/bin/python -e ".[engines,dev]"
git clone --depth 1 https://github.com/json-schema-org/JSON-Schema-Test-Suite vendor/JSON-Schema-Test-Suite
.venv/bin/python -m grammar_conformance.run --timeout 20
.venv/bin/python -m pytest -q
```

Results go to `results/results.json`, with engine versions, settings and the suite commit.

## Notes on reading results

- Documented narrowings are not defects. For example, llguidance fixes property order and disables `\uXXXX` for printable characters by default, and outlines-core disallows undeclared properties.
- A `false_reject` only removes legal spellings. A `false_accept` lets a model emit output that breaks the schema, which is worse.
- Before reporting anything upstream, check it against the engine's main branch, not only the latest release.

MIT licensed.
