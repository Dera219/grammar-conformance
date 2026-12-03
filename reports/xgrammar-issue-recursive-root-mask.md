Title: [Bug] Token mask forbids a valid token when the root rule refers to itself

### Checklist

- [x] 1. I have searched related issues but cannot get the expected help.
- [x] 2. The bug has not been fixed in the latest version.
- [x] 3. I have filled all the required information below.
- [x] 4. The bug report is in English.

### Describe the bug

When the root rule refers to itself, `fill_next_token_bitmask` leaves out a token that closes more than one level at once, while `accept_token` takes the same token. With the grammar `root ::= "{" ("\"x\":" root)? "}"` and the prefix `{"x":{`, the token `}}` is valid (it gives `{"x":{}}`), and `accept_token` returns `True` for it, but the mask forbids it. The same language written with the recursion in a child rule (`root ::= obj`, `obj ::= ...obj...`) gives the expected mask.

In JSON Schema this is a root `"$ref": "#"`, a common way to write a tree or a nested comment thread. With the Qwen2.5 tokenizer, the canonical tokenization of `{"x":{}}` ends in the token `}}` (id 3417), and the mask forbids it. `}}}` (id 75542) is forbidden the same way one level deeper. A model can still close with two `}` tokens, so the output stays valid, but the tokenizer's own tokenization of the output is masked out. If a vocabulary has no single `}` token, the mask never allows the closing token, and a decoder that follows the mask can only nest deeper: in the first grammar below with the vocabulary `["{", "\"x\":", "}}"]`, `}}` stays masked at every depth from 2 to 51, while `accept_token` accepts it at each one.

This is not #382 (there the mask allowed tokens that `accept_token` rejected; it was fixed in #395), and it does not look like the trie subtree ranges that #1006 changes: in the four-token vocabulary below, and in the serialized `TokenizerInfo` for Qwen2.5, the only token whose subtree range contains `}}` is `}`, which is a real prefix of it.

### Reproduction

Grammar only, with a four-token vocabulary:

```python
import xgrammar as xgr

vocab = ["{", '"x":', "}", "}}", "</s>"]
info = xgr.TokenizerInfo(vocab, stop_token_ids=[4])

for grammar in [
    'root ::= "{" ("\\"x\\":" root)? "}"',            # root refers to itself
    'root ::= obj\nobj ::= "{" ("\\"x\\":" obj)? "}"',  # same language, recursion in a child rule
]:
    matcher = xgr.GrammarMatcher(xgr.GrammarCompiler(info).compile_grammar(grammar))
    assert matcher.accept_string('{"x":{')
    bitmask = xgr.allocate_token_bitmask(1, info.vocab_size)
    matcher.fill_next_token_bitmask(bitmask)
    in_mask = bool(bitmask[0, 0] >> 3 & 1)
    print(f"'}}}}' in mask: {in_mask}, accept_token('}}}}'): {matcher.fork().accept_token(3)}")
```

Output on 0.2.9 and on main (bd24341c):

```
'}}' in mask: False, accept_token('}}'): True
'}}' in mask: True, accept_token('}}'): True
```

The JSON Schema case with a real tokenizer:

```python
import json
import xgrammar as xgr
from transformers import AutoTokenizer

tok = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-0.5B-Instruct")
info = xgr.TokenizerInfo.from_huggingface(tok)
schema = {"type": "object", "properties": {"x": {"$ref": "#"}}}
matcher = xgr.GrammarMatcher(xgr.GrammarCompiler(info).compile_json_schema(json.dumps(schema)))

ids = tok.encode('{"x":{}}', add_special_tokens=False)
print([tok.decode([i]) for i in ids])  # ['{"', 'x', '":', '{', '}}']
bitmask = xgr.allocate_token_bitmask(1, info.vocab_size)
for i in ids:
    matcher.fill_next_token_bitmask(bitmask)
    in_mask = bool(bitmask[0, i // 32] >> (i % 32) & 1)
    print(repr(tok.decode([i])), "in mask:", in_mask, "accept_token:", matcher.accept_token(i))
```

Output on 0.2.9 and on main (bd24341c):

```
['{"', 'x', '":', '{', '}}']
'{"' in mask: True accept_token: True
'x' in mask: True accept_token: True
'":' in mask: True accept_token: True
'{' in mask: True accept_token: True
'}}' in mask: False accept_token: True
```

The same schema with the recursion through `$defs` (`{"$defs": {"n": {"type": "object", "properties": {"x": {"$ref": "#/$defs/n"}}}}, "$ref": "#/$defs/n"}`) gives `True` for every token.

### Environment

- xgrammar 0.2.9 (PyPI) and main at bd24341c (0.2.10.dev7+gbd24341c1, built from source)
- Python 3.12.7, macOS arm64, CPU
- transformers tokenizer for Qwen/Qwen2.5-0.5B-Instruct
