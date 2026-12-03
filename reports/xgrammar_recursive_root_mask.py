"""fill_next_token_bitmask masks a token that accept_token accepts, when the root rule recurses."""

import importlib.metadata

import xgrammar as xgr

print("xgrammar", importlib.metadata.version("xgrammar"))


def run(name: str, grammar: str, vocab: list[str], prefix: str) -> None:
    info = xgr.TokenizerInfo(vocab + ["</s>"], stop_token_ids=[len(vocab)])
    matcher = xgr.GrammarMatcher(xgr.GrammarCompiler(info).compile_grammar(grammar))
    assert matcher.accept_string(prefix)
    bitmask = xgr.allocate_token_bitmask(1, info.vocab_size)
    matcher.fill_next_token_bitmask(bitmask)
    row = bitmask[0].tolist()
    cells = []
    for token_id, token in enumerate(vocab):
        in_mask = (row[token_id // 32] >> (token_id % 32)) & 1
        accepted = matcher.fork().accept_token(token_id)
        cells.append(f"{token!r}: mask={in_mask} accept_token={int(accepted)}")
    print(f"{name}\n  after {prefix!r}: " + ", ".join(cells))


vocab = ["{", '"x":', "}", "}}"]
run("A. root recurses (bug)", 'root ::= "{" ("\\"x\\":" root)? "}"', vocab, '{"x":{')
run("B. same language, recursion through a non-root rule (ok)",
    'root ::= obj\nobj ::= "{" ("\\"x\\":" obj)? "}"', vocab, '{"x":{')

# C. With no single "}" token, "}}" is the only way to close, and the mask never allows it:
# a decoder that follows the mask can only nest deeper, so the output can never be completed.
info = xgr.TokenizerInfo(["{", '"x":', "}}", "</s>"], stop_token_ids=[3])
matcher = xgr.GrammarMatcher(xgr.GrammarCompiler(info).compile_grammar('root ::= "{" ("\\"x\\":" root)? "}"'))
assert matcher.accept_string('{"x":{')
bitmask = xgr.allocate_token_bitmask(1, info.vocab_size)
for depth in range(2, 52):
    matcher.fill_next_token_bitmask(bitmask)
    row = bitmask[0].tolist()
    assert not (row[0] >> 2) & 1, depth  # "}}" masked ...
    assert matcher.fork().accept_token(2), depth  # ... although accept_token takes it
    assert matcher.accept_string('"x":{')  # follow the only allowed path: nest deeper
print("C. no single '}' token: '}}' masked at every depth 2..51 although accept_token takes it; the mask allows only nesting deeper")
