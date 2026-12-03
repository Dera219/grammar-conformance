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
