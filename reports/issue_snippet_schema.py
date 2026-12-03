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
