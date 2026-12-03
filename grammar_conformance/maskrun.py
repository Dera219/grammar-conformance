"""Run the token-mask consistency check over the suite's valid instances.

Only instances the engine already accepts at the byte level are used, so every report is
about the mask disagreeing with the engine itself, not about JSON Schema semantics.
"""

from __future__ import annotations

import argparse
import json
import random
import time
from collections import Counter, defaultdict
from collections.abc import Callable
from dataclasses import asdict
from pathlib import Path
from typing import Any

from . import spell
from .mask import LlgSession, MaskReport, Session, Vocab, XgrSession, check_string
from .run import ROOT, SUITE, usable_tests
from .suite import with_dialect

SESSIONS: dict[str, Callable[[Vocab, Any], Session]] = {
    "llguidance": lambda v, s: LlgSession(v, s),
    "xgrammar": lambda v, s: XgrSession(v, s),
    "xgrammar-any-order": lambda v, s: XgrSession(v, s, any_order=True),
}


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    p.add_argument("--byte-results", type=Path, default=ROOT / "results" / "results.json")
    p.add_argument("--out", type=Path, default=ROOT / "results" / "mask.json")
    p.add_argument("--engine", action="append")
    p.add_argument("--sample", type=int, default=128)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args(argv)

    byte = json.loads(args.byte_results.read_text(encoding="utf-8"))
    accepted = {(o["engine"], o["test"]) for o in byte["outcomes"] if o["valid"] and o["kind"] in ("agree", "spelling_reject")}
    usable, _, _ = usable_tests(SUITE)
    vocab = Vocab.load(args.model)
    rng = random.Random(args.seed)

    reports: list[MaskReport] = []
    checked: Counter[str] = Counter()
    not_viable: Counter[str] = Counter()
    errors: dict[str, list[str]] = defaultdict(list)
    timing: dict[str, float] = {}
    for name, make in SESSIONS.items():
        if args.engine and name not in args.engine:
            continue
        start = time.perf_counter()
        for t in usable:
            if not t.valid or (name, t.id) not in accepted:
                continue
            for style_name, style in (("plain", spell.Style()), ("space", spell.VARIANTS["space"])):
                text = spell.write(t.data, style, spell.schema_order, t.schema)
                try:
                    session = make(vocab, with_dialect(t.schema))
                    # The byte run accepted the instance in some spelling, not necessarily this one.
                    # Walk only strings the engine's own byte path takes, so a blocked canonical
                    # token is a mask defect and not a grammar narrowing.
                    if not session.byte_viable(text.encode()):
                        not_viable[name] += 1
                        continue
                    reports += check_string(name, session, vocab, f"{t.id} [{style_name}]", text, rng, args.sample)
                    checked[name] += 1
                except Exception as exc:
                    errors[name].append(f"{t.id}: {type(exc).__name__}: {str(exc)[:160]}")
        timing[name] = round(time.perf_counter() - start, 1)

    summary: dict[str, dict[str, int]] = defaultdict(dict)
    for r in reports:
        summary[r.engine][r.kind] = summary[r.engine].get(r.kind, 0) + 1
    meta = {"model": args.model, "vocab": vocab.size, "sample": args.sample, "seed": args.seed,
            "strings_checked": dict(checked), "skipped_byte_rejected": dict(not_viable), "seconds": timing, "errors": {k: v[:20] for k, v in errors.items()},
            "error_counts": {k: len(v) for k, v in errors.items()}}
    args.out.write_text(json.dumps({"meta": meta, "summary": summary, "reports": [asdict(r) for r in reports]}, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({"meta": {k: meta[k] for k in ("strings_checked", "skipped_byte_rejected", "seconds", "error_counts")}, "summary": summary}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
