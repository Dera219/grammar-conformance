"""Differential run: each engine's grammar against the oracle, test by test.

Outcomes per (engine, test):
  agree           the grammar's verdict matches the oracle on every spelling tried
  unsupported     the engine refused to compile the schema (honest; not a defect)
  timeout         compiling or matching the schema took longer than the limit
  false_reject    a valid instance is rejected under every member order tried
  false_accept    an invalid instance is accepted under some spelling: a constrained
                  model could emit output the schema forbids
  spelling_reject a valid instance is accepted in plain form but rejected when the same
                  value is spelled another legal way (axis recorded)

Each engine runs in a worker process (worker.py) so a hung compile can be killed.
"""

from __future__ import annotations

import argparse
import json
import select
import subprocess
import sys
import time
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from . import spell
from .engines import all_engines
from .suite import Test, asserts_format, load, oracle, with_dialect

ROOT = Path(__file__).resolve().parent.parent
SUITE = ROOT / "vendor" / "JSON-Schema-Test-Suite"
TIMEOUT_S = 30.0


@dataclass
class Outcome:
    engine: str
    test: str
    valid: bool
    kind: str
    detail: str = ""
    spellings: dict[str, str] = field(default_factory=dict)


@dataclass(frozen=True)
class Spelling:
    label: str  # "<order>" or "<order>+<axis>"
    order: str
    axis: str | None
    text: str
    verdict: bool


def oracle_text(t: Test, text: str) -> bool:
    """Verdict for one spelling. Every spelling here is the same JSON value as t.data.

    For format-*.json the suite's verdict is the oracle: python-jsonschema's format
    checkers are looser than the suite (its email check only looks for an "@"), and a
    respelling never changes a string's characters. Elsewhere jsonschema re-checks the
    parsed spelling, which guards against a writer bug changing the value.
    """
    if asserts_format(t.file):
        return t.valid
    return oracle(t.schema, json.loads(text))


def spellings(t: Test) -> list[Spelling]:
    out: list[Spelling] = []
    for order_name, base in spell.base_spellings(t.data, t.schema).items():
        out.append(Spelling(order_name, order_name, None, base, t.valid))
        for axis, text in spell.variant_spellings(t.data, t.schema, spell.ORDERS[order_name], base):
            out.append(Spelling(f"{order_name}+{axis}", order_name, axis, text, oracle_text(t, text)))
    return out


def classify(engine: str, t: Test, sp: list[Spelling], acc: dict[str, bool]) -> Outcome:
    comparable = [s for s in sp if s.verdict == t.valid]  # drop any spelling the guard flagged
    if not t.valid:
        hits = {s.label: s.text for s in comparable if acc[s.text]}
        if hits:
            return Outcome(engine, t.id, False, "false_accept", ",".join(hits), hits)
        return Outcome(engine, t.id, False, "agree")
    bases = [s for s in comparable if s.axis is None]
    ok = [s for s in bases if acc[s.text]]
    if not ok:
        return Outcome(engine, t.id, True, "false_reject", ",".join(s.label for s in bases), {s.label: s.text for s in bases})
    order = ok[0].order
    rejected = {s.axis: s.text for s in comparable if s.order == order and s.axis and not acc[s.text]}
    if rejected:
        detail = ",".join(str(a) for a in rejected)
        return Outcome(engine, t.id, True, "spelling_reject", detail, {"base": ok[0].text, **{str(k): v for k, v in rejected.items()}})
    return Outcome(engine, t.id, True, "agree")


class Worker:
    def __init__(self, engine: str) -> None:
        self.engine = engine
        self.proc: subprocess.Popen[str] | None = None

    def _start(self) -> subprocess.Popen[str]:
        if self.proc is None or self.proc.poll() is not None:
            self.proc = subprocess.Popen(
                [sys.executable, "-m", "grammar_conformance.worker", self.engine],
                cwd=ROOT, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                text=True, bufsize=1,
            )
        return self.proc

    def ask(self, schema: Any, texts: list[str], timeout: float) -> dict[str, Any]:
        proc = self._start()
        assert proc.stdin is not None and proc.stdout is not None
        proc.stdin.write(json.dumps({"schema": schema, "texts": texts}) + "\n")
        proc.stdin.flush()
        ready, _, _ = select.select([proc.stdout], [], [], timeout)
        if not ready:
            self.close()
            return {"ok": False, "timeout": True, "reason": f"no answer within {timeout:.0f}s"}
        line = proc.stdout.readline()
        if not line:
            code = proc.wait()
            self.proc = None
            return {"ok": False, "reason": f"crash: worker exited with code {code}"}
        reply: dict[str, Any] = json.loads(line)
        return reply

    def close(self) -> None:
        if self.proc is not None:
            self.proc.kill()
            self.proc.wait()
            self.proc = None


def usable_tests(suite_root: Path) -> tuple[list[Test], int, Counter[str]]:
    tests = list(load(suite_root))
    skipped: Counter[str] = Counter()
    usable: list[Test] = []
    for t in tests:
        if asserts_format(t.file):
            if "annotation" in t.case:
                skipped["format_annotation_case"] += 1  # these test format NOT being asserted
                continue
            usable.append(t)
            continue
        try:
            verdict = oracle(t.schema, t.data)
        except Exception as exc:  # unresolvable remote $ref and the like
            skipped[f"oracle_error:{type(exc).__name__}"] += 1
            continue
        if verdict != t.valid:
            skipped["oracle_disagrees_with_suite"] += 1
            continue
        usable.append(t)
    return usable, len(tests), skipped


def run(engine_names: list[str], suite_root: Path, timeout: float = TIMEOUT_S) -> tuple[list[Outcome], dict[str, Any]]:
    usable, total, skipped = usable_tests(suite_root)
    groups: dict[str, list[Test]] = defaultdict(list)
    for t in usable:
        groups[json.dumps(t.schema, sort_keys=True)].append(t)
    plan = {key: [(t, spellings(t)) for t in ts] for key, ts in groups.items()}

    outcomes: list[Outcome] = []
    timing: dict[str, float] = {}
    warnings: dict[str, dict[str, list[str]]] = {}
    for name in engine_names:
        worker = Worker(name)
        start = time.perf_counter()
        warnings[name] = {}
        for items in plan.values():
            texts = sorted({s.text for _, sp in items for s in sp})
            reply = worker.ask(with_dialect(items[0][0].schema), texts, timeout)
            if not reply["ok"]:
                kind = "timeout" if reply.get("timeout") else "unsupported"
                outcomes += [Outcome(name, t.id, t.valid, kind, str(reply["reason"])[:300]) for t, _ in items]
                continue
            if reply.get("warnings"):
                warnings[name][items[0][0].id] = reply["warnings"]
            acc = dict(zip(texts, reply["accepts"]))
            outcomes += [classify(name, t, sp, acc) for t, sp in items]
        worker.close()
        timing[name] = round(time.perf_counter() - start, 2)

    versions = {e.name: {"version": e.version(), "settings": e.settings} for e in all_engines() if e.name in engine_names}
    meta = {
        "suite_tests_2020": total,
        "usable": len(usable),
        "schemas": len(groups),
        "skipped": dict(skipped),
        "engines": versions,
        "timeout_s": timeout,
        "seconds": timing,
        "warnings": warnings,
    }
    return outcomes, meta


def summarize(outcomes: list[Outcome]) -> dict[str, dict[str, int]]:
    table: dict[str, Counter[str]] = defaultdict(Counter)
    for o in outcomes:
        table[o.engine][o.kind] += 1
    return {e: dict(sorted(c.items())) for e, c in table.items()}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Differential conformance run")
    parser.add_argument("--out", type=Path, default=ROOT / "results" / "results.json")
    parser.add_argument("--engine", action="append", help="limit to these engine names")
    parser.add_argument("--timeout", type=float, default=TIMEOUT_S)
    args = parser.parse_args(argv)
    names = [e.name for e in all_engines() if not args.engine or e.name in args.engine]
    outcomes, meta = run(names, SUITE, args.timeout)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    payload = {"meta": meta, "summary": summarize(outcomes), "outcomes": [asdict(o) for o in outcomes]}
    args.out.write_text(json.dumps(payload, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({"seconds": meta["seconds"], "summary": payload["summary"], "skipped": meta["skipped"]}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
