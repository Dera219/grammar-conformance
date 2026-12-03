"""One engine in its own process, so a schema that hangs the compiler can be timed out.

Protocol, one JSON object per line:
  request  {"schema": <schema>, "texts": [<str>, ...]}
  response {"ok": true, "accepts": [<bool>, ...], "warnings": [...]}
         | {"ok": false, "reason": <str>}
"""

from __future__ import annotations

import json
import os
import sys

from .engines import Unsupported, all_engines


def main(name: str) -> int:
    # Engine libraries print warnings to stdout/stderr from C++; keep the protocol channel clean.
    protocol = os.fdopen(os.dup(1), "w", buffering=1, encoding="utf-8")
    devnull = os.open(os.devnull, os.O_WRONLY)
    os.dup2(devnull, 1)
    os.dup2(devnull, 2)

    engine = next(e for e in all_engines() if e.name == name)
    for line in sys.stdin:
        request = json.loads(line)
        try:
            compiled = engine.compile(request["schema"])
            accepts = [compiled.accepts(t.encode("utf-8")) for t in request["texts"]]
            warnings = list(getattr(compiled, "warnings", []))
            reply = {"ok": True, "accepts": accepts, "warnings": warnings}
        except Unsupported as exc:
            reply = {"ok": False, "reason": str(exc)[:500]}
        except Exception as exc:  # report a crash as a refusal with its type, never hide it
            reply = {"ok": False, "reason": f"crash {type(exc).__name__}: {exc}"[:500]}
        protocol.write(json.dumps(reply) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1]))
