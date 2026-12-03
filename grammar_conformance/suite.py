"""Load the official JSON-Schema-Test-Suite cases that apply to draft 2020-12, and the oracle."""

from __future__ import annotations

import json
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import jsonschema

DIALECT = 2020
META_2020 = "https://json-schema.org/draft/2020-12/schema"


def compatible(spec: str | None, release: int = DIALECT) -> bool:
    """The suite's `compatibility` rule (validation/README.md, "Test Case Compatibility").

    Absent: every release. Constraints are read left to right, smallest to largest:
    "N" opens a range at N, "<=N" closes the open range (or covers everything up to N
    if none is open), "=N" is exactly N. A release matches if any range holds it.
    """
    if spec is None:
        return True
    ranges: list[tuple[float, float]] = []
    open_low: float | None = None
    for raw in spec.split(","):
        token = raw.strip()
        if token.startswith("<="):
            high = float(token[2:])
            ranges.append((open_low if open_low is not None else float("-inf"), high))
            open_low = None
        elif token.startswith("="):
            if open_low is not None:
                ranges.append((open_low, float("inf")))
                open_low = None
            n = float(token[1:])
            ranges.append((n, n))
        else:
            if open_low is not None:
                ranges.append((open_low, float("inf")))
            open_low = float(token)
    if open_low is not None:
        ranges.append((open_low, float("inf")))
    return any(low <= release <= high for low, high in ranges)


@dataclass(frozen=True)
class Test:
    file: str
    case: str
    test: str
    schema: Any
    data: Any
    valid: bool

    @property
    def id(self) -> str:
        return f"{self.file} :: {self.case} :: {self.test}"


def load(root: Path, include_optional: bool = False) -> Iterator[Test]:
    tests_dir = root / "validation" / "tests"
    files = sorted(tests_dir.glob("*.json"))
    if include_optional:
        files += sorted((tests_dir / "optional").rglob("*.json"))
    for path in files:
        if path.stem.endswith("-legacy"):
            continue
        doc = json.loads(path.read_text(encoding="utf-8"))
        rel = str(path.relative_to(tests_dir))
        for case in doc["tests"]:
            if not compatible(case.get("compatibility")):
                continue
            for test in case["tests"]:
                yield Test(rel, case["description"], test["description"], case["schema"], test["data"], test["valid"])


def with_dialect(schema: Any) -> Any:
    """Suite schemas carry no $schema; pin 2020-12 for engines that look at it."""
    if isinstance(schema, dict) and "$schema" not in schema:
        return {"$schema": META_2020, **schema}
    return schema


def asserts_format(file: str) -> bool:
    """The suite's format-*.json files expect `format` to be asserted; elsewhere it is an annotation."""
    return Path(file).name.startswith("format-")


def oracle(schema: Any, instance: Any, *, check_format: bool = False) -> bool:
    """python-jsonschema, Draft 2020-12. Formats are asserted only when asked."""
    checker = jsonschema.Draft202012Validator.FORMAT_CHECKER if check_format else None
    return bool(jsonschema.Draft202012Validator(schema, format_checker=checker).is_valid(instance))
