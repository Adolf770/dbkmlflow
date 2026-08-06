"""Enforce a per-file coverage floor.

coverage's own --fail-under is global, so a well-covered module can mask a
bare one. registry.py and lifecycle.py sat at 0% while the suite passed
green, which is exactly the failure this guards against.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

MINIMUM = 85.0
REQUIRED = ("registry.py", "lifecycle.py", "runs.py", "client.py")


def main() -> int:
    report = json.loads(Path("coverage.json").read_text(encoding="utf-8"))
    failures: list[str] = []

    total = report["totals"]["percent_covered"]
    if total < MINIMUM:
        failures.append(f"total coverage {total:.1f}% < {MINIMUM}%")

    for path, data in report["files"].items():
        name = Path(path).name
        if name not in REQUIRED:
            continue
        percent = data["summary"]["percent_covered"]
        if percent < MINIMUM:
            failures.append(f"{name} at {percent:.1f}% < {MINIMUM}%")

    for failure in failures:
        print(f"COVERAGE FAIL: {failure}", file=sys.stderr)
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
