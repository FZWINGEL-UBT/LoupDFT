#!/usr/bin/env python3
"""Check the one-way layer rule of PLAN.md section 2: a file includes only its own layer or lower ones."""

from __future__ import annotations

import re
import sys
from pathlib import Path

LAYER = {"core": 0, "numerics": 1, "crystal": 2, "operators": 3, "solvers": 4, "derived": 5, "api": 5}
ROOT = Path(__file__).resolve().parents[1] / "src"


def main() -> int:
    bad = []
    for path in sorted(ROOT.rglob("*")):
        if path.suffix not in (".hpp", ".cuh", ".cu", ".cpp", ".h"):
            continue
        own = LAYER[path.relative_to(ROOT).parts[0]]
        for line in path.read_text().splitlines():
            m = re.match(r'\s*#include\s+"([a-z]+)/', line)
            if m and m.group(1) in LAYER and LAYER[m.group(1)] > own:
                bad.append(f"{path.relative_to(ROOT)} (L{own}) includes {m.group(1)}/ (L{LAYER[m.group(1)]})")
    for b in bad:
        print("layer violation:", b)
    print(f"{'FAIL' if bad else 'ok'}: layer check")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
