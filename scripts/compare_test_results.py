#!/usr/bin/env python3
"""Summarize a run_upstream_tests.sh result directory and diff it against a baseline.

  python scripts/compare_test_results.py --results test-results/v2.15.0 --write-failures
  python scripts/compare_test_results.py --results test-results/v2.15.0 \
      --baseline baselines/v2.15.0/failures.txt

failures.txt holds one "Class::test_name<TAB>kind" line per failing test, sorted, where kind is
one of: mismatch (silently wrong numbers), vram (needs more VRAM than the GPU has), infra
(test-harness problem, not a torch bug), error (other exception), crash (aborted the whole
process; listed in crashes.txt by run_upstream_tests.sh, which then deselected it).
"""

from __future__ import annotations

import argparse
import collections
import glob
import os
import sys
import xml.etree.ElementTree as ET


def classify(message: str) -> str:
    if "not close" in message or "not equal" in message or "not less than" in message:
        return "mismatch"
    if "Invalid buffer size" in message or "out of memory" in message:
        return "vram"
    if "FileNotFoundError" in message or "kernel source not set" in message:
        return "infra"
    return "error"


def load(results_dir: str) -> tuple[dict[str, str], collections.Counter]:
    failures: dict[str, str] = {}
    totals: collections.Counter = collections.Counter()
    for path in sorted(glob.glob(os.path.join(results_dir, "junit", "*.xml"))):
        root = ET.parse(path).getroot()
        for tc in root.iter("testcase"):
            node = tc.find("failure")
            if node is None:
                node = tc.find("error")
            if node is not None:
                cls = (tc.get("classname") or "").split(".")[-1]
                failures[f"{cls}::{tc.get('name')}"] = classify(node.get("message") or "")
                totals["failed"] += 1
            elif tc.find("skipped") is not None:
                totals["skipped"] += 1
            else:
                totals["passed"] += 1
    crashes = os.path.join(results_dir, "crashes.txt")
    if os.path.exists(crashes):
        with open(crashes) as fh:
            for line in fh:
                name = line.split("\t")[0].strip()
                if name:
                    failures[name] = "crash"
                    totals["failed"] += 1
    return failures, totals


def read_baseline(path: str) -> dict[str, str]:
    out: dict[str, str] = {}
    with open(path) as fh:
        for line in fh:
            line = line.rstrip("\n")
            if line and not line.startswith("#"):
                name, _, kind = line.partition("\t")
                out[name] = kind
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", required=True)
    ap.add_argument("--baseline")
    ap.add_argument("--write-failures", action="store_true")
    args = ap.parse_args()

    failures, totals = load(args.results)
    kinds = collections.Counter(failures.values())
    print(f"passed={totals['passed']} failed={totals['failed']} skipped={totals['skipped']}  by kind: {dict(kinds)}")

    if args.write_failures:
        with open(os.path.join(args.results, "failures.txt"), "w") as fh:
            for name in sorted(failures):
                fh.write(f"{name}\t{failures[name]}\n")

    if args.baseline:
        base = read_baseline(args.baseline)
        new = sorted(set(failures) - set(base))
        fixed = sorted(set(base) - set(failures))
        print(f"\nNEW failures vs baseline: {len(new)}")
        for name in new:
            print(f"  + {name}\t{failures[name]}")
        print(f"\nFIXED vs baseline: {len(fixed)}")
        for name in fixed:
            print(f"  - {name}")
        return 1 if new else 0
    return 0


if __name__ == "__main__":
    sys.exit(main())
