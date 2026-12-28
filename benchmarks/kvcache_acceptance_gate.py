#!/usr/bin/env python3
"""Multi-round performance admission gate for libkvcache.

Runs `kvcache_bench --json` for N rounds, computes median metrics, checks them
against admission SLA thresholds, and writes `raw.json` and `summary.json`.
"""

from __future__ import annotations

import argparse
import json
import statistics
import subprocess
import sys
from pathlib import Path

# Conservative cross-platform admission thresholds (CI VM & developer laptop safe)
THRESHOLDS = {
    "l1_put_mib_s": ("min", 1000.0),   # >= 1,000 MiB/s async L1 hot-path put
    "l1_get_us": ("max", 5.0),         # <= 5.0 us/block L1 zero-copy get
    "l2_get_mib_s": ("min", 100.0),    # >= 100 MiB/s L2 NVMe segment get
    "l3_get_mib_s": ("min", 100.0),    # >= 100 MiB/s L3 FStoreBlob get
}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bench-bin", type=Path, required=True)
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--blocks", type=int, default=256)
    parser.add_argument("--block-kib", type=int, default=256)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    raw_results = []
    for r in range(1, args.rounds + 1):
        cmd = [
            str(args.bench_bin),
            "--json",
            f"--blocks={args.blocks}",
            f"--block-kib={args.block_kib}",
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if proc.returncode != 0:
            print(f"FAIL round {r}: {proc.stderr}", file=sys.stderr)
            return 1
        sample = json.loads(proc.stdout.strip())
        sample["round"] = r
        raw_results.append(sample)

    (args.output_dir / "raw.json").write_text(json.dumps(raw_results, indent=2))

    medians = {}
    for k in ("l1_put_mib_s", "l1_put_us", "flush_mib_s", "l1_get_mib_s",
              "l1_get_us", "l2_get_mib_s", "l2_get_us", "l3_get_mib_s", "l3_get_us"):
        medians[k] = round(statistics.median(item[k] for item in raw_results), 3)

    checks = []
    all_passed = True
    for metric, (op, limit) in THRESHOLDS.items():
        val = medians[metric]
        passed = (val >= limit) if op == "min" else (val <= limit)
        if not passed:
            all_passed = False
        checks.append({
            "metric": metric,
            "op": op,
            "threshold": limit,
            "median": val,
            "passed": passed,
        })

    summary = {
        "passed": all_passed,
        "rounds": args.rounds,
        "blocks": args.blocks,
        "block_kib": args.block_kib,
        "medians": medians,
        "checks": checks,
    }
    (args.output_dir / "summary.json").write_text(json.dumps(summary, indent=2))

    print("=== kvcache Performance Admission Gate ===")
    for c in checks:
        cmp_str = ">=" if c["op"] == "min" else "<="
        status = "PASS" if c["passed"] else "FAIL"
        print(f"  [{status}] {c['metric']}: median={c['median']} (required {cmp_str} {c['threshold']})")

    return 0 if all_passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
