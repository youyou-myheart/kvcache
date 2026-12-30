#!/usr/bin/env python3
"""Multi-round 12-SLA performance admission & baseline regression drift gate for libkvcache.

Runs `kvcache_bench --json` for N rounds, computes median metrics, checks them
against 12 admission SLA thresholds AND optional baseline regression drift
(`--baseline` + `--max-regression-pct`), and writes `raw.json` and `summary.json`.
"""

from __future__ import annotations

import argparse
import json
import statistics
import subprocess
import sys
from pathlib import Path

# 16 Cross-Platform Admission SLA Thresholds covering Throughput, P99 Tail Latency,
# 8-Thread Zipfian Contention, L3 Coalesced BatchGet, RDMA P/D Push, PrefixSegment,
# Tensor data_ptr() Paged Gather/Scatter, Sharded Directory Reg/Lookup QPS & Codec.
THRESHOLDS = {
    "l1_put_mib_s": ("min", 1000.0),                   # >= 1,000 MiB/s async L1 hot-path put
    "l1_get_us": ("max", 5.0),                         # <= 5.0 us/block L1 zero-copy mean get
    "l1_get_p99_us": ("max", 25.0),                    # <= 25.0 us/block L1 zero-copy P99 tail latency
    "mt8_mixed_mib_s": ("min", 2000.0),                # >= 2,000 MiB/s 8-thread Zipf 80/20 L1 throughput
    "l2_get_mib_s": ("min", 100.0),                    # >= 100 MiB/s L2 2-disk striped NVMe get
    "l3_get_mib_s": ("min", 100.0),                    # >= 100 MiB/s L3 FStoreBlob single get
    "l3_coalesced_batch_get_mib_s": ("min", 150.0),    # >= 150 MiB/s L3 32-block coalesced BatchGet
    "shm_get_mib_s": ("min", 500.0),                   # >= 500 MiB/s same-host SHM L1 get
    "p2p_get_mib_s": ("min", 200.0),                   # >= 200 MiB/s cross-node TCP P2P L1-to-L1 fetch
    "rdma_pd_push_mib_s": ("min", 200.0),              # >= 200 MiB/s RDMA P/D disaggregation batch push
    "prefix_segment_get_mib_s": ("min", 250.0),        # >= 250 MiB/s 32-block PrefixSegment 1-DMA fetch
    "paged_tensor_mib_s": ("min", 500.0),              # >= 500 MiB/s Tensor data_ptr() paged gather+scatter
    "dir_batch_reg_klocs_s": ("min", 20.0),            # >= 20,000 blocks/s sharded directory batch reg
    "dir_sharded_lookup_klocs_s": ("min", 25.0),       # >= 25,000 blocks/s sharded directory batch lookup
    "codec_int8_mib_s": ("min", 80.0),                 # >= 80 MiB/s INT8 quant encode+decode round-trip
    "codec_int8_ratio": ("min", 3.0),                  # >= 3.0x INT8 quantization compression ratio
    "codec_fp8_mib_s": ("min", 80.0),                  # >= 80 MiB/s OCP FP8 E4M3 encode+decode round-trip
    "codec_int4_ratio": ("min", 5.5),                  # >= 5.5x KIVI Asymmetric INT4 compression ratio
}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bench-bin", type=Path, required=True)
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--blocks", type=int, default=256)
    parser.add_argument("--block-kib", type=int, default=256)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--baseline", type=Path, default=None,
                        help="Optional baseline summary.json to guard against relative regressions")
    parser.add_argument("--max-regression-pct", type=float, default=30.0,
                        help="Maximum allowed relative regression percentage vs --baseline")
    parser.add_argument("--save-baseline", type=Path, default=None,
                        help="Optional path to save current medians as new baseline JSON")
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

    metric_keys = (
        "l1_put_mib_s", "l1_put_us", "l1_put_p50_us", "l1_put_p99_us",
        "flush_mib_s", "l1_get_mib_s", "l1_get_us", "l1_get_p50_us", "l1_get_p99_us",
        "mt8_mixed_mib_s", "mt8_mixed_qps", "mt8_mixed_p99_us",
        "l2_get_mib_s", "l2_get_us", "l2_get_p50_us", "l2_get_p99_us",
        "l3_get_mib_s", "l3_get_us", "l3_get_p99_us", "l3_coalesced_batch_get_mib_s",
        "shm_get_mib_s", "shm_get_us",
        "p2p_get_mib_s", "p2p_get_us", "p2p_get_p99_us",
        "rdma_pd_push_mib_s", "prefix_segment_get_mib_s",
        "paged_tensor_mib_s", "dir_batch_reg_klocs_s", "dir_sharded_lookup_klocs_s",
        "codec_int8_mib_s", "codec_int8_ratio", "codec_fp8_mib_s", "codec_int4_ratio",
    )
    medians = {k: round(statistics.median(item[k] for item in raw_results), 3) for k in metric_keys}

    baseline_medians = {}
    if args.baseline and args.baseline.exists():
        bdata = json.loads(args.baseline.read_text())
        baseline_medians = bdata.get("medians", bdata)

    checks = []
    all_passed = True
    for metric, (op, limit) in THRESHOLDS.items():
        val = medians[metric]
        sla_ok = (val >= limit) if op == "min" else (val <= limit)
        drift_pct = None
        drift_ok = True

        if metric in baseline_medians and baseline_medians[metric] > 0:
            base_val = float(baseline_medians[metric])
            if op == "min":
                # Throughput / ratio: negative delta means regression
                drift_pct = round(((val - base_val) / base_val) * 100.0, 2)
                if drift_pct < -args.max_regression_pct:
                    drift_ok = False
            else:
                # Latency: positive delta means regression
                drift_pct = round(((val - base_val) / base_val) * 100.0, 2)
                if drift_pct > args.max_regression_pct:
                    drift_ok = False

        passed = sla_ok and drift_ok
        if not passed:
            all_passed = False
        checks.append({
            "metric": metric,
            "op": op,
            "threshold": limit,
            "median": val,
            "baseline": baseline_medians.get(metric),
            "drift_pct": drift_pct,
            "sla_passed": sla_ok,
            "drift_passed": drift_ok,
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
    if args.save_baseline and all_passed:
        args.save_baseline.parent.mkdir(parents=True, exist_ok=True)
        args.save_baseline.write_text(json.dumps({"medians": medians}, indent=2))

    print(f"=== kvcache Performance Admission Gate ({len(THRESHOLDS)} SLAs) ===")
    for c in checks:
        cmp_str = ">=" if c["op"] == "min" else "<="
        status = "PASS" if c["passed"] else "FAIL"
        drift_note = ""
        if c["drift_pct"] is not None:
            sign = "+" if c["drift_pct"] >= 0 else ""
            drift_note = f" [vs baseline {c['baseline']}: {sign}{c['drift_pct']}%]"
        print(f"  [{status}] {c['metric']}: median={c['median']} "
              f"(required {cmp_str} {c['threshold']}){drift_note}")

    return 0 if all_passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
