#!/usr/bin/env python3
"""4-Tier Admission & Acceptance Orchestrator for kvcache.

Executes sequentially into an immutable report directory:
  1. Release build + full UT, Fault/Concurrency, E2E, Python C-ABI suites
  2. Multi-round Performance Admission Gate (SLA thresholds)
  3. ASan + UBSan full suite
  4. TSan concurrency & race suite

Produces `acceptance_summary.json` and `REPORT.md`.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path


def run_stage(name: str, cmd: list[str], logs_dir: Path, timeout: int = 600) -> dict:
    t0 = time.monotonic()
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    elapsed = round(time.monotonic() - t0, 2)
    log_path = logs_dir / f"{name}.log"
    log_path.write_text(proc.stdout + proc.stderr)
    ok = proc.returncode == 0
    print(f"{'PASS' if ok else 'FAIL'} [{name}] ({elapsed}s) -> {log_path}", flush=True)
    return {
        "name": name,
        "passed": ok,
        "returncode": proc.returncode,
        "elapsed_sec": elapsed,
        "log": str(log_path),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--sanitizers", default="asan+ubsan,tsan")
    parser.add_argument("--gate-rounds", type=int, default=3)
    parser.add_argument("--use-cmake", action="store_true")
    parser.add_argument("--skip-gate", action="store_true")
    args = parser.parse_args()

    root = Path(__file__).resolve().parents[1]
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    logs_dir = out / "logs"
    logs_dir.mkdir()
    builds_dir = out / "builds"
    builds_dir.mkdir()

    runner = str(root / "tools" / "run_tests.py")
    cmake_flag = ["--use-cmake"] if args.use_cmake else []
    stages = []

    rel_build = builds_dir / "release"
    stages.append(run_stage(
        "release-all",
        [sys.executable, "-B", runner, "--build-dir", str(rel_build), "--suite", "all", *cmake_flag],
        logs_dir,
    ))

    if not args.skip_gate and stages[-1]["passed"]:
        stages.append(run_stage(
            "perf-admission-gate",
            [
                sys.executable, "-B", runner,
                "--build-dir", str(rel_build),
                "--skip-build",
                "--suite", "gate",
                "--gate-rounds", str(args.gate_rounds),
            ],
            logs_dir,
        ))

    if args.sanitizers and args.sanitizers != "none":
        for san in [s.strip() for s in args.sanitizers.split(",") if s.strip()]:
            san_build = builds_dir / f"san-{san.replace('+', '_')}"
            stages.append(run_stage(
                f"sanitizer-{san}",
                [
                    sys.executable, "-B", runner,
                    "--build-dir", str(san_build),
                    "--suite", "all",
                    "--sanitizer", san,
                    *cmake_flag,
                ],
                logs_dir,
            ))

    overall = all(s["passed"] for s in stages)
    summary = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "passed": overall,
        "stages": stages,
    }
    (out / "acceptance_summary.json").write_text(json.dumps(summary, indent=2))

    lines = [
        "# kvcache Admission & Acceptance Report",
        "",
        f"- **Timestamp**: `{summary['timestamp']}`",
        f"- **Overall**: **{'PASS' if overall else 'FAIL'}**",
        "",
        "| Stage | Result | Elapsed (s) | Log |",
        "|---|---:|---:|---|",
    ]
    for s in stages:
        lines.append(f"| `{s['name']}` | {'PASS' if s['passed'] else 'FAIL'} | {s['elapsed_sec']} | `{s['log']}` |")
    (out / "REPORT.md").write_text("\n".join(lines) + "\n")

    print(f"\nAcceptance Result: {'PASS' if overall else 'FAIL'} -> {out / 'REPORT.md'}")
    return 0 if overall else 1


if __name__ == "__main__":
    raise SystemExit(main())
