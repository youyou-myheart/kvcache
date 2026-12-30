#!/usr/bin/env python3
"""4-Tier Zero-Warning Admission & Regression Acceptance Orchestrator for kvcache.

Executes into an immutable report directory:
  1. Release build (`-Werror`) + full C++ (UT, Fault, Differential Fuzz, Multi-Process E2E, v2..v5),
     Python Zero-Copy E2E, and Go CGO SDK (`go test`) suites
  2. Multi-round 12-SLA Performance Admission & Baseline Drift Gate
  3. ASan + UBSan (`-Werror`) full C++ & Differential Fuzz suite
  4. TSan (`-Werror`) concurrency, sharded lock & race suite

Produces `acceptance_summary.json` and a detailed per-suite & per-SLA `REPORT.md`.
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
    if not ok:
        print(proc.stdout[-2000:] + proc.stderr[-2000:], file=sys.stderr)
    return {
        "name": name,
        "passed": ok,
        "returncode": proc.returncode,
        "elapsed_sec": elapsed,
        "log": str(log_path),
    }


def load_json_if_exists(path: Path) -> object | None:
    if path.exists():
        try:
            return json.loads(path.read_text())
        except Exception:
            return None
    return None


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--sanitizers", default="asan+ubsan,tsan")
    parser.add_argument("--gate-rounds", type=int, default=3)
    parser.add_argument("--jobs", type=int, default=4)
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
    common_flags = ["--werror", "--jobs", str(args.jobs)]
    if args.use_cmake:
        common_flags.append("--use-cmake")
    stages = []

    rel_build = builds_dir / "release"
    stages.append(run_stage(
        "release-all",
        [sys.executable, "-B", runner, "--build-dir", str(rel_build), "--suite", "all", *common_flags],
        logs_dir,
    ))
    rel_cases = load_json_if_exists(rel_build / "test-results" / "test_results.json") or []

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
        stages.append(run_stage(
            "perf-blocksize-matrix",
            [str(rel_build / "kvcache_bench"), "--matrix"],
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
                    *common_flags,
                ],
                logs_dir,
            ))

    gate_summary = load_json_if_exists(rel_build / "test-results" / "gate" / "summary.json")

    overall = all(s["passed"] for s in stages)
    summary = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "passed": overall,
        "stages": stages,
        "release_cases": rel_cases,
        "perf_gate": gate_summary,
    }
    (out / "acceptance_summary.json").write_text(json.dumps(summary, indent=2))

    lines = [
        "# kvcache 4-Tier Admission & Regression Report",
        "",
        f"- **Timestamp**: `{summary['timestamp']}`",
        f"- **Compiler Gate**: `-Wall -Wextra -Wpedantic -Werror` (Zero Warnings Enforced)",
        f"- **Overall**: **{'PASS' if overall else 'FAIL'}**",
        "",
        "## 1. Pipeline Stages",
        "",
        "| Stage | Result | Elapsed (s) | Log |",
        "|---|---:|---:|---|",
    ]
    for s in stages:
        lines.append(
            f"| `{s['name']}` | **{'PASS' if s['passed'] else 'FAIL'}** | {s['elapsed_sec']} | `{s['log']}` |"
        )

    if isinstance(rel_cases, list) and rel_cases:
        lines.extend([
            "",
            f"## 2. Release Regression Suites ({sum(1 for c in rel_cases if c['passed'])}/{len(rel_cases)} Passed)",
            "",
            "| Suite | Result | Elapsed (s) |",
            "|---|---:|---:|",
        ])
        for c in rel_cases:
            lines.append(f"| `{c['name']}` | {'PASS' if c['passed'] else 'FAIL'} | {c['elapsed']} |")

    if isinstance(gate_summary, dict) and "checks" in gate_summary:
        checks = gate_summary["checks"]
        lines.extend([
            "",
            f"## 3. Performance Admission & Regression Drift Gate ({len(checks)} SLAs)",
            "",
            "| Metric | Median | Requirement | Baseline Drift | Status |",
            "|---|---:|---:|---:|---:|",
        ])
        for c in checks:
            cmp_str = ">=" if c["op"] == "min" else "<="
            drift = f"{c['drift_pct']:+.2f}%" if c.get("drift_pct") is not None else "N/A"
            lines.append(
                f"| `{c['metric']}` | `{c['median']}` | `{cmp_str} {c['threshold']}` | "
                f"`{drift}` | {'PASS' if c['passed'] else 'FAIL'} |"
            )

    matrix_log = logs_dir / "perf-blocksize-matrix.log"
    if matrix_log.exists():
        matrix_md = matrix_log.read_text().strip()
        if matrix_md.startswith("|"):
            lines.extend([
                "",
                "## 4. Multi-Model KV Block-Size Matrix Sweep (16KiB MLA -> 1MiB SuperBlock)",
                "",
                matrix_md,
            ])

    (out / "REPORT.md").write_text("\n".join(lines) + "\n")

    print(f"\nAcceptance Result: {'PASS' if overall else 'FAIL'} -> {out / 'REPORT.md'}")
    return 0 if overall else 1


if __name__ == "__main__":
    raise SystemExit(main())
