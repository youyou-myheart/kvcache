#!/usr/bin/env python3
"""Developer & CI Regression Entrypoint for libkvcache (`fast` / `full` / `--install-git-hook`).

Modes:
  - `fast` (~8-12s): Incremental `-Werror` build + parallel execution of all 12 C++/Python/Go
    suites (including differential oracle chaos/fuzz) + 1-round 12-SLA performance drift check.
    Ideal for local development and Git `pre-push` hook!
  - `full`: Complete 4-tier clean acceptance run (Release + 3-round 12-SLA Gate + ASan/UBSan + TSan)
    into a timestamped `/tmp/kvcache-regression-<ts>` report directory.
"""

from __future__ import annotations

import argparse
import stat
import subprocess
import sys
import tempfile
from datetime import datetime
from pathlib import Path


PRE_PUSH_HOOK = """#!/usr/bin/env sh
set -e
ROOT="$(git rev-parse --show-toplevel)"
echo "[kvcache pre-push] Running fast zero-warning regression & 12-SLA perf gate..."
python3 -B "$ROOT/tools/run_regression.py" --mode fast
"""


def install_git_hook(root: Path) -> int:
    hook_path = root / ".git" / "hooks" / "pre-push"
    hook_path.parent.mkdir(parents=True, exist_ok=True)
    hook_path.write_text(PRE_PUSH_HOOK)
    hook_path.chmod(hook_path.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    print(f"Installed Git pre-push regression hook at {hook_path}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("fast", "full"), default="fast")
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument("--repeat", type=int, default=1)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--bench-matrix", action="store_true",
                        help="Also run multi-model KV block-size performance matrix sweep")
    parser.add_argument("--save-baseline", action="store_true",
                        help="Save calibrated host performance baseline to build/perf_baseline.json")
    parser.add_argument("--install-git-hook", action="store_true")
    args = parser.parse_args()

    root = Path(__file__).resolve().parents[1]
    if args.install_git_hook:
        return install_git_hook(root)

    if args.mode == "fast":
        build_dir = root / "build"
        runner = str(root / "tools" / "run_tests.py")
        subprocess.run(
            [
                sys.executable, "-B", runner,
                "--build-dir", str(build_dir),
                "--suite", "all",
                "--werror",
                "--jobs", str(args.jobs),
                "--repeat", str(args.repeat),
            ],
            check=True,
        )
        host_baseline = build_dir / "perf_baseline.json"
        if args.save_baseline:
            subprocess.run(
                [
                    sys.executable, "-B",
                    str(root / "benchmarks" / "kvcache_acceptance_gate.py"),
                    "--bench-bin", str(build_dir / "kvcache_bench"),
                    "--rounds", "3",
                    "--output-dir", str(build_dir / "test-results" / "gate"),
                    "--save-baseline", str(host_baseline),
                ],
                check=True,
            )
        else:
            gate_cmd = [
                sys.executable, "-B", runner,
                "--build-dir", str(build_dir),
                "--skip-build",
                "--suite", "gate",
                "--gate-rounds", "1",
            ]
            if host_baseline.exists():
                gate_cmd.extend(["--baseline", str(host_baseline)])
            subprocess.run(gate_cmd, check=True)

        if args.bench_matrix:
            print("\n=== Multi-Model Block-Size Performance Matrix ===")
            subprocess.run([str(build_dir / "kvcache_bench"), "--matrix"], check=True)

        print("\n[PASS] Fast regression (14 suites + Go CGO + 18-SLA perf gate + -Werror) clean!")
        return 0

    ts = datetime.now().strftime("%Y%m%d-%H%M%S")
    out_dir = args.output or (Path(tempfile.gettempdir()) / f"kvcache-regression-{ts}")
    acc = str(root / "tools" / "run_acceptance.py")
    return subprocess.run(
        [
            sys.executable, "-B", acc,
            "--output", str(out_dir),
            "--jobs", str(args.jobs),
            "--gate-rounds", "3",
            "--sanitizers", "asan+ubsan,tsan",
        ],
        check=False,
    ).returncode


if __name__ == "__main__":
    raise SystemExit(main())
