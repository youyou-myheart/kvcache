#!/usr/bin/env python3
"""Unified build & regression test runner for kvcache.

Covers:
  - C++ Unit, Fault/Concurrency, Differential Oracle Chaos/Fuzz, Multi-Process E2E, v2..v5 suites
  - Python Zero-Copy C-ABI, vLLM V1 / SGLang `.data_ptr()`, Onebox & CLI E2E
  - Go CGO SDK automated tests (`go test -v ./...`)
  - 12-SLA Performance Admission & Baseline Drift Gate

Features:
  - `--werror` zero-warning enforcement
  - `--repeat N` flake-hunting stress mode
  - `--jobs J` parallel test execution
  - JUnit XML (`junit.xml`) + structured JSON (`test_results.json`) output
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import platform
import shutil
import subprocess
import sys
import time
import xml.etree.ElementTree as ET
from pathlib import Path


def detect_macos_sdk() -> str | None:
    if platform.system() != "Darwin":
        return None
    candidate = Path("/Library/Developer/CommandLineTools/SDKs/MacOSX13.3.sdk")
    if candidate.exists():
        try:
            ver = subprocess.run(["c++", "--version"], capture_output=True, text=True, check=False).stdout
            if "clang version 14." in ver:
                return str(candidate)
        except OSError:
            pass
    return os.environ.get("SDKROOT")


def sanitizer_flags(san: str) -> tuple[str, str]:
    if san == "none":
        return "-O2", ""
    if san == "asan+ubsan":
        f = "-O1 -g -fsanitize=address,undefined -fno-omit-frame-pointer"
        return f, "-fsanitize=address,undefined"
    if san == "tsan":
        f = "-O1 -g -fsanitize=thread -fno-omit-frame-pointer"
        return f, "-fsanitize=thread"
    raise ValueError(f"Unsupported sanitizer: {san}")


def pick_python_for_dylib() -> str:
    if platform.system() == "Darwin" and Path("/usr/bin/python3").exists():
        return "/usr/bin/python3"
    return sys.executable


def build_project(root: Path, build_dir: Path, sanitizer: str, use_cmake: bool, werror: bool) -> None:
    opt_flags, ld_san = sanitizer_flags(sanitizer)
    werr_flag = "-Werror" if werror else ""
    env = os.environ.copy()
    sdk = detect_macos_sdk()
    if sdk:
        env["SDKROOT"] = sdk

    if use_cmake and shutil.which("cmake"):
        cxx_f = f"{opt_flags} -Wall -Wextra -Wpedantic {werr_flag}".strip()
        cfg_cmd = [
            "cmake", "-S", str(root), "-B", str(build_dir),
            f"-DCMAKE_CXX_FLAGS={cxx_f}",
            f"-DCMAKE_EXE_LINKER_FLAGS={ld_san}",
            f"-DCMAKE_SHARED_LINKER_FLAGS={ld_san}",
        ]
        subprocess.run(cfg_cmd, env=env, check=True)
        subprocess.run(["cmake", "--build", str(build_dir), "-j"], env=env, check=True)
    else:
        sysroot_flag = f"-isysroot {sdk}" if sdk else ""
        cxxflags = (
            f"-std=c++20 {opt_flags} {sysroot_flag} -Wall -Wextra -Wpedantic {werr_flag} "
            f"-pthread -fPIC -Iinclude -Isrc"
        ).strip()
        ldflags = f"{ld_san} {sysroot_flag} -pthread".strip()
        cmd = [
            "make", "-C", str(root), "-j",
            f"BUILD_DIR={build_dir}",
            f"CXXFLAGS={cxxflags}",
            f"LDFLAGS={ldflags}",
            "all",
        ]
        subprocess.run(cmd, env=env, check=True)


def run_case(
    name: str,
    cmd: list[str],
    log_dir: Path,
    env: dict | None = None,
    cwd: Path | None = None,
    timeout: int = 300,
) -> dict:
    t0 = time.monotonic()
    proc = subprocess.run(cmd, capture_output=True, text=True, env=env, cwd=cwd, timeout=timeout)
    elapsed = round(time.monotonic() - t0, 3)
    log_path = log_dir / f"{name}.log"
    log_path.write_text(proc.stdout + proc.stderr)
    ok = proc.returncode == 0
    print(f"[{'PASS' if ok else 'FAIL'}] {name} ({elapsed}s) -> {log_path}", flush=True)
    if not ok:
        print(proc.stdout[-1500:] + proc.stderr[-1500:], file=sys.stderr)
    return {
        "name": name,
        "passed": ok,
        "elapsed": elapsed,
        "returncode": proc.returncode,
        "log": str(log_path),
    }


def write_junit(results: list[dict], out_path: Path) -> None:
    suite = ET.Element(
        "testsuite",
        name="kvcache",
        tests=str(len(results)),
        failures=str(sum(1 for r in results if not r["passed"])),
    )
    for r in results:
        tc = ET.SubElement(suite, "testcase", name=r["name"], time=str(r["elapsed"]))
        if not r["passed"]:
            ET.SubElement(tc, "failure", message=f"exit code {r['returncode']}")
    ET.ElementTree(suite).write(out_path, encoding="utf-8", xml_declaration=True)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build-dir", type=Path, default=Path("build"))
    parser.add_argument(
        "--suite",
        choices=("unit", "fault", "fuzz", "e2e", "python", "go", "gate", "all"),
        default="all",
    )
    parser.add_argument("--sanitizer", choices=("none", "asan+ubsan", "tsan"), default="none")
    parser.add_argument("--skip-build", action="store_true")
    parser.add_argument("--use-cmake", action="store_true")
    parser.add_argument("--werror", action="store_true", help="Fail build on any compiler warning")
    parser.add_argument("--repeat", type=int, default=1, help="Repeat selected test suites N times")
    parser.add_argument("--jobs", type=int, default=1, help="Parallel test execution workers")
    parser.add_argument("--gate-rounds", type=int, default=3)
    parser.add_argument("--baseline", type=Path, default=None)
    args = parser.parse_args()

    root = Path(__file__).resolve().parents[1]
    build_dir = args.build_dir if args.build_dir.is_absolute() else (root / args.build_dir)
    log_dir = build_dir / "test-results"
    log_dir.mkdir(parents=True, exist_ok=True)

    if not args.skip_build:
        build_project(root, build_dir, args.sanitizer, args.use_cmake, args.werror)

    specs: list[tuple[str, list[str], dict | None, Path | None]] = []

    for rep in range(1, max(1, args.repeat) + 1):
        suffix = f"_r{rep}" if args.repeat > 1 else ""

        if args.suite in ("unit", "all"):
            specs.append((f"unit_core{suffix}", [str(build_dir / "kvcache_test")], None, None))

        if args.suite in ("fault", "all"):
            specs.append((f"fault_concurrency{suffix}", [str(build_dir / "kvcache_fault_test")], None, None))

        if args.suite in ("fuzz", "fault", "all"):
            specs.append((
                f"fuzz_differential_chaos{suffix}",
                [str(build_dir / "kvcache_fuzz_stress_test")],
                None,
                None,
            ))

        if args.suite in ("e2e", "all"):
            specs.extend([
                (f"e2e_multiworker{suffix}", [str(build_dir / "kvcache_e2e_test")], None, None),
                (f"v2_features_e2e{suffix}", [str(build_dir / "kvcache_v2_test")], None, None),
                (f"distributed_cluster_e2e{suffix}", [str(build_dir / "kvcache_dist_e2e_test")], None, None),
                (f"turnkey_client_and_gaps{suffix}", [str(build_dir / "kvcache_gaps_test")], None, None),
                (f"v3_ops_and_coalescing{suffix}", [str(build_dir / "kvcache_v3_test")], None, None),
                (f"v4_mooncake_parity{suffix}", [str(build_dir / "kvcache_v4_test")], None, None),
                (f"v5_sharded_1000node_scale{suffix}", [str(build_dir / "kvcache_v5_test")], None, None),
                (f"prod_llm_scenarios{suffix}", [str(build_dir / "kvcache_prod_scenarios_test")], None, None),
                (f"v6_mainstream_gaps{suffix}", [str(build_dir / "kvcache_v6_test")], None, None),
            ])

        # Python & Go CGO load libkvcache_c dynamically without preloaded sanitizer runtimes.
        if args.suite in ("python", "all") and args.sanitizer == "none":
            ext = "dylib" if platform.system() == "Darwin" else "so"
            py_env = os.environ.copy()
            py_env["KVCACHE_C_LIB"] = str(build_dir / f"libkvcache_c.{ext}")
            specs.append((
                f"e2e_python_capi{suffix}",
                [pick_python_for_dylib(), "-B", str(root / "tests" / "test_python_e2e.py")],
                py_env,
                None,
            ))

        if args.suite in ("go", "all") and args.sanitizer == "none" and shutil.which("go"):
            go_env = os.environ.copy()
            go_env["CGO_ENABLED"] = "1"
            if platform.system() == "Darwin":
                hw_arch = subprocess.run(
                    ["/usr/sbin/sysctl", "-n", "hw.optional.arm64"],
                    capture_output=True, text=True, check=False,
                ).stdout.strip()
                if hw_arch == "1":
                    go_env["GOARCH"] = "arm64"
            go_env["CGO_CFLAGS"] = f"-I{root / 'include'}"
            go_env["CGO_LDFLAGS"] = f"-L{build_dir} -lkvcache_c -Wl,-rpath,{build_dir}"
            go_env["DYLD_LIBRARY_PATH"] = f"{build_dir}:{go_env.get('DYLD_LIBRARY_PATH', '')}"
            go_env["LD_LIBRARY_PATH"] = f"{build_dir}:{go_env.get('LD_LIBRARY_PATH', '')}"
            sdk = detect_macos_sdk()
            if sdk:
                go_env["SDKROOT"] = sdk
            specs.append((
                f"e2e_go_cgo_sdk{suffix}",
                ["go", "test", "-v", "-count=1", "./..."],
                go_env,
                root / "bindings" / "go",
            ))

    if args.suite == "gate":
        gate_dir = log_dir / "gate"
        baseline_path = args.baseline or (root / "benchmarks" / "baseline_reference.json")
        gate_cmd = [
            sys.executable, "-B", str(root / "benchmarks" / "kvcache_acceptance_gate.py"),
            "--bench-bin", str(build_dir / "kvcache_bench"),
            "--rounds", str(args.gate_rounds),
            "--output-dir", str(gate_dir),
        ]
        if baseline_path.exists():
            gate_cmd.extend(["--baseline", str(baseline_path)])
        specs.append(("perf_admission_gate", gate_cmd, None, None))

    results: list[dict] = []
    if args.jobs > 1 and len(specs) > 1:
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.jobs) as pool:
            futs = [
                pool.submit(run_case, name, cmd, log_dir, env, cwd)
                for (name, cmd, env, cwd) in specs
            ]
            for f in futs:
                results.append(f.result())
    else:
        for (name, cmd, env, cwd) in specs:
            results.append(run_case(name, cmd, log_dir, env, cwd))

    write_junit(results, log_dir / "junit.xml")
    (log_dir / "test_results.json").write_text(json.dumps(results, indent=2))
    passed = all(r["passed"] for r in results)
    print(f"\nSuite '{args.suite}' (sanitizer={args.sanitizer}): "
          f"{'PASSED' if passed else 'FAILED'} ({sum(r['passed'] for r in results)}/{len(results)})")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
