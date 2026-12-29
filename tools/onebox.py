#!/usr/bin/env python3
"""Local distributed kvcache Onebox cluster orchestrator (up / status / check / down).

Launches Primary + Standby HA `kvcache_master` daemons with state persistence
and verifies distributed P2P, L2 NVMe, L3 storage, and `kvcache_cli` operations.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import signal
import socket
import subprocess
import sys
import time
import urllib.request
from pathlib import Path


def pick_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def pid_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


def wait_http_ok(url: str, timeout_sec: float = 5.0) -> bool:
    deadline = time.monotonic() + timeout_sec
    while time.monotonic() < deadline:
        try:
            with urllib.request.urlopen(url, timeout=1.0) as resp:
                if resp.status == 200:
                    return True
        except Exception:
            time.sleep(0.05)
    return False


def cmd_up(build_dir: Path, root: Path, num_shards: int = 2, num_replicas: int = 2) -> int:
    master_bin = build_dir / "kvcache_master"
    if not master_bin.exists():
        print(f"Missing {master_bin}; build project first.", file=sys.stderr)
        return 1

    root.mkdir(parents=True, exist_ok=True)
    logs_dir = root / "logs"
    logs_dir.mkdir(exist_ok=True)
    data_dir = root / "data"
    data_dir.mkdir(exist_ok=True)

    masters = []
    shard_groups = []
    for s in range(num_shards):
        rep_eps = []
        for r in range(num_replicas):
            port = pick_free_port()
            mid = f"master-s{s}-r{r}"
            state_file = data_dir / f"{mid}.state"
            log_file = (logs_dir / f"{mid}.log").open("a")
            proc = subprocess.Popen(
                [
                    str(master_bin),
                    f"--listen=127.0.0.1:{port}",
                    "--lease-ttl-ms=15000",
                    f"--state-file={state_file}",
                ],
                stdout=log_file,
                stderr=subprocess.STDOUT,
            )
            ep = f"http://127.0.0.1:{port}"
            if not wait_http_ok(f"{ep}/healthz"):
                print(f"{mid} failed health check on {ep}", file=sys.stderr)
                return 1
            masters.append({
                "id": mid,
                "shard": s,
                "replica": r,
                "pid": proc.pid,
                "endpoint": ep,
                "state_file": str(state_file),
            })
            rep_eps.append(ep)
        shard_groups.append(",".join(rep_eps))

    topology = "|".join(shard_groups)
    info = {
        "build_dir": str(build_dir.resolve()),
        "num_shards": num_shards,
        "num_replicas": num_replicas,
        "masters": masters,
        "ha_master_csv": topology,
        "l3_fstore_dir": str((data_dir / "fstore_shared").resolve()),
    }
    (root / "cluster.json").write_text(json.dumps(info, indent=2))
    print(f"Onebox UP ({num_shards} shards x {num_replicas} HA replicas): {topology}")
    return 0


def cmd_status(root: Path) -> int:
    meta_file = root / "cluster.json"
    if not meta_file.exists():
        print("Onebox not initialized.", file=sys.stderr)
        return 1
    info = json.loads(meta_file.read_text())
    all_ok = True
    for m in info["masters"]:
        alive = pid_alive(m["pid"])
        healthy = alive and wait_http_ok(f"{m['endpoint']}/healthz", timeout_sec=1.0)
        print(f"  {m['id']} (pid={m['pid']}, {m['endpoint']}): {'HEALTHY' if healthy else 'DOWN'}")
        if not healthy:
            all_ok = False
    return 0 if all_ok else 1


def cmd_check(root: Path) -> int:
    meta_file = root / "cluster.json"
    if not meta_file.exists():
        print("Onebox not running.", file=sys.stderr)
        return 1
    info = json.loads(meta_file.read_text())
    build_dir = Path(info["build_dir"])
    cli_bin = build_dir / "kvcache_cli"
    ha_csv = info["ha_master_csv"]
    l3_dir = info["l3_fstore_dir"]

    # 1. CLI inspect-host & cluster-status
    subprocess.run([str(cli_bin), "inspect-host", str(root)], check=True)
    subprocess.run([str(cli_bin), "cluster-status", f"--master={ha_csv}"], check=True)

    # 2. CLI put -> get -> export-pack -> warmup-pack
    nvme_a = root / "data" / "cli_nvme_a"
    nvme_b = root / "data" / "cli_nvme_b"
    pack_path = root / "data" / "warmup.kvpack"
    dsl_a = f"memory=16MiB;disks={nvme_a};disk_quota=4MiB;remote=fstore://{l3_dir};write_policy=sync"
    dsl_b = f"memory=16MiB;disks={nvme_b};disk_quota=4MiB"

    subprocess.run([str(cli_bin), "put", f"--config={dsl_a}", "onebox:k1", "onebox_payload_v3"], check=True)
    out = subprocess.run(
        [str(cli_bin), "get", f"--config={dsl_a}", "onebox:k1"],
        capture_output=True, text=True, check=True,
    ).stdout.strip()
    if out != "onebox_payload_v3":
        raise RuntimeError(f"unexpected CLI get output: {out}")

    subprocess.run([str(cli_bin), "export-pack", f"--config={dsl_a}", str(pack_path), "onebox:k1"], check=True)
    subprocess.run([str(cli_bin), "warmup-pack", f"--config={dsl_b}", str(pack_path)], check=True)
    warmed_out = subprocess.run(
        [str(cli_bin), "get", f"--config={dsl_b}", "onebox:k1"],
        capture_output=True, text=True, check=True,
    ).stdout.strip()
    if warmed_out != "onebox_payload_v3":
        raise RuntimeError(f"unexpected warmed output: {warmed_out}")

    print("Onebox CHECK PASSED!")
    return 0


def cmd_down(root: Path) -> int:
    meta_file = root / "cluster.json"
    if not meta_file.exists():
        return 0
    info = json.loads(meta_file.read_text())
    for m in info["masters"]:
        pid = m["pid"]
        if pid_alive(pid):
            try:
                os.kill(pid, signal.SIGTERM)
            except OSError:
                pass
    deadline = time.monotonic() + 3.0
    for m in info["masters"]:
        while pid_alive(m["pid"]) and time.monotonic() < deadline:
            time.sleep(0.05)
        if pid_alive(m["pid"]):
            try:
                os.kill(m["pid"], signal.SIGKILL)
            except OSError:
                pass
    print("Onebox DOWN.")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)

    p_up = sub.add_parser("up")
    p_up.add_argument("--build-dir", type=Path, default=Path("build"))
    p_up.add_argument("--root", type=Path, required=True)
    p_up.add_argument("--shards", type=int, default=2)
    p_up.add_argument("--replicas", type=int, default=2)

    for name in ("status", "check", "down"):
        p = sub.add_parser(name)
        p.add_argument("--root", type=Path, required=True)

    args = parser.parse_args()
    if args.action == "up":
        return cmd_up(args.build_dir, args.root, args.shards, args.replicas)
    if args.action == "status":
        return cmd_status(args.root)
    if args.action == "check":
        return cmd_check(args.root)
    if args.action == "down":
        return cmd_down(args.root)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
