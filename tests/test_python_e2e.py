#!/usr/bin/env python3
"""End-to-end Python tests for libkvcache_c zero-copy, vLLM Connector, and SGLang HiCache."""

import os
import socket
import subprocess
import sys
import tempfile
import time
import unittest
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "bindings" / "python"))

from kvcache_py import KVCacheClient, open_client  # noqa: E402
from sglang_hicache_backend import SGLangHiCacheBackend  # noqa: E402
from vllm_connector import VllmKVCacheConnector  # noqa: E402


def resolve_lib_path():
    env_path = os.environ.get("KVCACHE_C_LIB")
    return Path(env_path) if env_path else None


class TestKVCachePythonE2E(unittest.TestCase):
    def test_tiered_put_get_and_restart_recovery(self):
        with tempfile.TemporaryDirectory(prefix="kvcache_py_e2e_") as tmp:
            l2_dir = os.path.join(tmp, "nvme")
            fstore_dir = os.path.join(tmp, "fstore")
            s3_dir = os.path.join(tmp, "s3")
            lib_path = resolve_lib_path()

            payloads = [f"kv_tensor_block_{i}_".encode() * 256 for i in range(6)]
            keys = []

            with KVCacheClient(
                l1_max_bytes=8 * 1024 * 1024,
                l2_dir=l2_dir,
                l2_engine_type=1,
                l3_fstore_sim_dir=fstore_dir,
                l3_s3_sim_dir=s3_dir,
                lib_path=lib_path,
            ) as client:
                parent = None
                for i, payload in enumerate(payloads):
                    k = client.compute_prefix_key(
                        "ns-py", "llama3-8b", "bf16-tp2", [i * 10 + j for j in range(8)], parent
                    )
                    keys.append(k)
                    parent = k
                    client.put(k, payload)
                client.flush(5000)

                got, tier = client.get(keys[0])
                self.assertEqual(got, payloads[0])
                self.assertEqual(tier, 1)

                prom = client.export_prometheus()
                self.assertIn("kvcache_hits_total", prom)

            with KVCacheClient(
                l1_max_bytes=8 * 1024 * 1024,
                l2_dir=l2_dir,
                l2_engine_type=1,
                lib_path=lib_path,
            ) as restarted:
                for i, k in enumerate(keys):
                    got, tier = restarted.get(k)
                    self.assertEqual(got, payloads[i])
                    self.assertEqual(tier, 2)

                missing = restarted.compute_prefix_key("ns-py", "llama3-8b", "bf16-tp2", [9999])
                got, tier = restarted.get(missing)
                self.assertIsNone(got)
                self.assertEqual(tier, 0)

    def test_zero_copy_vllm_and_sglang_connectors(self):
        lib_path = resolve_lib_path()
        with KVCacheClient(l1_max_bytes=8 * 1024 * 1024, lib_path=lib_path) as client:
            # 1. Zero-copy buffer test
            k = client.compute_prefix_key("ns", "qwen", "bf16", [1, 2, 3, 4])
            data = b"Z" * 4096
            with client.alloc_buffer(len(data)) as zbuf:
                zbuf.as_memoryview()[:] = data
                client.put_buffer(k, zbuf)
            got_buf, tier = client.get_buffer(k)
            self.assertIsNotNone(got_buf)
            self.assertEqual(tier, 1)
            self.assertEqual(bytes(got_buf.as_memoryview()), data)
            got_buf.release()

            # 2. vLLM V1 Connector lifecycle
            vllm = VllmKVCacheConnector(client, "prod", "deepseek-v3", "bf16-tp8", block_size=4)
            tokens = list(range(16))  # 4 full blocks
            block_payloads = [bytes([i + 1]) * 1024 for i in range(4)]
            self.assertEqual(vllm.save_kv_layer(tokens, block_payloads), 4)
            vllm.wait_for_save()

            # Extended prompt (20 tokens = 5 blocks, 4 cached)
            matched_tokens = vllm.get_num_new_matched_tokens(list(range(20)), num_computed_tokens=0)
            self.assertEqual(matched_tokens, 16)
            self.assertEqual(vllm.start_load_kv("req-1", list(range(20))), 4)
            loaded = vllm.wait_for_layer_load("req-1")
            self.assertEqual(len(loaded), 4)
            for i, zb in enumerate(loaded):
                self.assertEqual(bytes(zb.as_memoryview()), block_payloads[i])
                zb.release()

            # 3. SGLang HiCache Backend lifecycle
            sglang = SGLangHiCacheBackend(client, "sgl", "llama3-70b", "fp8-tp8")
            self.assertEqual(sglang.batch_set(["h0", "h1"], [b"aaa" * 64, b"bbb" * 64]), 2)
            self.assertTrue(sglang.exists("h0"))
            self.assertEqual(sglang.batch_exists(["h0", "h1", "h_missing"]), 2)
            self.assertEqual(sglang.batch_get(["h0", "h1"]), [b"aaa" * 64, b"bbb" * 64])

    def test_standalone_kvcache_master_and_python_p2p(self):
        lib_path = resolve_lib_path()
        master_bin = (lib_path.parent if lib_path else (ROOT / "build")) / "kvcache_master"
        self.assertTrue(master_bin.exists(), f"missing {master_bin}")

        # Pick an ephemeral free port for kvcache_master daemon.
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.bind(("127.0.0.1", 0))
            port = s.getsockname()[1]

        proc = subprocess.Popen(
            [str(master_bin), f"--listen=127.0.0.1:{port}", "--lease-ttl-ms=10000"],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        try:
            endpoint = f"http://127.0.0.1:{port}"
            # Wait for /healthz
            for _ in range(40):
                try:
                    with urllib.request.urlopen(f"{endpoint}/healthz", timeout=1) as resp:
                        if resp.status == 200:
                            break
                except Exception:
                    time.sleep(0.05)

            with KVCacheClient(
                l1_max_bytes=4 * 1024 * 1024,
                node_id="py-prefill",
                master_endpoint=endpoint,
                p2p_bind_host="127.0.0.1",
                lib_path=lib_path,
            ) as prefill, KVCacheClient(
                l1_max_bytes=4 * 1024 * 1024,
                node_id="py-decode",
                master_endpoint=endpoint,
                p2p_bind_host="127.0.0.1",
                lib_path=lib_path,
            ) as decode:
                key = prefill.compute_prefix_key("ns", "deepseek", "bf16", [11, 22, 33, 44])
                payload = b"python_distributed_p2p_kv_tensor" * 128
                prefill.put(key, payload)

                got, tier = decode.get(key)
                self.assertEqual(got, payload)
                self.assertEqual(tier, 4)  # Tier::kPeerL1 over kvcache_master + TCP P2P!
                self.assertEqual(decode.stats().peer_p2p_hits, 1)

            with urllib.request.urlopen(f"{endpoint}/metrics", timeout=2) as resp:
                metrics_text = resp.read().decode("utf-8")
                self.assertIn("kvcache_master_lookups_total", metrics_text)
        finally:
            proc.terminate()
            proc.wait(timeout=5)

    def test_turnkey_open_client_dsl_and_dict_api(self):
        lib_path = resolve_lib_path()
        with tempfile.TemporaryDirectory(prefix="kvcache_py_turnkey_") as tmp:
            nvme_dir = os.path.join(tmp, "nvme0")
            dsl = f"memory=auto:5%;disks={nvme_dir};disk_quota=4MiB;remote=memory://16MiB"
            with open_client(dsl, lib_path=lib_path) as cli:
                cli["chat:req-1:blk-0"] = b"turnkey_python_kv_bytes" * 64
                cli.flush(3000)
                self.assertEqual(cli["chat:req-1:blk-0"], b"turnkey_python_kv_bytes" * 64)

    def test_onebox_orchestrator_and_kvcache_cli(self):
        lib_path = resolve_lib_path()
        build_dir = lib_path.parent if lib_path else (ROOT / "build")
        onebox_py = ROOT / "tools" / "onebox.py"
        with tempfile.TemporaryDirectory(prefix="kvcache_onebox_e2e_") as tmp:
            try:
                subprocess.run(
                    [sys.executable, "-B", str(onebox_py), "up", "--build-dir", str(build_dir), "--root", tmp],
                    check=True,
                )
                subprocess.run([sys.executable, "-B", str(onebox_py), "status", "--root", tmp], check=True)
                subprocess.run([sys.executable, "-B", str(onebox_py), "check", "--root", tmp], check=True)
            finally:
                subprocess.run([sys.executable, "-B", str(onebox_py), "down", "--root", tmp], check=False)


if __name__ == "__main__":
    unittest.main(verbosity=2)
