#!/usr/bin/env python3
"""End-to-end Python tests for libkvcache_c zero-copy, vLLM Connector, and SGLang HiCache."""

import os
import ctypes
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

    def test_v4_paged_tensor_dataptr_and_pd_disaggregation(self):
        """Verifies PyTorch-style `.data_ptr()` zero-copy paged Gather/Scatter and RDMA P/D Push."""

        class MockTorchTensor:
            """Mimics torch.Tensor.data_ptr() over a contiguous physical paged KV cache pool."""

            def __init__(self, num_pages: int, page_bytes: int):
                self.page_bytes = page_bytes
                self._buf = (ctypes.c_uint8 * (num_pages * page_bytes))()

            def data_ptr(self) -> int:
                return ctypes.addressof(self._buf)

            def write_page(self, page_id: int, data: bytes) -> None:
                off = page_id * self.page_bytes
                ctypes.memmove(self.data_ptr() + off, data, len(data))

            def read_page(self, page_id: int) -> bytes:
                off = page_id * self.page_bytes
                return ctypes.string_at(self.data_ptr() + off, self.page_bytes)

        lib_path = resolve_lib_path()
        with open_client("memory=16MiB;node_id=py-rdma-prefill;transport=rdma", lib_path=lib_path) as prefill, \
             open_client("memory=16MiB;node_id=py-rdma-decode;transport=rdma", lib_path=lib_path) as decode:
            decode_ep = decode.p2p_endpoint()
            self.assertTrue(len(decode_ep) > 0)

            page_bytes = 1024
            prefill_k = MockTorchTensor(16, page_bytes)
            prefill_v = MockTorchTensor(16, page_bytes)
            src_bids = [11, 4, 9, 2]
            for i, bid in enumerate(src_bids):
                prefill_k.write_page(bid, bytes([0x10 + i]) * page_bytes)
                prefill_v.write_page(bid, bytes([0x90 + i]) * page_bytes)

            vllm_prefill = VllmKVCacheConnector(prefill, "prod", "deepseek-v3", "bf16", block_size=4)
            vllm_decode = VllmKVCacheConnector(decode, "prod", "deepseek-v3", "bf16", block_size=4)
            tokens = list(range(16))  # 4 blocks

            # 1. Local save & scatter via `.data_ptr()`
            self.assertEqual(
                vllm_prefill.save_kv_layer_from_paged_tensors(
                    tokens, prefill_k, src_bids, page_bytes, v_cache=prefill_v
                ),
                4,
            )
            local_out_k = MockTorchTensor(16, page_bytes)
            local_out_v = MockTorchTensor(16, page_bytes)
            dst_bids = [0, 1, 2, 3]
            self.assertEqual(
                vllm_prefill.load_kv_layer_to_paged_tensors(
                    tokens, local_out_k, dst_bids, page_bytes, v_cache=local_out_v
                ),
                4,
            )
            for i in range(4):
                self.assertEqual(local_out_k.read_page(dst_bids[i]), prefill_k.read_page(src_bids[i]))
                self.assertEqual(local_out_v.read_page(dst_bids[i]), prefill_v.read_page(src_bids[i]))

            # 2. P/D Disaggregation: push paged tensors directly from Prefill pool -> Decode L1 -> Decode pool!
            self.assertEqual(
                vllm_prefill.disagg_push_kv_layer_from_paged_tensors(
                    decode_ep, tokens, prefill_k, src_bids, page_bytes, v_cache=prefill_v
                ),
                4,
            )
            decode_k = MockTorchTensor(16, page_bytes)
            decode_v = MockTorchTensor(16, page_bytes)
            dec_bids = [7, 6, 5, 4]
            self.assertEqual(
                vllm_decode.load_kv_layer_to_paged_tensors(
                    tokens, decode_k, dec_bids, page_bytes, v_cache=decode_v
                ),
                4,
            )
            for i in range(4):
                self.assertEqual(decode_k.read_page(dec_bids[i]), prefill_k.read_page(src_bids[i]))
                self.assertEqual(decode_v.read_page(dec_bids[i]), prefill_v.read_page(src_bids[i]))

            # 3. Pre-registered one-sided target window streaming from Python
            wire_tok, tid = decode.prepare_receive_target(2048)
            commit_k = decode.compute_prefix_key("prod", "deepseek-v3", "bf16", [77, 88, 99, 100])
            prefill.write_peer_target(wire_tok, 0, b"A" * 1024)
            prefill.write_peer_target(wire_tok, 1024, b"B" * 1024, commit_key=commit_k)
            got_streamed, tier = decode.get(commit_k)
            self.assertEqual(tier, 1)
            self.assertEqual(got_streamed, (b"A" * 1024) + (b"B" * 1024))
            decode.release_receive_target(tid)

            # 4. SGLang HiCache `.data_ptr()` Radix pool P/D push & scatter
            sgl_p = SGLangHiCacheBackend(prefill, "sgl", "qwen2.5", "bf16")
            sgl_d = SGLangHiCacheBackend(decode, "sgl", "qwen2.5", "bf16")
            radix_keys = ["radix-n0", "radix-n1", "radix-n2", "radix-n3"]
            self.assertEqual(
                sgl_p.push_paged_to_decode_peer(decode_ep, radix_keys, prefill_k, src_bids, page_bytes),
                4,
            )
            sgl_out = MockTorchTensor(16, page_bytes)
            self.assertEqual(
                sgl_d.get_into_paged_tensors(radix_keys, sgl_out, [3, 2, 1, 0], page_bytes),
                4,
            )
            for i in range(4):
                self.assertEqual(sgl_out.read_page(3 - i), prefill_k.read_page(src_bids[i]))

    def test_v5_sharded_masters_and_prefix_segments(self):
        """Verifies `|`-sharded multi-master topology and 16-block compressed PrefixSegment via Python."""
        lib_path = resolve_lib_path()
        master_bin = (lib_path.parent if lib_path else (ROOT / "build")) / "kvcache_master"
        procs = []
        ports = []
        for _ in range(2):
            with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
                s.bind(("127.0.0.1", 0))
                ports.append(s.getsockname()[1])

        try:
            for p in ports:
                procs.append(
                    subprocess.Popen(
                        [str(master_bin), f"--listen=127.0.0.1:{p}", "--lease-ttl-ms=15000"],
                        stdout=subprocess.PIPE,
                        stderr=subprocess.PIPE,
                    )
                )
            for p in ports:
                for _ in range(40):
                    try:
                        with urllib.request.urlopen(f"http://127.0.0.1:{p}/healthz", timeout=1) as r:
                            if r.status == 200:
                                break
                    except Exception:
                        time.sleep(0.05)

            sharded_topo = f"http://127.0.0.1:{ports[0]}|http://127.0.0.1:{ports[1]}"
            with open_client(
                f"memory=16MiB;node_id=py-seg-p;transport=rdma;master={sharded_topo}",
                lib_path=lib_path,
            ) as prefill, open_client(
                f"memory=16MiB;node_id=py-seg-d;transport=rdma;master={sharded_topo}",
                lib_path=lib_path,
            ) as decode:
                keys = []
                blocks = []
                parent = None
                for i in range(16):
                    k = prefill.compute_prefix_key(
                        "ns-seg", "deepseek-r1", "bf16", [i * 4 + j for j in range(4)], parent
                    )
                    keys.append(k)
                    parent = k
                    blocks.append(bytes([0x30 + i]) * 4096)

                prefill.put_prefix_segment(keys, blocks)
                fetched = decode.get_prefix_segment(keys, 4096)
                self.assertEqual(len(fetched), 16)
                self.assertEqual(fetched, blocks)
        finally:
            for proc in procs:
                proc.terminate()
                proc.wait(timeout=5)

    def test_multi_turn_agent_prefix_reuse_and_boundary_guards(self):
        """Verifies multi-turn incremental prefix growth (16 -> 32 -> 48 tokens) and boundary guards."""
        lib_path = resolve_lib_path()
        with open_client("memory=16MiB;compression=lz", lib_path=lib_path) as cli:
            vllm = VllmKVCacheConnector(cli, "agent-ns", "qwen2.5-72b", "bf16-tp4", block_size=8)

            # Turn 1: 16 tokens (2 blocks)
            turn1 = list(range(100, 116))
            p1 = [b"turn1_blk0_" * 64, b"turn1_blk1_" * 64]
            self.assertEqual(vllm.save_kv_layer(turn1, p1), 2)

            # Turn 2 appends 16 tokens -> 32 tokens total; 16 tokens must match Turn 1!
            turn2 = turn1 + list(range(200, 216))
            self.assertEqual(vllm.get_num_new_matched_tokens(turn2, num_computed_tokens=0), 16)
            self.assertEqual(vllm.get_num_new_matched_tokens(turn2, num_computed_tokens=8), 8)

            p2 = p1 + [b"turn2_blk2_" * 64, b"turn2_blk3_" * 64]
            self.assertEqual(vllm.save_kv_layer(turn2, p2), 4)

            # Turn 3 diverges at block 2 (shares first 16 tokens, different tool output)
            turn3_branch = turn1 + list(range(900, 916))
            self.assertEqual(vllm.get_num_new_matched_tokens(turn3_branch), 16)

            # Boundary guards: empty prefix & mismatched paged tensor lengths must raise cleanly
            self.assertEqual(cli.match_prefix([]), 0)
            with self.assertRaises(ValueError):
                cli.save_paged_tensors([b"0" * 32], 0x1000, [0, 1], 1024)

    def test_v6_async_layer_pipeline_and_rag_rope_chunks(self):
        """Verifies non-blocking C++ layer-by-layer async prefetching, RAG chunks & RoPE shift."""
        lib_path = resolve_lib_path()
        with tempfile.TemporaryDirectory(prefix="kvcache_py_v6_") as tmp:
            nvme = os.path.join(tmp, "nvme")
            dsl = f"memory=16MiB;disks={nvme};disk_quota=16MiB;direct_io=true;compression=fp8;write_policy=sync"
            with open_client(dsl, lib_path=lib_path) as cli:
                vllm = VllmKVCacheConnector(cli, "v6-ns", "qwen3-next", "fp32", block_size=4)
                tokens = list(range(16))  # 4 blocks
                page_bytes = 256  # 64 float32s

                # Save 4 layers into paged pools and overlap Layer L+1 async C++ fetch!
                layer_src_pools = []
                for layer_id in range(4):
                    buf = (ctypes.c_float * (4 * 64))()
                    for idx in range(4 * 64):
                        buf[idx] = float((layer_id + 1) * 0.25 + (idx % 17) * 0.05)
                    layer_src_pools.append(buf)
                    self.assertEqual(
                        vllm.save_kv_layer_from_paged_tensors(
                            tokens, buf, [0, 1, 2, 3], page_bytes, layer_group_id=layer_id
                        ),
                        4,
                    )

                # Pipeline: kick off Layer 0 & Layer 1 async loads before awaiting Layer 0!
                layer_dst_pools = [(ctypes.c_float * (4 * 64))() for _ in range(4)]
                vllm.start_load_kv_to_paged_tensors(
                    "req-pipe", tokens, layer_dst_pools[0], [3, 2, 1, 0], page_bytes, layer_group_id=0
                )
                for layer_id in range(4):
                    if layer_id + 1 < 4:
                        vllm.start_load_kv_to_paged_tensors(
                            "req-pipe",
                            tokens,
                            layer_dst_pools[layer_id + 1],
                            [3, 2, 1, 0],
                            page_bytes,
                            layer_group_id=layer_id + 1,
                        )
                    hits = vllm.wait_for_paged_layer_load("req-pipe", layer_group_id=layer_id, timeout_ms=5000)
                    self.assertEqual(hits, 4)
                    # Block 0 in src was scattered into block 3 in dst ([3, 2, 1, 0])
                    self.assertAlmostEqual(layer_dst_pools[layer_id][3 * 64], layer_src_pools[layer_id][0], places=2)

                # SGLang async paged load handle
                sgl = SGLangHiCacheBackend(cli, "sgl-v6", "qwen3", "fp32")
                sgl.set_from_paged_tensors(["rk0", "rk1"], layer_src_pools[0], [0, 1], page_bytes)
                sgl_dst = (ctypes.c_float * (2 * 64))()
                with sgl.start_load_into_paged_tensors_async(["rk0", "rk1"], sgl_dst, [1, 0], page_bytes) as h:
                    self.assertEqual(h.wait(5000), 2)
                self.assertAlmostEqual(sgl_dst[1 * 64], layer_src_pools[0][0], places=2)

                # Position-independent RAG chunk + RoPE delta shift (+128 -> -128 round-trip identity!)
                doc_tokens = [501, 502, 503, 504]
                k_chunk = (ctypes.c_float * 64)(*[float(i + 1) * 0.1 for i in range(64)])
                orig_vals = list(k_chunk)
                vllm.save_rag_chunk(doc_tokens, ctypes.string_at(ctypes.addressof(k_chunk), 256))
                loaded_raw = vllm.load_rag_chunk(doc_tokens)
                self.assertIsNotNone(loaded_raw)
                restored_k = (ctypes.c_float * 64).from_buffer_copy(loaded_raw)
                cli.rope_shift_f32(restored_k, num_tokens=4, num_kv_heads=2, head_dim=8, cached_start_pos=0, target_start_pos=128)
                cli.rope_shift_f32(restored_k, num_tokens=4, num_kv_heads=2, head_dim=8, cached_start_pos=128, target_start_pos=0)
                for a, b in zip(orig_vals, list(restored_k)):
                    self.assertAlmostEqual(a, b, places=2)

    def test_fstore_fha_master_daemon_election_and_kill9_failover(self):
        """Verifies 2-process `kvcache_master --coordinator=fstore-fha://...` election & SIGKILL failover."""
        lib_path = resolve_lib_path()
        master_bin = (lib_path.parent if lib_path else (ROOT / "build")) / "kvcache_master"
        with tempfile.TemporaryDirectory(prefix="kvcache_fha_e2e_") as tmp:
            coord_uri = f"fstore-fha://{tmp}/fha_coord"
            ports = []
            for _ in range(2):
                with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
                    s.bind(("127.0.0.1", 0))
                    ports.append(s.getsockname()[1])

            procs = []
            try:
                for idx, p in enumerate(ports):
                    procs.append(
                        subprocess.Popen(
                            [
                                str(master_bin),
                                f"--listen=127.0.0.1:{p}",
                                f"--master-id=fha-daemon-{idx}",
                                f"--coordinator={coord_uri}",
                                "--leader-ttl-ms=400",
                                "--lease-ttl-ms=20000",
                            ],
                            stdout=subprocess.PIPE,
                            stderr=subprocess.PIPE,
                        )
                    )

                def fetch_role(port: int):
                    with urllib.request.urlopen(f"http://127.0.0.1:{port}/v1/role", timeout=1) as r:
                        kv = {}
                        for ln in r.read().decode("utf-8").splitlines():
                            if "=" in ln:
                                k, v = ln.split("=", 1)
                                kv[k] = v
                        return kv

                roles = {}
                for _ in range(40):
                    try:
                        roles = {idx: fetch_role(p) for idx, p in enumerate(ports)}
                        if sum(1 for r in roles.values() if r.get("role") == "leader") == 1:
                            break
                    except Exception:
                        pass
                    time.sleep(0.05)

                leaders = [idx for idx, r in roles.items() if r.get("role") == "leader"]
                followers = [idx for idx, r in roles.items() if r.get("role") == "follower"]
                self.assertEqual(len(leaders), 1)
                self.assertEqual(len(followers), 1)
                leader_idx, follower_idx = leaders[0], followers[0]
                initial_term = int(roles[leader_idx]["term"])

                # Clients discover elected leader purely via `fstore-fha://...` URI!
                with open_client(
                    f"memory=8MiB;node_id=py-fha-p;transport=rdma;master={coord_uri}",
                    lib_path=lib_path,
                ) as prefill, open_client(
                    f"memory=8MiB;node_id=py-fha-d;transport=rdma;master={coord_uri}",
                    lib_path=lib_path,
                ) as decode:
                    k = prefill.compute_prefix_key("fha-ns", "deepseek-r1", "bf16", [7, 8, 9, 10])
                    payload = b"fha_consensus_protected_kv_block" * 64
                    prefill.put(k, payload)

                    # Wait briefly so standby daemon pulls delta from leader before SIGKILL
                    time.sleep(0.25)

                    # Hard SIGKILL active leader daemon!
                    procs[leader_idx].kill()
                    procs[leader_idx].wait(timeout=5)

                    # Wait for surviving follower daemon to win new FHA term (> initial_term)
                    promoted = False
                    for _ in range(40):
                        r_surv = fetch_role(ports[follower_idx])
                        if r_surv.get("role") == "leader" and int(r_surv["term"]) > initial_term:
                            promoted = True
                            break
                        time.sleep(0.05)
                    self.assertTrue(promoted)

                    # Decode client transparently discovers promoted leader & fetches block via RDMA/P2P!
                    got, tier = decode.get(k)
                    self.assertEqual(tier, 4)
                    self.assertEqual(got, payload)
            finally:
                for proc in procs:
                    if proc.poll() is None:
                        proc.terminate()
                        proc.wait(timeout=5)


if __name__ == "__main__":
    unittest.main(verbosity=2)
