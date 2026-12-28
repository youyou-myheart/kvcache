#!/usr/bin/env python3
"""End-to-end Python ctypes tests for libkvcache_c."""

import os
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "bindings" / "python"))

from kvcache_py import KVCacheClient  # noqa: E402


def resolve_lib_path() -> Path:
    env_path = os.environ.get("KVCACHE_C_LIB")
    if env_path:
        return Path(env_path)
    return None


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

                # Verify L1 hit
                got, tier = client.get(keys[0])
                self.assertEqual(got, payloads[0])
                self.assertEqual(tier, 1)

                st = client.stats()
                self.assertEqual(st.l1_hits, 1)
                self.assertEqual(st.crc_mismatches, 0)

            # Re-open on same L2 directory -> cold L1, warm L2 NVMe recovery!
            with KVCacheClient(
                l1_max_bytes=8 * 1024 * 1024,
                l2_dir=l2_dir,
                l2_engine_type=1,
                lib_path=lib_path,
            ) as restarted:
                for i, k in enumerate(keys):
                    got, tier = restarted.get(k)
                    self.assertEqual(got, payloads[i])
                    self.assertEqual(tier, 2)  # Hit recovered L2 NVMe

                # Miss check
                missing = restarted.compute_prefix_key("ns-py", "llama3-8b", "bf16-tp2", [9999])
                got, tier = restarted.get(missing)
                self.assertIsNone(got)
                self.assertEqual(tier, 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
