"""Lightweight Python ctypes wrapper over libkvcache_c for inference engines."""

import ctypes
import platform
from pathlib import Path
from typing import List, Optional, Tuple


class KVCacheConfig(ctypes.Structure):
    _fields_ = [
        ("l1_max_bytes", ctypes.c_size_t),
        ("l1_num_shards", ctypes.c_size_t),
        ("l2_dir_path", ctypes.c_char_p),
        ("l2_engine_type", ctypes.c_int),
        ("l2_max_bytes", ctypes.c_size_t),
        ("l2_segment_bytes", ctypes.c_size_t),
        ("write_policy", ctypes.c_int),
        ("l3_fstore_sim_dir", ctypes.c_char_p),
        ("l3_s3_sim_dir", ctypes.c_char_p),
    ]


class KVCacheStats(ctypes.Structure):
    _fields_ = [
        ("l1_hits", ctypes.c_uint64),
        ("l2_hits", ctypes.c_uint64),
        ("l3_hits", ctypes.c_uint64),
        ("misses", ctypes.c_uint64),
        ("l1_used_bytes", ctypes.c_uint64),
        ("l2_used_bytes", ctypes.c_uint64),
        ("write_dropped", ctypes.c_uint64),
        ("crc_mismatches", ctypes.c_uint64),
    ]


def _default_lib_path() -> Path:
    ext = "dylib" if platform.system() == "Darwin" else "so"
    return Path(__file__).resolve().parents[2] / "build" / f"libkvcache_c.{ext}"


class KVCacheClient:
    def __init__(
        self,
        l1_max_bytes: int = 256 * 1024 * 1024,
        l2_dir: Optional[str] = None,
        l2_engine_type: int = 1,
        l3_fstore_sim_dir: Optional[str] = None,
        l3_s3_sim_dir: Optional[str] = None,
        lib_path: Optional[Path] = None,
    ):
        self._lib = ctypes.CDLL(str(lib_path or _default_lib_path()))
        self._cfg = KVCacheConfig()
        self._lib.kvcache_c_default_config(ctypes.byref(self._cfg))
        self._cfg.l1_max_bytes = l1_max_bytes
        self._keepalive: List[bytes] = []
        if l2_dir:
            b = l2_dir.encode()
            self._keepalive.append(b)
            self._cfg.l2_dir_path = b
            self._cfg.l2_engine_type = l2_engine_type
        if l3_fstore_sim_dir:
            b = l3_fstore_sim_dir.encode()
            self._keepalive.append(b)
            self._cfg.l3_fstore_sim_dir = b
        if l3_s3_sim_dir:
            b = l3_s3_sim_dir.encode()
            self._keepalive.append(b)
            self._cfg.l3_s3_sim_dir = b

        self._handle = ctypes.c_void_p()
        rc = self._lib.kvcache_c_create(ctypes.byref(self._cfg), ctypes.byref(self._handle))
        if rc != 0:
            raise RuntimeError(f"kvcache_c_create failed with code {rc}")

    def close(self) -> None:
        if getattr(self, "_handle", None):
            self._lib.kvcache_c_destroy(self._handle)
            self._handle = None

    def __enter__(self) -> "KVCacheClient":
        return self

    def __exit__(self, *args) -> None:
        self.close()

    def compute_prefix_key(
        self,
        namespace_id: str,
        model_id: str,
        kv_layout_sig: str,
        tokens: List[int],
        parent_key: Optional[bytes] = None,
        layer_group_id: int = 0xFFFF,
    ) -> bytes:
        arr = (ctypes.c_int32 * len(tokens))(*tokens)
        out = (ctypes.c_uint8 * 32)()
        parent_ptr = (ctypes.c_uint8 * 32).from_buffer_copy(parent_key) if parent_key else None
        self._lib.kvcache_c_compute_prefix_key(
            namespace_id.encode(),
            model_id.encode(),
            kv_layout_sig.encode(),
            ctypes.c_uint16(layer_group_id),
            parent_ptr,
            arr,
            len(tokens),
            out,
        )
        return bytes(out)

    def put(self, key: bytes, data: bytes) -> None:
        k = (ctypes.c_uint8 * 32).from_buffer_copy(key)
        rc = self._lib.kvcache_c_put(self._handle, k, data, len(data))
        if rc != 0:
            raise RuntimeError(f"kvcache_c_put failed with code {rc}")

    def get(self, key: bytes, buf_size: int = 4 * 1024 * 1024) -> Tuple[Optional[bytes], int]:
        k = (ctypes.c_uint8 * 32).from_buffer_copy(key)
        buf = ctypes.create_string_buffer(buf_size)
        length = ctypes.c_size_t(buf_size)
        tier = ctypes.c_int(0)
        rc = self._lib.kvcache_c_get(
            self._handle, k, buf, ctypes.byref(length), ctypes.byref(tier)
        )
        if rc == 1:
            return None, 0
        if rc != 0:
            raise RuntimeError(f"kvcache_c_get failed with code {rc}")
        return buf.raw[: length.value], tier.value

    def flush(self, timeout_ms: int = 5000) -> None:
        self._lib.kvcache_c_flush(self._handle, timeout_ms)

    def stats(self) -> KVCacheStats:
        st = KVCacheStats()
        self._lib.kvcache_c_get_stats(self._handle, ctypes.byref(st))
        return st
