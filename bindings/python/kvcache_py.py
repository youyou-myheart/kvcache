"""Python zero-copy ctypes wrapper over libkvcache_c for inference engines."""
from __future__ import annotations

import ctypes
import platform
from pathlib import Path
from typing import Any, List, Optional, Tuple


def resolve_raw_data_ptr(obj: Any) -> Tuple[int, Any]:
    """Resolves a raw C/GPU memory pointer from torch.Tensor, numpy.ndarray,
    ZeroCopyBuffer, ctypes buffer, bytearray/memoryview, or int address.
    Returns (address_int, keepalive_owner).
    """
    if obj is None:
        return 0, None
    if isinstance(obj, int):
        return obj, None
    if hasattr(obj, "data_ptr"):
        dp = obj.data_ptr
        addr = dp() if callable(dp) else int(dp)
        return int(addr), obj
    if hasattr(obj, "ctypes") and hasattr(obj.ctypes, "data"):
        return int(obj.ctypes.data), obj
    if isinstance(obj, (bytearray, memoryview)):
        mv = memoryview(obj).cast("B")
        c_arr = (ctypes.c_uint8 * len(mv)).from_buffer(mv)
        return ctypes.addressof(c_arr), (obj, mv, c_arr)
    if isinstance(obj, ctypes.Array) or isinstance(obj, ctypes._SimpleCData):
        return ctypes.addressof(obj), obj
    raise TypeError(f"Unsupported tensor/buffer pointer object: {type(obj)!r}")


class KVCacheConfig(ctypes.Structure):
    _fields_ = [
        ("l1_max_bytes", ctypes.c_size_t),
        ("l1_num_shards", ctypes.c_size_t),
        ("l1_shm_name", ctypes.c_char_p),
        ("l2_dir_path", ctypes.c_char_p),
        ("l2_engine_type", ctypes.c_int),
        ("l2_max_bytes", ctypes.c_size_t),
        ("l2_segment_bytes", ctypes.c_size_t),
        ("write_policy", ctypes.c_int),
        ("compression_type", ctypes.c_int),
        ("l3_fstore_sim_dir", ctypes.c_char_p),
        ("l3_s3_sim_dir", ctypes.c_char_p),
        ("l3_s3_endpoint", ctypes.c_char_p),
        ("l3_s3_bucket", ctypes.c_char_p),
        ("node_id", ctypes.c_char_p),
        ("master_endpoint", ctypes.c_char_p),
        ("p2p_bind_host", ctypes.c_char_p),
        ("p2p_bind_port", ctypes.c_uint16),
        ("cluster_lease_ttl_ms", ctypes.c_uint32),
    ]


class KVCacheStats(ctypes.Structure):
    _fields_ = [
        ("l1_hits", ctypes.c_uint64),
        ("shm_hits", ctypes.c_uint64),
        ("peer_p2p_hits", ctypes.c_uint64),
        ("l2_hits", ctypes.c_uint64),
        ("l3_hits", ctypes.c_uint64),
        ("misses", ctypes.c_uint64),
        ("l1_used_bytes", ctypes.c_uint64),
        ("l2_used_bytes", ctypes.c_uint64),
        ("write_dropped", ctypes.c_uint64),
        ("crc_mismatches", ctypes.c_uint64),
        ("compressed_bytes_saved", ctypes.c_uint64),
    ]


def _default_lib_path() -> Path:
    ext = "dylib" if platform.system() == "Darwin" else "so"
    return Path(__file__).resolve().parents[2] / "build" / f"libkvcache_c.{ext}"


class ZeroCopyBuffer:
    """RAII wrapper pinning an L1 aligned slab buffer for zero-copy memoryview / torch.frombuffer."""

    def __init__(self, lib: ctypes.CDLL, handle: ctypes.c_void_p):
        self._lib = lib
        self._handle = handle
        self._ptr = lib.kvcache_c_buffer_data(handle)
        self._size = lib.kvcache_c_buffer_size(handle)

    @property
    def data_ptr(self) -> int:
        return int(self._ptr)

    @property
    def size(self) -> int:
        return int(self._size)

    def as_memoryview(self) -> memoryview:
        arr_type = ctypes.c_uint8 * self._size
        return memoryview(arr_type.from_address(self._ptr)).cast("B")

    def release(self) -> None:
        if getattr(self, "_handle", None):
            self._lib.kvcache_c_release_buffer(self._handle)
            self._handle = None

    def __enter__(self) -> "ZeroCopyBuffer":
        return self

    def __exit__(self, *args) -> None:
        self.release()

    def __del__(self) -> None:
        self.release()


class AsyncLoadHandle:
    """Non-blocking C++ background load future for layer-pipelined KV prefetch & paged scatter."""

    def __init__(
        self,
        lib: ctypes.CDLL,
        req_handle: ctypes.c_void_p,
        num_blocks: int,
        keepalive: Any = None,
    ):
        self._lib = lib
        self._req = req_handle
        self._num_blocks = num_blocks
        self._keepalive = keepalive

    def is_ready(self) -> bool:
        if not getattr(self, "_req", None):
            return True
        return bool(self._lib.kvcache_c_async_is_ready(self._req))

    def wait(self, timeout_ms: int = 0) -> int:
        if not getattr(self, "_req", None):
            return 0
        hits = ctypes.c_size_t(0)
        rc = self._lib.kvcache_c_async_wait(self._req, ctypes.c_uint32(timeout_ms), ctypes.byref(hits))
        if rc == 7:
            raise TimeoutError(f"kvcache_c_async_wait timed out after {timeout_ms} ms")
        if rc != 0:
            raise RuntimeError(f"kvcache_c_async_wait failed with code {rc}")
        return int(hits.value)

    def take_buffers(self, timeout_ms: int = 0) -> List[ZeroCopyBuffer]:
        hits = self.wait(timeout_ms=timeout_ms)
        out: List[ZeroCopyBuffer] = []
        if not getattr(self, "_req", None):
            return out
        for i in range(hits):
            buf_h = ctypes.c_void_p()
            tier = ctypes.c_int(0)
            rc = self._lib.kvcache_c_async_take_buffer(
                self._req, ctypes.c_size_t(i), ctypes.byref(buf_h), ctypes.byref(tier)
            )
            if rc != 0 or not buf_h.value:
                break
            out.append(ZeroCopyBuffer(self._lib, buf_h))
        return out

    def release(self) -> None:
        if getattr(self, "_req", None):
            self._lib.kvcache_c_async_destroy(self._req)
            self._req = None
            self._keepalive = None

    def __enter__(self) -> "AsyncLoadHandle":
        return self

    def __exit__(self, *args) -> None:
        self.release()

    def __del__(self) -> None:
        self.release()


class KVCacheClient:
    def __init__(
        self,
        l1_max_bytes: int = 256 * 1024 * 1024,
        l1_shm_name: Optional[str] = None,
        l2_dir: Optional[str] = None,
        l2_engine_type: int = 1,
        write_policy: int = 0,
        compression_type: int = 0,
        l3_fstore_sim_dir: Optional[str] = None,
        l3_s3_sim_dir: Optional[str] = None,
        l3_s3_endpoint: Optional[str] = None,
        l3_s3_bucket: Optional[str] = None,
        node_id: Optional[str] = None,
        master_endpoint: Optional[str] = None,
        p2p_bind_host: Optional[str] = None,
        p2p_bind_port: int = 0,
        cluster_lease_ttl_ms: int = 15000,
        dsl: Optional[str] = None,
        use_env: bool = False,
        lib_path: Optional[Path] = None,
    ):
        self._lib = ctypes.CDLL(str(lib_path or _default_lib_path()))
        self._lib.kvcache_c_buffer_data.argtypes = [ctypes.c_void_p]
        self._lib.kvcache_c_buffer_data.restype = ctypes.c_void_p
        self._lib.kvcache_c_buffer_size.argtypes = [ctypes.c_void_p]
        self._lib.kvcache_c_buffer_size.restype = ctypes.c_size_t
        self._lib.kvcache_c_release_buffer.argtypes = [ctypes.c_void_p]
        self._lib.kvcache_c_alloc_buffer.argtypes = [
            ctypes.c_void_p, ctypes.c_size_t, ctypes.POINTER(ctypes.c_void_p)
        ]
        self._lib.kvcache_c_put_buffer.argtypes = [
            ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint8), ctypes.c_void_p
        ]
        self._lib.kvcache_c_get_buffer.argtypes = [
            ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint8),
            ctypes.POINTER(ctypes.c_void_p), ctypes.POINTER(ctypes.c_int)
        ]
        self._lib.kvcache_c_export_prometheus.argtypes = [
            ctypes.c_void_p, ctypes.c_char_p, ctypes.c_size_t
        ]
        self._lib.kvcache_c_export_prometheus.restype = ctypes.c_size_t
        self._lib.kvcache_c_open.argtypes = [
            ctypes.c_char_p, ctypes.POINTER(ctypes.c_void_p)
        ]
        self._lib.kvcache_c_put_str.argtypes = [
            ctypes.c_void_p, ctypes.c_char_p, ctypes.c_void_p, ctypes.c_size_t
        ]
        self._lib.kvcache_c_get_str.argtypes = [
            ctypes.c_void_p, ctypes.c_char_p, ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_size_t), ctypes.POINTER(ctypes.c_int)
        ]
        self._lib.kvcache_c_p2p_endpoint.argtypes = [
            ctypes.c_void_p, ctypes.c_char_p, ctypes.c_size_t
        ]
        self._lib.kvcache_c_p2p_endpoint.restype = ctypes.c_size_t
        self._lib.kvcache_c_push_to_peer.argtypes = [
            ctypes.c_void_p, ctypes.c_char_p, ctypes.POINTER(ctypes.c_uint8),
            ctypes.c_void_p, ctypes.c_size_t
        ]
        self._lib.kvcache_c_push_str_to_peer.argtypes = [
            ctypes.c_void_p, ctypes.c_char_p, ctypes.c_char_p,
            ctypes.c_void_p, ctypes.c_size_t
        ]
        self._lib.kvcache_c_prepare_receive_target.argtypes = [
            ctypes.c_void_p, ctypes.c_size_t, ctypes.c_char_p,
            ctypes.c_size_t, ctypes.POINTER(ctypes.c_uint64)
        ]
        self._lib.kvcache_c_release_receive_target.argtypes = [
            ctypes.c_void_p, ctypes.c_uint64
        ]
        self._lib.kvcache_c_write_peer_target.argtypes = [
            ctypes.c_void_p, ctypes.c_char_p, ctypes.c_size_t,
            ctypes.c_void_p, ctypes.c_size_t, ctypes.POINTER(ctypes.c_uint8)
        ]
        self._lib.kvcache_c_save_paged_tensors.argtypes = [
            ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint8), ctypes.c_size_t,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.POINTER(ctypes.c_int32),
            ctypes.c_size_t, ctypes.c_size_t
        ]
        self._lib.kvcache_c_load_paged_tensors.argtypes = [
            ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint8), ctypes.c_size_t,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.POINTER(ctypes.c_int32),
            ctypes.c_size_t, ctypes.c_size_t, ctypes.POINTER(ctypes.c_size_t)
        ]
        self._lib.kvcache_c_push_paged_tensors.argtypes = [
            ctypes.c_void_p, ctypes.c_char_p, ctypes.POINTER(ctypes.c_uint8),
            ctypes.c_size_t, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_int32), ctypes.c_size_t, ctypes.c_size_t
        ]
        self._lib.kvcache_c_put_prefix_segment.argtypes = [
            ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint8), ctypes.c_size_t,
            ctypes.c_void_p, ctypes.c_size_t
        ]
        self._lib.kvcache_c_get_prefix_segment.argtypes = [
            ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint8), ctypes.c_size_t,
            ctypes.c_void_p, ctypes.c_size_t, ctypes.POINTER(ctypes.c_size_t)
        ]
        self._lib.kvcache_c_compute_chunk_key.argtypes = [
            ctypes.c_char_p, ctypes.c_char_p, ctypes.c_char_p,
            ctypes.c_uint16, ctypes.POINTER(ctypes.c_int32), ctypes.c_size_t,
            ctypes.POINTER(ctypes.c_uint8)
        ]
        self._lib.kvcache_c_rope_shift_f32.argtypes = [
            ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32,
            ctypes.c_int64, ctypes.c_int64, ctypes.c_float, ctypes.c_int
        ]
        self._lib.kvcache_c_batch_get_buffers_async.argtypes = [
            ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint8), ctypes.c_size_t,
            ctypes.POINTER(ctypes.c_void_p)
        ]
        self._lib.kvcache_c_load_paged_tensors_async.argtypes = [
            ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint8), ctypes.c_size_t,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.POINTER(ctypes.c_int32),
            ctypes.c_size_t, ctypes.c_size_t, ctypes.POINTER(ctypes.c_void_p)
        ]
        self._lib.kvcache_c_async_is_ready.argtypes = [ctypes.c_void_p]
        self._lib.kvcache_c_async_is_ready.restype = ctypes.c_int
        self._lib.kvcache_c_async_wait.argtypes = [
            ctypes.c_void_p, ctypes.c_uint32, ctypes.POINTER(ctypes.c_size_t)
        ]
        self._lib.kvcache_c_async_take_buffer.argtypes = [
            ctypes.c_void_p, ctypes.c_size_t, ctypes.POINTER(ctypes.c_void_p),
            ctypes.POINTER(ctypes.c_int)
        ]
        self._lib.kvcache_c_async_destroy.argtypes = [ctypes.c_void_p]

        self._handle = ctypes.c_void_p()
        if dsl is not None or use_env:
            dsl_bytes = dsl.encode() if dsl else None
            rc = self._lib.kvcache_c_open(dsl_bytes, ctypes.byref(self._handle))
            if rc != 0:
                raise RuntimeError(f"kvcache_c_open failed with code {rc}")
            return

        self._cfg = KVCacheConfig()
        self._lib.kvcache_c_default_config(ctypes.byref(self._cfg))
        self._cfg.l1_max_bytes = l1_max_bytes
        self._cfg.write_policy = write_policy
        self._cfg.compression_type = compression_type
        self._keepalive: List[bytes] = []

        def _pin_str(s: Optional[str]) -> Optional[bytes]:
            if not s:
                return None
            b = s.encode()
            self._keepalive.append(b)
            return b

        self._cfg.l1_shm_name = _pin_str(l1_shm_name)
        if l2_dir:
            self._cfg.l2_dir_path = _pin_str(l2_dir)
            self._cfg.l2_engine_type = l2_engine_type
        self._cfg.l3_fstore_sim_dir = _pin_str(l3_fstore_sim_dir)
        self._cfg.l3_s3_sim_dir = _pin_str(l3_s3_sim_dir)
        self._cfg.l3_s3_endpoint = _pin_str(l3_s3_endpoint)
        self._cfg.l3_s3_bucket = _pin_str(l3_s3_bucket)
        self._cfg.node_id = _pin_str(node_id)
        self._cfg.master_endpoint = _pin_str(master_endpoint)
        self._cfg.p2p_bind_host = _pin_str(p2p_bind_host)
        self._cfg.p2p_bind_port = p2p_bind_port
        self._cfg.cluster_lease_ttl_ms = cluster_lease_ttl_ms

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

    def alloc_buffer(self, num_bytes: int) -> ZeroCopyBuffer:
        buf_h = ctypes.c_void_p()
        rc = self._lib.kvcache_c_alloc_buffer(self._handle, num_bytes, ctypes.byref(buf_h))
        if rc != 0:
            raise RuntimeError(f"kvcache_c_alloc_buffer failed with code {rc}")
        return ZeroCopyBuffer(self._lib, buf_h)

    def put_buffer(self, key: bytes, buf: ZeroCopyBuffer) -> None:
        k = (ctypes.c_uint8 * 32).from_buffer_copy(key)
        rc = self._lib.kvcache_c_put_buffer(self._handle, k, buf._handle)
        if rc != 0:
            raise RuntimeError(f"kvcache_c_put_buffer failed with code {rc}")

    def get_buffer(self, key: bytes) -> Tuple[Optional[ZeroCopyBuffer], int]:
        k = (ctypes.c_uint8 * 32).from_buffer_copy(key)
        buf_h = ctypes.c_void_p()
        tier = ctypes.c_int(0)
        rc = self._lib.kvcache_c_get_buffer(
            self._handle, k, ctypes.byref(buf_h), ctypes.byref(tier)
        )
        if rc == 1:
            return None, 0
        if rc != 0:
            raise RuntimeError(f"kvcache_c_get_buffer failed with code {rc}")
        return ZeroCopyBuffer(self._lib, buf_h), tier.value

    def match_prefix(self, keys: List[bytes]) -> int:
        if not keys:
            return 0
        packed = b"".join(keys)
        arr = (ctypes.c_uint8 * len(packed)).from_buffer_copy(packed)
        matched = ctypes.c_size_t(0)
        rc = self._lib.kvcache_c_match_prefix(
            self._handle, arr, len(keys), ctypes.byref(matched)
        )
        if rc != 0:
            raise RuntimeError(f"kvcache_c_match_prefix failed with code {rc}")
        return int(matched.value)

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

    def export_prometheus(self) -> str:
        buf = ctypes.create_string_buffer(16384)
        n = self._lib.kvcache_c_export_prometheus(self._handle, buf, 16384)
        return buf.raw[:n].decode("utf-8")

    def put_str(self, key: str, data: bytes) -> None:
        rc = self._lib.kvcache_c_put_str(self._handle, key.encode(), data, len(data))
        if rc != 0:
            raise RuntimeError(f"kvcache_c_put_str failed with code {rc}")

    def get_str(self, key: str, buf_size: int = 4 * 1024 * 1024) -> Tuple[Optional[bytes], int]:
        buf = ctypes.create_string_buffer(buf_size)
        length = ctypes.c_size_t(buf_size)
        tier = ctypes.c_int(0)
        rc = self._lib.kvcache_c_get_str(
            self._handle, key.encode(), buf, ctypes.byref(length), ctypes.byref(tier)
        )
        if rc == 1:
            return None, 0
        if rc != 0:
            raise RuntimeError(f"kvcache_c_get_str failed with code {rc}")
        return buf.raw[: length.value], tier.value

    def __setitem__(self, key: str, data: bytes) -> None:
        self.put_str(key, data)

    def __getitem__(self, key: str) -> bytes:
        val, _ = self.get_str(key)
        if val is None:
            raise KeyError(key)
        return val

    def p2p_endpoint(self) -> str:
        buf = ctypes.create_string_buffer(256)
        n = self._lib.kvcache_c_p2p_endpoint(self._handle, buf, 256)
        return buf.raw[:n].decode("utf-8")

    def push_to_peer(self, peer_endpoint: str, key: bytes, data: bytes) -> None:
        k = (ctypes.c_uint8 * 32).from_buffer_copy(key)
        rc = self._lib.kvcache_c_push_to_peer(
            self._handle, peer_endpoint.encode(), k, data, len(data)
        )
        if rc != 0:
            raise RuntimeError(f"kvcache_c_push_to_peer failed with code {rc}")

    def push_str_to_peer(self, peer_endpoint: str, key_str: str, data: bytes) -> None:
        rc = self._lib.kvcache_c_push_str_to_peer(
            self._handle, peer_endpoint.encode(), key_str.encode(), data, len(data)
        )
        if rc != 0:
            raise RuntimeError(f"kvcache_c_push_str_to_peer failed with code {rc}")

    def prepare_receive_target(self, capacity_bytes: int) -> Tuple[str, int]:
        wire_buf = ctypes.create_string_buffer(512)
        tid = ctypes.c_uint64(0)
        rc = self._lib.kvcache_c_prepare_receive_target(
            self._handle, capacity_bytes, wire_buf, 512, ctypes.byref(tid)
        )
        if rc != 0:
            raise RuntimeError(f"kvcache_c_prepare_receive_target failed with code {rc}")
        return wire_buf.value.decode("utf-8"), int(tid.value)

    def release_receive_target(self, target_id: int) -> None:
        rc = self._lib.kvcache_c_release_receive_target(self._handle, ctypes.c_uint64(target_id))
        if rc != 0:
            raise RuntimeError(f"kvcache_c_release_receive_target failed with code {rc}")

    def write_peer_target(
        self,
        target_wire_token: str,
        remote_offset: int,
        src_data_or_ptr: Any,
        length: Optional[int] = None,
        commit_key: Optional[bytes] = None,
    ) -> None:
        ck_ptr = (ctypes.c_uint8 * 32).from_buffer_copy(commit_key) if commit_key else None
        if isinstance(src_data_or_ptr, bytes):
            nbytes = len(src_data_or_ptr) if length is None else length
            src_arg: Any = src_data_or_ptr
            keep = None
        else:
            addr, keep = resolve_raw_data_ptr(src_data_or_ptr)
            if length is None:
                raise ValueError("length is required when passing raw tensor/buffer pointer")
            nbytes = length
            src_arg = ctypes.c_void_p(addr)
        _ = keep
        rc = self._lib.kvcache_c_write_peer_target(
            self._handle, target_wire_token.encode(), remote_offset, src_arg, nbytes, ck_ptr
        )
        if rc != 0:
            raise RuntimeError(f"kvcache_c_write_peer_target failed with code {rc}")

    def save_paged_tensors(
        self,
        keys: List[bytes],
        k_tensor_or_ptr: Any,
        block_ids: List[int],
        page_stride_bytes: int,
        page_copy_bytes: int = 0,
        v_tensor_or_ptr: Any = None,
    ) -> None:
        if not keys:
            return
        if len(keys) != len(block_ids):
            raise ValueError("keys and block_ids must have identical length")
        copy_bytes = page_copy_bytes if page_copy_bytes > 0 else page_stride_bytes
        packed = b"".join(keys)
        k_arr = (ctypes.c_uint8 * len(packed)).from_buffer_copy(packed)
        b_arr = (ctypes.c_int32 * len(block_ids))(*block_ids)
        k_ptr, k_keep = resolve_raw_data_ptr(k_tensor_or_ptr)
        v_ptr, v_keep = resolve_raw_data_ptr(v_tensor_or_ptr)
        _ = (k_keep, v_keep)
        rc = self._lib.kvcache_c_save_paged_tensors(
            self._handle,
            k_arr,
            len(keys),
            ctypes.c_void_p(k_ptr),
            ctypes.c_void_p(v_ptr) if v_ptr else None,
            b_arr,
            page_stride_bytes,
            copy_bytes,
        )
        if rc != 0:
            raise RuntimeError(f"kvcache_c_save_paged_tensors failed with code {rc}")

    def load_paged_tensors(
        self,
        keys: List[bytes],
        k_tensor_or_ptr: Any,
        block_ids: List[int],
        page_stride_bytes: int,
        page_copy_bytes: int = 0,
        v_tensor_or_ptr: Any = None,
    ) -> int:
        if not keys:
            return 0
        if len(keys) != len(block_ids):
            raise ValueError("keys and block_ids must have identical length")
        copy_bytes = page_copy_bytes if page_copy_bytes > 0 else page_stride_bytes
        packed = b"".join(keys)
        k_arr = (ctypes.c_uint8 * len(packed)).from_buffer_copy(packed)
        b_arr = (ctypes.c_int32 * len(block_ids))(*block_ids)
        k_ptr, k_keep = resolve_raw_data_ptr(k_tensor_or_ptr)
        v_ptr, v_keep = resolve_raw_data_ptr(v_tensor_or_ptr)
        _ = (k_keep, v_keep)
        loaded = ctypes.c_size_t(0)
        rc = self._lib.kvcache_c_load_paged_tensors(
            self._handle,
            k_arr,
            len(keys),
            ctypes.c_void_p(k_ptr),
            ctypes.c_void_p(v_ptr) if v_ptr else None,
            b_arr,
            page_stride_bytes,
            copy_bytes,
            ctypes.byref(loaded),
        )
        if rc != 0:
            raise RuntimeError(f"kvcache_c_load_paged_tensors failed with code {rc}")
        return int(loaded.value)

    def push_paged_tensors(
        self,
        peer_endpoint: str,
        keys: List[bytes],
        k_tensor_or_ptr: Any,
        block_ids: List[int],
        page_stride_bytes: int,
        page_copy_bytes: int = 0,
        v_tensor_or_ptr: Any = None,
    ) -> None:
        if not keys:
            return
        if len(keys) != len(block_ids):
            raise ValueError("keys and block_ids must have identical length")
        copy_bytes = page_copy_bytes if page_copy_bytes > 0 else page_stride_bytes
        packed = b"".join(keys)
        k_arr = (ctypes.c_uint8 * len(packed)).from_buffer_copy(packed)
        b_arr = (ctypes.c_int32 * len(block_ids))(*block_ids)
        k_ptr, k_keep = resolve_raw_data_ptr(k_tensor_or_ptr)
        v_ptr, v_keep = resolve_raw_data_ptr(v_tensor_or_ptr)
        _ = (k_keep, v_keep)
        rc = self._lib.kvcache_c_push_paged_tensors(
            self._handle,
            peer_endpoint.encode(),
            k_arr,
            len(keys),
            ctypes.c_void_p(k_ptr),
            ctypes.c_void_p(v_ptr) if v_ptr else None,
            b_arr,
            page_stride_bytes,
            copy_bytes,
        )
        if rc != 0:
            raise RuntimeError(f"kvcache_c_push_paged_tensors failed with code {rc}")

    def put_prefix_segment(self, keys: List[bytes], equal_blocks: List[bytes]) -> None:
        if not keys:
            return
        if len(keys) != len(equal_blocks):
            raise ValueError("keys and equal_blocks length mismatch")
        blk_len = len(equal_blocks[0])
        if any(len(b) != blk_len for b in equal_blocks):
            raise ValueError("put_prefix_segment requires equal-length block payloads")
        packed_k = b"".join(keys)
        packed_v = b"".join(equal_blocks)
        k_arr = (ctypes.c_uint8 * len(packed_k)).from_buffer_copy(packed_k)
        rc = self._lib.kvcache_c_put_prefix_segment(
            self._handle, k_arr, len(keys), packed_v, blk_len
        )
        if rc != 0:
            raise RuntimeError(f"kvcache_c_put_prefix_segment failed with code {rc}")

    def get_prefix_segment(self, keys: List[bytes], per_block_bytes: int) -> List[bytes]:
        if not keys:
            return []
        packed_k = b"".join(keys)
        k_arr = (ctypes.c_uint8 * len(packed_k)).from_buffer_copy(packed_k)
        out_buf = ctypes.create_string_buffer(len(keys) * per_block_bytes)
        hits = ctypes.c_size_t(0)
        rc = self._lib.kvcache_c_get_prefix_segment(
            self._handle, k_arr, len(keys), out_buf, per_block_bytes, ctypes.byref(hits)
        )
        if rc != 0:
            raise RuntimeError(f"kvcache_c_get_prefix_segment failed with code {rc}")
        raw = out_buf.raw
        return [raw[i * per_block_bytes : (i + 1) * per_block_bytes] for i in range(hits.value)]

    def compute_chunk_key(
        self,
        namespace_id: str,
        model_id: str,
        kv_layout_sig: str,
        tokens: List[int],
        layer_group_id: int = 0xFFFF,
    ) -> bytes:
        arr = (ctypes.c_int32 * len(tokens))(*tokens)
        out = (ctypes.c_uint8 * 32)()
        self._lib.kvcache_c_compute_chunk_key(
            namespace_id.encode(),
            model_id.encode(),
            kv_layout_sig.encode(),
            ctypes.c_uint16(layer_group_id),
            arr,
            len(tokens),
            out,
        )
        return bytes(out)

    def rope_shift_f32(
        self,
        key_tensor_or_ptr: Any,
        num_tokens: int,
        num_kv_heads: int,
        head_dim: int,
        cached_start_pos: int,
        target_start_pos: int,
        rope_theta: float = 10000.0,
        neox_half_split_style: bool = True,
    ) -> None:
        ptr, keep = resolve_raw_data_ptr(key_tensor_or_ptr)
        _ = keep
        rc = self._lib.kvcache_c_rope_shift_f32(
            ctypes.c_void_p(ptr),
            ctypes.c_uint32(num_tokens),
            ctypes.c_uint32(num_kv_heads),
            ctypes.c_uint32(head_dim),
            ctypes.c_int64(cached_start_pos),
            ctypes.c_int64(target_start_pos),
            ctypes.c_float(rope_theta),
            1 if neox_half_split_style else 0,
        )
        if rc != 0:
            raise RuntimeError(f"kvcache_c_rope_shift_f32 failed with code {rc}")

    def batch_get_buffers_async(self, keys: List[bytes]) -> AsyncLoadHandle:
        packed = b"".join(keys)
        k_arr = (ctypes.c_uint8 * len(packed)).from_buffer_copy(packed) if keys else None
        req_h = ctypes.c_void_p()
        rc = self._lib.kvcache_c_batch_get_buffers_async(
            self._handle, k_arr, len(keys), ctypes.byref(req_h)
        )
        if rc != 0:
            raise RuntimeError(f"kvcache_c_batch_get_buffers_async failed with code {rc}")
        return AsyncLoadHandle(self._lib, req_h, len(keys), keepalive=(self, k_arr))

    def load_paged_tensors_async(
        self,
        keys: List[bytes],
        k_tensor_or_ptr: Any,
        block_ids: List[int],
        page_stride_bytes: int,
        page_copy_bytes: int = 0,
        v_tensor_or_ptr: Any = None,
    ) -> AsyncLoadHandle:
        if len(keys) != len(block_ids):
            raise ValueError("keys and block_ids must have identical length")
        copy_bytes = page_copy_bytes if page_copy_bytes > 0 else page_stride_bytes
        packed = b"".join(keys)
        k_arr = (ctypes.c_uint8 * len(packed)).from_buffer_copy(packed) if keys else None
        b_arr = (ctypes.c_int32 * len(block_ids))(*block_ids) if block_ids else None
        k_ptr, k_keep = resolve_raw_data_ptr(k_tensor_or_ptr) if keys else (0, None)
        v_ptr, v_keep = resolve_raw_data_ptr(v_tensor_or_ptr) if (keys and v_tensor_or_ptr is not None) else (0, None)
        req_h = ctypes.c_void_p()
        rc = self._lib.kvcache_c_load_paged_tensors_async(
            self._handle,
            k_arr,
            len(keys),
            ctypes.c_void_p(k_ptr) if k_ptr else None,
            ctypes.c_void_p(v_ptr) if v_ptr else None,
            b_arr,
            page_stride_bytes,
            copy_bytes,
            ctypes.byref(req_h),
        )
        if rc != 0:
            raise RuntimeError(f"kvcache_c_load_paged_tensors_async failed with code {rc}")
        return AsyncLoadHandle(
            self._lib, req_h, len(keys), keepalive=(self, k_arr, b_arr, k_keep, v_keep)
        )


def open_client(dsl: Optional[str] = None, lib_path: Optional[Path] = None) -> KVCacheClient:
    """Turnkey 1-line opener: open_client('memory=auto:20%;disks=/tmp/nvme') or open_client() from env."""
    return KVCacheClient(dsl=dsl, use_env=(dsl is None), lib_path=lib_path)
