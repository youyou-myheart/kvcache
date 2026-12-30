"""SGLang HiCache Storage Backend adapter backed by libkvcache.

Supports both byte-buffer RadixCache interfaces and direct zero-copy PyTorch
`Tensor.data_ptr()` paged KV pool Gather/Scatter + P/D Disaggregation Push.
"""
from __future__ import annotations

from typing import Any, List, Optional
from kvcache_py import AsyncLoadHandle, KVCacheClient


class SGLangHiCacheBackend:
    """Drop-in HiCacheStorage interface for SGLang radix prefix caching & P/D disaggregation."""

    def __init__(
        self,
        client: KVCacheClient,
        namespace_id: str = "sglang",
        model_id: str = "default",
        kv_layout_sig: str = "bf16-tp1",
    ):
        self.client = client
        self.namespace_id = namespace_id
        self.model_id = model_id
        self.kv_layout_sig = kv_layout_sig

    def _to_key(self, radix_hash_str: str) -> bytes:
        tokens = [ord(c) for c in radix_hash_str]
        return self.client.compute_prefix_key(
            self.namespace_id, self.model_id, self.kv_layout_sig, tokens
        )

    def exists(self, key_str: str) -> bool:
        return self.client.match_prefix([self._to_key(key_str)]) == 1

    def batch_exists(self, key_strs: List[str]) -> int:
        keys = [self._to_key(s) for s in key_strs]
        return self.client.match_prefix(keys)

    def get(self, key_str: str) -> Optional[bytes]:
        buf, _tier = self.client.get_buffer(self._to_key(key_str))
        if buf is None:
            return None
        try:
            return bytes(buf.as_memoryview())
        finally:
            buf.release()

    def batch_get(self, key_strs: List[str]) -> List[Optional[bytes]]:
        return [self.get(s) for s in key_strs]

    def set(self, key_str: str, payload: bytes) -> bool:
        with self.client.alloc_buffer(len(payload)) as zbuf:
            zbuf.as_memoryview()[:] = payload
            self.client.put_buffer(self._to_key(key_str), zbuf)
        return True

    def batch_set(self, key_strs: List[str], payloads: List[bytes]) -> int:
        count = 0
        for k, p in zip(key_strs, payloads):
            if self.set(k, p):
                count += 1
        return count

    # --- Zero-Copy Tensor data_ptr() Radix Page Pool Gather/Scatter & P/D Push ---
    def set_from_paged_tensors(
        self,
        key_strs: List[str],
        k_pool: Any,
        block_ids: List[int],
        page_stride_bytes: int,
        page_copy_bytes: int = 0,
        v_pool: Any = None,
    ) -> int:
        keys = [self._to_key(s) for s in key_strs]
        self.client.save_paged_tensors(
            keys,
            k_pool,
            block_ids,
            page_stride_bytes=page_stride_bytes,
            page_copy_bytes=page_copy_bytes,
            v_tensor_or_ptr=v_pool,
        )
        return len(keys)

    def get_into_paged_tensors(
        self,
        key_strs: List[str],
        k_pool: Any,
        block_ids: List[int],
        page_stride_bytes: int,
        page_copy_bytes: int = 0,
        v_pool: Any = None,
    ) -> int:
        keys = [self._to_key(s) for s in key_strs]
        return self.client.load_paged_tensors(
            keys,
            k_pool,
            block_ids,
            page_stride_bytes=page_stride_bytes,
            page_copy_bytes=page_copy_bytes,
            v_tensor_or_ptr=v_pool,
        )

    def start_load_into_paged_tensors_async(
        self,
        key_strs: List[str],
        k_pool: Any,
        block_ids: List[int],
        page_stride_bytes: int,
        page_copy_bytes: int = 0,
        v_pool: Any = None,
    ) -> AsyncLoadHandle:
        """Dispatches non-blocking C++ background fetch + scatter for layer-wise compute overlap."""
        keys = [self._to_key(s) for s in key_strs]
        return self.client.load_paged_tensors_async(
            keys,
            k_pool,
            block_ids,
            page_stride_bytes=page_stride_bytes,
            page_copy_bytes=page_copy_bytes,
            v_tensor_or_ptr=v_pool,
        )

    def push_paged_to_decode_peer(
        self,
        decode_endpoint: str,
        key_strs: List[str],
        k_pool: Any,
        block_ids: List[int],
        page_stride_bytes: int,
        page_copy_bytes: int = 0,
        v_pool: Any = None,
    ) -> int:
        keys = [self._to_key(s) for s in key_strs]
        self.client.push_paged_tensors(
            decode_endpoint,
            keys,
            k_pool,
            block_ids,
            page_stride_bytes=page_stride_bytes,
            page_copy_bytes=page_copy_bytes,
            v_tensor_or_ptr=v_pool,
        )
        return len(keys)
