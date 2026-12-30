"""vLLM V1 KVConnector adapter backed by libkvcache (L1 DRAM + L2 NVMe + L3 FStore/S3 + RDMA/P2P).

Supports:
  1. Hierarchical Prefix Cache Pooling (zero-copy `torch.Tensor.data_ptr()` paged Gather/Scatter)
  2. True Non-Blocking C++ Layer-by-Layer Async Prefetching (`start_load_kv` / `start_load_kv_to_paged_tensors`)
  3. Position-Independent RAG Chunk Reuse + RoPE Position Delta Re-Encoding (CacheBlend-style)
  4. Prefill-Decode (P/D) Disaggregation Direct Layer Push & Pre-Registered One-Sided Target Streaming
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple
from kvcache_py import AsyncLoadHandle, KVCacheClient, ZeroCopyBuffer


class VllmKVCacheConnector:
    def __init__(
        self,
        client: KVCacheClient,
        namespace_id: str,
        model_id: str,
        kv_layout_sig: str,
        block_size: int = 16,
    ):
        self.client = client
        self.namespace_id = namespace_id
        self.model_id = model_id
        self.kv_layout_sig = kv_layout_sig
        self.block_size = block_size
        self._pending_buffer_loads: Dict[Tuple[str, int], AsyncLoadHandle] = {}
        self._pending_paged_loads: Dict[Tuple[str, int], AsyncLoadHandle] = {}

    def _build_block_keys(self, token_ids: List[int], layer_group_id: int = 0xFFFF) -> List[bytes]:
        num_full_blocks = len(token_ids) // self.block_size
        keys: List[bytes] = []
        parent: Optional[bytes] = None
        for b in range(num_full_blocks):
            chunk = token_ids[b * self.block_size : (b + 1) * self.block_size]
            k = self.client.compute_prefix_key(
                self.namespace_id,
                self.model_id,
                self.kv_layout_sig,
                chunk,
                parent_key=parent,
                layer_group_id=layer_group_id,
            )
            keys.append(k)
            parent = k
        return keys

    def get_num_new_matched_tokens(
        self, token_ids: List[int], num_computed_tokens: int = 0, layer_group_id: int = 0xFFFF
    ) -> int:
        keys = self._build_block_keys(token_ids, layer_group_id=layer_group_id)
        matched_blocks = self.client.match_prefix(keys)
        matched_tokens = matched_blocks * self.block_size
        return max(0, matched_tokens - num_computed_tokens)

    def start_load_kv(
        self, request_id: str, token_ids: List[int], layer_group_id: int = 0xFFFF
    ) -> int:
        """Schedules non-blocking C++ background tier fetch for `layer_group_id` immediately."""
        keys = self._build_block_keys(token_ids, layer_group_id=layer_group_id)
        matched = self.client.match_prefix(keys)
        prev = self._pending_buffer_loads.pop((request_id, layer_group_id), None)
        if prev is not None:
            prev.release()
        if matched > 0:
            self._pending_buffer_loads[(request_id, layer_group_id)] = (
                self.client.batch_get_buffers_async(keys[:matched])
            )
        return matched

    def is_layer_load_ready(self, request_id: str, layer_group_id: int = 0xFFFF) -> bool:
        h = self._pending_buffer_loads.get((request_id, layer_group_id)) or self._pending_paged_loads.get(
            (request_id, layer_group_id)
        )
        return True if h is None else h.is_ready()

    def wait_for_layer_load(
        self, request_id: str, layer_group_id: int = 0xFFFF, timeout_ms: int = 0
    ) -> List[ZeroCopyBuffer]:
        handle = self._pending_buffer_loads.pop((request_id, layer_group_id), None)
        if handle is None:
            return []
        try:
            return handle.take_buffers(timeout_ms=timeout_ms)
        finally:
            handle.release()

    def start_load_kv_to_paged_tensors(
        self,
        request_id: str,
        token_ids: List[int],
        k_cache: Any,
        block_ids: List[int],
        page_stride_bytes: int,
        page_copy_bytes: int = 0,
        v_cache: Any = None,
        layer_group_id: int = 0xFFFF,
    ) -> int:
        """Layer-pipelined async DMA fetch -> PagedAttention pool scatter (overlaps Layer L compute with Layer L+1 load)."""
        keys = self._build_block_keys(token_ids, layer_group_id=layer_group_id)
        n = min(len(keys), len(block_ids))
        prev = self._pending_paged_loads.pop((request_id, layer_group_id), None)
        if prev is not None:
            prev.release()
        if n == 0:
            return 0
        self._pending_paged_loads[(request_id, layer_group_id)] = (
            self.client.load_paged_tensors_async(
                keys[:n],
                k_cache,
                block_ids[:n],
                page_stride_bytes=page_stride_bytes,
                page_copy_bytes=page_copy_bytes,
                v_tensor_or_ptr=v_cache,
            )
        )
        return n

    def wait_for_paged_layer_load(
        self, request_id: str, layer_group_id: int = 0xFFFF, timeout_ms: int = 0
    ) -> int:
        handle = self._pending_paged_loads.pop((request_id, layer_group_id), None)
        if handle is None:
            return 0
        try:
            return handle.wait(timeout_ms=timeout_ms)
        finally:
            handle.release()

    def save_kv_layer(
        self,
        token_ids: List[int],
        block_payloads: List[bytes],
        layer_group_id: int = 0xFFFF,
    ) -> int:
        keys = self._build_block_keys(token_ids, layer_group_id=layer_group_id)
        saved = 0
        for k, payload in zip(keys, block_payloads):
            with self.client.alloc_buffer(len(payload)) as zbuf:
                zbuf.as_memoryview()[:] = payload
                self.client.put_buffer(k, zbuf)
                saved += 1
        return saved

    # --- Position-Independent RAG Chunk Cache + RoPE Delta Shift (CacheBlend-style) ---
    def save_rag_chunk(
        self, chunk_tokens: List[int], payload: bytes, layer_group_id: int = 0xFFFF
    ) -> bytes:
        ckey = self.client.compute_chunk_key(
            self.namespace_id,
            self.model_id,
            self.kv_layout_sig,
            chunk_tokens,
            layer_group_id=layer_group_id,
        )
        self.client.put(ckey, payload)
        return ckey

    def load_rag_chunk(
        self, chunk_tokens: List[int], layer_group_id: int = 0xFFFF
    ) -> Optional[bytes]:
        ckey = self.client.compute_chunk_key(
            self.namespace_id,
            self.model_id,
            self.kv_layout_sig,
            chunk_tokens,
            layer_group_id=layer_group_id,
        )
        data, _tier = self.client.get(ckey)
        return data

    # --- Direct PyTorch Tensor data_ptr() PagedAttention Gather / Scatter ---
    def save_kv_layer_from_paged_tensors(
        self,
        token_ids: List[int],
        k_cache: Any,
        block_ids: List[int],
        page_stride_bytes: int,
        page_copy_bytes: int = 0,
        v_cache: Any = None,
        layer_group_id: int = 0xFFFF,
    ) -> int:
        keys = self._build_block_keys(token_ids, layer_group_id=layer_group_id)
        n = min(len(keys), len(block_ids))
        if n == 0:
            return 0
        self.client.save_paged_tensors(
            keys[:n],
            k_cache,
            block_ids[:n],
            page_stride_bytes=page_stride_bytes,
            page_copy_bytes=page_copy_bytes,
            v_tensor_or_ptr=v_cache,
        )
        return n

    def load_kv_layer_to_paged_tensors(
        self,
        token_ids: List[int],
        k_cache: Any,
        block_ids: List[int],
        page_stride_bytes: int,
        page_copy_bytes: int = 0,
        v_cache: Any = None,
        layer_group_id: int = 0xFFFF,
    ) -> int:
        keys = self._build_block_keys(token_ids, layer_group_id=layer_group_id)
        n = min(len(keys), len(block_ids))
        if n == 0:
            return 0
        return self.client.load_paged_tensors(
            keys[:n],
            k_cache,
            block_ids[:n],
            page_stride_bytes=page_stride_bytes,
            page_copy_bytes=page_copy_bytes,
            v_tensor_or_ptr=v_cache,
        )

    # --- Prefill-Decode (P/D) Disaggregation Direct Layer Push ---
    def disagg_push_kv_layer_from_paged_tensors(
        self,
        decode_endpoint: str,
        token_ids: List[int],
        k_cache: Any,
        block_ids: List[int],
        page_stride_bytes: int,
        page_copy_bytes: int = 0,
        v_cache: Any = None,
        layer_group_id: int = 0xFFFF,
    ) -> int:
        keys = self._build_block_keys(token_ids, layer_group_id=layer_group_id)
        n = min(len(keys), len(block_ids))
        if n == 0:
            return 0
        self.client.push_paged_tensors(
            decode_endpoint,
            keys[:n],
            k_cache,
            block_ids[:n],
            page_stride_bytes=page_stride_bytes,
            page_copy_bytes=page_copy_bytes,
            v_tensor_or_ptr=v_cache,
        )
        return n

    def wait_for_save(self, timeout_ms: int = 5000) -> None:
        self.client.flush(timeout_ms)
