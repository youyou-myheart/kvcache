"""vLLM V1 KVConnector adapter backed by libkvcache (L1 DRAM + L2 NVMe + L3 FStore/S3 + RDMA/P2P).

Supports both:
  1. Hierarchical Prefix Cache Pooling (zero-copy `torch.Tensor.data_ptr()` paged Gather/Scatter)
  2. Prefill-Decode (P/D) Disaggregation Direct Layer Push & Pre-Registered One-Sided Target Streaming
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple
from kvcache_py import KVCacheClient, ZeroCopyBuffer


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
        self._loaded_buffers: Dict[Tuple[str, int], List[ZeroCopyBuffer]] = {}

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
        keys = self._build_block_keys(token_ids, layer_group_id=layer_group_id)
        loaded: List[ZeroCopyBuffer] = []
        for k in keys:
            buf, _tier = self.client.get_buffer(k)
            if buf is None:
                break
            loaded.append(buf)
        self._loaded_buffers[(request_id, layer_group_id)] = loaded
        return len(loaded)

    def wait_for_layer_load(
        self, request_id: str, layer_group_id: int = 0xFFFF
    ) -> List[ZeroCopyBuffer]:
        return self._loaded_buffers.pop((request_id, layer_group_id), [])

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
