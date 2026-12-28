"""SGLang HiCache Storage Backend adapter backed by libkvcache."""

from typing import List, Optional
from kvcache_py import KVCacheClient


class SGLangHiCacheBackend:
    """Drop-in HiCacheStorage interface for SGLang radix prefix caching."""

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
