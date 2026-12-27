"""Tests for `lore.sglang.LOREHiCacheStorage` V1 and V2 interfaces."""

from __future__ import annotations

import tempfile
from types import SimpleNamespace

import torch

from lore.sglang import LOREHiCacheStorage, build_sglang_hicache_args


def test_sglang_hicache_v1_and_v2_bit_exact_roundtrip():
    torch.manual_seed(77)
    with tempfile.TemporaryDirectory() as td:
        storage = LOREHiCacheStorage({"store_dir": td, "codec": "bf16e8"})

        # Simulate SGLang KV pages of shape [2, page_size=64, heads=4, dim=64] in bf16
        pages = [
            (torch.randn(2, 64, 4, 64) * 0.15).to(torch.bfloat16)
            for _ in range(3)
        ]
        keys = ["block_hash_0", "block_hash_1", "block_hash_2"]

        assert storage.batch_exists(keys) == 0
        assert storage.batch_set(keys[:2], values=pages[:2]) is True

        # Prefix hit count stops at index 2 because block_hash_2 is absent
        assert storage.batch_exists(keys) == 2
        assert storage.batch_exists_v2(keys) == [True, True, False]

        # Retrieve into pre-allocated target host buffers (zero-copy target fill)
        dst0 = torch.empty_like(pages[0])
        got0 = storage.get(keys[0], target_location=dst0)
        assert got0 is dst0
        assert torch.equal(dst0.view(torch.int16), pages[0].view(torch.int16))

        # Test V2 transfer descriptors + registered HostKVCache pool
        host_pool = SimpleNamespace(
            kv_buffer=torch.zeros((2, 4, 64, 4, 64), dtype=torch.bfloat16)
        )
        host_pool.kv_buffer[:, 2].copy_(pages[2])
        storage.register_mem_pool_host(host_pool)

        v2_set_res = storage.batch_set_v2([{"key": keys[2], "target_location": 2}])
        assert v2_set_res == [True]
        assert storage.batch_exists(keys) == 3

        host_pool.kv_buffer[:, 3].zero_()
        v2_get_res = storage.batch_get_v2([{"key": keys[2], "target_location": 3}])
        assert v2_get_res == [True]
        assert torch.equal(
            host_pool.kv_buffer[:, 3].view(torch.int16),
            pages[2].view(torch.int16),
        )

        st = storage.stats()
        assert st["sets"] == 3 and st["hits"] == 2
        assert st["raw_bytes_saved"] > 0  # Lossless bf16e8 saved bytes over raw bf16!

        cli_args = build_sglang_hicache_args(td, codec="bf16e8")
        assert "--hicache-storage-backend" in cli_args and "dynamic" in cli_args
