"""Standalone `lore.core` tests: multi-dtype lossless codecs, Tree-DP, KVStore, and QCOL2."""

from __future__ import annotations

import os
import sys
import tempfile

import numpy as np
import pytest
import torch

from lore.core import kv_branch_store, kv_codec, kv_columnar, kv_store
from lore.core.types import KVArenaLite, lore_env


def _bit_equal(a: torch.Tensor, b: torch.Tensor) -> bool:
    if a.dtype != b.dtype or a.shape != b.shape:
        return False
    return torch.equal(
        kv_codec.view_as_uint8(torch, a),
        kv_codec.view_as_uint8(torch, b),
    )


def test_quail_is_hard_blocked():
    with pytest.raises(ModuleNotFoundError):
        import quail  # noqa: F401
    assert sys.modules["quail"] is None


def test_lore_env_dual_compatibility(monkeypatch):
    monkeypatch.delenv("LORE_KV_STORE", raising=False)
    monkeypatch.delenv("QUAIL_KV_STORE", raising=False)
    assert lore_env("QUAIL_KV_STORE") is None

    monkeypatch.setenv("QUAIL_KV_STORE", "/legacy/path")
    assert lore_env("LORE_KV_STORE") == "/legacy/path"
    assert kv_store.store_dir() == "/legacy/path"

    monkeypatch.setenv("LORE_KV_STORE", "/canonical/lore/path")
    assert lore_env("QUAIL_KV_STORE") == "/canonical/lore/path"
    assert kv_store.store_dir() == "/canonical/lore/path"


def test_exhaustive_bijection_all_16bit_8bit_and_fp32_transforms():
    all_u16 = torch.arange(0, 65536, dtype=torch.int32).to(torch.uint16).view(torch.int16)

    # 1. BF16 E8_ROT16
    bf16_all = all_u16.view(torch.bfloat16).view(64, 1024)
    c, r, dt, tf = kv_codec.split_bitplanes(
        torch, bf16_all, kv_codec.DTypeId.BF16, kv_codec.TransformId.E8_ROT16
    )
    rec_bf16 = kv_codec.recombine_bitplanes(torch, c, r, dt, tf, bf16_all.shape)
    assert _bit_equal(bf16_all, rec_bf16)

    # 2. FP16 E5_HI16 and E5_PACK8
    fp16_all = all_u16.view(torch.float16).view(64, 1024)
    for tf_fp16 in (kv_codec.TransformId.E5_HI16, kv_codec.TransformId.E5_PACK8):
        c, r, dt, tf = kv_codec.split_bitplanes(
            torch, fp16_all, kv_codec.DTypeId.FP16, tf_fp16
        )
        rec_fp16 = kv_codec.recombine_bitplanes(torch, c, r, dt, tf, fp16_all.shape)
        assert _bit_equal(fp16_all, rec_fp16)

    # 3. FP8_E4M3 E4X2_PAIR across all 65,536 byte pairs
    fp8_pairs = all_u16.view(torch.uint8).view(torch.float8_e4m3fn).view(128, 1024)
    c, r, dt, tf = kv_codec.split_bitplanes(
        torch, fp8_pairs, kv_codec.DTypeId.FP8_E4M3, kv_codec.TransformId.E4X2_PAIR
    )
    rec_fp8 = kv_codec.recombine_bitplanes(torch, c, r, dt, tf, fp8_pairs.shape)
    assert _bit_equal(fp8_pairs, rec_fp8)

    # 4. INT8 ZIGZAG8
    i8_all = torch.arange(-128, 128, dtype=torch.int16).to(torch.int8)
    c, r, dt, tf = kv_codec.split_bitplanes(
        torch, i8_all, kv_codec.DTypeId.INT8, kv_codec.TransformId.ZIGZAG8
    )
    rec_i8 = kv_codec.recombine_bitplanes(torch, c, r, dt, tf, i8_all.shape)
    assert _bit_equal(i8_all, rec_i8)

    # 5. FP32 E8_ROT32 including NaNs, +/-Inf, -0.0, subnormals
    rng = np.random.RandomState(11)
    rand_u32 = rng.randint(0, 1 << 31, size=8192, dtype=np.int64).astype(np.uint32)
    special_u32 = np.array(
        [0x00000000, 0x80000000, 0x00000001, 0x807FFFFF, 0x7F800000, 0xFF800000, 0x7FC00001],
        dtype=np.uint32,
    )
    u32_arr = np.concatenate([special_u32, rand_u32])
    fp32_t = torch.from_numpy(u32_arr.view(np.int32)).view(torch.float32)
    c, r, dt, tf = kv_codec.split_bitplanes(
        torch, fp32_t, kv_codec.DTypeId.FP32, kv_codec.TransformId.E8_ROT32
    )
    rec_fp32 = kv_codec.recombine_bitplanes(torch, c, r, dt, tf, fp32_t.shape)
    assert _bit_equal(fp32_t, rec_fp32)


def test_qkv3_dump_restore_and_qcol2_columnar_conversion(monkeypatch):
    torch.manual_seed(19)
    layers, heads, dim = 4, 2, 16
    docs = [
        ([101 + i for i in range(48)], (torch.randn(layers, 2, 48, heads, dim) * 0.2).to(torch.bfloat16)),
        ([201 + i for i in range(64)], (torch.randn(layers, 2, 64, heads, dim) * 0.2).to(torch.bfloat16)),
        ([301 + i for i in range(32)], (torch.randn(layers, 2, 32, heads, dim) * 0.2).to(torch.bfloat16)),
    ]

    with tempfile.TemporaryDirectory() as td:
        qkv_dir = os.path.join(td, "qkv_store")
        qcol_dir = os.path.join(td, "qcol2_store")
        os.makedirs(qkv_dir, exist_ok=True)

        # 1. Dump bf16e8 QKV3 files and verify bit-exact decode
        for tok_ids, kv in docs:
            fname, nbytes = kv_store.dump_kv_tensor(
                torch,
                kv,
                tok_ids,
                dump_to=qkv_dir,
                model="toy-qwen",
                codec_name="bf16e8",
                async_write=False,
            )
            full_path = os.path.join(qkv_dir, fname)
            assert nbytes > 0 and os.path.isfile(full_path)
            raw_blob = open(full_path, "rb").read()
            decoded = kv_store.decode_qkv_file_bytes(torch, raw_blob, device="cpu")
            assert _bit_equal(kv, decoded)

        # 2. Also dump raw bf16 .qkv files and convert to CLORE QCOL2 columnar store
        raw_dir = os.path.join(td, "raw_qkv")
        os.makedirs(raw_dir, exist_ok=True)
        for tok_ids, kv in docs:
            kv_store.dump_kv_tensor(
                torch,
                kv,
                tok_ids,
                dump_to=raw_dir,
                model="toy-qwen",
                codec_name="bf16",
                async_write=False,
            )
        manifest = kv_columnar.convert_qkv_dir_to_columnar(
            torch, raw_dir, qcol_dir, codec="bf16", model="toy-qwen", rg_tokens=64
        )
        assert os.path.isfile(os.path.join(qcol_dir, "manifest.json"))
        assert manifest["format"] == "QCOL2"

        col_idx = kv_columnar.open_columnar_index(qcol_dir)
        assert col_idx is not None
        assert col_idx.layers == layers
        assert len(col_idx.keys) == 3
        for tok_ids, kv in docs:
            khex = kv_store.key_of(tok_ids, kv_store.salted_model_id("toy-qwen", torch.bfloat16))
            assert col_idx.has_key(khex)
            restored_qcol = col_idx.read_single_doc_kv(torch, khex, device="cpu")
            assert _bit_equal(kv, restored_qcol)

        # 3. Verify Tree-DP Lagrangian solver in kv_branch_store
        parent = [None, 0, 0]
        gains = [0.02, 0.08, 0.06]
        byte_costs = [4096, 2048, 2048]
        lambdas, order, bundles = kv_branch_store.solve_tree_lagrangian(parent, gains, byte_costs)
        assert len(lambdas) == 3 and len(order) == 3 and any(0 in b.node_ids for b in bundles)

        # 4. Verify KVArenaLite standalone page allocator
        arena = KVArenaLite(layers=layers, num_pages=16, page_tokens=16, num_kv_heads=heads, head_dim=dim)
        pages = arena.alloc_pages(arena.page_cost(48))
        assert len(pages) == 3 and arena.free_pages == 13
        rows = arena.rows_for_pages(pages, 48)
        assert rows.shape == (48,)
        arena.free(pages)
        assert arena.free_pages == 16
