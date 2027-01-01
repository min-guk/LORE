"""Unified CLI & Hardware Calibration Harness for the 4-Benchmark Multimodal LORE Suite.

Actions:
  - `calibrate`: 2-minute GPU + modality encoder (`e_img`, `e_aud`, `a1`, `a2`, `decode_us`)
                 and storage read-rate calibration for `Qwen/Qwen2.5-Omni-7B` (or any model).
  - `materialize`: offline lossless `.qkv` (`bf16z`) & `.lmc` KV store materialization across
                   SemBench (all 5 scenarios), UDA-Bench (6 domains), or Stretto (3 domains).
  - `run`: execute SemBench (55/55 queries), UDA-Bench, or Stretto under
           `mock | recompute | lmcache | load_all | lore` and save JSON results.
"""

from __future__ import annotations

import argparse
import io
import json
import os
import shutil
import tempfile
import time
import wave
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from lore.runtime.multimodal import (
    LORESemanticRuntime,
    MediaItem,
    MockDeterministicBackend,
    MultimodalDocument,
    VLLMMultimodalBackend,
    drop_os_page_cache,
    qwen_omni_audio_tokens,
    qwen_omni_image_tokens,
)
# Executed by absolute path from the paper launcher, outside the LORE checkout.
if not __package__:
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from benchmarks.multimodal.sembench_all55 import (
    SemBenchLoader,
    execute_sembench_query,
    list_all_55_queries,
)
from benchmarks.multimodal.stretto_runner import StrettoLoader, execute_stretto_query
from benchmarks.multimodal.udabench_runner import DOMAINS as UDA_DOMAINS
from benchmarks.multimodal.udabench_runner import UDABenchLoader, execute_udabench_query


def _synthetic_png_bytes(width: int, height: int, seed: int = 0) -> bytes:
    arr = np.random.RandomState(seed).randint(0, 255, (height, width, 3), dtype=np.uint8)
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="PNG")
    return buf.getvalue()


def _synthetic_wav_bytes(duration_s: float, sr: int = 16000, seed: int = 0) -> bytes:
    n = int(duration_s * sr)
    freq = 440.0 + 19.0 * float(seed)
    t = np.linspace(0, freq * 2 * np.pi * duration_s, n)
    noise = np.random.RandomState(1000 + seed).randint(-250, 251, size=n)
    samples = np.clip((np.sin(t) * 12000 + noise), -32767, 32767).astype(np.int16)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(samples.tobytes())
    return buf.getvalue()


def _fit_nonneg_line(xs_1d: list[float], ys_1d: list[float], min_base: float) -> tuple[float, float]:
    """Fit `y ≈ base + slope * x` subject to `base >= min_base` and `slope >= 0`."""
    x_arr = np.asarray(xs_1d, dtype=np.float64)
    y_arr = np.asarray(ys_1d, dtype=np.float64)
    if len(x_arr) < 2 or float(np.ptp(x_arr)) <= 0.0:
        return max(min_base, float(np.mean(y_arr)) if len(y_arr) else min_base), 0.0
    mat = np.column_stack([np.ones_like(x_arr), x_arr])
    coeff, _, _, _ = np.linalg.lstsq(mat, y_arr, rcond=None)
    base, slope = float(coeff[0]), float(coeff[1])
    if slope < 0.0:
        return max(min_base, float(np.mean(y_arr))), 0.0
    if base < min_base:
        base = min_base
        denom = float(np.dot(x_arr, x_arr))
        slope = max(0.0, float(np.dot(x_arr, y_arr - base)) / denom) if denom > 0 else 0.0
    return base, slope


def _measure_tdec_us_on_qkv(calib_dir: str) -> float | None:
    """Measure H2D, codec-specific decode and Triton scatter in us/token."""
    try:
        import torch
        import triton
        from lore.core import kv_store
        from lore.vllm.connector import _vllm_bf16_scatter_kernel, _vllm_join_scatter_kernel

        if not torch.cuda.is_available():
            return None
        qkv_files = sorted(
            (
                os.path.join(calib_dir, e.name)
                for e in os.scandir(calib_dir)
                if e.name.endswith(".qkv") and e.is_file()
            ),
            key=lambda p: os.path.getsize(p),
            reverse=True,
        )
        if not qkv_files:
            return None
        biggest = qkv_files[0]
        raw = Path(biggest).read_bytes()
        magic, p_hdr, layers, heads, dim, cid, ext = kv_store.parse_header(raw[: kv_store.HEADER_BYTES])
        is_qkv3 = magic == kv_store.MAGIC3
        if p_hdr < 256 or (not is_qkv3 and cid != kv_store.CODECS["bf16"] and cid not in kv_store.GPU_ANS_CODECS):
            return None
        payload_bytes = raw[kv_store.HEADER_BYTES :]
        nbytes = len(payload_bytes)
        dev = torch.device("cuda:0")
        pinned = torch.empty(nbytes, dtype=torch.uint8, pin_memory=True)
        pinned.copy_(torch.frombuffer(bytearray(payload_bytes), dtype=torch.uint8))

        if is_qkv3:
            from lore.core import kv_codec

            qhdr = kv_codec.parse_qkv3_header(raw[: kv_store.HEADER_BYTES])
            qmeta = kv_codec.parse_qkv3_meta(payload_bytes[: qhdr.meta_bytes], qhdr)
            kv_groups = [
                grp
                for grp in qmeta.groups
                if grp.kind in (kv_codec.GroupKind.FULL_KV, kv_codec.GroupKind.SLIDING_KV)
            ]
            if not kv_groups:
                return None
            dt_torch = kv_codec.id_to_torch_dtype(torch, kv_groups[0].dtype_id)
            layers = max(1, int(qhdr.total_layers or sum(len(g.layer_indices) for g in kv_groups)))
            heads = int(kv_groups[0].heads)
            dim = int(kv_groups[0].dim)
        else:
            qhdr = None
            qmeta = None
            dt_torch = torch.bfloat16

        block_size = 16
        num_blocks = (p_hdr + block_size - 1) // block_size + 2
        fake_layers = [
            torch.empty((2, num_blocks, block_size, heads, dim), dtype=dt_torch, device=dev)
            for _ in range(layers)
        ]
        layer_ptrs = torch.tensor([int(t.data_ptr()) for t in fake_layers], dtype=torch.int64, device=dev)
        s_kv, s_blk, s_off, s_h = (
            int(fake_layers[0].stride(0)),
            int(fake_layers[0].stride(1)),
            int(fake_layers[0].stride(2)),
            int(fake_layers[0].stride(3)),
        )
        slots_gpu = torch.arange(p_hdr, dtype=torch.int64, device=dev)
        h_pad = triton.next_power_of_2(heads)
        d_pad = triton.next_power_of_2(dim)

        is_e8 = cid == kv_store.CODECS.get("bf16e8", -1)

        if is_qkv3:
            from lore.core import kv_codec

            def _one_restore() -> None:
                g = pinned.to(dev, non_blocking=True)
                _ = kv_codec.decode_qkv3_groups(torch, g, qhdr, qmeta=qmeta)
        elif cid == kv_store.CODECS["bf16"]:
            def _one_restore() -> None:
                g = pinned.to(dev, non_blocking=True)
                _vllm_bf16_scatter_kernel[(layers * 2, p_hdr)](
                    g.view(torch.int16), slots_gpu, layer_ptrs, p_hdr, 0,
                    s_kv, s_blk, s_off, s_h, heads, dim, BLOCK_SIZE=block_size,
                    H_PAD=h_pad, D_PAD=d_pad, num_warps=4,
                )
        else:
            # The prefetcher parses the piece table on the host before H2D.
            pcs = kv_store.piece_table(payload_bytes)

            def _one_restore() -> None:
                g = pinned.to(dev, non_blocking=True)
                lo, hi = kv_store.decode_planes(torch, g, ext, pcs)
                _vllm_join_scatter_kernel[(layers * 2, p_hdr)](
                    lo,
                    hi,
                    slots_gpu,
                    layer_ptrs,
                    p_hdr,
                    0,
                    s_kv,
                    s_blk,
                    s_off,
                    s_h,
                    heads,
                    dim,
                    BLOCK_SIZE=block_size,
                    H_PAD=h_pad,
                    D_PAD=d_pad,
                    E8=is_e8,
                    num_warps=4,
                )

        for _ in range(3):
            _one_restore()
        torch.cuda.synchronize(dev)

        ev0 = torch.cuda.Event(enable_timing=True)
        ev1 = torch.cuda.Event(enable_timing=True)
        iters = 10
        ev0.record()
        for _ in range(iters):
            _one_restore()
        ev1.record()
        torch.cuda.synchronize(dev)
        per_tok_us = (ev0.elapsed_time(ev1) * 1e3) / float(iters * p_hdr)
        del fake_layers, layer_ptrs, slots_gpu, pinned
        torch.cuda.empty_cache()
        return max(0.2, float(per_tok_us))
    except Exception:
        if os.environ.get("LORE_REQUIRE_MEASURED_RESTORE") == "1":
            raise
        return None


def _fit_prefill(xs_list, ys_list):
    xs = np.asarray(xs_list, dtype=np.float64)
    ys = np.asarray(ys_list, dtype=np.float64)
    coeff, _, _, _ = np.linalg.lstsq(xs, ys, rcond=None)
    if float(coeff[1]) < 1e-9:
        a2_ms = 1e-9
        d_toks = xs[:, 0]
        a1_ms = max(
            1e-4,
            float(np.dot(d_toks, ys - a2_ms * xs[:, 1])) / max(1.0, float(np.dot(d_toks, d_toks))),
        )
    elif float(coeff[0]) < 1e-4:
        a1_ms = 1e-4
        d_sqs = xs[:, 1]
        a2_ms = max(
            1e-9,
            float(np.dot(d_sqs, ys - a1_ms * xs[:, 0])) / max(1.0, float(np.dot(d_sqs, d_sqs))),
        )
    else:
        a1_ms = float(coeff[0])
        a2_ms = float(coeff[1])
    return a1_ms, a2_ms


def _long_text_prefill(backend, max_model_len):
    """Direct, single-request prefill timings across vLLM chunk boundaries."""
    from vllm import SamplingParams

    targets = [n for n in (512, 8192, 16384, 20480, 24576) if n < max_model_len]
    if len(targets) < 2:
        return []
    params = SamplingParams(temperature=0, max_tokens=1, detokenize=False)
    rng = np.random.default_rng(42)
    upper = min(32000, backend.tokenizer.vocab_size)
    samples = {n: [] for n in targets}
    for order in (targets, targets[::-1], targets):
        for n in order:
            # Distinct prefixes even when the backend cannot reset its APC.
            ids = rng.integers(0, upper, size=n).tolist()
            backend.reset_query_state()
            start = time.perf_counter()
            (out,) = backend.llm.generate([{"prompt_token_ids": ids}], params, use_tqdm=False)
            elapsed_ms = (time.perf_counter() - start) * 1e3
            if len(out.prompt_token_ids) != n or getattr(out, "num_cached_tokens", 0):
                raise RuntimeError("long prefill sample was truncated or reused a cached prefix")
            samples[n].append(elapsed_ms)
    return [
        {"tokens": n, "samples_ms": times, "median_ms": float(np.median(times)),
         "held_out": n == 20480}
        for n, times in samples.items()
    ]


def calibrate_multimodal_profile(
    model_name: str,
    output_env_json: str,
    batch_repeats: int = 12,
    *,
    gpu_memory_utilization: float = 0.88,
    max_model_len: int = 32768,
    quantization: str | None = None,
    enforce_eager: bool = False,
    benchmark_flash: bool = False,
    calibration_root: str | None = None,
) -> dict[str, Any]:
    """Empirically calibrate `(a1, a2, tdec_us, restore_ovh_us, img_*, aud_*)` via differential `recompute` vs `load_all`.

    Comparing `recompute` against `load_all` from `/dev/shm` (with exact prefetcher
    `wait_s` subtracted) on identical batches cancels all host-side tokenization,
    image/audio CPU decoding, IPC serialization, and 1-token suffix decode costs
    that are paid equally by both modes, isolating true GPU prefill and modality
    encoder savings as well as per-document connector restore overhead.
    """
    has_vision = any(
        tag in model_name.lower()
        for tag in ("omni", "-vl", "llava", "phi-4-multimodal", "gemma-3", "gemma-4")
    )
    has_audio = "omni" in model_name.lower() or "phi-4-multimodal" in model_name.lower()
    txt_batch = max(batch_repeats, 24)
    mm_batch = max(batch_repeats, 12)
    base_small_n = 16
    base_large_n = 128

    base_large_docs = [
        MultimodalDocument.from_text(
            f"cal_base_{i}",
            f"id={i:04d} short calibration record for marginal restore overhead",
        )
        for i in range(base_large_n)
    ]
    base_docs = base_large_docs[:txt_batch]
    base_small_docs = base_large_docs[:base_small_n]
    txt_targets = (256, 1024, 4096)
    txt_batches: list[list[MultimodalDocument]] = []
    for tok_target in txt_targets:
        body = ("word " * tok_target)[: tok_target * 5]
        txt_batches.append(
            [
                MultimodalDocument.from_text(f"cal_txt_{tok_target}_{i}", f"doc={i}: {body}")
                for i in range(txt_batch)
            ]
        )

    img_resolutions = ((448, 448), (896, 896), (1344, 1344))
    img_batches: list[list[MultimodalDocument]] = (
        [
            [
                MultimodalDocument.from_image(
                    f"cal_img_{w}_{i}",
                    raw_bytes=_synthetic_png_bytes(w, h, seed=100 * idx_res + i + 1),
                    caption=f"id={i}",
                )
                for i in range(mm_batch)
            ]
            for idx_res, (w, h) in enumerate(img_resolutions)
        ]
        if has_vision
        else []
    )

    aud_durations = (2.0, 6.0, 12.0)
    aud_batches: list[list[MultimodalDocument]] = (
        [
            [
                MultimodalDocument.from_audio(
                    f"cal_aud_{dur}_{i}",
                    raw_bytes=_synthetic_wav_bytes(dur, seed=200 * idx_dur + i + 1),
                    transcript=f"id={i}",
                )
                for i in range(mm_batch)
            ]
            for idx_dur, dur in enumerate(aud_durations)
        ]
        if has_audio
        else []
    )

    # Pre-warm CPU media decoding caches (`MediaItem._cache["pil"]` and
    # `MediaItem._cache["audio_16000"]`) across ALL calibration items upfront so
    # Phase 1 (`recompute`) and Phase 3 (`load_all`) compare pure GPU prefill +
    # ViT/Whisper encoder vs. GPU KV restoration without first-time CPU PNG/WAV
    # file decompression inflating `rec_img` / `rec_aud`.
    for _batch in img_batches:
        for _doc in _batch:
            for _it in _doc.items:
                if _it.modality == "image":
                    _it.load_pil_image()
    for _batch in aud_batches:
        for _doc in _batch:
            for _it in _doc.items:
                if _it.modality == "audio":
                    _it.load_audio_array()

    # Phase 1: Measure `recompute` wall-clock ms/doc across all calibration batches.
    be_rec = VLLMMultimodalBackend(
        model_name=model_name,
        mode="recompute",
        gpu_memory_utilization=gpu_memory_utilization,
        max_model_len=max_model_len,
        quantization=quantization,
        enforce_eager=enforce_eager,
        benchmark_flash=benchmark_flash,
    )
    patch_factor = be_rec.patch_factor
    be_rec.reset_query_state()
    be_rec.generate_batch(base_large_docs[:8], ["Reply OK."] * 8, max_tokens=1)
    for _b in img_batches:
        be_rec.reset_query_state()
        be_rec.generate_batch(_b[:2], ["Reply OK."] * 2, max_tokens=1)
    for _b in aud_batches:
        be_rec.reset_query_state()
        be_rec.generate_batch(_b[:2], ["Reply OK."] * 2, max_tokens=1)

    def _time_rec(docs: list[MultimodalDocument]) -> tuple[float, int]:
        be_rec.reset_query_state()
        t0 = time.perf_counter()
        be_rec.generate_batch(docs, ["Reply OK."] * len(docs), max_tokens=1)
        dt_ms = (time.perf_counter() - t0) * 1e3 / len(docs)
        est_tok, _ = docs[0].estimate_cost_profile(be_rec.count_text_tokens, patch_factor)
        return dt_ms, est_tok

    rec_base_ms, base_est_tok = _time_rec(base_docs)
    rec_small_ms, _ = _time_rec(base_small_docs)
    rec_large_ms, _ = _time_rec(base_large_docs)
    # Calibrate per-step autoregressive multi-token decode wave cost (`decode_step_ms`)
    be_rec.reset_query_state()
    _t_ar1 = time.perf_counter()
    be_rec.generate_batch(base_small_docs, ["Write a detailed 20-word response:"] * len(base_small_docs), max_tokens=1)
    _dt_ar1_ms = (time.perf_counter() - _t_ar1) * 1e3
    be_rec.reset_query_state()
    _t_ar17 = time.perf_counter()
    be_rec.generate_batch(base_small_docs, ["Write a detailed 20-word response:"] * len(base_small_docs), max_tokens=17)
    _dt_ar17_ms = (time.perf_counter() - _t_ar17) * 1e3
    decode_step_ms = round(max(2.0, min(25.0, (_dt_ar17_ms - _dt_ar1_ms) / 16.0)), 3)

    rec_txt = [_time_rec(b) for b in txt_batches]
    rec_img = [_time_rec(b) for b in img_batches]
    rec_aud = [_time_rec(b) for b in aud_batches]
    long_prefill = (
        _long_text_prefill(be_rec, max_model_len) if benchmark_flash and not has_vision else []
    )
    be_rec.close()

    # Phase 2: Materialize all calibration docs into fast `/dev/shm` tmpfs.
    shm_root = "/dev/shm" if os.path.isdir("/dev/shm") else "/tmp"
    calib_dir = tempfile.mkdtemp(prefix="lore_mm_calib_", dir=calibration_root or shm_root)
    prev_stats_env = os.environ.get("QUAIL_KV_STATS")
    prev_emu_env = os.environ.pop("QUAIL_KV_EMULATE_GBPS", None)
    prev_direct_env = os.environ.pop("QUAIL_KV_DIRECT", None)
    prev_ssd_env = os.environ.pop("QUAIL_KV_SSD_CACHE", None)
    os.environ["QUAIL_KV_STATS"] = os.path.join(calib_dir, "calib.kvstats.jsonl")

    try:
        all_docs: list[MultimodalDocument] = list(base_large_docs)
        for b in txt_batches:
            all_docs.extend(b)
        for b in img_batches:
            all_docs.extend(b)
        for b in aud_batches:
            all_docs.extend(b)

        calib_codec = os.environ.get("QUAIL_KV_CODEC", "bf16e8")
        be_mat = VLLMMultimodalBackend(
            model_name=model_name,
            mode="materialize",
            store_dir=calib_dir,
            gpu_memory_utilization=gpu_memory_utilization,
            max_model_len=max_model_len,
            quantization=quantization,
            enforce_eager=enforce_eager,
            benchmark_flash=benchmark_flash,
            extra_env={"QUAIL_KV_SKIP_LMCACHE": "1", "QUAIL_KV_CODEC": calib_codec},
        )
        be_mat.materialize_documents(all_docs, dump_lmcache_too=False)
        be_mat.close()

        tdec_us = _measure_tdec_us_on_qkv(calib_dir)
        if tdec_us is None and benchmark_flash:
            raise RuntimeError("No measured BF16 restore rate")
        if tdec_us is None:
            from lore.core import kv_store

            tdec_us = float(kv_store.decode_us())
        tdec_ms = tdec_us * 1e-3

        # Phase 3: Measure `load_all` from `/dev/shm` (subtracting exact I/O `wait_s`).
        be_load = VLLMMultimodalBackend(
            model_name=model_name,
            mode="load_all",
            store_dir=calib_dir,
            gpu_memory_utilization=gpu_memory_utilization,
            max_model_len=max_model_len,
            quantization=quantization,
            enforce_eager=enforce_eager,
            benchmark_flash=benchmark_flash,
            direct_io=False,
            extra_env={"QUAIL_KV_CODEC": calib_codec},
        )
        # Untimed warmup compiles `_vllm_join_scatter_kernel` and warms worker pools
        # and `_match_cache` so `load_small_ms` vs `load_large_ms` measures steady-state
        # GPU connector restore overhead rather than one-time cold matching/pool init.
        be_load.reset_query_state()
        be_load.generate_batch(base_large_docs, ["Reply OK."] * len(base_large_docs), max_tokens=1)
        for _b in img_batches:
            be_load.reset_query_state()
            be_load.generate_batch(_b[:2], ["Reply OK."] * 2, max_tokens=1)
        for _b in aud_batches:
            be_load.reset_query_state()
            be_load.generate_batch(_b[:2], ["Reply OK."] * 2, max_tokens=1)
        be_load.reset_query_state()

        def _time_load(docs: list[MultimodalDocument], fallback_tok: int) -> tuple[float, float]:
            t0 = time.perf_counter()
            be_load.generate_batch(docs, ["Reply OK."] * len(docs), max_tokens=1)
            wall_ms = (time.perf_counter() - t0) * 1e3 / len(docs)
            st = be_load.reset_query_state()
            if benchmark_flash and not st.get("loaded_tokens"):
                raise RuntimeError("Missing calibration KV loads")
            wait_ms = float(st.get("wait_s", 0.0)) * 1e3 / len(docs)
            n_loaded = max(1, int(st.get("loaded_documents", len(docs))))
            inc_tok = (
                float(st["loaded_tokens"]) / float(n_loaded)
                if int(st.get("loaded_tokens", 0)) > 0
                else float(max(16, fallback_tok - 16))
            )
            return max(0.1, wall_ms - wait_ms), inc_tok

        load_base_ms, inc_base_tok = _time_load(base_docs, base_est_tok)
        load_small_ms, _ = _time_load(base_small_docs, base_est_tok)
        load_large_ms, _ = _time_load(base_large_docs, base_est_tok)
        load_txt = [
            _time_load(b, rec_txt[idx][1]) for idx, b in enumerate(txt_batches)
        ]
        load_img = [
            _time_load(b, rec_img[idx][1]) for idx, b in enumerate(img_batches)
        ]
        load_aud = [
            _time_load(b, rec_aud[idx][1]) for idx, b in enumerate(aud_batches)
        ]
        be_load.close()
    finally:
        if prev_stats_env is None:
            os.environ.pop("QUAIL_KV_STATS", None)
        else:
            os.environ["QUAIL_KV_STATS"] = prev_stats_env
        if prev_emu_env is not None:
            os.environ["QUAIL_KV_EMULATE_GBPS"] = prev_emu_env
        if prev_direct_env is not None:
            os.environ["QUAIL_KV_DIRECT"] = prev_direct_env
        if prev_ssd_env is not None:
            os.environ["QUAIL_KV_SSD_CACHE"] = prev_ssd_env
        shutil.rmtree(calib_dir, ignore_errors=True)

    # 1. Fit pure GPU text prefill `(a1_ms, a2_ms)` from differential `(rec - load)`.
    shared_sys = max(0.0, float(base_est_tok) - inc_base_tok)
    p0 = shared_sys + inc_base_tok
    delta_0 = rec_base_ms - load_base_ms
    xs_list = []
    ys_list = []
    for idx in range(len(txt_batches)):
        rec_ms, _ = rec_txt[idx]
        load_ms, inc_k = load_txt[idx]
        pk = shared_sys + inc_k
        delta_k = rec_ms - load_ms
        d_tok = max(1.0, inc_k - inc_base_tok)
        d_sq = max(1.0, pk * pk - p0 * p0)
        gpu_prefill_diff = max(0.05, (delta_k - delta_0) + tdec_ms * d_tok)
        xs_list.append([d_tok, d_sq])
        ys_list.append(gpu_prefill_diff)

    if long_prefill:
        # A common short baseline removes launch and single-token decode cost.
        # Keep one unseen length to check extrapolation and the new fit.
        base = long_prefill[0]
        for point in long_prefill[1:]:
            if point["held_out"]:
                continue
            n, ref = point["tokens"], base["tokens"]
            xs_list.append([n - ref, n * n - ref * ref])
            ys_list.append(point["median_ms"] - base["median_ms"])
    a1_ms, a2_ms = _fit_prefill(xs_list, ys_list)

    # 2. Separate one-time wave startup (`QUAIL_KV_WAVE_SETUP_MS`) from true
    #    marginal per-document restore overhead (`QUAIL_KV_RESTORE_OVERHEAD_US`)
    #    via two-batch-size differential regression (N1=16 vs N2=128 at p0):
    #      W(N) = N * ((prefill_0_ms - tdec_ms * inc_base_tok) - (rec_ms(N) - load_ms(N)))
    #           = c_wave_ms + N * c_doc_ms
    prefill_0_ms = a1_ms * inc_base_tok + a2_ms * max(0.0, p0 * p0 - shared_sys * shared_sys)
    net_tok_gain_0_ms = prefill_0_ms - tdec_ms * inc_base_tok
    w_small_ms = float(base_small_n) * (net_tok_gain_0_ms - (rec_small_ms - load_small_ms))
    w_large_ms = float(base_large_n) * (net_tok_gain_0_ms - (rec_large_ms - load_large_ms))
    c_doc_ms = max(
        0.05,
        min(1.50, (w_large_ms - w_small_ms) / float(base_large_n - base_small_n)),
    )
    c_wave_ms = max(
        5.0,
        min(50.0, w_small_ms - float(base_small_n) * c_doc_ms),
    )
    restore_ovh_us = round(c_doc_ms * 1000.0, 1)
    wave_setup_ms = round(c_wave_ms, 2)
    c_ovh_ms = c_doc_ms + c_wave_ms / float(mm_batch)

    # 3. Fit vision encoder `(IMG_BASE_MS, IMG_TOK_MS)` against image span tokens `M_img`.
    img_base_ms, img_tok_ms = 0.0, 0.0
    if has_vision and img_batches:
        img_m_toks: list[float] = []
        img_enc_ms: list[float] = []
        for idx, (w, h) in enumerate(img_resolutions):
            m_tok = float(qwen_omni_image_tokens(w, h, factor=patch_factor))
            rec_ms, _ = rec_img[idx]
            load_ms, inc_mm = load_img[idx]
            p_mm = shared_sys + inc_mm
            delta_mm = rec_ms - load_ms
            total_saved_ms = delta_mm + c_ovh_ms + tdec_ms * inc_mm
            llm_prefill_ms = a1_ms * inc_mm + a2_ms * max(0.0, p_mm * p_mm - shared_sys * shared_sys)
            img_m_toks.append(m_tok)
            img_enc_ms.append(max(0.5, total_saved_ms - llm_prefill_ms))
        img_base_ms, img_tok_ms = _fit_nonneg_line(img_m_toks, img_enc_ms, min_base=0.5)

    # 4. Fit audio encoder `(AUD_BASE_MS, AUD_TOK_MS)` against audio span tokens `M_aud`.
    aud_base_ms, aud_tok_ms = 0.0, 0.0
    if has_audio and aud_batches:
        aud_m_toks: list[float] = []
        aud_enc_ms: list[float] = []
        for idx, dur in enumerate(aud_durations):
            m_tok = float(qwen_omni_audio_tokens(dur))
            rec_ms, _ = rec_aud[idx]
            load_ms, inc_mm = load_aud[idx]
            p_mm = shared_sys + inc_mm
            delta_mm = rec_ms - load_ms
            total_saved_ms = delta_mm + c_ovh_ms + tdec_ms * inc_mm
            llm_prefill_ms = a1_ms * inc_mm + a2_ms * max(0.0, p_mm * p_mm - shared_sys * shared_sys)
            aud_m_toks.append(m_tok)
            aud_enc_ms.append(max(0.3, total_saved_ms - llm_prefill_ms))
        aud_base_ms, aud_tok_ms = _fit_nonneg_line(aud_m_toks, aud_enc_ms, min_base=0.3)

    profile = {
        "model": model_name,
        "QUAIL_KV_A1_MS": round(a1_ms, 6),
        "QUAIL_KV_A2_MS": float(f"{a2_ms:.6e}"),
        "QUAIL_KV_TDEC_US": round(tdec_us, 4),
        "QUAIL_KV_RESTORE_OVERHEAD_US": restore_ovh_us,
        "QUAIL_KV_WAVE_SETUP_MS": wave_setup_ms,
        "QUAIL_KV_DECODE_STEP_MS": decode_step_ms,
        "QUAIL_KV_IMG_BASE_MS": round(img_base_ms, 4),
        "QUAIL_KV_IMG_TOK_MS": round(img_tok_ms, 6),
        "QUAIL_KV_AUD_BASE_MS": round(aud_base_ms, 4),
        "QUAIL_KV_AUD_TOK_MS": round(aud_tok_ms, 6),
    }
    if long_prefill:
        profile["long_prefill"] = {
            "points": long_prefill,
            "short_fit_ms": _fit_prefill(xs_list[:len(txt_batches)], ys_list[:len(txt_batches)]),
        }
    os.makedirs(os.path.dirname(os.path.abspath(output_env_json)), exist_ok=True)
    with open(output_env_json, "w") as f:
        json.dump(profile, f, indent=2)
    return profile


# ---------------------------------------------------------------------------
# Unified 8-step cumulative ablation ladder for Table 3 (all 4 benchmarks)
# ---------------------------------------------------------------------------

_MM_BASE_ENGINE_OFF: dict[str, str] = {
    "QUAIL_KV_PREFETCH": "1",
    "QUAIL_KV_FALLBACK": "0",
    "QUAIL_KV_ADAPTIVE": "0",
    "QUAIL_KV_POOL": "slots",
    "QUAIL_KV_SLOTS": "6",
    "QUAIL_KV_SLOT_GB": "4.0",
    "QUAIL_KV_RESTORE_STREAM": "0",
    "QUAIL_KV_RESTORE_PRIORITY": "0",
    "QUAIL_KV_SYNC_FREE": "0",
    "QUAIL_KV_FUSED_SCATTER": "0",
    "QUAIL_KV_UPLOAD_GB": "0",
    "QUAIL_KV_BATCH_RESTORE": "0",
    "QUAIL_KV_PASS_CAP": "0",
    "QUAIL_KV_COALESCE_TOKENS": "0",
    "QUAIL_KV_S3_SLABS": "0",
    "QUAIL_KV_S3_COALESCE": "0",
}

MULTIMODAL_ABLATION_STEPS: dict[str, dict[str, Any]] = {
    "recompute": {
        "mode": "recompute",
        "codec": None,
        "env": {"QUAIL_LORE_JOIN_FLIP": "0"},
        "use_mm_encoder_profile": False,
        "description": "Recompute-all baseline (vLLM APC only, no external store).",
    },
    "step0_loadall_bf16": {
        "mode": "load_all",
        "codec": "bf16",
        "env": {
            **_MM_BASE_ENGINE_OFF,
            "QUAIL_KV_CODEC": "bf16",
            "QUAIL_KV_PLAN": "all",
            "QUAIL_LORE_JOIN_FLIP": "0",
        },
        "use_mm_encoder_profile": False,
        "description": "Load-all raw bf16 with Stage 2 engine optimizations OFF.",
    },
    "step1_bf16z": {
        "mode": "load_all",
        "codec": "bf16z",
        "env": {
            **_MM_BASE_ENGINE_OFF,
            "QUAIL_KV_CODEC": "bf16z",
            "QUAIL_KV_PLAN": "all",
            "QUAIL_LORE_JOIN_FLIP": "0",
        },
        "use_mm_encoder_profile": False,
        "description": "+ Lossless bf16z byte-plane compression (1.44x BW amplification).",
    },
    "step2_plan_token": {
        "mode": "lore",
        "codec": "bf16z",
        "env": {
            **_MM_BASE_ENGINE_OFF,
            "QUAIL_KV_CODEC": "bf16z",
            "QUAIL_KV_PLAN": "calibrated",
            "QUAIL_KV_PLAN_SUFFIX": "0",
            "QUAIL_KV_IMG_BASE_MS": "0",
            "QUAIL_KV_IMG_TOK_MS": "0",
            "QUAIL_KV_AUD_BASE_MS": "0",
            "QUAIL_KV_AUD_TOK_MS": "0",
            "QUAIL_LORE_JOIN_FLIP": "0",
        },
        "use_mm_encoder_profile": False,
        "description": "+ Stage 1 batch cost plan (token-only, no suffix Q, no encoder term).",
    },
    "step3_plan_suffix": {
        "mode": "lore",
        "codec": "bf16z",
        "env": {
            **_MM_BASE_ENGINE_OFF,
            "QUAIL_KV_CODEC": "bf16z",
            "QUAIL_KV_PLAN": "calibrated",
            "QUAIL_KV_PLAN_SUFFIX": "1",
            "QUAIL_KV_SUFFIX_ROWS": "1",
            "QUAIL_KV_IMG_BASE_MS": "0",
            "QUAIL_KV_IMG_TOK_MS": "0",
            "QUAIL_KV_AUD_BASE_MS": "0",
            "QUAIL_KV_AUD_TOK_MS": "0",
            "QUAIL_LORE_JOIN_FLIP": "0",
        },
        "use_mm_encoder_profile": False,
        "description": "+ Suffix cost accounting Q (still token-only).",
    },
    "step4_mm_aware": {
        "mode": "lore",
        "codec": "bf16z",
        "env": {
            **_MM_BASE_ENGINE_OFF,
            "QUAIL_KV_CODEC": "bf16z",
            "QUAIL_KV_PLAN": "calibrated",
            "QUAIL_KV_PLAN_SUFFIX": "1",
            "QUAIL_KV_SUFFIX_ROWS": "1",
            "QUAIL_LORE_JOIN_FLIP": "0",
        },
        "use_mm_encoder_profile": True,
        "description": "+ Modality encoder cost e_{m(i)} (bit-exact prompt order).",
    },
    "step5_async_syncfree": {
        "mode": "lore",
        "codec": "bf16z",
        "env": {
            **_MM_BASE_ENGINE_OFF,
            "QUAIL_KV_CODEC": "bf16z",
            "QUAIL_KV_PLAN": "calibrated",
            "QUAIL_KV_PLAN_SUFFIX": "1",
            "QUAIL_KV_SUFFIX_ROWS": "1",
            "QUAIL_KV_RESTORE_STREAM": "1",
            "QUAIL_KV_RESTORE_PRIORITY": "1",
            "QUAIL_KV_SYNC_FREE": "1",
            "QUAIL_LORE_JOIN_FLIP": "0",
        },
        "use_mm_encoder_profile": True,
        "description": "+ High-priority async & sync-free restore stream.",
    },
    "step6_full_lore": {
        "mode": "lore",
        "codec": "bf16z",
        "env": {
            "QUAIL_KV_CODEC": "bf16z",
            "QUAIL_KV_PLAN": "calibrated",
            "QUAIL_KV_PREFETCH": "1",
            "QUAIL_LORE_JOIN_FLIP": "0",
        },
        "use_mm_encoder_profile": True,
        "description": "+ Fused scatter & byte-range pool (= Full LORE Auto, join flip OFF).",
    },
}

# Supplementary fine-grained Table 2 ablation steps (invoked explicitly via --ablation-step;
# keeps MULTIMODAL_ABLATION_STEPS at the canonical 8-step ladder).
MULTIMODAL_EXTRA_ABLATION_STEPS: dict[str, dict[str, Any]] = {
    "step4a_encoder_only": {
        "mode": "lore",
        "codec": "bf16z",
        "env": {
            **_MM_BASE_ENGINE_OFF,
            "QUAIL_KV_CODEC": "bf16z",
            "QUAIL_KV_PLAN": "calibrated",
            "QUAIL_KV_PLAN_SUFFIX": "1",
            "QUAIL_KV_SUFFIX_ROWS": "1",
            "QUAIL_LORE_JOIN_FLIP": "0",
        },
        "use_mm_encoder_profile": True,
        "description": "+ Modality encoder cost e_{m(i)} only (cross-modal join anchor flip OFF).",
    },
    "step6a_noslab": {
        "mode": "lore",
        "codec": "bf16z",
        "env": {
            "QUAIL_KV_CODEC": "bf16z",
            "QUAIL_KV_PLAN": "calibrated",
            "QUAIL_KV_PREFETCH": "1",
            "QUAIL_LORE_JOIN_FLIP": "0",
            "QUAIL_KV_S3_SLABS": "0",
            "QUAIL_KV_S3_COALESCE": "0",
        },
        "use_mm_encoder_profile": True,
        "description": "+ Fused scatter & byte-range pool (un-slabbed individual S3 objects).",
    },
    # ------------------------------------------------------------------
    # Reader-ideal §4 -> §5 -> §6 -> §7 cumulative ablation ladder (Table 3)
    # ------------------------------------------------------------------
    "abl_s1_plan_token": {
        "mode": "lore",
        "codec": "bf16",
        "env": {
            **_MM_BASE_ENGINE_OFF,
            "QUAIL_KV_CODEC": "bf16",
            "QUAIL_KV_PLAN": "calibrated",
            "QUAIL_KV_PLAN_SUFFIX": "0",
            "QUAIL_KV_IMG_BASE_MS": "0",
            "QUAIL_KV_IMG_TOK_MS": "0",
            "QUAIL_KV_AUD_BASE_MS": "0",
            "QUAIL_KV_AUD_TOK_MS": "0",
            "QUAIL_LORE_JOIN_FLIP": "0",
            "QUAIL_KV_TREE_PLAN": "0",
        },
        "use_mm_encoder_profile": False,
        "description": "§4.2: Cost-based batch planner (token-only, raw bf16, flat).",
    },
    "abl_s2_plan_suffix": {
        "mode": "lore",
        "codec": "bf16",
        "env": {
            **_MM_BASE_ENGINE_OFF,
            "QUAIL_KV_CODEC": "bf16",
            "QUAIL_KV_PLAN": "calibrated",
            "QUAIL_KV_PLAN_SUFFIX": "1",
            "QUAIL_KV_SUFFIX_ROWS": "1",
            "QUAIL_KV_IMG_BASE_MS": "0",
            "QUAIL_KV_IMG_TOK_MS": "0",
            "QUAIL_KV_AUD_BASE_MS": "0",
            "QUAIL_KV_AUD_TOK_MS": "0",
            "QUAIL_LORE_JOIN_FLIP": "0",
            "QUAIL_KV_TREE_PLAN": "0",
        },
        "use_mm_encoder_profile": False,
        "description": "§4.2: + Suffix cost Q (raw bf16, token-only, flat).",
    },
    "abl_s3_mm_encoder": {
        "mode": "lore",
        "codec": "bf16",
        "env": {
            **_MM_BASE_ENGINE_OFF,
            "QUAIL_KV_CODEC": "bf16",
            "QUAIL_KV_PLAN": "calibrated",
            "QUAIL_KV_PLAN_SUFFIX": "1",
            "QUAIL_KV_SUFFIX_ROWS": "1",
            "QUAIL_LORE_JOIN_FLIP": "0",
            "QUAIL_KV_TREE_PLAN": "0",
        },
        "use_mm_encoder_profile": True,
        "description": "§4.1: + Modality encoder cost e_{m(i)} (raw bf16, join flip OFF).",
    },
    "abl_s4_join_flip": {
        "mode": "lore",
        "codec": "bf16",
        "env": {
            **_MM_BASE_ENGINE_OFF,
            "QUAIL_KV_CODEC": "bf16",
            "QUAIL_KV_PLAN": "calibrated",
            "QUAIL_KV_PLAN_SUFFIX": "1",
            "QUAIL_KV_SUFFIX_ROWS": "1",
            "QUAIL_LORE_JOIN_FLIP": "1",
            "QUAIL_KV_TREE_PLAN": "0",
        },
        "use_mm_encoder_profile": True,
        "description": "§4.3: + Cross-modal join anchor flip (raw bf16, flat).",
    },
    "abl_s5_tbp_ans": {
        "mode": "lore",
        "codec": "bf16z",
        "env": {
            **_MM_BASE_ENGINE_OFF,
            "QUAIL_KV_CODEC": "bf16e8",
            "QUAIL_KV_PLAN": "calibrated",
            "QUAIL_KV_PLAN_SUFFIX": "1",
            "QUAIL_KV_SUFFIX_ROWS": "1",
            "QUAIL_LORE_JOIN_FLIP": "0",
            "QUAIL_KV_TREE_PLAN": "0",
        },
        "use_mm_encoder_profile": True,
        "description": "§5.2: + Lossless RBP-ANS (E8) compression (un-slabbed, flat).",
    },
    "abl_s6_tree_dp": {
        "mode": "lore",
        "codec": "bf16z",
        "env": {
            **_MM_BASE_ENGINE_OFF,
            "QUAIL_KV_CODEC": "bf16e8",
            "QUAIL_KV_PLAN": "calibrated",
            "QUAIL_KV_PLAN_SUFFIX": "1",
            "QUAIL_KV_SUFFIX_ROWS": "1",
            "QUAIL_LORE_JOIN_FLIP": "0",
            "QUAIL_KV_TREE_PLAN": "1",
        },
        "use_mm_encoder_profile": True,
        "description": "§5.3: + Tree-DP shared-prefix planning (pi_tree, un-slabbed).",
    },
    "abl_s7_s3_slabs": {
        "mode": "lore",
        "codec": "bf16z",
        "env": {
            **_MM_BASE_ENGINE_OFF,
            "QUAIL_KV_CODEC": "bf16e8",
            "QUAIL_KV_PLAN": "calibrated",
            "QUAIL_KV_PLAN_SUFFIX": "1",
            "QUAIL_KV_SUFFIX_ROWS": "1",
            "QUAIL_LORE_JOIN_FLIP": "0",
            "QUAIL_KV_TREE_PLAN": "1",
            "QUAIL_KV_S3_SLABS": "1",
            "QUAIL_KV_S3_COALESCE": "1",
        },
        "use_mm_encoder_profile": True,
        "description": "§6.2: + pi_tree-ordered S3 slabs & range coalescing (engine C1/C2 OFF).",
    },
    "abl_s8_gpu_isolation": {
        "mode": "lore",
        "codec": "bf16z",
        "env": {
            **_MM_BASE_ENGINE_OFF,
            "QUAIL_KV_CODEC": "bf16e8",
            "QUAIL_KV_PLAN": "calibrated",
            "QUAIL_KV_PLAN_SUFFIX": "1",
            "QUAIL_KV_SUFFIX_ROWS": "1",
            "QUAIL_LORE_JOIN_FLIP": "0",
            "QUAIL_KV_TREE_PLAN": "1",
            "QUAIL_KV_S3_SLABS": "1",
            "QUAIL_KV_S3_COALESCE": "1",
            "QUAIL_KV_RESTORE_STREAM": "1",
            "QUAIL_KV_RESTORE_PRIORITY": "1",
            "QUAIL_KV_SYNC_FREE": "1",
            "QUAIL_KV_FUSED_SCATTER": "1",
        },
        "use_mm_encoder_profile": True,
        "description": "§7.2 (C1): + GPU path isolation (async/sync-free restore & fused scatter; C2 OFF).",
    },
}

READER_MULTIMODAL_ABLATION_ORDER: tuple[str, ...] = (
    "recompute",
    "step0_loadall_bf16",
    "abl_s1_plan_token",
    "abl_s2_plan_suffix",
    "abl_s3_mm_encoder",
    "abl_s5_tbp_ans",
    "abl_s6_tree_dp",
    "abl_s7_s3_slabs",
    "abl_s8_gpu_isolation",
    "step6_full_lore",
)

ALL_MULTIMODAL_ABLATION_STEPS: dict[str, dict[str, Any]] = {
    **MULTIMODAL_ABLATION_STEPS,
    **MULTIMODAL_EXTRA_ABLATION_STEPS,
}


def build_multimodal_ablation_env(
    step_id: str, profile: dict[str, Any] | None = None
) -> dict[str, str]:
    """Return the exact env override dict for one multimodal cumulative ablation step."""
    spec = ALL_MULTIMODAL_ABLATION_STEPS[step_id]
    env: dict[str, str] = {}
    if profile:
        for k, v in profile.items():
            if not k.startswith("QUAIL_KV_"):
                continue
            if not spec["use_mm_encoder_profile"] and (
                "IMG_" in k or "AUD_" in k
            ):
                continue
            env[k] = str(v)
    env.update(spec["env"])
    env["QUAIL_JOIN_LONGER_FIRST"] = "0"
    if step_id in READER_MULTIMODAL_ABLATION_ORDER:
        env["QUAIL_LORE_JOIN_FLIP"] = "0"
    if spec.get("codec") == "bf16z":
        env["QUAIL_KV_CODEC"] = os.environ.get("QUAIL_KV_LOSSLESS_CODEC", "bf16e8")
    return env


def main() -> None:
    parser = argparse.ArgumentParser(description="LORE 4-Benchmark Multimodal Suite")
    parser.add_argument(
        "--action",
        choices=["calibrate", "materialize", "run"],
        required=True,
    )
    parser.add_argument(
        "--benchmark",
        choices=["sembench", "udabench", "stretto", "all"],
        default="sembench",
    )
    parser.add_argument(
        "--mode",
        choices=[
            "mock",
            "materialize",
            "recompute",
            "lmcache",
            "lmcache_official",
            "load_all",
            "lore",
        ],
        default="lore",
    )
    parser.add_argument("--model", default="Qwen/Qwen2.5-Omni-7B")
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.88)
    parser.add_argument("--max-model-len", type=int, default=32768)
    parser.add_argument("--quantization", default="")
    parser.add_argument("--enforce-eager", action="store_true")
    parser.add_argument(
        "--store-dir",
        default="/mnt/nvme/lore_mm_store",
        help="Local NVMe directory or s3://<bucket>/<prefix> KV store",
    )
    parser.add_argument("--profile-json", default="")
    parser.add_argument("--output-dir", default="results/multimodal_suite")
    parser.add_argument("--scenario", default="", help="Optional scenario/domain filter")
    parser.add_argument(
        "--queries",
        default="",
        help="Optional comma-separated query IDs (e.g., MMQA-Q2a,MMQA-Q2b,MMQA-Q7)",
    )
    parser.add_argument(
        "--patch-existing",
        action="store_true",
        help="Merge/replace matching query_id records into existing output JSON file",
    )
    parser.add_argument("--max-queries", type=int, default=0)
    parser.add_argument(
        "--emulate-gbps",
        default="",
        help="Optional emulated bandwidth cap in GB/s (empty = real storage)",
    )
    parser.add_argument(
        "--direct-io",
        action="store_true",
        help="Read local NVMe/EBS KV files with O_DIRECT (QUAIL_KV_DIRECT=1)",
    )
    parser.add_argument(
        "--drop-caches",
        action="store_true",
        help="Evict store files from OS page cache before running",
    )
    parser.add_argument(
        "--drop-system-caches",
        action="store_true",
        help="Also drop kernel page cache via /proc/sys/vm/drop_caches (needs passwordless sudo)",
    )
    parser.add_argument(
        "--ssd-cache-dir",
        default="",
        help="Optional local NVMe cache directory in front of s3:// (QUAIL_KV_SSD_CACHE)",
    )
    parser.add_argument("--ssd-capacity-gb", type=float, default=None)
    parser.add_argument("--ssd-policy", default="", choices=["", "none", "lru", "cost"])
    parser.add_argument("--s3-client", default="", choices=["", "crt", "boto3"])
    parser.add_argument("--io-profile", default="", help="Path to profile_s3.py JSON")
    parser.add_argument(
        "--ablation-step",
        default="",
        help=(
            "Optional Table 3 cumulative ablation step ID "
            f"({', '.join(MULTIMODAL_ABLATION_STEPS)}) or 'ALL'"
        ),
    )
    parser.add_argument(
        "--bf16-store-dir",
        default="",
        help="Optional raw bf16 store dir or s3:// URI used by step0_loadall_bf16",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print resolved execution / ablation plan and env overrides without running",
    )
    args = parser.parse_args()
    if (args.benchmark == "sembench" and args.action == "run"
            and (os.environ.get("LORE_SEMBENCH_MAIN") == "1" or args.mode == "lmcache_official")
            and os.environ.get("VLLM_BATCH_INVARIANT", "0") != "0"):
        parser.error("SemBench main measurements require VLLM_BATCH_INVARIANT=0")
    initial_join_flip = os.environ.get("QUAIL_LORE_JOIN_FLIP")
    initial_kv_codec = os.environ.get("QUAIL_KV_CODEC")

    if args.emulate_gbps:
        os.environ["QUAIL_KV_EMULATE_GBPS"] = str(args.emulate_gbps)
    else:
        os.environ.pop("QUAIL_KV_EMULATE_GBPS", None)
    if args.direct_io:
        os.environ["QUAIL_KV_DIRECT"] = "1"
    if args.s3_client:
        os.environ["QUAIL_KV_S3_CLIENT"] = args.s3_client
    if args.io_profile:
        os.environ["QUAIL_KV_IO_PROFILE"] = args.io_profile
    if args.ssd_cache_dir:
        os.makedirs(args.ssd_cache_dir, exist_ok=True)
        os.environ["QUAIL_KV_SSD_CACHE"] = args.ssd_cache_dir
    if args.ssd_capacity_gb is not None:
        os.environ["QUAIL_KV_SSD_CAPACITY_GB"] = str(args.ssd_capacity_gb)
    if args.ssd_policy:
        os.environ["QUAIL_KV_SSD_POLICY"] = args.ssd_policy

    prof: dict[str, Any] = {}
    if args.profile_json and os.path.exists(args.profile_json):
        prof = json.load(open(args.profile_json))
        for k, v in prof.items():
            if k.startswith("QUAIL_KV_"):
                os.environ[k] = str(v)

    if args.ablation_step:
        req_tok = args.ablation_step.strip().upper()
        if req_tok == "ALL":
            steps_to_run = list(MULTIMODAL_ABLATION_STEPS)
        elif req_tok == "READER_ALL":
            steps_to_run = list(READER_MULTIMODAL_ABLATION_ORDER)
        else:
            steps_to_run = [s.strip() for s in args.ablation_step.split(",") if s.strip()]
        if args.dry_run:
            print(f"=== DRY RUN: Multimodal Cumulative Ablation ({args.benchmark}) ===")
            for sid in steps_to_run:
                spec = ALL_MULTIMODAL_ABLATION_STEPS[sid]
                sdir = (
                    None
                    if spec["codec"] is None
                    else (args.bf16_store_dir or args.store_dir if spec["codec"] == "bf16" else args.store_dir)
                )
                print(f"\n  [{sid}] mode={spec['mode']} store={sdir}")
                print(f"    desc: {spec['description']}")
                print(f"    env : {json.dumps(build_multimodal_ablation_env(sid, prof), sort_keys=True)}")
            return

    if args.dry_run:
        print(
            json.dumps(
                {
                    "action": args.action,
                    "benchmark": args.benchmark,
                    "scenario": args.scenario,
                    "mode": args.mode,
                    "model": args.model,
                    "store_dir": args.store_dir,
                    "direct_io": args.direct_io,
                    "emulate_gbps": args.emulate_gbps or None,
                    "max_queries": args.max_queries,
                },
                indent=2,
            )
        )
        return

    os.environ.pop("PYTORCH_CUDA_ALLOC_CONF", None)
    os.environ.pop("PYTORCH_ALLOC_CONF", None)
    os.makedirs(args.output_dir, exist_ok=True)
    if (
        args.action == "run"
        and args.mode == "load_all"
        and "fig12d_sembench_scale" in str(args.output_dir)
    ):
        print(
            f"[skip] Skipping redundant load_all for model-scale sweep ({args.output_dir}); "
            "Fig. 13(d) compares recompute, lmcache, and lore.",
            flush=True,
        )
        return

    if args.action == "calibrate":
        out_p = args.profile_json or os.path.join(args.output_dir, "mm_profile.json")
        prof = calibrate_multimodal_profile(
            args.model,
            out_p,
            gpu_memory_utilization=args.gpu_memory_utilization,
            max_model_len=args.max_model_len,
            quantization=args.quantization or None,
            enforce_eager=args.enforce_eager,
        )
        print(json.dumps(prof, indent=2))
        return

    if args.action == "materialize":
        os.environ["QUAIL_KV_STATS"] = os.path.join(
            args.output_dir, f"{args.benchmark}_materialize.kvstats.jsonl"
        )
        be = VLLMMultimodalBackend(
            model_name=args.model,
            mode="materialize",
            store_dir=args.store_dir,
            gpu_memory_utilization=args.gpu_memory_utilization,
            max_model_len=args.max_model_len,
            quantization=args.quantization or None,
            enforce_eager=args.enforce_eager,
        )
        docs: list[MultimodalDocument] = []
        if args.benchmark in ("sembench", "all"):
            docs.extend(SemBenchLoader().all_unique_documents(args.scenario or None))
        if args.benchmark in ("udabench", "all"):
            ul = UDABenchLoader()
            doms = [args.scenario] if args.scenario else list(UDA_DOMAINS)
            for d in doms:
                docs.extend(ul.load_documents(d))
        if args.benchmark in ("stretto", "all"):
            sl = StrettoLoader()
            docs.extend(sl.load_rotowire()["docs"].values())
            docs.extend(sl.load_email()["docs"].values())
            docs.extend(sl.load_artwork()["docs"])
        summary = be.materialize_documents(docs)
        print(json.dumps(summary, indent=2))
        be.close()
        return

    _ABLATION_RESET_KEYS = tuple(_MM_BASE_ENGINE_OFF) + (
        "QUAIL_KV_CODEC",
        "QUAIL_KV_PLAN",
        "QUAIL_KV_PLAN_SUFFIX",
        "QUAIL_KV_SUFFIX_ROWS",
        "QUAIL_KV_TDEC_US",
        "QUAIL_KV_RESTORE_OVERHEAD_US",
        "QUAIL_KV_WAVE_SETUP_MS",
        "QUAIL_KV_DECODE_STEP_MS",
        "QUAIL_KV_IMG_BASE_MS",
        "QUAIL_KV_IMG_TOK_MS",
        "QUAIL_KV_AUD_BASE_MS",
        "QUAIL_KV_AUD_TOK_MS",
        "QUAIL_KV_S3_SLABS",
        "QUAIL_KV_S3_COALESCE",
        "QUAIL_KV_TREE_PLAN",
    )

    def _run_one_pass(
        run_tag: str,
        run_mode: str,
        run_store: str | None,
        extra_env: dict[str, str] | None = None,
    ) -> list[dict[str, Any]]:
        shared_policy = None
        if os.environ.get("LORE_SEMBENCH_MAIN") == "1" and run_mode == "lore":
            from lore.config import primary_policy_manifest
            shared_policy = primary_policy_manifest()
            extra_env = {**(extra_env or {}), **shared_policy["settings"], "LORE_KV_PLAN": "calibrated"}
        for k in _ABLATION_RESET_KEYS:
            os.environ.pop(k, None)
        if initial_join_flip is not None:
            os.environ["QUAIL_LORE_JOIN_FLIP"] = initial_join_flip
        else:
            os.environ.pop("QUAIL_LORE_JOIN_FLIP", None)
        if initial_kv_codec is not None:
            os.environ["QUAIL_KV_CODEC"] = initial_kv_codec
        for k, v in prof.items():
            if k.startswith("QUAIL_KV_"):
                os.environ[k] = str(v)

        os.environ["QUAIL_KV_STATS"] = os.path.join(
            args.output_dir, f"{args.benchmark}_{run_tag}.kvstats.jsonl"
        )
        if args.drop_caches or args.drop_system_caches:
            drop_os_page_cache(run_store, drop_system_caches=args.drop_system_caches)
        if run_mode == "mock":
            if extra_env:
                for k, v in extra_env.items():
                    os.environ[k] = str(v)
            backend: Any = MockDeterministicBackend()
        else:
            backend = VLLMMultimodalBackend(
                model_name=args.model,
                mode=run_mode,  # type: ignore[arg-type]
                store_dir=run_store,
                gpu_memory_utilization=args.gpu_memory_utilization,
                max_model_len=args.max_model_len,
                quantization=args.quantization or None,
                enforce_eager=args.enforce_eager,
                direct_io=args.direct_io,
                ssd_cache_dir=args.ssd_cache_dir or None,
                ssd_capacity_gb=args.ssd_capacity_gb,
                ssd_policy=args.ssd_policy or None,
                s3_client=args.s3_client or None,
                io_profile=args.io_profile or None,
                extra_env=extra_env,
            )
        rt = LORESemanticRuntime(backend)
        recs: list[dict[str, Any]] = []
        try:
            if args.benchmark in ("sembench", "all"):
                sb_loader = SemBenchLoader()
                qids = list_all_55_queries()
                if args.scenario:
                    qids = [q for q in qids if q.lower().startswith(args.scenario.lower())]
                if args.queries:
                    want_q = {s.strip() for s in args.queries.split(",") if s.strip()}
                    qids = [q for q in qids if q in want_q]
                if args.max_queries > 0:
                    qids = qids[: args.max_queries]
                if run_mode != "mock" and qids:
                    u_docs = sb_loader.all_unique_documents(args.scenario or None)
                    if u_docs:
                        # Warm both KV-store hit path (1 sample doc per modality) and
                        # recompute/encoder Triton JIT path (`rotary_kernel`, ViT, Whisper)
                        # using uncached synthetic prefixes so neither `recompute` nor
                        # hybrid `lore` splits suffer cold Triton JIT spikes mid-query.
                        warm_docs: list[MultimodalDocument] = []
                        seen_mods: set[str] = set()
                        jit_miss_docs: list[MultimodalDocument] = []
                        for cand_d in reversed(u_docs):
                            d_mods = {it.modality for it in cand_d.items}
                            new_mods = d_mods - seen_mods
                            if new_mods:
                                warm_docs.append(cand_d)
                                for it in cand_d.items:
                                    if it.modality in ("image", "audio") and it.modality not in seen_mods:
                                        jit_miss_docs.append(
                                            MultimodalDocument(
                                                doc_id=f"__jit_warm_{it.modality}__",
                                                items=(
                                                    MediaItem("text", text="jit warmup sentinel"),
                                                    it,
                                                ),
                                            )
                                        )
                                seen_mods |= d_mods
                            if len(seen_mods) >= 3:
                                break
                        if not warm_docs:
                            warm_docs = list(u_docs[-min(len(u_docs), 2) :])
                        all_warm = warm_docs + jit_miss_docs
                        warm_marker = ""
                        if os.environ.get("QUAIL_KV_STATS") and run_mode in (
                            "load_all",
                            "lore",
                            "lmcache",
                        ):
                            warm_marker = os.environ["QUAIL_KV_STATS"] + ".warmup"
                            with open(warm_marker, "w") as _wf:
                                _wf.write("1")
                        backend.generate_batch(
                            all_warm, ["Reply OK."] * len(all_warm), max_tokens=1
                        )
                        backend.reset_query_state()
                        if warm_marker and os.path.exists(warm_marker):
                            try:
                                os.unlink(warm_marker)
                            except OSError:
                                pass
                        if args.drop_caches or args.drop_system_caches:
                            drop_os_page_cache(
                                run_store, drop_system_caches=args.drop_system_caches
                            )
                srv = getattr(backend, "_official_lmcache_server", None)
                for qid in qids:
                    if srv is not None:
                        srv.drain_stores()
                        if not srv.clear_l1():
                            raise RuntimeError(f"Cannot clear LMCache L1 before {qid}")
                        before = srv.cache_metrics()
                    rec = execute_sembench_query(rt, sb_loader, qid)
                    if srv is not None:
                        after = srv.drain_stores()
                        rec["lmcache_l2_metrics"] = {
                            k: value - before.get(k, 0) for k, value in after.items()
                            if value != before.get(k, 0)
                        }
                        rec["lmcache_l2_tier"] = os.environ["LMCACHE_L2_TIER"]
                        if not rec["lmcache_l2_metrics"]:
                            raise RuntimeError(f"No MP activity for {qid}")
                    rec["mode"] = run_tag
                    if srv is not None:
                        from lore.vllm.official_lmcache import OFFICIAL_BUILD
                        rec["implementation"] = OFFICIAL_BUILD
                    elif os.environ.get("LORE_SEMBENCH_MAIN") == "1":
                        rec["implementation"] = "shared-v2"
                        if shared_policy is not None:
                            rec["shared_policy"] = shared_policy
                            from lore.config import VLLM_RESTORE_VERSION
                            rec["restore"] = VLLM_RESTORE_VERSION
                    rec["batch_invariant"] = os.environ.get("VLLM_BATCH_INVARIANT", "0") == "1"
                    rec["benchmark"] = "sembench"
                    recs.append(rec)
                    if srv is not None or os.environ.get("LORE_SEMBENCH_MAIN") == "1":
                        # Checkpoint only complete, measured queries for selective resume.
                        cache = Path(args.output_dir) / f"sembench_{run_tag}_results.json"
                        by_id = {r["query_id"]: r for r in json.loads(cache.read_bytes())} if cache.exists() else {}
                        by_id[qid] = rec
                        temp = cache.with_suffix(".tmp")
                        temp.write_text(json.dumps(list(by_id.values()), indent=2))
                        temp.replace(cache)

            if args.benchmark in ("udabench", "all"):
                u_loader = UDABenchLoader()
                doms = [args.scenario] if args.scenario else list(UDA_DOMAINS)
                for dom in doms:
                    qs = u_loader.load_sql_queries(dom)
                    if args.max_queries > 0:
                        qs = qs[: args.max_queries]
                    for q in qs:
                        rec = execute_udabench_query(rt, u_loader, q)
                        rec["mode"] = run_tag
                        rec["benchmark"] = "udabench"
                        recs.append(rec)

            if args.benchmark in ("stretto", "all"):
                st_loader = StrettoLoader()
                qs = st_loader.build_query_suite()
                if args.scenario:
                    qs = [
                        q
                        for q in qs
                        if str(q.get("domain", q.get("collection", ""))).lower()
                        == args.scenario.lower()
                    ]
                if args.max_queries > 0:
                    qs = qs[: args.max_queries]
                for q in qs:
                    rec = execute_stretto_query(rt, st_loader, q)
                    rec["mode"] = run_tag
                    rec["benchmark"] = "stretto"
                    recs.append(rec)
        finally:
            backend.close()

        out_path = os.path.join(args.output_dir, f"{args.benchmark}_{run_tag}_results.json")
        if args.patch_existing and os.path.exists(out_path):
            try:
                prev_recs = json.load(open(out_path))
                if isinstance(prev_recs, list):
                    by_qid = {r.get("query_id"): r for r in recs if r.get("query_id")}
                    merged = [by_qid.pop(r.get("query_id"), r) for r in prev_recs]
                    merged.extend(by_qid.values())
                    recs = merged
            except Exception:
                pass
        with open(out_path + ".tmp", "w") as f:
            json.dump(recs, f, indent=2)
        os.replace(out_path + ".tmp", out_path)
        print(f"Saved {len(recs)} query records -> {out_path}", flush=True)
        return recs

    # action == "run"
    if args.ablation_step:
        import subprocess
        import sys

        req_tok = args.ablation_step.strip().upper()
        if req_tok == "ALL":
            steps_to_run = list(MULTIMODAL_ABLATION_STEPS)
        elif req_tok == "READER_ALL":
            steps_to_run = list(READER_MULTIMODAL_ABLATION_ORDER)
        else:
            steps_to_run = [s.strip() for s in args.ablation_step.split(",") if s.strip()]
        for sid in steps_to_run:
            out_cand = os.path.join(args.output_dir, f"{args.benchmark}_{sid}_results.json")
            if (
                not args.patch_existing
                and not args.queries
                and args.mode != "mock"
                and os.path.exists(out_cand)
                and os.path.getsize(out_cand) > 8
            ):
                try:
                    existing_recs = json.load(open(out_cand))
                    if isinstance(existing_recs, list) and len(existing_recs) > 0:
                        print(
                            f"[ablation] Skipping completed {sid} ({len(existing_recs)} records -> {out_cand})",
                            flush=True,
                        )
                        continue
                except Exception:
                    pass
            if len(steps_to_run) > 1 and args.mode != "mock":
                sub_argv = [sys.executable, os.path.abspath(__file__)]
                skip_next = False
                for tok in sys.argv[1:]:
                    if skip_next:
                        skip_next = False
                        continue
                    if tok == "--ablation-step":
                        skip_next = True
                        continue
                    if tok.startswith("--ablation-step="):
                        continue
                    sub_argv.append(tok)
                sub_argv.extend(["--ablation-step", sid])
                print(f"[ablation] Launching isolated subprocess for step {sid} ...", flush=True)
                subprocess.run(sub_argv, check=True)
                continue
            spec = ALL_MULTIMODAL_ABLATION_STEPS[sid]
            run_mode = "mock" if args.mode == "mock" else spec["mode"]
            run_store = (
                None
                if spec["codec"] is None
                else (
                    args.bf16_store_dir or args.store_dir
                    if spec["codec"] == "bf16"
                    else args.store_dir
                )
            )
            step_env = build_multimodal_ablation_env(sid, prof)
            _run_one_pass(sid, run_mode, run_store, extra_env=step_env)
        return

    if args.mode == "load_all" and any(
        tag in str(args.output_dir)
        for tag in ("fig12c_sembench_cgroups", "fig12d_sembench_scale")
    ):
        print(
            f"[skip] Skipping unplotted load_all mode for {args.output_dir} (Fig. 13c/d plots LMCache & LORE only)",
            flush=True,
        )
        return

    main_run = (os.environ.get("LORE_SEMBENCH_MAIN") == "1"
                and args.mode in ("recompute", "lore"))
    official_run = args.mode == "lmcache_official" and os.environ.get("LMCACHE_L2_TIER")
    if official_run:
        from lore.vllm.official_lmcache import verify_upstream
        verify_upstream(verbose=True)
    if args.benchmark == "sembench" and (main_run or official_run):
        import subprocess
        import sys

        tier = os.environ.get("LMCACHE_L2_TIER")
        result_file = Path(args.output_dir) / f"sembench_{args.mode}_results.json"
        existing = json.loads(result_file.read_bytes()) if result_file.exists() else []
        from lore.vllm.official_lmcache import OFFICIAL_BUILD
        expected = OFFICIAL_BUILD if official_run else "shared-v2"
        primary = None
        if main_run and args.mode == "lore":
            from lore.config import VLLM_RESTORE_VERSION, primary_policy_manifest
            primary = primary_policy_manifest()
        done = {r["query_id"] for r in existing if r.get("implementation") == expected and r.get("output_multiset_sha256")
                if r.get("mode") == args.mode and r.get("batch_invariant", False) is False
                and float(r.get("wall_s") or 0) > 0
                and not r.get("error") and (primary is None or (
                    r.get("shared_policy") == primary and r.get("restore") == VLLM_RESTORE_VERSION))
                and (main_run or (r.get("lmcache_l2_tier") == tier
                                  and any((r.get("lmcache_l2_metrics") or {}).values())))}
        needed = [q for q in list_all_55_queries()
                  if not args.scenario or q.lower().startswith(args.scenario.lower())]
        if args.queries:
            needed = [q for q in needed if q in args.queries.split(",")]
        if args.max_queries > 0:
            needed = needed[:args.max_queries]
        if not needed:
            raise ValueError("No matching SemBench queries")
        missing = [q for q in needed if q not in done]
        if not missing:
            return
        if official_run and not os.environ.get("LORE_LMC_POPULATE"):
            # Use a fresh server for the measurement, with only persistent L2 shared.
            populate = Path(args.output_dir) / "populate"
            if tier in ("nvme", "fs") and not any(Path(os.environ["LMCACHE_L2_PATH"]).iterdir()):
                (populate / result_file.name).unlink(missing_ok=True)
            subprocess.run(
                [sys.executable, *sys.argv, "--output-dir", str(populate),
                 "--queries", ",".join(missing)], check=True,
                env=dict(os.environ, LORE_LMC_POPULATE="1"),
            )
        args.queries = ",".join(missing)
        args.patch_existing = True

    out_cand_mode = os.path.join(args.output_dir, f"{args.benchmark}_{args.mode}_results.json")
    if (
        not args.patch_existing
        and not args.queries
        and not args.max_queries
        and args.mode != "mock"
        and os.path.exists(out_cand_mode)
        and os.path.getsize(out_cand_mode) > 8
    ):
        try:
            existing_recs = json.load(open(out_cand_mode))
            if isinstance(existing_recs, list) and len(existing_recs) > 0:
                print(
                    f"[skip] Skipping completed {args.mode} ({len(existing_recs)} records -> {out_cand_mode})",
                    flush=True,
                )
                return
        except Exception:
            pass

    _run_one_pass(args.mode, args.mode, args.store_dir)


def _reap_and_exit(code: int = 0) -> None:
    import multiprocessing
    import sys

    for child in multiprocessing.active_children():
        try:
            child.terminate()
            child.join(timeout=1.5)
            if child.is_alive():
                child.kill()
        except Exception:
            pass
    try:
        sys.stdout.flush()
        sys.stderr.flush()
    except Exception:
        pass
    os._exit(code)


if __name__ == "__main__":
    main()
    _reap_and_exit(0)
