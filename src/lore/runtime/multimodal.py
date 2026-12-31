"""Engine-decoupled DuckDB + 5-Operator Multimodal Semantic Query Runtime for LORE.

Decouples relational algebra (DuckDB / PyArrow) and the 5 standard declarative semantic
operators (`SEM_FILTER`, `SEM_CLASSIFY`, `SEM_MAP`, `SEM_SCORE/RANK`, `SEM_JOIN`) from
any single engine's SQL/Substrait parser, supporting Text, Image, Audio, and multi-span
mixed documents (`Image + Text`, `Image + Audio`) across:
  - `materialize`: offline lossless `.qkv` (`bf16e8` / RBP-ANS) and `.lmc` (LMCache) creation
  - `recompute`: stock vLLM V1 intra-query prefix caching (cleared between queries)
  - `lmcache`: local emulation. Use `lmcache_official` for the LMCache MP server.
  - `load_all`: vLLM V1 + `LOREKVConnectorV1` (`QUAIL_KV_PLAN=all`, `bf16e8`)
  - `lore`: vLLM V1 + `LOREKVConnectorV1` (modality-aware cost-based load-or-recompute)
"""

from __future__ import annotations

import hashlib
import io
import json
import math
import os
import re
import time
import wave
from dataclasses import dataclass, field
from typing import Any, Callable, Literal, Sequence

import duckdb
import numpy as np
from PIL import Image

from lore.core import kv_store
from lore.core.types import lore_env

Modality = Literal["text", "image", "audio"]
ExecutionMode = Literal[
    "materialize", "recompute", "lmcache", "lmcache_official", "load_all", "lore", "clore", "clore_worker",
    "cake", "cacheflow",
]

SYSTEM_PROMPT = "You are an expert multimodal data analyst. Answer accurately and concisely."
# Appended immediately after `[sys][document]` before any query-specific task suffix so
# that the stored KV prefix boundary always advances past the final image/audio token
# onto a full 16/32-token paging block boundary (guaranteeing 100% encoder skip on load).
ALIGN_PAD_TEXT = (
    "\n\n--- END OF DOCUMENT CONTEXT (CACHED REFERENCE RECORD FOR ANALYTICAL QUERY) ---\n"
)


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def qwen_omni_image_tokens(
    width: int,
    height: int,
    factor: int = 28,
    min_pixels: int = 3136,
    max_pixels: int = 12845056,
) -> int:
    """Visual token count for Qwen2.5-Omni / Qwen2.5-VL (factor=28) or Qwen3-Omni/VL (factor=32)."""
    h_bar = max(factor, round(height / factor) * factor)
    w_bar = max(factor, round(width / factor) * factor)
    if h_bar * w_bar > max_pixels:
        beta = math.sqrt((height * width) / max_pixels)
        h_bar = max(factor, math.floor(height / beta / factor) * factor)
        w_bar = max(factor, math.floor(width / beta / factor) * factor)
    elif h_bar * w_bar < min_pixels:
        beta = math.sqrt(min_pixels / max(1, height * width))
        h_bar = max(factor, math.ceil(height * beta / factor) * factor)
        w_bar = max(factor, math.ceil(width * beta / factor) * factor)
    return (h_bar // factor) * (w_bar // factor) + 2


def qwen_omni_audio_tokens(duration_s: float, n_window: int = 50) -> int:
    """Audio token count (~25 Hz for Qwen2.5-Omni, ~13 Hz for Qwen3-Omni)."""
    mel_frames = max(1, int(math.floor(max(0.05, duration_s) * 100.0)))
    return max(4, (mel_frames + 3) // 4 + 2)


@dataclass(frozen=True)
class MediaItem:
    """One atomic text, image, or audio segment inside a multimodal document."""

    modality: Modality
    text: str | None = None
    path: str | None = None
    raw_bytes: bytes | None = None
    label: str = ""
    _cache: dict[str, Any] = field(default_factory=dict, repr=False, hash=False, compare=False)

    def content_bytes(self) -> bytes:
        if self.raw_bytes is not None:
            return self.raw_bytes
        if self.modality == "text":
            return (self.text or "").encode("utf-8", errors="replace")
        if self.path and os.path.exists(self.path):
            with open(self.path, "rb") as f:
                return f.read()
        return f"missing:{self.modality}:{self.path or self.label}".encode()

    def load_bytes(self) -> bytes:
        return self.content_bytes()

    def content_hash(self) -> str:
        cached = self._cache.get("hash")
        if cached is not None:
            return cached
        if self.modality == "text":
            digest = _sha256_bytes((self.text or "").encode("utf-8", errors="replace"))
        elif self.raw_bytes is not None:
            digest = _sha256_bytes(self.raw_bytes)
        elif self.path and os.path.exists(self.path):
            with open(self.path, "rb") as f:
                digest = _sha256_bytes(f.read())
        else:
            digest = _sha256_bytes(f"{self.modality}:{self.path}".encode())
        self._cache["hash"] = digest
        return digest

    def load_pil_image(self) -> Image.Image:
        cached = self._cache.get("pil")
        if cached is not None:
            return cached
        if self.path and os.path.exists(self.path) and self.raw_bytes is None:
            with Image.open(self.path) as im:
                pil = im.convert("RGB")
        else:
            data = self.content_bytes()
            with Image.open(io.BytesIO(data)) as im:
                pil = im.convert("RGB")
        self._cache["pil"] = pil
        return pil

    def image_size(self) -> tuple[int, int]:
        cached = self._cache.get("img_size")
        if cached is not None:
            return cached
        if self.path and os.path.exists(self.path) and self.raw_bytes is None:
            with Image.open(self.path) as im:
                sz = im.size
        else:
            data = self.content_bytes()
            with Image.open(io.BytesIO(data)) as im:
                sz = im.size
        self._cache["img_size"] = sz
        return sz

    def load_audio_array(self, target_sr: int = 16000) -> tuple[np.ndarray, int]:
        """Load WAV/FLAC/MP3 audio as float32 mono waveform + sample rate for vLLM."""
        cache_key = f"audio_{target_sr}"
        cached = self._cache.get(cache_key)
        if cached is not None:
            return cached
        if self.path and os.path.exists(self.path):
            try:
                import torchaudio

                wav, sr = torchaudio.load(self.path)
                if wav.shape[0] > 1:
                    wav = wav.mean(dim=0, keepdim=True)
                if sr != target_sr:
                    wav = torchaudio.functional.resample(wav, sr, target_sr)
                    sr = target_sr
                res = (wav.squeeze(0).numpy().astype(np.float32), sr)
                self._cache[cache_key] = res
                return res
            except Exception:
                pass
        data = self.content_bytes()
        try:
            import soundfile as sf

            arr_sf, sr = sf.read(io.BytesIO(data), dtype="float32", always_2d=False)
            if arr_sf.ndim > 1:
                arr_sf = arr_sf.mean(axis=1)
            arr = np.asarray(arr_sf, dtype=np.float32)
        except Exception:
            with wave.open(io.BytesIO(data), "rb") as wf:
                sr = wf.getframerate()
                n_ch = wf.getnchannels()
                sw = wf.getsampwidth()
                frames = wf.readframes(wf.getnframes())
            dtype = np.int16 if sw == 2 else np.uint8
            arr = np.frombuffer(frames, dtype=dtype).astype(np.float32)
            if sw == 2:
                arr /= 32768.0
            else:
                arr = (arr - 128.0) / 128.0
            if n_ch > 1:
                arr = arr.reshape(-1, n_ch).mean(axis=1)
        if sr != target_sr and len(arr) > 0:
            try:
                import torch
                import torchaudio

                wav_t = torch.from_numpy(arr).unsqueeze(0)
                arr = torchaudio.functional.resample(wav_t, sr, target_sr).squeeze(0).numpy().astype(np.float32)
                sr = target_sr
            except Exception:
                pass
        res = (arr, sr)
        self._cache[cache_key] = res
        return res

    def audio_duration_s(self) -> float:
        data = self.content_bytes()
        try:
            with wave.open(io.BytesIO(data), "rb") as wf:
                return wf.getnframes() / max(1.0, float(wf.getframerate()))
        except Exception:
            arr, sr = self.load_audio_array()
            return len(arr) / max(1.0, float(sr))


@dataclass(frozen=True)
class MultimodalDocument:
    """Immutable document prefix `[sys][items...][align_pad]` reusable across queries."""

    doc_id: str
    items: tuple[MediaItem, ...]

    @staticmethod
    def from_text(doc_id: str, text: str, max_chars: int | None = None) -> MultimodalDocument:
        t = text or ""
        if max_chars is not None and len(t) > max_chars:
            t = t[:max_chars]
        return MultimodalDocument(doc_id=str(doc_id), items=(MediaItem("text", text=t),))

    @staticmethod
    def from_image(
        doc_id: str, path: str | None = None, raw_bytes: bytes | None = None, caption: str | None = None
    ) -> MultimodalDocument:
        parts = [MediaItem("image", path=path, raw_bytes=raw_bytes)]
        if caption:
            parts.append(MediaItem("text", text=caption))
        return MultimodalDocument(doc_id=str(doc_id), items=tuple(parts))

    @staticmethod
    def from_audio(
        doc_id: str, path: str | None = None, raw_bytes: bytes | None = None, transcript: str | None = None
    ) -> MultimodalDocument:
        parts = [MediaItem("audio", path=path, raw_bytes=raw_bytes)]
        if transcript:
            parts.append(MediaItem("text", text=transcript))
        return MultimodalDocument(doc_id=str(doc_id), items=tuple(parts))

    @property
    def modalities(self) -> tuple[Modality, ...]:
        return tuple(it.modality for it in self.items)

    def has_modality(self, mod: Modality) -> bool:
        return any(it.modality == mod for it in self.items)

    def estimate_cost_profile(
        self, text_tok_fn: Callable[[str], int], patch_factor: int = 28
    ) -> tuple[int, float]:
        """Return `(estimated_prefix_tokens, estimated_encoder_seconds)` for planning."""
        total_tok = 8 + text_tok_fn(ALIGN_PAD_TEXT)
        enc_s = 0.0
        for it in self.items:
            if it.modality == "text":
                total_tok += text_tok_fn(it.text or "")
            elif it.modality == "image":
                try:
                    w, h = it.image_size()
                except Exception:
                    w, h = 512, 512
                itok = qwen_omni_image_tokens(w, h, factor=patch_factor)
                total_tok += itok
                enc_s += kv_store.encoder_seconds("image", itok)
            elif it.modality == "audio":
                try:
                    dur = it.audio_duration_s()
                except Exception:
                    dur = 3.0
                atok = qwen_omni_audio_tokens(dur)
                total_tok += atok
                enc_s += kv_store.encoder_seconds("audio", atok)
        return total_tok, enc_s


@dataclass
class BatchMetrics:
    """Per-operator execution telemetry."""

    operator: str
    label: str
    num_requests: int
    wall_s: float
    kv_stats: dict[str, Any] = field(default_factory=dict)


class MultimodalBackendBase:
    """Abstract batch inference interface for the 5 semantic operators."""

    model_name: str = "mock"
    patch_factor: int = 28

    def count_text_tokens(self, text: str) -> int:
        return max(1, len(text) // 4)

    def reset_query_state(self) -> dict[str, Any]:
        return {}

    def close(self) -> None:
        return None

    def generate_batch(
        self,
        docs: Sequence[MultimodalDocument],
        suffixes: Sequence[str],
        partner_docs: Sequence[MultimodalDocument | None] | None = None,
        max_tokens: int = 16,
        choices: Sequence[str] | None = None,
    ) -> list[str]:
        raise NotImplementedError


class MockDeterministicBackend(MultimodalBackendBase):
    """Fast CPU backend for end-to-end query plan, schema, and evaluator verification."""

    model_name = "mock-omni-cpu"

    def generate_batch(
        self,
        docs: Sequence[MultimodalDocument],
        suffixes: Sequence[str],
        partner_docs: Sequence[MultimodalDocument | None] | None = None,
        max_tokens: int = 16,
        choices: Sequence[str] | None = None,
    ) -> list[str]:
        del partner_docs, max_tokens
        out: list[str] = []
        for doc, sfx in zip(docs, suffixes):
            h = hashlib.sha256(
                (doc.doc_id + "|" + "|".join(i.content_hash() for i in doc.items) + "|" + sfx).encode()
            ).digest()
            if choices:
                out.append(choices[h[0] % len(choices)])
            elif "TRUE or FALSE" in sfx:
                out.append("TRUE" if (h[0] % 3 == 0) else "FALSE")
            elif "Score from" in sfx or "numeric score" in sfx.lower():
                out.append(str(1 + (h[0] % 5)))
            else:
                out.append(f"val_{h[0] % 10}")
        return out


def drop_os_page_cache(
    store_dir: str | None, *, drop_system_caches: bool = False
) -> None:
    """Evict KV files in a local disk store from the Linux OS page cache."""
    if not store_dir or store_dir.startswith("s3://") or store_dir.startswith("/dev/shm"):
        return
    if os.path.isdir(store_dir) and hasattr(os, "posix_fadvise"):
        for entry in os.scandir(store_dir):
            if (entry.name.endswith(".qkv") or entry.name.endswith(".lmc")) and entry.is_file(
                follow_symlinks=False
            ):
                fd = os.open(entry.path, os.O_RDONLY)
                try:
                    os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
                finally:
                    os.close(fd)
    if drop_system_caches:
        import subprocess

        try:
            subprocess.run(["sync"], check=False, timeout=60)
            subprocess.run(
                ["sudo", "-n", "sh", "-c", "echo 3 > /proc/sys/vm/drop_caches"],
                check=False,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=90,
            )
        except (OSError, subprocess.SubprocessError):
            pass


class VLLMMultimodalBackend(MultimodalBackendBase):
    """Production vLLM V1 backend supporting Text + Image + Audio with LORE / LMCache."""

    def __init__(
        self,
        model_name: str = "Qwen/Qwen2.5-Omni-7B",
        mode: ExecutionMode = "lore",
        store_dir: str | None = None,
        gpu_memory_utilization: float = 0.88,
        max_model_len: int = 32768,
        block_size: int = 16,
        quantization: str | None = None,
        enforce_eager: bool = False,
        max_images_per_prompt: int = 2,
        max_audios_per_prompt: int = 2,
        direct_io: bool = False,
        ssd_cache_dir: str | None = None,
        ssd_capacity_gb: float | None = None,
        ssd_policy: str | None = None,
        s3_client: str | None = None,
        io_profile: str | None = None,
        extra_env: dict[str, str] | None = None,
        legacy_wave_buffering: bool = False,
        trust_remote_code: bool = False,
        hybrid_chunk_tokens: int = 512,
        benchmark_flash: bool = False,
    ) -> None:
        from vllm import LLM
        from vllm.config import KVTransferConfig

        self.model_name = model_name
        self.mode: ExecutionMode = mode
        self.legacy_wave_buffering = legacy_wave_buffering
        self.store_dir = store_dir
        self.block_size = block_size
        self.patch_factor = 32 if "Qwen3" in model_name else 28

        spec_tag = re.sub(r"[^a-zA-Z0-9._-]+", "-", model_name.lower()).strip("-")
        os.environ["QUAIL_VLLM_MODEL_SPEC"] = spec_tag

        # Configure LORE / LMCache environment for this mode
        for k in ("QUAIL_KV_STORE", "QUAIL_KV_DUMP", "QUAIL_KV_DUMP_TOKENS"):
            os.environ.pop(k, None)

        if direct_io:
            os.environ["QUAIL_KV_DIRECT"] = "1"
        if ssd_cache_dir:
            os.makedirs(ssd_cache_dir, exist_ok=True)
            os.environ["QUAIL_KV_SSD_CACHE"] = ssd_cache_dir
        if ssd_capacity_gb is not None:
            os.environ["QUAIL_KV_SSD_CAPACITY_GB"] = str(ssd_capacity_gb)
        if ssd_policy:
            os.environ["QUAIL_KV_SSD_POLICY"] = ssd_policy
        if s3_client:
            os.environ["QUAIL_KV_S3_CLIENT"] = s3_client
        if io_profile:
            os.environ["QUAIL_KV_IO_PROFILE"] = io_profile
        if mode in ("materialize", "load_all", "lore"):
            if not (extra_env and "QUAIL_KV_CODEC" in extra_env) and "QUAIL_KV_CODEC" not in os.environ:
                os.environ["QUAIL_KV_CODEC"] = "bf16e8"
        if extra_env:
            for k, v in extra_env.items():
                os.environ[k] = str(v)

        kv_transfer_cfg = None
        is_s3 = bool(store_dir and store_dir.startswith("s3://"))
        if mode == "materialize":
            if not store_dir:
                raise ValueError("store_dir is required for mode='materialize'")
            if is_s3:
                raise ValueError(
                    "mode='materialize' writes locally; materialize to local NVMe "
                    "and sync to s3:// via `aws s3 sync`."
                )
            os.makedirs(store_dir, exist_ok=True)
            os.environ["QUAIL_KV_DUMP"] = store_dir
            kv_transfer_cfg = KVTransferConfig(
                kv_connector="LOREKVConnectorV1",
                kv_connector_module_path="lore.vllm.connector",
                kv_role="kv_both",
            )
        elif mode in ("cake", "cacheflow"):
            from lore.vllm.plugin import build_lore_kv_transfer_config

            if not store_dir or not os.path.isdir(store_dir) or direct_io:
                raise ValueError("Hybrid restoration requires a local buffered store")
            os.environ["QUAIL_KV_STORE"] = os.environ["LORE_KV_STORE"] = store_dir
            os.environ["QUAIL_KV_CODEC"] = os.environ["LORE_KV_CODEC"] = "bf16"
            kv_transfer_cfg = build_lore_kv_transfer_config(
                mode, kv_role="kv_consumer", extra_config={"chunk_tokens": hybrid_chunk_tokens},
            )
        elif mode == "lmcache":
            if store_dir:
                os.environ["QUAIL_KV_STORE"] = store_dir
            kv_transfer_cfg = KVTransferConfig(
                kv_connector="LMCacheKVConnectorV1",
                kv_connector_module_path="lore.vllm.connector",
                kv_role="kv_both",
            )
        elif mode == "lmcache_official":
            from lore.vllm.official_lmcache import (
                build_official_lmcache_kv_transfer_config,
                server_from_env,
            )

            self._official_lmcache_server = server_from_env()
            if self._official_lmcache_server is not None:
                self._official_lmcache_server.start()
                mp_host = self._official_lmcache_server.host
                mp_port = self._official_lmcache_server.port
            else:
                mp_host = os.environ.get("LMCACHE_MP_HOST", "127.0.0.1")
                mp_port = int(os.environ.get("LMCACHE_MP_PORT", "5555"))
            kv_transfer_cfg = build_official_lmcache_kv_transfer_config(
                host=mp_host,
                port=mp_port,
                kv_role=os.environ.get("LMCACHE_KV_ROLE", "kv_both"),
                chunk_size=int(os.environ.get("LMCACHE_CHUNK_SIZE", "256")),
                save_unfull_chunk=os.environ.get("LMCACHE_SAVE_UNFULL_CHUNK", "0") == "1",
                eager_prefetch=os.environ.get("LMCACHE_EAGER_PREFETCH", "0") == "1",
            )
        elif mode in ("load_all", "lore", "clore", "clore_worker"):
            if store_dir:
                os.environ["QUAIL_KV_STORE"] = store_dir
                os.environ["LORE_KV_STORE"] = store_dir
            os.environ["QUAIL_KV_PLAN"] = "all" if mode == "load_all" else "cost"
            if mode in ("clore", "clore_worker"):
                os.environ.setdefault("LORE_KV_COLUMNAR", "auto")
            kv_transfer_cfg = KVTransferConfig(
                kv_connector="CLOREKVConnectorV1" if mode in ("clore", "clore_worker") else "LOREKVConnectorV1",
                kv_connector_module_path="lore.vllm.connector",
                kv_role="kv_both",
            )

        is_text_only = all(
            tag not in model_name.lower() for tag in ("omni", "-vl", "llava", "phi-4-multimodal", "gemma-3", "gemma-4")
        )
        mm_limits: dict[str, int] = {}
        if not is_text_only:
            mm_limits["image"] = max_images_per_prompt
            if "omni" in model_name.lower() or "phi-4-multimodal" in model_name.lower():
                mm_limits["audio"] = max_audios_per_prompt

        llm_kwargs: dict[str, Any] = dict(
            model=model_name,
            gpu_memory_utilization=gpu_memory_utilization,
            max_model_len=max_model_len,
            block_size=block_size,
            enable_prefix_caching=True,
            trust_remote_code=trust_remote_code,
        )
        if mm_limits:
            llm_kwargs["limit_mm_per_prompt"] = mm_limits
        if quantization:
            llm_kwargs["quantization"] = quantization
        if enforce_eager:
            llm_kwargs["enforce_eager"] = True
        if kv_transfer_cfg is not None:
            llm_kwargs["kv_transfer_config"] = kv_transfer_cfg
            os.environ.pop("PYTORCH_CUDA_ALLOC_CONF", None)
            os.environ.pop("PYTORCH_ALLOC_CONF", None)
        if benchmark_flash or mode in ("cake", "cacheflow"):
            llm_kwargs.update(
                enforce_eager=True, dtype="bfloat16", async_scheduling=False,
                attention_config={"backend": "FLASH_ATTN"}, seed=0,
                max_num_seqs=32, max_num_batched_tokens=8192,
            )
        if mode in ("cake", "cacheflow"):
            llm_kwargs["worker_cls"] = "lore.vllm.hybrid_worker.HybridWorker"
        if benchmark_flash and mode == "lore":
            llm_kwargs["worker_cls"] = "lore.vllm.hybrid_worker.LoreAuditWorker"
        if mode == "clore_worker":
            llm_kwargs["worker_cls"] = "lore.vllm.CLOREWorker"

        self._wave_seq = 0
        self._wave_hint_path = os.path.join(
            "/dev/shm" if os.path.isdir("/dev/shm") else "/tmp",
            f"lore_vllm_wave_{os.getpid()}.hint",
        )
        if legacy_wave_buffering:
            os.environ["QUAIL_KV_WAVE_HINT"] = self._wave_hint_path
        else:
            self._wave_hint_path = None
            os.environ.pop("QUAIL_KV_WAVE_HINT", None)

        if os.environ.get("QUAIL_KV_DUMP") and mode in ("lore", "load_all") and "QUAIL_KV_PREFIX_END_TOKENS" not in os.environ:
            # Delimit reusable document prefix right at ALIGN_PAD_TEXT BEFORE spawning EngineCore
            try:
                from transformers import AutoTokenizer

                _pre_tok = AutoTokenizer.from_pretrained(model_name, trust_remote_code=trust_remote_code)
                core_pad = "--- END OF DOCUMENT CONTEXT (CACHED REFERENCE RECORD FOR ANALYTICAL QUERY) ---\n"
                pad_ids = _pre_tok.encode(core_pad, add_special_tokens=False)
                if pad_ids:
                    os.environ["QUAIL_KV_PREFIX_END_TOKENS"] = ",".join(str(t) for t in pad_ids)
            except Exception:
                pass

        os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")
        self.llm = LLM(**llm_kwargs)
        self.tokenizer = self.llm.get_tokenizer()

    def close(self) -> None:
        """Release vLLM EngineCore subprocess and GPU HBM cleanly between steps."""
        import gc
        import multiprocessing
        import threading

        try:
            self.reset_query_state()
        except Exception:
            pass
        llm = getattr(self, "llm", None)
        self.llm = None  # type: ignore[assignment]
        if llm is not None:
            def _shutdown_ec(obj: Any) -> None:
                try:
                    eng = getattr(obj, "llm_engine", None)
                    ec = getattr(eng, "engine_core", None)
                    if ec is not None and hasattr(ec, "shutdown"):
                        ec.shutdown()
                except Exception:
                    pass

            t = threading.Thread(target=_shutdown_ec, args=(llm,), daemon=True)
            t.start()
            t.join(timeout=8.0)
            del llm
        for child in multiprocessing.active_children():
            if "EngineCore" in getattr(child, "name", "") or not t.is_alive():
                try:
                    child.terminate()
                    child.join(timeout=2.0)
                    if child.is_alive():
                        child.kill()
                except Exception:
                    pass
        try:
            from vllm.distributed.parallel_state import (
                destroy_distributed_environment,
                destroy_model_parallel,
            )

            destroy_model_parallel()
            destroy_distributed_environment()
        except Exception:
            pass
        gc.collect()
        hint_p = getattr(self, "_wave_hint_path", None)
        if hint_p and os.path.exists(hint_p):
            try:
                os.unlink(hint_p)
            except OSError:
                pass
        srv = getattr(self, "_official_lmcache_server", None)
        if srv is not None:
            self._official_lmcache_server = None
            try:
                srv.stop()
            except Exception:
                pass
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass

    def count_text_tokens(self, text: str) -> int:
        return len(self.tokenizer.encode(text, add_special_tokens=False))

    def _render_prompt_and_mm(
        self,
        doc: MultimodalDocument,
        suffix: str,
        partner: MultimodalDocument | None = None,
        *,
        materialize_only: bool = False,
    ) -> dict[str, Any]:
        """Build a prefix-first ChatML multimodal prompt dict for vLLM.

        Layout:
          `<|im_start|>system\n{SYSTEM_PROMPT}<|im_end|>\n<|im_start|>user\nDOCUMENT:\n`
          + `{doc items (text / <|vision_bos|><|IMAGE|><|vision_eos|> / <|audio_bos|><|AUDIO|><|audio_eos|>)}`
          + `{ALIGN_PAD_TEXT}`          <-- end of reusable cached KV prefix!
          + `{suffix}` (+ `{partner}` if join)
          + `\nANSWER:<|im_end|>\n<|im_start|>assistant\n`

        When `materialize_only=True`, appends only a single 1-token sentinel (`"X"`)
        after `{ALIGN_PAD_TEXT}` so `usable = len(prompt_ids) - 1 == P_prefix` and
        zero task-suffix tokens ever contaminate the final 16-token block digest.
        """
        is_qwen3 = "qwen3" in self.model_name.lower()
        uses_vision_start = is_qwen3 or "-vl" in self.model_name.lower()
        img_placeholder = (
            "<|vision_start|><|image_pad|><|vision_end|>"
            if uses_vision_start
            else "<|vision_bos|><|IMAGE|><|vision_eos|>"
        )
        aud_placeholder = (
            "<|audio_start|><|audio_pad|><|audio_end|>"
            if is_qwen3
            else "<|audio_bos|><|AUDIO|><|audio_eos|>"
        )

        images: list[Image.Image] = []
        image_uuids: list[str] = []
        audios: list[tuple[np.ndarray, int]] = []
        audio_uuids: list[str] = []

        def _append_doc(d: MultimodalDocument) -> str:
            chunks: list[str] = []
            for it in d.items:
                if it.modality == "text":
                    chunks.append(it.text or "")
                elif it.modality == "image":
                    images.append(it.load_pil_image())
                    image_uuids.append(it.content_hash())
                    chunks.append(img_placeholder)
                elif it.modality == "audio":
                    audios.append(it.load_audio_array())
                    audio_uuids.append(it.content_hash())
                    chunks.append(aud_placeholder)
            return "\n".join(chunks)

        doc_body = _append_doc(doc)
        if materialize_only:
            full_prompt = (
                f"<|im_start|>system\n{SYSTEM_PROMPT}<|im_end|>\n"
                f"<|im_start|>user\nDOCUMENT:\n{doc_body}{ALIGN_PAD_TEXT}X"
            )
        else:
            tail_turn = (
                "\nANSWER:<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
                if is_qwen3 and "omni" not in self.model_name.lower()
                else "\nANSWER:<|im_end|>\n<|im_start|>assistant\n"
            )
            partner_body = ""
            if partner is not None:
                partner_body = "\nDOCUMENT 2:\n" + _append_doc(partner)
            clean_sfx = suffix.lstrip("\r\n")
            full_prompt = (
                f"<|im_start|>system\n{SYSTEM_PROMPT}<|im_end|>\n"
                f"<|im_start|>user\nDOCUMENT:\n{doc_body}{ALIGN_PAD_TEXT}"
                f"{clean_sfx}{partner_body}{tail_turn}"
            )
        req: dict[str, Any] = {"prompt": full_prompt}
        if self.mode == "lmcache_official":
            from lore.vllm.official_lmcache import cache_generation

            if generation := cache_generation():
                req["cache_salt"] = generation
        mm_data: dict[str, Any] = {}
        mm_uuids: dict[str, list[str]] = {}
        if images:
            mm_data["image"] = images[0] if len(images) == 1 else images
            mm_uuids["image"] = image_uuids
        if audios:
            mm_data["audio"] = audios[0] if len(audios) == 1 else audios
            mm_uuids["audio"] = audio_uuids
        if mm_data:
            req["multi_modal_data"] = mm_data
            req["multi_modal_uuids"] = mm_uuids
        return req

    def reset_query_state(self) -> dict[str, Any]:
        from lore.vllm.connector import flush_vllm_kv_stats

        stats: dict[str, Any] = {}
        stats_file = os.environ.get("QUAIL_KV_STATS")
        before = (
            os.path.getsize(stats_file)
            if stats_file and os.path.exists(stats_file)
            else 0
        )
        if self.mode in ("lore", "clore", "clore_worker", "load_all", "lmcache", "materialize"):
            flush_vllm_kv_stats()
        try:
            try:
                self.llm.reset_prefix_cache(reset_connector=True)
            except TypeError:
                self.llm.reset_prefix_cache()
        except Exception:
            pass
        if stats_file and os.path.exists(stats_file) and os.path.getsize(stats_file) > before:
            with open(stats_file) as f:
                f.seek(before)
                lines = [ln.strip() for ln in f if ln.strip()]
            if lines:
                stats = json.loads(lines[-1])
        return stats

    def materialize_documents(
        self, docs: Sequence[MultimodalDocument], dump_lmcache_too: bool = True
    ) -> dict[str, Any]:
        """Materialize exact `.qkv` (`bf16z`) and optional `.lmc` stores for unique docs."""
        from vllm import SamplingParams

        unique: dict[str, MultimodalDocument] = {}
        for d in docs:
            sig = "|".join(f"{it.modality}:{it.content_hash()}" for it in d.items)
            unique.setdefault(sig, d)
        dedup_docs = list(unique.values())
        if not dedup_docs:
            return {"unique_docs": 0, "total_candidate_docs": 0, "materialized_docs": 0}

        contract_bw = kv_store.dump_contract_bw_bps()
        if os.environ.get("QUAIL_KV_SKIP_LMCACHE") == "1" or contract_bw is not None:
            dump_lmcache_too = False

        selected_docs = dedup_docs
        if contract_bw is not None:
            profiles = [
                d.estimate_cost_profile(self.count_text_tokens, patch_factor=self.patch_factor)
                for d in dedup_docs
            ]
            lengths = [p[0] for p in profiles]
            enc_s = [p[1] for p in profiles]
            est_beta = 57344.0 / 1.452  # Qwen2.5-Omni-7B bf16e8 fallback (28L * 2 * 4H * 128D * 2B / 1.452)
            try:
                from lore.core import kv_codec

                mcfg = getattr(self.llm.llm_engine, "model_config", None)
                ccfg = getattr(self.llm.llm_engine, "cache_config", None)
                hf_tc = getattr(mcfg, "hf_text_config", None)
                if hf_tc is not None:
                    L_l = int(getattr(hf_tc, "num_hidden_layers", 28))
                    H_kv = int(getattr(hf_tc, "num_key_value_heads", 4))
                    D_h = int(
                        getattr(hf_tc, "head_dim", 0)
                        or (int(hf_tc.hidden_size) // int(hf_tc.num_attention_heads))
                    )
                    cache_dt = str(getattr(ccfg, "cache_dtype", "auto") or "auto").lower()
                    model_dt = str(getattr(mcfg, "dtype", "bfloat16") or "bfloat16").replace("torch.", "").lower()
                    if "fp8" in cache_dt or "float8" in cache_dt:
                        dt_id = (
                            kv_codec.DTypeId.FP8_E5M2
                            if "e5m2" in cache_dt
                            else kv_codec.DTypeId.FP8_E4M3
                        )
                        elem_b = 1.0
                    elif "float16" in model_dt or "fp16" in model_dt or "half" in model_dt:
                        dt_id = kv_codec.DTypeId.FP16
                        elem_b = 2.0
                    else:
                        dt_id = kv_codec.DTypeId.BF16
                        elem_b = 2.0
                    raw_b = elem_b * L_l * 2 * H_kv * D_h
                    c_active = "bf16" if kv_store.backend_mode() == "lmcache" else kv_store.codec()
                    if c_active in ("bf16", "raw"):
                        est_beta = float(raw_b)
                    elif c_active == "bf16e8" and dt_id == kv_codec.DTypeId.BF16:
                        est_beta = raw_b / 1.452
                    elif c_active in ("bf16z", "bf16zc") and dt_id == kv_codec.DTypeId.BF16:
                        est_beta = raw_b / 1.44
                    elif c_active == "fp8ans":
                        est_beta = raw_b / 1.14
                    else:
                        est_beta = raw_b / kv_codec.EXPECTED_COMPRESSION_RATIO.get(dt_id, 1.0)
            except Exception:
                pass
            keep_idx = kv_store.plan_contract_materialization(
                lengths,
                hw_bandwidth_cap_bps=contract_bw,
                contract_max_suffix_tokens=kv_store.contract_max_suffix_tokens(),
                beta_bytes_per_tok=est_beta,
                encoder_s=enc_s,
            )
            selected_docs = [dedup_docs[i] for i in sorted(keep_idx)]
            if not selected_docs:
                manifest_path = None
                if self.store_dir and os.path.isdir(self.store_dir):
                    manifest_path = kv_store.write_store_manifest(self.store_dir)
                return {
                    "unique_docs": len(dedup_docs),
                    "total_candidate_docs": len(dedup_docs),
                    "materialized_docs": 0,
                    "elapsed_s": 0.0,
                    "lmcache_chunks": 0,
                    "manifest": manifest_path,
                    "connector_stats": {},
                }

        prompts = [
            self._render_prompt_and_mm(d, "", materialize_only=True)
            for d in selected_docs
        ]
        sp = SamplingParams(temperature=0.0, max_tokens=1)
        t0 = time.perf_counter()
        self.llm.generate(prompts, sp, use_tqdm=False)
        st = self.reset_query_state()
        elapsed = time.perf_counter() - t0

        # Optionally also convert `.qkv` files into 256-token `.lmc` chunks so LMCache
        # shares the exact same materialized KV activations! (Skipped when virtual LMCacheSource
        # serves 256-token chunks directly from _manifest.json + .qkv, or when HBM is tight.)
        lmc_chunks = 0
        skip_lmc_disk = os.environ.get("QUAIL_LMC_SKIP_DISK_CONVERT", "").strip().lower() in (
            "1",
            "true",
            "yes",
        )
        if not skip_lmc_disk and dump_lmcache_too and self.store_dir and os.path.isdir(self.store_dir):
            try:
                import torch as _t_chk
                if _t_chk.cuda.is_available() and _t_chk.cuda.mem_get_info()[0] < (8 << 30):
                    print(
                        "[materialize] Free HBM < 8 GiB while vLLM EngineCore is resident; "
                        "skipping disk .lmc conversion (LMCacheSource serves virtual 256-tok chunks from _manifest.json).",
                        flush=True,
                    )
                    skip_lmc_disk = True
            except Exception:
                pass
        if not skip_lmc_disk and dump_lmcache_too and self.store_dir and os.path.isdir(self.store_dir):
            lmc_chunks = convert_qkv_store_to_lmcache(
                self.store_dir, model_spec=os.environ["QUAIL_VLLM_MODEL_SPEC"]
            )
        manifest_path = None
        if self.store_dir and os.path.isdir(self.store_dir):
            manifest_path = kv_store.write_store_manifest(self.store_dir)
        qcol2_out = os.environ.get("QUAIL_KV_QCOL2_OUT_DIR")
        qcol2_manifest = None
        if qcol2_out and self.store_dir and os.path.isdir(self.store_dir):
            import torch

            from lore.core import kv_columnar

            qcol2_manifest = kv_columnar.convert_qkv_dir_to_columnar(
                torch,
                self.store_dir,
                qcol2_out,
                model=os.environ.get("QUAIL_VLLM_MODEL_SPEC"),
            )
        return {
            "unique_docs": len(dedup_docs),
            "total_candidate_docs": len(dedup_docs),
            "materialized_docs": len(selected_docs),
            "elapsed_s": round(elapsed, 3),
            "lmcache_chunks": lmc_chunks,
            "manifest": manifest_path,
            "qcol2_manifest": qcol2_manifest,
            "connector_stats": st,
        }

    def generate_batch(
        self,
        docs: Sequence[MultimodalDocument],
        suffixes: Sequence[str],
        partner_docs: Sequence[MultimodalDocument | None] | None = None,
        max_tokens: int = 16,
        choices: Sequence[str] | None = None,
    ) -> list[str]:
        from vllm import SamplingParams
        from vllm.sampling_params import StructuredOutputsParams

        if not docs:
            return []
        if len(docs) != len(suffixes) or (partner_docs is not None and len(partner_docs) != len(docs)):
            raise ValueError("Expected one suffix and optional partner per document")
        partners = partner_docs or [None] * len(docs)
        prompts = [
            self._render_prompt_and_mm(d, s, p)
            for d, s, p in zip(docs, suffixes, partners)
        ]
        sp_kwargs: dict[str, Any] = dict(temperature=0.0, max_tokens=max_tokens)
        if choices:
            sp_kwargs["structured_outputs"] = StructuredOutputsParams(
                choice=list(choices)
            )
        sp = SamplingParams(**sp_kwargs)
        n_batch = len(prompts)
        # Use the public API by default. The archived wave experiment below
        # depends on the internal EngineCore client and is opt-in.
        if not self.legacy_wave_buffering:
            outputs = self.llm.generate(prompts, sp, use_tqdm=False)
            return self._texts(outputs, n_batch)
        # Buffer `engine_core.add_request` across the `input_processor` loop into
        # anchor-aligned atomic waves:
        #   - Standard batches (`n_batch <= 640`, covering all non-join operators)
        #     flush as 1 atomic wave so `LOREKVConnectorV1` plans the full batch
        #     with zero 1-by-1 drip-feeding.
        #   - Multi-thousand-pair joins (`n_batch > 640`, e.g., 2.6k..10k join pairs)
        #     flush in ~512-request anchor-complete waves so GPU execution starts
        #     after ~0.5s and overlaps 100% with remaining CPU input preprocessing.
        ec = getattr(getattr(self.llm, "llm_engine", None), "engine_core", None)
        orig_add = getattr(ec, "add_request", None) if ec is not None else None
        hint_p = getattr(self, "_wave_hint_path", None)
        if n_batch > 1 and orig_add is None:
            raise RuntimeError("This vLLM version cannot run the legacy buffered wave experiment")
        if n_batch > 1:
            wave_sizes: list[int] = []
            if n_batch <= 640:
                wave_sizes.append(n_batch)
            else:
                prev_end = 0
                for idx_d in range(n_batch):
                    span_len = idx_d + 1 - prev_end
                    is_last = idx_d + 1 == n_batch
                    anc_boundary = is_last or (
                        docs[idx_d + 1].doc_id != docs[idx_d].doc_id
                    )
                    if is_last or (span_len >= 512 and anc_boundary) or span_len >= 1024:
                        wave_sizes.append(span_len)
                        prev_end = idx_d + 1

            staged_reqs: list[Any] = []
            wave_cursor = 0

            def _flush_staged() -> None:
                nonlocal wave_cursor
                if not staged_reqs:
                    return
                c_len = len(staged_reqs)
                self._wave_seq = getattr(self, "_wave_seq", 0) + 1
                if hint_p:
                    try:
                        tmp_h = f"{hint_p}.tmp"
                        with open(tmp_h, "w") as hf:
                            hf.write(f"{self._wave_seq} {c_len}\n")
                        os.replace(tmp_h, hint_p)
                    except OSError:
                        pass
                for r_item in staged_reqs:
                    orig_add(r_item)
                staged_reqs.clear()
                if wave_cursor + 1 < len(wave_sizes):
                    wave_cursor += 1

            # Pre-publish first wave size before the first request can arrive
            if hint_p and wave_sizes:
                try:
                    tmp_h = f"{hint_p}.tmp"
                    with open(tmp_h, "w") as hf:
                        hf.write(f"{getattr(self, '_wave_seq', 0) + 1} {wave_sizes[0]}\n")
                    os.replace(tmp_h, hint_p)
                except OSError:
                    pass

            def _buffered_add(req_obj: Any) -> None:
                staged_reqs.append(req_obj)
                if len(staged_reqs) >= wave_sizes[wave_cursor]:
                    _flush_staged()

            ec.add_request = _buffered_add  # type: ignore[method-assign]
            try:
                outputs = self.llm.generate(prompts, sp, use_tqdm=False)
            finally:
                if staged_reqs:
                    _flush_staged()
                ec.add_request = orig_add  # type: ignore[method-assign]
        else:
            if hint_p:
                try:
                    self._wave_seq = getattr(self, "_wave_seq", 0) + 1
                    with open(hint_p, "w") as hf:
                        hf.write(f"{self._wave_seq} {n_batch}\n")
                except OSError:
                    pass
            outputs = self.llm.generate(prompts, sp, use_tqdm=False)
        return self._texts(outputs, n_batch)

    @staticmethod
    def _texts(outputs, expected):
        if len(outputs) != expected or any(not o.outputs for o in outputs):
            raise RuntimeError("Incomplete vLLM generation batch")
        return [o.outputs[0].text.strip() for o in outputs]


def convert_qkv_store_to_lmcache(store_dir: str, model_spec: str) -> int:
    """Populate missing 256-token `.lmc` chunks in `store_dir` from `.qkv`+`.meta` files
    when raw/CPU-decodable, or verify existing `.lmc` chunks.
    """
    import torch

    written = 0
    for entry in os.scandir(store_dir):
        if not entry.name.endswith(".meta"):
            continue
        with open(entry.path) as mf:
            meta = json.load(mf)
        tokens = int(meta.get("tokens", 0))
        b256 = meta.get("b256") or (meta.get("b16_chain") or [])[15::16]
        if tokens < kv_store.LMCACHE_CHUNK or not b256:
            continue
        qkv_path = os.path.join(store_dir, meta["name"])
        if not os.path.exists(qkv_path):
            continue
        if all(os.path.exists(os.path.join(store_dir, f"{dg}.lmc")) for dg in b256):
            continue
        # Only convert directly if chunks aren't already dumped via LMCacheKVConnectorV1
        with open(qkv_path, "rb") as qf:
            raw = qf.read()
        if raw[:4] == kv_store.MAGIC3:
            continue
        _, p_hdr, layers, heads, dim, cid = kv_store._HDR.unpack_from(raw, 0)
        ext = kv_store._EXT.unpack_from(raw, kv_store._HDR.size)
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        if cid in kv_store.GPU_ANS_CODECS and dev != "cuda":
            continue
        buf = torch.frombuffer(bytearray(raw[kv_store.HEADER_BYTES :]), dtype=torch.uint8).to(dev)
        kv = kv_store.decode(torch, buf, cid, layers, heads, dim, p_hdr, ext)
        # Reconstruct LMCache chunk files keyed by b256 if stored in meta
        total = len(b256) * kv_store.LMCACHE_CHUNK
        tm = kv[:, :, :total].permute(2, 0, 1, 3, 4).contiguous()
        for idx, dg in enumerate(b256):
            cpath = os.path.join(store_dir, f"{dg}.lmc")
            if not os.path.exists(cpath):
                chunk_bytes = tm[
                    idx * kv_store.LMCACHE_CHUNK : (idx + 1) * kv_store.LMCACHE_CHUNK
                ].contiguous().view(torch.uint8).cpu().numpy().tobytes()
                with open(cpath, "wb") as f:
                    f.write(chunk_bytes)
                written += 1
        del tm, kv, buf
    return written


class LORESemanticRuntime:
    """Engine-decoupled DuckDB + 5-Operator Multimodal Semantic Query Runtime."""

    def __init__(self, backend: MultimodalBackendBase) -> None:
        self.backend = backend
        self.con = duckdb.connect(":memory:")
        self.history: list[BatchMetrics] = []

    def begin_query(self) -> None:
        self.history.clear()

    def end_query(self) -> dict[str, Any]:
        st = self.backend.reset_query_state()
        tot_w = round(sum(m.wall_s for m in self.history), 4)
        return {
            "total_operator_wall_s": tot_w,
            "wall_s": tot_w,
            "total_llm_calls": sum(m.num_requests for m in self.history),
            "operators": [
                dict(
                    operator=m.operator,
                    label=m.label,
                    calls=m.num_requests,
                    wall_s=round(m.wall_s, 4),
                )
                for m in self.history
            ],
            "kv_stats": st,
        }

    # ---- 1. SEM_FILTER -----------------------------------------------------
    def sem_filter(
        self,
        docs: Sequence[MultimodalDocument],
        question: str | Sequence[str],
        label: str = "filter",
    ) -> list[bool]:
        if not docs:
            return []
        questions = (
            [question] * len(docs) if isinstance(question, str) else list(question)
        )
        suffixes = [
            f"Evaluate TRUE or FALSE for the following condition:\n{q}\nRespond with TRUE or FALSE only."
            for q in questions
        ]
        t0 = time.perf_counter()
        raw = self.backend.generate_batch(
            docs, suffixes, max_tokens=4, choices=["TRUE", "FALSE"]
        )
        dt = time.perf_counter() - t0
        self.history.append(BatchMetrics("SEM_FILTER", label, len(docs), dt))
        return [r.strip().upper().startswith("T") for r in raw]

    # ---- 2. SEM_CLASSIFY ---------------------------------------------------
    def sem_classify(
        self,
        docs: Sequence[MultimodalDocument],
        instruction: str,
        categories: Sequence[str],
        descriptions: dict[str, str] | None = None,
        label: str = "classify",
    ) -> list[str]:
        if not docs:
            return []
        cat_block = "\n".join(
            f"- {c}: {descriptions[c]}" if descriptions and c in descriptions else f"- {c}"
            for c in categories
        )
        sfx = f"{instruction}\nCategories:\n{cat_block}\nRespond with the exact category name only."
        t0 = time.perf_counter()
        raw = self.backend.generate_batch(
            docs, [sfx] * len(docs), max_tokens=16, choices=list(categories)
        )
        dt = time.perf_counter() - t0
        self.history.append(BatchMetrics("SEM_CLASSIFY", label, len(docs), dt))
        cat_lookup = {c.lower(): c for c in categories}
        out: list[str] = []
        for r in raw:
            clean = r.strip()
            if clean in categories:
                out.append(clean)
            elif clean.lower() in cat_lookup:
                out.append(cat_lookup[clean.lower()])
            else:
                matched = next(
                    (c for c in categories if c.lower() in clean.lower()),
                    categories[0],
                )
                out.append(matched)
        return out

    # ---- 3. SEM_MAP / EXTRACT ----------------------------------------------
    def sem_map(
        self,
        docs: Sequence[MultimodalDocument],
        instruction: str | Sequence[str],
        max_tokens: int = 64,
        label: str = "map",
    ) -> list[str]:
        if not docs:
            return []
        insts = (
            [instruction] * len(docs)
            if isinstance(instruction, str)
            else list(instruction)
        )
        t0 = time.perf_counter()
        raw = self.backend.generate_batch(docs, insts, max_tokens=max_tokens)
        dt = time.perf_counter() - t0
        self.history.append(BatchMetrics("SEM_MAP", label, len(docs), dt))
        return [r.strip() for r in raw]

    # ---- 4. SEM_SCORE / RANK -----------------------------------------------
    def sem_score(
        self,
        docs: Sequence[MultimodalDocument],
        rubric: str | Sequence[str],
        min_score: int = 1,
        max_score: int = 5,
        label: str = "score",
    ) -> list[float]:
        if not docs:
            return []
        choices = [str(v) for v in range(min_score, max_score + 1)]
        rubrics = [rubric] * len(docs) if isinstance(rubric, str) else list(rubric)
        suffixes = [
            f"{rb}\nRespond with a single integer score from {min_score} to {max_score}."
            for rb in rubrics
        ]
        t0 = time.perf_counter()
        raw = self.backend.generate_batch(
            docs, suffixes, max_tokens=4, choices=choices
        )
        dt = time.perf_counter() - t0
        self.history.append(BatchMetrics("SEM_SCORE", label, len(docs), dt))
        scores: list[float] = []
        mid = 0.5 * (min_score + max_score)
        for r in raw:
            m = re.search(r"-?\d+(?:\.\d+)?", r)
            val = float(m.group(0)) if m else mid
            scores.append(max(float(min_score), min(float(max_score), val)))
        return scores

    # ---- 5. SEM_JOIN (with Cost-Based Cross-Modal Anchor Orientation) ------
    def sem_join(
        self,
        left_docs: Sequence[MultimodalDocument],
        right_docs: Sequence[MultimodalDocument],
        predicate_left_anchor: str,
        predicate_right_anchor: str | None = None,
        candidate_pairs: Sequence[tuple[int, int]] | None = None,
        limit: int | None = None,
        label: str = "join",
    ) -> tuple[list[tuple[int, int]], str]:
        """Execute a semantic join over `(left_idx, right_idx)` candidate pairs.

        Preserves strict written left-anchor prompt order by default (`QUAIL_LORE_JOIN_FLIP=0`)
        for bit-exactness; when `QUAIL_LORE_JOIN_FLIP=1`, selects the higher-cost side
        (`p_i = e_m + a1 L + a2 L^2`) as the cached Anchor prefix `[sys][Anchor][align_pad]`
        and groups pairs by Anchor so each Anchor's KV stays hot in GPU HBM across probes.

        Returns `(matched_pairs, chosen_anchor_side)`.
        """
        if not left_docs or not right_docs:
            return [], "left"

        pairs = (
            list(candidate_pairs)
            if candidate_pairs is not None
            else [(i, j) for i in range(len(left_docs)) for j in range(len(right_docs))]
        )
        if not pairs:
            return [], "left"

        l_profiles = [
            d.estimate_cost_profile(
                self.backend.count_text_tokens, self.backend.patch_factor
            )
            for d in left_docs
        ]
        r_profiles = [
            d.estimate_cost_profile(
                self.backend.count_text_tokens, self.backend.patch_factor
            )
            for d in right_docs
        ]
        if (lore_env("QUAIL_LORE_JOIN_FLIP", "0") or "0") != "1":
            anchor_side = "left"
        else:
            anchor_side = kv_store.choose_join_anchor_side(
                left_lengths=[p[0] for p in l_profiles],
                right_lengths=[p[0] for p in r_profiles],
                left_encoder_s=[p[1] for p in l_profiles],
                right_encoder_s=[p[1] for p in r_profiles],
            )

        # Group candidate pairs by Anchor index so Anchor KV is reused contiguously
        if anchor_side == "right":
            pairs_sorted = sorted(pairs, key=lambda ij: (ij[1], ij[0]))
            anc_docs = [right_docs[j] for _, j in pairs_sorted]
            ptr_docs = [left_docs[i] for i, _ in pairs_sorted]
            pred = predicate_right_anchor or predicate_left_anchor
        else:
            anchor_side = "left"
            pairs_sorted = sorted(pairs, key=lambda ij: (ij[0], ij[1]))
            anc_docs = [left_docs[i] for i, _ in pairs_sorted]
            ptr_docs = [right_docs[j] for _, j in pairs_sorted]
            pred = predicate_left_anchor

        sfx = (
            f"Evaluate TRUE or FALSE for the following join condition between DOCUMENT "
            f"and DOCUMENT 2:\n{pred}\nRespond with TRUE or FALSE only."
        )

        matched: list[tuple[int, int]] = []
        t0 = time.perf_counter()
        calls_run = 0
        # Under LIMIT, step in waves to permit early stopping while preserving batching
        wave_size = max(64, limit * 8) if limit else len(pairs_sorted)
        for offset in range(0, len(pairs_sorted), wave_size):
            sl = slice(offset, offset + wave_size)
            sub_pairs = pairs_sorted[sl]
            raw = self.backend.generate_batch(
                anc_docs[sl],
                [sfx] * len(sub_pairs),
                partner_docs=ptr_docs[sl],
                max_tokens=4,
                choices=["TRUE", "FALSE"],
            )
            calls_run += len(sub_pairs)
            for ij, ans in zip(sub_pairs, raw):
                if ans.strip().upper().startswith("T"):
                    matched.append(ij)
                    if limit and len(matched) >= limit:
                        break
            if limit and len(matched) >= limit:
                break

        dt = time.perf_counter() - t0
        self.history.append(
            BatchMetrics(f"SEM_JOIN({anchor_side})", label, calls_run, dt)
        )
        return matched, anchor_side
