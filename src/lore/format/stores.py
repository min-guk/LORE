"""`lore.format.stores`: Clean open-format APIs for `.qkv3` (Row-Major TBP-ANS) and `.qcol2` (Layer-Major Columnar).

Exposes Lance/Parquet-style dataset and store classes over LORE's physical storage formats
without requiring any `StageExecutor`, `KVArena`, or global environment variables:
  - `QKV3Store`: Multi-dtype lossless TBP-ANS (`bf16e8`, `fp16e5`, `fp8e4x2`, `fp32e8`, `int8zz`, `raw`)
    per-document KV object store.
  - `QCOL2Dataset`: 4KiB-aligned length-sorted Row-Group layer-major (`layer_00..{L-1}.qcol`)
    columnar KV dataset supporting direct zero-intermediate creation (`QCOL2Dataset.write`),
    `bf16zc` GIL-free multi-threaded C/OpenMP+Zstd compression, `bf16z` GPU ANS, and `bf16` raw.
"""

from __future__ import annotations

import contextlib
import os
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any

import torch

from lore.config import CodecName, LOREConfig
from lore.core import kv_columnar, kv_store


MediaSpans = Sequence[tuple[str, int, int, str]]


class QKV3Store:
    """Clean object-store interface over lossless `.qkv` (`QKV1` / `QKV3`) KV records."""

    def __init__(
        self,
        root_dir: str | Path,
        *,
        model: str = "default",
        codec: CodecName = "bf16e8",
        dtype: torch.dtype = torch.bfloat16,
    ) -> None:
        self.root_dir = str(root_dir)
        self.model = model
        self.codec: CodecName = codec
        self.dtype = dtype
        if not self.root_dir.startswith("s3://"):
            Path(self.root_dir).mkdir(parents=True, exist_ok=True)
        self._source = kv_store.open_source(self.root_dir)

    @property
    def salted_model(self) -> str:
        return kv_store.salted_model_id(self.model, self.dtype)

    def key_of(self, token_ids: Sequence[int], *, mm_spans: MediaSpans = ()) -> str:
        return kv_store.key_of(kv_store.mm_augmented_token_ids(token_ids, mm_spans), self.salted_model)

    def filename_of(self, token_ids: Sequence[int], *, mm_spans: MediaSpans = ()) -> str:
        return f"{self.key_of(token_ids, mm_spans=mm_spans)}.qkv"

    def exists(self, token_ids: Sequence[int], *, mm_spans: MediaSpans = ()) -> bool:
        fname = self.filename_of(token_ids, mm_spans=mm_spans)
        if not self.root_dir.startswith("s3://"):
            return (Path(self.root_dir) / fname).is_file()
        return bool(self._source is not None and self._source.exists(fname))

    def size(self, token_ids: Sequence[int], *, mm_spans: MediaSpans = ()) -> int:
        fname = self.filename_of(token_ids, mm_spans=mm_spans)
        if not self.root_dir.startswith("s3://"):
            p = Path(self.root_dir) / fname
            return p.stat().st_size if p.is_file() else 0
        if self._source is not None and self._source.exists(fname):
            return int(self._source.size(fname))
        return 0

    def put(
        self,
        token_ids: Sequence[int],
        kv_tensor: torch.Tensor,
        *,
        mm_spans: Sequence[tuple[str, int, int, str]] = (),
        async_write: bool = False,
    ) -> tuple[str, int]:
        """Encode and persist `[L, 2, P, H_kv, D]` `kv_tensor` into the store."""
        if kv_tensor.ndim != 5 or kv_tensor.shape[1] != 2:
            raise ValueError(
                f"Expected 5D [L, 2, P, H_kv, D] KV tensor, got shape {tuple(kv_tensor.shape)}"
            )
        if kv_tensor.shape[2] != len(token_ids) or kv_tensor.dtype != self.dtype:
            raise ValueError("KV token count or dtype does not match the key")
        fname, nbytes = kv_store.dump_kv_tensor(
            torch,
            kv_tensor,
            list(token_ids),
            dump_to=self.root_dir,
            model=self.model,
            codec_name=self.codec,
            mm_spans=list(mm_spans),
            async_write=async_write,
        )
        return fname, int(nbytes)

    def get(
        self,
        token_ids: Sequence[int],
        *,
        device: str | torch.device = "cpu",
        mm_spans: MediaSpans = (),
    ) -> torch.Tensor | None:
        """Load and decode `[L, 2, P, H_kv, D]` KV tensor for `token_ids`, or None if absent."""
        fname = self.filename_of(token_ids, mm_spans=mm_spans)
        if not self.root_dir.startswith("s3://"):
            p = Path(self.root_dir) / fname
            if not p.is_file():
                return None
            blob = p.read_bytes()
        elif self._source is not None:
            if not self._source.exists(fname):
                return None
            sz = int(self._source.size(fname))
            buf = bytearray(sz)
            self._source.read_into(fname, memoryview(buf))
            blob = bytes(buf)
        else:
            return None
        out = kv_store.decode_qkv_file_bytes(torch, blob, device=device)
        if isinstance(out, list):
            raise ValueError("Multi-group QKV3 requires kv_store.decode_qkv_file_bytes")
        return out

    def to_qcol2(
        self,
        dst_dir: str | Path,
        *,
        codec: Literal_QCOL_Codec = "bf16zc",
        row_group_tokens: int = 16384,
        device: str = "cpu",
    ) -> "QCOL2Dataset":
        """Convert this row-major `.qkv` directory into a 4KiB-aligned `QCOL2` columnar dataset."""
        kv_columnar.convert_qkv_dir_to_columnar(
            torch,
            self.root_dir,
            str(dst_dir),
            codec=codec,
            model=self.salted_model,
            device=device,
            rg_tokens=row_group_tokens,
        )
        return QCOL2Dataset.open(dst_dir, model=self.model, dtype=self.dtype)


Literal_QCOL_Codec = str  # "bf16" | "bf16zc" | "bf16z"


class QCOL2Dataset:
    """4KiB-aligned Row-Group Layer-Major (`QCOL2`) Columnar KV Dataset."""

    def __init__(
        self,
        index: kv_columnar.ColumnarIndex,
        *,
        raw_model_name: str | None = None,
        dtype: torch.dtype = torch.bfloat16,
    ) -> None:
        self.index = index
        self.root = index.root
        self.source = index.source
        self._raw_model = raw_model_name
        self._dtype = dtype
        self._salted_model = (
            str(index.model)
            if index.model
            else kv_store.salted_model_id(raw_model_name or "default", dtype)
        )

    @classmethod
    def open(
        cls,
        root_dir: str | Path,
        *,
        model: str | None = None,
        dtype: torch.dtype = torch.bfloat16,
    ) -> "QCOL2Dataset":
        root = str(root_dir)
        idx = kv_columnar.open_columnar_index(root)
        if idx is None:
            raise FileNotFoundError(f"No valid QCOL1/QCOL2 manifest found at {root!r}")
        if model and idx.model and idx.model != kv_store.salted_model_id(model, dtype):
            raise ValueError(f"Model mismatch for QCOL2 store: {idx.model!r} vs {model!r}")
        return cls(idx, raw_model_name=model, dtype=dtype)

    @classmethod
    def write(
        cls,
        dst_dir: str | Path,
        records: Iterable[tuple[Sequence[int], torch.Tensor]],
        *,
        model: str = "default",
        codec: str = "bf16zc",
        row_group_tokens: int = 16384,
        config: LOREConfig | None = None,
    ) -> "QCOL2Dataset":
        """Directly write `[(token_ids, kv_tensor [L, 2, P, H_kv, D]), ...]` into a `QCOL2` dataset
        in one pass (`0` intermediate `.qkv` files) via `ColumnarWriteThroughSpooler`.
        """
        if codec not in ("bf16", "bf16z", "bf16zc") or row_group_tokens <= 0:
            raise ValueError("QCOL2 requires bf16, bf16z or bf16zc and a positive row group size")
        dst = str(dst_dir)
        ctx = config.activate() if config is not None else contextlib.nullcontext()
        with ctx:
            local_dir, s3_url, target_id = kv_store._resolve_dump_targets(dst)
            if local_dir:
                os.makedirs(local_dir, exist_ok=True)
                # Skipping existing keys while replacing the layer files loses the old rows.
                if (Path(local_dir) / kv_columnar.MANIFEST_FILE).exists():
                    raise FileExistsError(f"QCOL2 dataset already exists at {local_dir}")
            spooler = None
            salted = kv_store.salted_model_id(model, torch.bfloat16)
            try:
                for tok_ids, kv in records:
                    if kv.ndim != 5 or kv.shape[1] != 2 or kv.dtype != torch.bfloat16:
                        raise ValueError("QCOL2 requires BF16 [layers, 2, tokens, heads, dim]")
                    p_tok = len(tok_ids)
                    if p_tok == 0 or kv.shape[2] != p_tok:
                        raise ValueError("KV token count must match the nonempty prefix")
                    if spooler is None:
                        layers, _, _, heads, dim = kv.shape
                        spooler = kv_columnar.ColumnarWriteThroughSpooler(
                            torch, target_id=f"{target_id}:{id(records)}",
                            local_dir=local_dir, s3_url=s3_url, model=salted, codec=codec,
                            layers=layers, heads=heads, dim=dim, rg_tokens=row_group_tokens,
                        )
                    if kv.shape != (layers, 2, p_tok, heads, dim):
                        raise ValueError("Inconsistent QCOL2 layer or head geometry")
                    stem = kv_store.key_of(list(tok_ids), salted)
                    raw_bytes = kv.numel() * kv.element_size()
                    if spooler.try_claim(stem, raw_bytes) >= 0:
                        # Keep the source live only until the async D2H copy has been issued.
                        event = None
                        if kv.is_cuda:
                            host = torch.empty(kv.shape, dtype=kv.dtype, pin_memory=True)
                            host.copy_(kv.detach(), non_blocking=True)
                            event = torch.cuda.current_stream(kv.device).record_event()
                        else:
                            host = kv.detach().cpu().contiguous()
                        spooler.enqueue(stem, p_tok, host, event, raw_bytes)
                        del host
                    del kv
                if spooler is None:
                    raise ValueError("records must be non-empty to build a QCOL2Dataset")
                spooler.finalize_and_upload()
            except BaseException:
                if spooler is not None:
                    spooler.abort()
                raise
            return cls.open(local_dir or dst, model=model)

    @property
    def salted_model(self) -> str:
        return self._salted_model

    @property
    def num_documents(self) -> int:
        return len(self.index.keys)

    @property
    def num_row_groups(self) -> int:
        return int(self.index.num_rgs)

    @property
    def layers(self) -> int:
        return int(self.index.layers)

    @property
    def heads(self) -> int:
        return int(self.index.heads)

    @property
    def dim(self) -> int:
        return int(self.index.dim)

    @property
    def codec(self) -> str:
        return str(self.index.codec)

    def key_of(self, token_ids: Sequence[int]) -> str:
        toks = token_ids if isinstance(token_ids, list) else list(token_ids)
        k_salted = kv_store.key_of(toks, self._salted_model)
        if k_salted in self.index.key_to_doc:
            return k_salted
        if self._raw_model is not None:
            k_raw = kv_store.key_of(toks, self._raw_model)
            if k_raw in self.index.key_to_doc:
                return k_raw
        return k_salted

    def lookup_doc_index(self, token_ids: Sequence[int]) -> int | None:
        toks = token_ids if isinstance(token_ids, list) else list(token_ids)
        key_to_doc = self.index.key_to_doc
        d_idx = key_to_doc.get(kv_store.key_of(toks, self._salted_model))
        if d_idx is not None:
            return d_idx
        if self._raw_model is not None:
            return key_to_doc.get(kv_store.key_of(toks, self._raw_model))
        return None

    def has(self, token_ids: Sequence[int]) -> bool:
        return bool(self.index.has_key(self.key_of(token_ids)))

    def doc_index(self, token_ids: Sequence[int]) -> int:
        return int(self.index.doc_index(self.key_of(token_ids)))

    def doc_tokens(self, token_ids: Sequence[int]) -> int:
        return int(self.index.tokens[self.doc_index(token_ids)])

    def doc_stored_bytes(self, token_ids: Sequence[int]) -> int:
        return int(self.index.total_bytes(self.key_of(token_ids)))

    def read_document(
        self,
        token_ids: Sequence[int],
        *,
        device: str | torch.device = "cpu",
    ) -> torch.Tensor:
        """Read back one document's `[L, 2, P, H_kv, D]` tensor across all `L` layer slabs."""
        return self.index.read_single_doc_kv(torch, self.key_of(token_ids), device=str(device))

    def summary(self) -> dict[str, Any]:
        tot_stored = int(self.index.offsets[:, :, 1].sum())
        tot_tok = int(self.index.tokens.sum())
        tot_raw = tot_tok * self.layers * 2 * self.heads * self.dim * 2
        return {
            "format": self.index.format,
            "root": self.root,
            "model": self.index.model,
            "codec": self.codec,
            "layers": self.layers,
            "heads": self.heads,
            "dim": self.dim,
            "num_documents": self.num_documents,
            "num_row_groups": self.num_row_groups,
            "total_tokens": tot_tok,
            "stored_bytes": tot_stored,
            "aligned_layer_bytes": int(((self.index.offsets[:, :, 1] + 4095) // 4096 * 4096).sum()),
            "raw_bytes": tot_raw,
            "compression_ratio": round(tot_raw / max(1, tot_stored), 3),
        }
