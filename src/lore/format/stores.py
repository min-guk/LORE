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

import os
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import torch

from lore.config import CodecName, LOREConfig
from lore.core import kv_columnar, kv_store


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

    def key_of(self, token_ids: Sequence[int]) -> str:
        return kv_store.key_of(list(token_ids), self.salted_model)

    def filename_of(self, token_ids: Sequence[int]) -> str:
        return f"{self.key_of(token_ids)}.qkv"

    def exists(self, token_ids: Sequence[int]) -> bool:
        fname = self.filename_of(token_ids)
        if not self.root_dir.startswith("s3://"):
            return (Path(self.root_dir) / fname).is_file()
        return bool(self._source is not None and self._source.exists(fname))

    def size(self, token_ids: Sequence[int]) -> int:
        fname = self.filename_of(token_ids)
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
    ) -> torch.Tensor | None:
        """Load and decode `[L, 2, P, H_kv, D]` KV tensor for `token_ids`, or None if absent."""
        fname = self.filename_of(token_ids)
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
            return out[0][1]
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
        return cls(idx, raw_model_name=model, dtype=dtype)

    @classmethod
    def write(
        cls,
        dst_dir: str | Path,
        records: Sequence[tuple[Sequence[int], torch.Tensor]],
        *,
        model: str = "default",
        codec: str = "bf16zc",
        row_group_tokens: int = 16384,
        config: LOREConfig | None = None,
    ) -> "QCOL2Dataset":
        """Directly write `[(token_ids, kv_tensor [L, 2, P, H_kv, D]), ...]` into a `QCOL2` dataset
        in one pass (`0` intermediate `.qkv` files) via `ColumnarWriteThroughSpooler`.
        """
        if not records:
            raise ValueError("records must be non-empty to build a QCOL2Dataset")
        dst = str(dst_dir)
        first_kv = records[0][1]
        if first_kv.ndim != 5 or first_kv.shape[1] != 2:
            raise ValueError(
                f"Expected 5D [L, 2, P, H_kv, D] KV tensors, got {tuple(first_kv.shape)}"
            )
        layers, _, _, heads, dim = (int(x) for x in first_kv.shape)
        dt = first_kv.dtype
        salted = kv_store.salted_model_id(model, dt)
        local_dir, s3_url, target_id = kv_store._resolve_dump_targets(dst)
        if local_dir:
            os.makedirs(local_dir, exist_ok=True)

        ctx = config.activate() if config is not None else kv_columnar.contextlib.nullcontext()
        with ctx:
            spooler = kv_columnar.ColumnarWriteThroughSpooler(
                torch,
                target_id=f"{target_id}:{id(records)}",
                local_dir=local_dir,
                s3_url=s3_url,
                model=salted,
                codec=codec,
                layers=layers,
                heads=heads,
                dim=dim,
                rg_tokens=int(row_group_tokens),
            )
            for tok_ids, kv in records:
                p_tok = int(kv.shape[2])
                if p_tok != len(tok_ids):
                    raise ValueError(
                        f"Token count mismatch: len(token_ids)={len(tok_ids)} vs kv.shape[2]={p_tok}"
                    )
                stem = kv_store.key_of(list(tok_ids), salted)
                raw_b = layers * 2 * p_tok * heads * dim * int(kv.element_size())
                wait_s = spooler.try_claim(stem, raw_b)
                if wait_s < 0.0:
                    continue
                host_kv = kv.detach().to(device="cpu", dtype=torch.bfloat16).contiguous()
                spooler.enqueue(stem, p_tok, host_kv, None, raw_b)
            spooler.finalize_and_upload()

        return cls.open(local_dir or dst, model=model, dtype=dt)

    @property
    def salted_model(self) -> str:
        if self.index.model:
            return str(self.index.model)
        return kv_store.salted_model_id(self._raw_model or "default", self._dtype)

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
        k_salted = kv_store.key_of(list(token_ids), self.salted_model)
        if self.index.has_key(k_salted):
            return k_salted
        if self._raw_model is not None:
            k_raw = kv_store.key_of(list(token_ids), self._raw_model)
            if self.index.has_key(k_raw):
                return k_raw
        return k_salted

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
            "raw_bytes": tot_raw,
            "compression_ratio": round(tot_raw / max(1, tot_stored), 3),
        }
