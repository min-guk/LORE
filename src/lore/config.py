"""`lore.config`: Explicit, immutable, thread/task-scoped configuration for `lore-kv`.

Replaces scattered global environment variables (`os.environ`) with typed configuration
dataclasses (`LOREConfig`, `StorageConfig`, `PlannerConfig`, `CLOREConfig`, `EarlyExitConfig`).
Multiple `LOREConfig` instances can run concurrently in the same process via `with cfg.activate():`
without polluting `os.environ`.
"""

from __future__ import annotations

import contextlib
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal

# Connector provenance is distinct from the shared cost and admission policy.
# v3 keeps the physical start of a record separate from its priced start.
VLLM_RESTORE_VERSION = "bounded-wave-v3"

CodecName = Literal[
    "bf16e8",
    "bf16z",
    "bf16zc",
    "bf16",
    "tbp",
    "raw",
    "fp16e5",
    "fp16p8",
    "fp8e4x2",
    "fp8ans",
    "fp32e8",
    "int8zz",
]
PlanPolicy = Literal["calibrated", "cost", "all", "none"]
ColumnarPolicy = Literal["off", "auto", "force"]
ColumnarExecMode = Literal["auto", "fast", "memory_efficient"]
EarlyExitPolicy = Literal["off", "auto", "logit_lens", "pilot_ltt", "pilot_crc"]


def primary_policy_env() -> dict[str, str]:
    """Shared BF16 LORE settings for the primary Quail and vLLM comparisons.

    ADAPTIVE enables speculative reads for *all* planned prefills. Throughput-
    driven promotion of pending work uses the normal native replanning path.
    """
    return {
        "LORE_KV_SELECTOR": "native",
        "LORE_KV_BF16_ONLY": "1",
        "LORE_KV_CONTRACT_LOOKAHEAD": "1",
        "LORE_KV_REUSE_PARENTS": "1",
        "QUAIL_KV_PLAN": "calibrated",
        "QUAIL_KV_REQUIRE_PROFILE": "1",
        "QUAIL_KV_PLAN_SUFFIX": "1",
        "QUAIL_KV_REPLAN": "1",
        "QUAIL_KV_PREFETCH": "1",
        "QUAIL_KV_ADAPTIVE": "0",
        "QUAIL_KV_FALLBACK": "1",
        "QUAIL_KV_NAIVE_OVERLAP": "0",
        "QUAIL_KV_RESTORE_STREAM": "1",
        "QUAIL_KV_CODEC": "bf16e8",
    }


def primary_policy_manifest() -> dict[str, Any]:
    """Make the shared policy reproducible independently of block layouts."""
    import hashlib

    root = Path(__file__).parent / "core"
    hashes = {
        name: hashlib.sha256((root / name).read_bytes()).hexdigest()
        for name in ("kv_policy.py", "kv_branch_store.py", "kv_store.py", "kv_overlap.py",
                     "profile_context.py", "hybrid_calibration.py")
    }
    return {"settings": primary_policy_env(), "sources": hashes}


@dataclass(frozen=True)
class StorageConfig:
    """Physical KV storage, compression, and tiered cache settings."""

    store_dir: str | None = None
    dump_dir: str | None = None
    codec: CodecName = "bf16e8"
    direct_io: bool = False
    ssd_cache_dir: str | None = None
    ssd_capacity_gb: float = 6.0
    s3_client: Literal["crt", "boto3"] = "crt"
    s3_slabs: bool = True
    s3_coalesce: bool = True
    pinned_pool_gb: float | None = None
    stats_jsonl_path: str | None = None


@dataclass(frozen=True)
class PlannerConfig:
    """Batch & multi-query cost-based optimization policy."""

    mode: PlanPolicy = "calibrated"
    enable_tree_dp: bool = True
    enable_join_anchor_flip: bool = False
    min_join_reuse_degree: int = 2
    contract_max_suffix_tokens: int = 256
    hbm_headroom_gb: float = 6.25


@dataclass(frozen=True)
class EarlyExitConfig:
    """Distribution-free statistical early-exit (`LTT` / `CRC`) configuration."""

    mode: EarlyExitPolicy = "off"
    alpha: float = 0.02
    delta: float = 0.05
    pilot_docs: int = 32
    auto_gain_ratio: float = 1.25
    checkpoints: tuple[int, ...] = ()


@dataclass(frozen=True)
class CLOREConfig:
    """Columnar Layer-Major (`QCOL2`) O(1) 2-layer execution configuration (disabled by default)."""

    policy: ColumnarPolicy = "off"
    execution_mode: ColumnarExecMode = "auto"
    layer_slab_gb: float = 2.0
    hbm_cache_gb: float = 0.0
    row_group_tokens: int = 16384
    prefetch_layers: int | None = None
    max_suffix_tokens: int = 16384
    qcol_to_paged_mode: Literal["auto", "rolling", "async", "wave", "off"] = "auto"


@dataclass(frozen=True)
class LOREConfig:
    """Top-level immutable configuration for a LORE / CLORE engine or session."""

    storage: StorageConfig = field(default_factory=StorageConfig)
    planner: PlannerConfig = field(default_factory=PlannerConfig)
    clore: CLOREConfig = field(default_factory=CLOREConfig)
    early_exit: EarlyExitConfig = field(default_factory=EarlyExitConfig)
    model_spec: str | None = None

    @classmethod
    def create(
        cls,
        *,
        store_dir: str | None = None,
        dump_dir: str | None = None,
        codec: CodecName = "bf16e8",
        plan_mode: PlanPolicy = "calibrated",
        columnar: ColumnarPolicy = "off",
        columnar_exec_mode: ColumnarExecMode = "auto",
        layer_slab_gb: float = 2.0,
        hbm_cache_gb: float = 0.0,
        row_group_tokens: int = 16384,
        early_exit_mode: EarlyExitPolicy = "off",
        early_exit_alpha: float = 0.02,
        direct_io: bool = False,
        ssd_cache_dir: str | None = None,
        stats_jsonl_path: str | None = None,
        model_spec: str | None = None,
    ) -> "LOREConfig":
        """Ergonomic flat constructor for common LORE & CLORE configurations."""
        return cls(
            storage=StorageConfig(
                store_dir=store_dir,
                dump_dir=dump_dir,
                codec=codec,
                direct_io=direct_io,
                ssd_cache_dir=ssd_cache_dir,
                stats_jsonl_path=stats_jsonl_path,
            ),
            planner=PlannerConfig(mode=plan_mode),
            clore=CLOREConfig(
                policy=columnar,
                execution_mode=columnar_exec_mode,
                layer_slab_gb=layer_slab_gb,
                hbm_cache_gb=hbm_cache_gb,
                row_group_tokens=row_group_tokens,
            ),
            early_exit=EarlyExitConfig(
                mode=early_exit_mode,
                alpha=early_exit_alpha,
            ),
            model_spec=model_spec,
        )

    def to_env_overrides(self) -> dict[str, str]:
        """Project typed settings onto internal scoped `LORE_KV_*` keys (no `os.environ` mutation)."""
        cached = getattr(self, "_env_cache", None)
        if cached is not None:
            return cached
        env: dict[str, str] = {
            "LORE_KV_CODEC": self.storage.codec,
            "LORE_KV_PLAN": self.planner.mode,
            "LORE_KV_TREE_PLAN": "1" if self.planner.enable_tree_dp else "0",
            "LORE_LORE_JOIN_FLIP": "1" if self.planner.enable_join_anchor_flip else "0",
            "LORE_KV_CONTRACT_MAX_SUFFIX_TOKENS": str(self.planner.contract_max_suffix_tokens),
            "LORE_KV_HEADROOM_GB": str(self.planner.hbm_headroom_gb),
            "LORE_KV_COLUMNAR": "0" if self.clore.policy == "off" else self.clore.policy,
            "LORE_KV_COL_MODE": self.clore.execution_mode,
            "LORE_KV_COL_LAYER_GB": str(self.clore.layer_slab_gb),
            "LORE_KV_COL_RG_TOKENS": str(self.clore.row_group_tokens),
            "LORE_KV_COL_MAX_SUFFIX_TOKENS": str(self.clore.max_suffix_tokens),
            "LORE_KV_COL_PAGED": self.clore.qcol_to_paged_mode,
            "LORE_KV_COL_EARLY_EXIT": self.early_exit.mode,
            "LORE_KV_COL_EE_ALPHA": str(self.early_exit.alpha),
            "LORE_KV_COL_EE_DELTA": str(self.early_exit.delta),
            "LORE_KV_COL_EE_PILOT_DOCS": str(self.early_exit.pilot_docs),
            "LORE_KV_COL_EE_GAIN_RATIO": str(self.early_exit.auto_gain_ratio),
            "LORE_KV_S3_CLIENT": self.storage.s3_client,
            "LORE_KV_S3_SLABS": "1" if self.storage.s3_slabs else "0",
            "LORE_KV_S3_COALESCE": "1" if self.storage.s3_coalesce else "0",
        }
        if self.storage.store_dir:
            env["LORE_KV_STORE"] = self.storage.store_dir
        if self.storage.dump_dir:
            env["LORE_KV_DUMP"] = self.storage.dump_dir
        if self.storage.direct_io:
            env["LORE_KV_DIRECT"] = "1"
        if self.storage.ssd_cache_dir:
            env["LORE_KV_SSD_CACHE"] = self.storage.ssd_cache_dir
            env["LORE_KV_SSD_CAPACITY_GB"] = str(self.storage.ssd_capacity_gb)
        if self.storage.pinned_pool_gb is not None:
            env["LORE_KV_PINNED_GB"] = str(self.storage.pinned_pool_gb)
        if self.storage.stats_jsonl_path:
            env["LORE_KV_STATS"] = self.storage.stats_jsonl_path
        if self.clore.prefetch_layers is not None:
            env["LORE_KV_COL_PREFETCH_LAYERS"] = str(self.clore.prefetch_layers)
        if self.clore.hbm_cache_gb > 0:
            env["LORE_KV_COL_HBM_CACHE_GB"] = str(self.clore.hbm_cache_gb)
        if self.model_spec:
            env["LORE_VLLM_MODEL_SPEC"] = self.model_spec
        object.__setattr__(self, "_env_cache", env)
        return env

    @contextlib.contextmanager
    def activate(self):
        """Activate this `LOREConfig` in the current thread/task scope without touching `os.environ`."""
        from lore.core.types import scoped_lore_env

        with scoped_lore_env(self.to_env_overrides()):
            yield self

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def save_json(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.to_dict(), indent=2) + "\n")

    @classmethod
    def load_json(cls, path: str | Path) -> "LOREConfig":
        raw = json.loads(Path(path).read_text())
        ee_raw = dict(raw.get("early_exit") or {})
        if "checkpoints" in ee_raw:
            ee_raw["checkpoints"] = tuple(ee_raw["checkpoints"])
        return cls(
            storage=StorageConfig(**(raw.get("storage") or {})),
            planner=PlannerConfig(**(raw.get("planner") or {})),
            clore=CLOREConfig(**(raw.get("clore") or {})),
            early_exit=EarlyExitConfig(**ee_raw),
            model_spec=raw.get("model_spec"),
        )
