"""Bind the existing vLLM V1 model runner to the hybrid restoration connector."""

import os

from vllm.distributed.kv_transfer import get_kv_transfer_group
from vllm.v1.worker.gpu_worker import Worker


class LoreAuditWorker(Worker):
    def initialize_from_config(self, kv_cache_config):
        super().initialize_from_config(kv_cache_config)
        if os.getenv("LORE_HYBRID_VARIANT") in ("lore_split", "lore_cf_grid"):
            from lore.vllm.connector import _HUB
            from lore.vllm.hybrid_tiles import PartialRestore

            connector = get_kv_transfer_group()
            connector.partial_restore = PartialRestore(
                self.model_runner, connector._block_size, _HUB
            )

    def set_lore_check(self, enabled):
        """Capture fused-scatter checks only during a separate untimed replay."""
        from lore.vllm.connector import _HUB

        prior = getattr(_HUB, "checked_tokens", None)
        _HUB.checked_tokens = 0 if enabled else None
        return prior


class HybridWorker(Worker):
    def initialize_from_config(self, kv_cache_config):
        super().initialize_from_config(kv_cache_config)
        get_kv_transfer_group().attach_runner(self.model_runner)

    def set_hybrid_check(self, verify=False, load_only=False):
        """Control an untimed page check or an isolated planner ablation."""
        connector = get_kv_transfer_group()
        if connector.record is not None or connector.pending:
            raise RuntimeError("Cannot change policy mid-step")
        connector.verify = verify
        connector.load_only = load_only
