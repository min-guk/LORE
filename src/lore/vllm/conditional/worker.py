"""Bind the existing vLLM V1 model runner to the hybrid restoration connector."""

from vllm.distributed.kv_transfer import get_kv_transfer_group
from vllm.v1.worker.gpu_worker import Worker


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
