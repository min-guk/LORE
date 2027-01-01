"""Default restoration path for token-aware QUAIL-B joins on Qwen3."""

ENGINE = {
    "dtype": "bfloat16",
    "enable_prefix_caching": True,
    "block_size": 16,
    "enforce_eager": True,
    "attention_backend": "FLASH_ATTN",
    "max_model_len": 32768,
    "max_num_batched_tokens": 8192,
    "max_num_seqs": 32,
    "gpu_memory_utilization": 0.84,
    "tensor_parallel_size": 1,
    "seed": 0,
    "disable_log_stats": True,
}


def join_engine_options(profile):
    """Use the same worker and connector for the default plan and explicit controls."""
    from vllm.config import KVTransferConfig

    if profile.layers not in (36, 40) or profile.chunk % 16:
        raise ValueError("Expected 36 or 40 layers and page-aligned chunks")
    return {
        **ENGINE,
        "worker_cls": "lore.vllm.conditional.worker.JoinWorker",
        "kv_transfer_config": KVTransferConfig(
            kv_connector="ConditionalJoinConnectorV1",
            kv_connector_module_path="lore.vllm.conditional.connector",
            kv_role="kv_both",
            kv_connector_extra_config={"profile": vars(profile).copy()},
        ),
    }
