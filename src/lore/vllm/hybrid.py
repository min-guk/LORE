"""Read-only vLLM V1 connectors for independent Cake and CacheFlow baselines.

Requires a local, uncompressed BF16 store made by LORE materialization.
Only lookup is shared with LORE. Scheduling, reads and prefix execution are
specific to the baselines. Fail closed on unsupported models or short reads.
"""

from __future__ import annotations

import json
import os
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace

import torch
from vllm.distributed.kv_transfer.kv_connector.v1.base import (
    KVConnectorBase_V1,
    KVConnectorMetadata,
)

from lore.core import kv_store
from lore.core.types import lore_env
from lore.vllm.connector import _ConnectorHub, _extract_mm_spans
from lore.vllm.hybrid_forward import recompute
from lore.vllm.hybrid_io import page_view
from lore.vllm.hybrid_plan import Hit, cacheflow, cake, read_ranges


@dataclass
class HybridMetadata(KVConnectorMetadata):
    hits: list[Hit]
    other_tokens: tuple[int, ...]


def groups(hits, block, capacity, budget):
    """Order dependent APC restores and bound host staging and prefill memory."""
    group, written, current, total = [], set(), set(), 0
    for hit in hits:
        pages = hit.pages
        if (
            len(pages) * block != hit.end
            or hit.start % block
            or not 0 <= hit.start < hit.end
            or min(pages) < 0
            or max(pages) >= capacity
            or len(set(pages)) != len(pages)
        ):
            raise ValueError(
                f"Invalid prefix page table: {len(pages)} pages at {block} tokens/page, "
                f"span=[{hit.start},{hit.end}), capacity={capacity}, "
                f"max_page={max(pages, default=-1)}, distinct={len(set(pages))}"
            )
        local = pages[: hit.start // block]
        new = pages[hit.start // block :]
        if written.intersection(new):
            raise ValueError("Duplicate destination page")
        if group and (total + hit.end - hit.start > budget or current.intersection(local)):
            yield group
            group, current, total = [], set(), 0
        group.append(hit)
        current.update(new)
        written.update(pages)
        total += hit.end - hit.start
    if group:
        yield group


class HybridConnector(KVConnectorBase_V1):
    policy: str

    def __init__(self, vllm_config, role, kv_cache_config):
        super().__init__(vllm_config, role, kv_cache_config)
        self.block = int(vllm_config.cache_config.block_size)
        extra = self._kv_transfer_config.kv_connector_extra_config or {}
        self.chunk = int(extra.get("chunk_tokens", 512))
        self.budget = int(extra.get("window_tokens", 8192))
        self.host_budget = int(os.environ.get("LORE_HYBRID_PINNED_BUDGET_BYTES", "0"))
        self.fetch_chunk = int(extra.get("fetch_tokens", 128))
        if self.fetch_chunk <= 0 or self.fetch_chunk % self.block:
            raise ValueError("Fetch chunk must be a positive multiple of the page size")
        self.verify = False
        self.load_only = False
        if self.chunk < self.block or self.chunk % self.block or self.budget < self.chunk:
            raise ValueError("Chunk must be a positive multiple of the page size within the window")
        if (
            vllm_config.parallel_config.world_size != 1
            or not vllm_config.model_config.enforce_eager
            or vllm_config.speculative_config is not None
        ):
            raise ValueError("Hybrid connectors require one eager vLLM worker without speculation")
        self.store = kv_store.store_dir()
        if not self.store or not os.path.isdir(self.store) or kv_store.codec() != "bf16":
            raise ValueError("Provide a local uncompressed BF16 KV store")
        self.index = _ConnectorHub()
        self.lookup = {}
        self.admitted = {}
        self.media = {}
        self.pending = {}
        self.pool = None
        self.runner = None
        self.record = None

    def get_num_new_matched_tokens(self, request, num_computed_tokens):
        rid = request.request_id
        self.lookup.pop(rid, None)
        chain = self.index.match_prompt_chain(
            request.prompt_token_ids, "lore", self.block, _extract_mm_spans(request)
        )
        if not chain or chain[-1][3] <= num_computed_tokens:
            return 0, False
        if len(chain) != 1 or chain[0][1] != 0:
            raise ValueError("Hybrid baselines require full documents, not delta files")
        path, _, _, end, _ = chain[0]
        expected = kv_store.local_qkv_path(self.store, os.path.basename(path))
        if not os.path.isfile(path) or os.path.realpath(path) != os.path.join(
            os.path.realpath(os.path.dirname(expected)), os.path.basename(expected)
        ):
            raise ValueError("Missing or invalid local document")
        self.lookup[rid] = (path, num_computed_tokens, end)
        return end - num_computed_tokens, False

    def update_state_after_alloc(self, request, blocks, num_external_tokens):
        rid = request.request_id
        match = self.lookup.pop(rid, None)
        if num_external_tokens:
            path, start, end = match
            if num_external_tokens != end - start or len(blocks.blocks) != 1:
                raise ValueError("Inconsistent external token allocation")
            pages = blocks.get_block_ids()[0][: end // self.block]
            if request.mm_features:
                self.media[rid] = request.mm_features
            self.admitted[rid] = Hit(rid, path, tuple(pages), start, end, 0)

    def build_connector_meta(self, scheduler_output):
        # vLLM strips encoder tensors for spans covered by a prefix hit.
        # A hybrid hit can still need these tensors during prefix prefill.
        for req in scheduler_output.scheduled_new_reqs:
            if req.req_id in self.media:
                req.mm_features = self.media[req.req_id]
        scheduled = scheduler_output.num_scheduled_tokens
        hits = [
            replace(h, suffix=scheduled[rid])
            for rid, h in self.admitted.items()
            if rid in scheduled
        ]
        other = tuple(n for rid, n in scheduled.items() if rid not in self.admitted)
        self.admitted.clear()
        self.media.clear()
        self.lookup.clear()
        return HybridMetadata(hits, other)

    def reset_cache(self):
        self.lookup.clear()
        self.admitted.clear()
        self.media.clear()
        return True

    def register_kv_caches(self, kv_caches):
        self.caches = {k: page_view(v, self.block) for k, v in kv_caches.items()}
        first = next(iter(self.caches.values()))
        if any(c.shape != first.shape for c in self.caches.values()):
            raise ValueError("Expected dense attention layers with equal KV geometry")
        self.geometry = (len(self.caches), *first.shape[3:])
        self.capacity = first.shape[1]
        self.device = first.device
        self.pool = ThreadPoolExecutor(max_workers=8, thread_name_prefix=self.policy)

    def attach_runner(self, runner):
        model = runner.get_model()
        layers = getattr(model, "language_model", model).model.layers
        if not all(
            type(layer).__name__ in {"Qwen3DecoderLayer", "Qwen2DecoderLayer"} for layer in layers
        ):
            raise ValueError("Expected Qwen3 or Qwen2.5-Omni dense decoder")
        self.names = [layer.self_attn.attn.layer_name for layer in layers]
        if set(self.names) != set(self.caches) or len(layers) != len(self.caches):
            raise ValueError("Mismatch between registered KV pages and decoder")
        self.runner = runner
        if self.policy == "cacheflow":
            if not kv_store.calibrated():
                raise ValueError("CacheFlow needs a calibrated prefill profile")
            io = kv_store.read_model(self.store)
            if io["source"].startswith("default"):
                raise ValueError("CacheFlow needs a measured local .rate.json")
            self.bps = kv_store.planned_bps(io)

        from lore.vllm.hybrid_transfer import Transfer

        self.transfer = Transfer(self)
        if self.policy == "cacheflow":
            from lore.vllm.hybrid_plan import warm_planner
            from lore.vllm.hybrid_profile import OnlineProfile

            warm_planner()
            with open(os.path.join(self.store, ".rate.json")) as f:
                shape = json.load(f)["one_document"]
            one = shape["GBps"] * 1.0e9
            if not one > 0 or not self.bps > 0:
                raise ValueError("Missing measured per-document throughput")
            self.profile = OnlineProfile(self.bps, one)

    def _cake(self, hits, context):
        encoded = {}
        layers = len(self.names)

        def forward(batch):
            limits = {h.request: (hi,) * layers for h, lo, hi in batch}
            recompute(
                self.runner,
                context,
                self.names,
                self.block,
                [(h, lo) for h, lo, _ in batch],
                limits,
                encoded,
            )
            # Only advance the front pointer when this chunk really finished.
            # The transfer stream remains free to publish completed reads.
            torch.cuda.current_stream(self.device).record_event().synchronize()
            self.record["recomputed_layer_tokens"] += layers * sum(hi - lo for _, lo, hi in batch)
            self.record["compute_rounds"] += 1

        discarded = cake(
            hits,
            self.chunk,
            self.pool,
            self.transfer.read,
            forward,
            self.transfer.install,
            fetch_chunk=self.fetch_chunk,
            release=self.transfer.release,
        )
        self.record["encoded_media"] += len(encoded)
        self.record["discarded_layer_tokens"] += layers * discarded
        self.transfer.fence()

    def _cacheflow(self, hits, context, other, groups_):
        from functools import lru_cache

        from lore.vllm.hybrid_profile import encoder_charge

        layers, heads, dim = self.geometry
        self.ndev = len({f.dev for f in self.transfer.files.values()})
        if not self.verify:
            self.profile.drain()
        bps = self.profile.bandwidth(self.ndev)
        self.record.update(
            used_Bps=bps,
            profile_updates=self.profile.updates,
            active_devices=self.ndev,
            joint_requests=len(hits),
        )
        t0 = time.perf_counter()

        @lru_cache(None)
        def media(rid, lo, hi):
            state = self.runner.requests[rid]
            return encoder_charge(state.mm_features or (), lo, hi, self.profile.encoder)

        plan = (
            [(h.start,) * layers for h in hits]
            if self.load_only
            else cacheflow(
                hits,
                layers,
                self.chunk,
                4 * heads * dim,
                bps,
                lru_cache(None)(self.profile.cost),
                other_suffix_s=sum(kv_store.prefill_seconds(n) for n in other),
                encoder_seconds=lambda h, end: media(h.request, h.start, end),
                metrics=self.record,
            )
        )
        self.record["plan_s"] += time.perf_counter() - t0
        self.record["staircases"] += sum(row[0] != row[-1] for row in plan)
        limits = {h.request: row for h, row in zip(hits, plan, strict=True)}
        self.record["recomputed_layer_tokens"] += sum(
            sum(lo - h.start for lo in row) for h, row in zip(hits, plan, strict=True)
        )
        self.record["predicted_encoder_s"] = sum(
            media(h.request, h.start, limits[h.request][0]) for h in hits
        )
        pending = {}
        # Layer-major reads for the whole batch can progress during prefix
        # execution. Prefix prefill only accesses [start, cut), never the
        # concurrently installed [cut, end) destinations.
        stride = 4 * heads * dim
        for first, last, h, lo in read_ranges(hits, plan):
            depth = max(1, self.transfer.capacity // ((h.end - lo) * stride))
            for a in range(first, last, depth):
                future = self.pool.submit(self.transfer.restore, h, lo, a, min(a + depth, last))
                pending.setdefault(self.names[a], []).append(future)

        def replay(batch):
            if not batch:
                return
            encoded = {}
            recompute(
                self.runner,
                context,
                self.names,
                self.block,
                [(h, h.start) for h in batch],
                limits,
                encoded,
                None if self.verify else self.profile,
            )
            self.record["encoded_media"] += len(encoded)
            self.record["compute_rounds"] += 1

        for i, g in enumerate(groups_):
            if i:
                # A later APC prefix uses pages populated by earlier hits.
                # The shared local pages are now needed even during replay.
                for futures in pending.values():
                    for f in futures:
                        torch.cuda.current_stream(self.device).wait_event(f.result())
                pending.clear()
            batch = []
            count = 0
            for h in g:
                n = limits[h.request][0] - h.start
                if not n:
                    continue
                if count + n > self.budget:
                    replay(batch)
                    batch = []
                    count = 0
                batch.append(h)
                count += n
            replay(batch)
        self.pending = pending

    def start_load_kv(self, forward_context, **kwargs):
        meta = self._get_connector_metadata()
        if not meta.hits:
            return
        if self.runner is None:
            raise RuntimeError("Use the HybridWorker")
        if self.record is not None or self.pending:
            raise RuntimeError("Previous restore did not finish")
        # Only APC dependencies partition the I/O path. Neither the token
        # budget nor the size of the pinned pool partitions DP planning.
        batches = list(groups(meta.hits, self.block, self.capacity, 1 << 60))
        self.record = {
            "policy": self.policy,
            "requests": len(meta.hits),
            "windows": len(batches),
            "layers": len(self.names),
            "chunk": self.chunk,
            "fetch_tokens": self.fetch_chunk if self.policy == "cake" else None,
            "verified_layer_tokens": 0,
            "external_tokens": sum(h.end - h.start for h in meta.hits),
            "loaded_layer_tokens": 0,
            "recomputed_layer_tokens": 0,
            "discarded_layer_tokens": 0,
            "staircases": 0,
            "plan_s": 0.0,
            "dma_bytes": 0,
            "compute_rounds": 0,
            "encoded_media": 0,
        }
        self.pages = {
            h.request: torch.tensor(h.pages, device=self.device, dtype=torch.long)
            for h in meta.hits
        }
        self.transfer.start(meta.hits)
        if self.policy == "cake":
            for batch in batches:
                self._cake(batch, forward_context)
        else:
            self._cacheflow(meta.hits, forward_context, meta.other_tokens, batches)

    def wait_for_layer_load(self, layer_name):
        for future in self.pending.pop(layer_name, ()):
            torch.cuda.current_stream(self.device).wait_event(future.result())

    def save_kv_layer(self, layer_name, kv_layer, attn_metadata, **kwargs):
        pass

    def wait_for_save(self):
        if self.record is None:
            return
        r = self.record
        if (
            self.pending
            or r["loaded_layer_tokens"] + r["recomputed_layer_tokens"]
            != r["layers"] * r["external_tokens"]
        ):
            raise RuntimeError("Incomplete hybrid restoration")
        _, heads, dim = self.geometry
        r["read_payload_bytes"] = (
            (r["loaded_layer_tokens"] + r["discarded_layer_tokens"]) * 4 * heads * dim
        )
        self.transfer.finish()
        if r["fetched_bytes"] < r["read_payload_bytes"]:
            raise RuntimeError("Missing read accounting")
        if self.policy == "cacheflow" and not self.verify and not self.load_only:
            self.profile.observe(self.ndev, r["fetched_bytes"], r["read_union_s"])
        path = lore_env("QUAIL_KV_STATS")
        if path:
            with open(path, "a") as out:
                print(json.dumps(r), file=out)
        self.record = None
        self.pages = {}

    def shutdown(self):
        if self.pool is not None:
            self.pool.shutdown(wait=True, cancel_futures=True)
        if hasattr(self, "transfer"):
            self.transfer.shutdown()


class CakeConnectorV1(HybridConnector):
    policy = "cake"


class CacheFlowConnectorV1(HybridConnector):
    policy = "cacheflow"
