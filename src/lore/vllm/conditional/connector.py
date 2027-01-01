"""Shared BF16 restore path for CacheFlow controls and SQL-issued layer cuts."""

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
from lore.planner.workload.conditional import Profile
from lore.vllm.conditional.io import page_view
from lore.vllm.conditional.plan import Hit, cacheflow, join_decision, read_ranges
from lore.vllm.connector import _ConnectorHub, _extract_mm_spans
from lore.vllm.hybrid_forward import recompute


@dataclass
class JoinMetadata(KVConnectorMetadata):
    hits: list[Hit]
    other_tokens: tuple[int, ...]
    hints: dict
    resumed: tuple[int, int]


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


class ConditionalJoinConnectorV1(KVConnectorBase_V1):
    policy = "conditional_join"

    def __init__(self, vllm_config, role, kv_cache_config):
        super().__init__(vllm_config, role, kv_cache_config)
        self.block = int(vllm_config.cache_config.block_size)
        extra = self._kv_transfer_config.kv_connector_extra_config or {}
        self.profile = Profile(**extra["profile"])
        self.control_ready = False
        self.hints = {}
        self.resume = {}
        self.chunk = self.profile.chunk
        self.budget = int(extra.get("window_tokens", 8192))
        self.host_budget = int(extra.get("pinned_budget_bytes", 0))
        self.verify = False
        self.load_only = False
        if self.chunk < self.block or self.chunk % self.block or self.budget < self.chunk:
            raise ValueError("Chunk must be a positive multiple of the page size within the window")
        if (
            vllm_config.parallel_config.world_size != 1
            or not vllm_config.model_config.enforce_eager
            or vllm_config.speculative_config is not None
        ):
            raise ValueError("Conditional joins require one eager vLLM worker without speculation")
        self.store = kv_store.store_dir()
        if not self.store or not os.path.isdir(self.store) or kv_store.codec() != "bf16":
            raise ValueError("Provide a local uncompressed BF16 KV store")
        self.index = _ConnectorHub()
        self.lookup = {}
        self.admitted = {}
        self.pending = {}
        self.pool = None
        self.runner = None
        self.record = None

    def get_num_new_matched_tokens(self, request, num_computed_tokens):
        rid = request.request_id
        self.lookup.pop(rid, None)
        hint = (request.kv_transfer_params or {}).get("lore_join")
        if not hint:
            raise ValueError("Missing per-request join metadata")
        self.hints[rid] = hint
        if hint.get("resume"):
            self.resume[rid] = int(num_computed_tokens >= hint["end"])
        chain = self.index.match_prompt_chain(
            request.prompt_token_ids, "lore", self.block, _extract_mm_spans(request)
        )
        if num_computed_tokens < hint["end"] and not chain:
            raise ValueError("No KV record for the selected anchor")
        if not chain or chain[-1][3] <= num_computed_tokens:
            return 0, False
        if len(chain) != 1 or chain[0][1] != 0:
            raise ValueError("Conditional joins require full documents")
        path, _, _, end, _ = chain[0]
        expected = os.path.join(self.store, os.path.basename(path))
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
                raise ValueError("Text inputs only")
            self.admitted[rid] = Hit(rid, path, tuple(pages), start, end, 0)

    def build_connector_meta(self, scheduler_output):
        scheduled = scheduler_output.num_scheduled_tokens
        hits = [
            replace(h, suffix=scheduled[rid])
            for rid, h in self.admitted.items()
            if rid in scheduled
        ]
        other = tuple(n for rid, n in scheduled.items() if rid not in self.admitted)
        self.admitted.clear()
        self.lookup.clear()
        hints = {h.request: self.hints[h.request] for h in hits}
        observed = [x for rid, x in self.resume.items() if rid in scheduled]
        self.hints.clear()
        self.resume.clear()
        return JoinMetadata(hits, other, hints, (len(observed), sum(observed)))

    def reset_cache(self):
        self.hints.clear()
        self.resume.clear()
        self.lookup.clear()
        self.admitted.clear()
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
        if not all(type(layer).__name__ == "Qwen3DecoderLayer" for layer in layers):
            raise ValueError("Expected Qwen3 dense decoder")
        self.names = [layer.self_attn.attn.layer_name for layer in layers]
        if set(self.names) != set(self.caches) or len(layers) != len(self.caches):
            raise ValueError("Mismatch between registered KV pages and decoder")
        self.runner = runner
        if self.profile.layers not in (36, 40) or self.geometry != (self.profile.layers, 8, 128):
            raise ValueError("Join profile must match the Qwen3 KV geometry")
        from lore.vllm.conditional.transfer import Transfer

        self.transfer = Transfer(self)

    def _prefill(self, n, shared=0):
        # Use the same immutable calibration as the query planner on every worker.
        return self.profile.suffix(shared, n - shared, (n - shared) ** 2) / self.profile.units

    def _restore(self, hits, context, other, groups_, hints):
        from functools import lru_cache

        layers, heads, dim = self.geometry
        bps = 4 * heads * dim * layers * 1e15 / self.profile.transfer
        self.record.update(used_Bps=bps, joint_requests=len(hits))
        t0 = time.perf_counter()
        proposed, extra, mode = join_decision(hits, hints, layers, self.block)
        self.record.update(join_mode=mode, pending_s=extra)
        if self.load_only:
            plan = [(h.start,) * layers for h in hits]
        elif mode == "cuts":
            plan = proposed
        else:
            if not self.control_ready:
                from lore.vllm.conditional.plan import warm_planner

                warm_planner()
                self.control_ready = True
            plan = cacheflow(
                hits,
                layers,
                self.chunk,
                4 * heads * dim,
                bps,
                lru_cache(None)(self._prefill),
                other_suffix_s=extra + sum(self._prefill(n) for n in other),
                metrics=self.record,
            )
        self.record["plan_s"] += time.perf_counter() - t0
        self.record["staircases"] += sum(row[0] != row[-1] for row in plan)
        limits = {h.request: row for h, row in zip(hits, plan, strict=True)}
        self.record["recomputed_layer_tokens"] += sum(
            sum(lo - h.start for lo in row) for h, row in zip(hits, plan, strict=True)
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
            recompute(
                self.runner,
                context,
                self.names,
                self.block,
                [(h, h.start) for h in batch],
                limits,
            )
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
        if meta.resumed[0]:
            path = lore_env("QUAIL_KV_STATS")
            if path:
                with open(path, "a") as out:
                    print(
                        json.dumps(
                            {"resume_checked": meta.resumed[0], "resume_resident": meta.resumed[1]}
                        ),
                        file=out,
                    )
        if not meta.hits:
            return
        if self.runner is None:
            raise RuntimeError("Use the JoinWorker")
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
            "verified_layer_tokens": 0,
            "external_tokens": sum(h.end - h.start for h in meta.hits),
            "loaded_layer_tokens": 0,
            "recomputed_layer_tokens": 0,
            "staircases": 0,
            "plan_s": 0.0,
            "dma_bytes": 0,
            "compute_rounds": 0,
        }
        self.pages = {
            h.request: torch.tensor(h.pages, device=self.device, dtype=torch.long)
            for h in meta.hits
        }
        self.transfer.start(meta.hits)
        self._restore(meta.hits, forward_context, meta.other_tokens, batches, meta.hints)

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
            raise RuntimeError("Incomplete join restoration")
        _, heads, dim = self.geometry
        r["read_payload_bytes"] = r["loaded_layer_tokens"] * 4 * heads * dim
        self.transfer.finish()
        if r["fetched_bytes"] < r["read_payload_bytes"]:
            raise RuntimeError("Missing read accounting")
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
