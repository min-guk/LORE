"""LORE planner ablations. All decisions precede reads, including partial ones."""

from __future__ import annotations

import math
import os

import numpy as np

from lore.vllm.hybrid_plan import Hit, cacheflow

VARIANTS = ("lore_cf_doc", "lore_cf_grid", "lore_split")
TILED = VARIANTS[1:]


def binary_plan(prefill, restore, sizes, bandwidth, fixed, layers):
    """CacheFlow DP restricted to the two endpoints of each document.

    Each transition is the whole request. Preserve LORE's measured costs
    including the compressed length and GPU installation charge. Quantize
    aggregate bytes only, and rescore the selected plan and both endpoints.
    """
    if not sizes or min(*sizes, bandwidth, layers) <= 0:
        raise ValueError("Invalid document costs")
    unit = max(math.gcd(*sizes), math.ceil(sum(sizes) / 32768))
    dp = np.zeros(1)
    history = []
    for p, g, n in zip(prefill, restore, sizes, strict=True):
        width = max(1, int(n / unit + 0.5))
        new = np.full(len(dp) + width, np.inf)
        new[: len(dp)] = dp + p
        take = dp + g < new[width:]
        np.minimum(dp + g, new[width:], out=new[width:])
        history.append((width, take))
        dp = new
    io = np.arange(len(dp)) * unit / bandwidth + fixed / layers
    x = int(np.argmin(np.maximum(dp + fixed, io)))
    selected = set()
    for i in reversed(range(len(history))):
        width, take = history[i]
        if x >= width and take[x - width]:
            selected.add(i)
            x -= width
    assert x == 0

    def score(chosen):
        gpu_s = fixed + sum(g if i in chosen else prefill[i] for i, g in enumerate(restore))
        io_s = fixed / layers + sum(sizes[i] for i in chosen) / bandwidth
        return max(gpu_s, io_s), gpu_s, io_s

    selected = min((selected, set(), set(range(len(sizes)))), key=score)
    elapsed, gpu, transfer = score(selected)
    return selected, {
        "dp_unit_bytes": unit,
        "dp_states": len(dp),
        "gpu_s": gpu,
        "io_s": transfer,
        "makespan_s": elapsed,
    }


def best_cut(start, end, block, base_gpu, base_io, compute, install, transfer):
    """All legal cuts, including both unsplit endpoints. Prefer an endpoint on ties."""
    if not 0 <= start < end or start % block or end % block:
        raise ValueError("Unaligned LORE prefix")

    def score(cut):
        gpu = base_gpu + compute(cut) + install(cut)
        io = base_io + transfer(cut)
        return max(gpu, io), gpu, io

    load, replay = score(start), score(end)
    elapsed, _, cut, gpu, io = min(
        (max(g, t), k not in (start, end), k, g, t)
        for k in range(start, end + 1, block)
        for _, g, t in [score(k)]
    )
    return cut, {
        "start": start,
        "end": end,
        "cut": cut,
        "candidates": 1 + (end - start) // block,
        "load_s": load[0],
        "recompute_s": replay[0],
        "makespan_s": elapsed,
        "gpu_s": gpu,
        "io_s": io,
    }


def choose(
    variant,
    primaries,
    wave,
    parents,
    fixed,
    p_costs,
    g_costs,
    model,
    prior,
    trace,
    layers,
    block,
    prefetch_order,
):
    from lore.core import kv_store
    from lore.vllm.hybrid_tiles import layout

    sizes = [p[4] for p in primaries]
    bps = kv_store.planned_bps(model)
    partial = {}
    hits = [Hit(p[0], p[1], (), p[5], p[3], 0) for p in primaries]

    def encoder(h, e):
        seen = set()
        cost = 0.0
        for key, offset, length, modality in wave[h.request][3] or ():
            if key not in seen and max(h.start, offset) < min(e, offset + length):
                cost += kv_store.encoder_seconds(modality, length)
                seen.add(key)
        return cost

    def prefill(end, start):
        return kv_store.incremental_prefill_seconds(end, start) if end > start else 0.0

    if variant == "lore_cf_doc":
        chosen, metrics = binary_plan(p_costs, g_costs, sizes, bps, fixed, layers)
        trace.update(metrics)
    elif variant == "lore_cf_grid":
        if any(p is not None for p in parents):
            raise ValueError("CacheFlow grid needs independent document prefixes")
        # The paper uses a single bytes/layer-token value. Fit that constant
        # to the real BF16E8 store. The read path counts actual tiled bytes.
        avg = sum(sizes) / (layers * sum(h.end for h in hits))
        chunk = int(os.environ.get("LORE_GRID_CHUNK", "512"))
        rows = cacheflow(
            hits,
            layers,
            chunk,
            avg,
            bps,
            prefill,
            other_suffix_s=fixed,
            encoder_seconds=encoder,
            metrics=trace,
        )
        chosen = set()
        for i, (row, h) in enumerate(zip(rows, hits, strict=True)):
            if row[-1] < h.end:
                chosen.add(i)
                if row[0] > h.start:
                    partial[i] = row
        trace.update(
            makespan_s=trace["prediction_s"],
            bytes_per_layer_token=avg,
            planned_staircases=sum(len(set(row)) > 1 for row in partial.values()),
        )
    elif variant == "lore_split":
        chosen = set(prior or ())
        # Refine exactly the final independent document on the longer lane.
        # The other lane can be empty, including for a one-document wave.
        gpu = fixed + sum(g_costs[i] if i in chosen else p for i, p in enumerate(p_costs))
        io = sum(sizes[i] for i in chosen) / bps
        loading = prefetch_order(chosen)
        replay = [i for i in range(len(hits)) if i not in chosen]
        lane = (loading if io >= gpu else replay) or (replay if io >= gpu else loading)
        i = next((k for k in reversed(lane) if parents[k] is None and k not in parents), None)
        if i is not None:
            h = hits[i]
            table = layout(h.path)
            if table.layers != layers or h.end > table.tokens:
                raise ValueError("Wrong tiled store geometry")
            start, end = h.start, h.end

            def compute(k):
                if k == end:
                    return p_costs[i]
                return prefill(k, start) + (encoder(h, k) if k > start else 0.0)

            def install(k):
                if k == end:
                    return 0.0
                if k == start:
                    return g_costs[i]
                return max(0.0, g_costs[i] - (k - start) * kv_store.decode_us() * 1e-6)

            def transfer(k):
                if k == end:
                    return 0.0
                return (sizes[i] if k == start else table.tail_bytes(k, end)) / bps

            cut, detail = best_cut(
                start,
                end,
                block,
                gpu - (g_costs[i] if i in chosen else p_costs[i]),
                io - (sizes[i] / bps if i in chosen else 0.0),
                compute,
                install,
                transfer,
            )
            trace.update(
                native_makespan_s=trace["makespan_s"],
                split=dict(
                    detail,
                    index=i,
                    was_load=i in chosen,
                    file=os.path.basename(h.path),
                    read_bytes=round(transfer(cut) * bps),
                ),
            )
            trace.update({k: detail[k] for k in ("makespan_s", "gpu_s", "io_s")})
            chosen.discard(i)
            if cut < end:
                chosen.add(i)
                if cut > start:
                    partial[i] = (cut,) * layers
    else:
        raise ValueError(variant)
    trace.update(
        selector=variant,
        chosen_count=len(chosen),
        planned_partial=len(partial),
        partial_cuts=[
            {"index": i, "start": hits[i].start, "end": hits[i].end, "cuts": row}
            for i, row in partial.items()
        ],
    )
    return chosen, partial
