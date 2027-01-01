"""Finite-buffer timing for LORE's document reads and GPU admissions."""

from __future__ import annotations

import bisect
import heapq
import math
from collections import defaultdict, deque
from dataclasses import dataclass

from lore.core.types import lore_env

ALIGN = 4096
DEFAULT_MODE = "auto"
MODES = (DEFAULT_MODE, "all")


def mode():
    """Keep external comparison policies independent of the native scheduler."""
    path = lore_env("LORE_KV_OVERLAP_PATH")
    if path:  # The benchmark driver switches at quiescent query boundaries.
        import json

        with open(path) as handle:
            value = json.load(handle)["mode"]
    else:
        value = lore_env("LORE_KV_OVERLAP", DEFAULT_MODE)
    if value not in MODES:
        raise ValueError(f"Unknown LORE_KV_OVERLAP {value!r}. Expected 'auto' or 'all'.")
    if lore_env("LORE_HYBRID_VARIANT") or lore_env("LORE_KV_SELECTOR", "native") != "native":
        return "external"
    if lore_env("LORE_KV_PLAN") == "all":
        return "all"
    return value


def aligned(n):
    return ((n + ALIGN - 1) // ALIGN) * ALIGN


def upload_bytes(files, budget):
    """Size staging for two large transfers within the post-workspace budget.

    Round down the ceiling and round up each payload. Leave room for the
    compressed decode scratch buffers and the destination page mapping.
    """
    limit = (int(0.60 * budget) // ALIGN) * ALIGN
    sizes = [aligned(n) for n in files if 0 < aligned(n) <= limit]
    if not sizes:
        return 0
    peak = max(sizes)
    # A persistent first wave can have only one observed document.
    target = max(64 << 20, peak * 2, min(sum(sizes), 256 << 20))
    return min(limit, aligned(target))


@dataclass(frozen=True)
class PendingRead:
    """A previous vLLM wave still owns this read and its buffer reservation."""

    size: int
    unread: int
    restore_s: float
    uploaded: bool = False
    lane: str | None = None
    remaining_s: float | None = None
    suffix_tokens: int = 1


@dataclass(frozen=True)
class Window:
    engine: str
    pinned: int
    device: int
    bandwidth: float
    h2d: float
    chunk: int
    launch: float = 0.0
    read_latency: float = 0.0
    schedule: bool = True
    initial_io: float = 0.0
    # When the source has multiple tiers, model their independent queues.
    tier_jobs: dict | None = None
    # Quail times from the landed copy. vLLM profiles include the transfer.
    landed: bool = False
    pending: tuple[PendingRead, ...] = ()
    local_readers: int = 0
    suffix_tokens: tuple[int, ...] = ()

    def __post_init__(self):
        if self.engine not in ("vllm", "quail"):
            raise ValueError("Unknown KV execution engine")
        if self.chunk <= 0 or self.pinned < 0 or self.device < 0:
            raise ValueError("Invalid chunk or buffer budget")
        if not all(math.isfinite(x) and x > 0 for x in (self.bandwidth, self.h2d)):
            raise ValueError("Invalid transfer rate")


class _Pool:
    """Simulate the first-fit byte ranges used by the host and upload pools."""

    def __init__(self, size):
        self.spans = [(0, size)]
        self.events = []

    def expire(self, now):
        while self.events and self.events[0][0] <= now:
            _, start, end = heapq.heappop(self.events)
            i = bisect.bisect_left(self.spans, (start,))
            if i and self.spans[i - 1][1] == start:
                i -= 1
                start = self.spans.pop(i)[0]
            if i < len(self.spans) and self.spans[i][0] == end:
                end = self.spans.pop(i)[1]
            self.spans.insert(i, (start, end))

    def fits(self, size):
        for start, end in self.spans:
            if end - start >= size:
                return True
        return False

    def available(self, size, now):
        self.expire(now)
        while not self.fits(size):
            if not self.events:
                return math.inf
            now = self.events[0][0]
            self.expire(now)
        return now

    def hold(self, size, until):
        for i, (start, end) in enumerate(self.spans):
            if end - start < size:
                continue
            if start + size == end:
                del self.spans[i]
            else:
                self.spans[i] = (start + size, end)
            heapq.heappush(self.events, (until, start, start + size))
            return
        raise ValueError("No contiguous KV buffer reservation")


def read_order(indices, sizes, lengths, window):
    """Pair a large record with one that can share the pinned pool."""
    order = sorted(indices, key=lambda i: (-lengths[i], i))
    if not window.schedule or len(order) < 2:
        return order
    # Preserve descending order if the largest two can already coexist.
    if aligned(sizes[order[0]]) + aligned(sizes[order[1]]) <= window.pinned:
        return order
    result = []
    left, right = 0, len(order) - 1
    while left <= right:
        head = order[left]
        result.append(head)
        left += 1
        if left <= right and aligned(sizes[head]) + aligned(sizes[order[right]]) <= window.pinned:
            result.append(order[right])
            right -= 1
    return result


def _drive_order(order, window):
    """Prefer a different NVMe device for the next reader, preserving order per disk."""
    queues = defaultdict(deque)
    for pos, i in enumerate(order):
        queues[window.tier_jobs[i][0]].append((pos, i))
    if len(queues) < 2:
        return order
    previous = next((job.lane for job in reversed(window.pending) if job.unread), None)
    result = []
    while queues:
        # Drain the busiest eligible disk first to avoid leaving a serial tail.
        lane = min(queues, key=lambda d: (d == previous, -len(queues[d]), queues[d][0][0]))
        result.append(queues[lane].popleft()[1])
        if not queues[lane]:
            del queues[lane]
        previous = lane
    return result


def quail_budget(chunk, room_bytes, rate, seconds_per_token, knee=1):
    """Keep Quail's next pass within the time until the readers run out of space."""
    if rate <= 0 or seconds_per_token <= 0 or chunk <= 0:
        return chunk
    target = int(max(0, room_bytes) / rate / seconds_per_token)
    return min(chunk, max(1, knee, target))


def predict(order, sizes, restore, replay_s, replay_tokens, fixed, window):
    """Estimate the finish time with measured storage lanes and a serial GPU.

    A file takes pinned space before a read can start. An asynchronous copy
    releases pinned bytes at DMA completion and retains device bytes through
    installation. Otherwise the host allocation lives through installation.
    Rates are constant within each planning window.
    """
    host, device = _Pool(window.pinned), _Pool(window.device)
    io = window.initial_io
    lanes = {}
    readers = [io] * window.local_readers
    gaps = []
    frontier = io
    copy_end = idle = 0.0
    chunk = window.chunk
    if window.engine == "quail" and window.schedule and replay_tokens:
        chunk = quail_budget(
            chunk, window.pinned + window.device, window.bandwidth, replay_s / max(1, replay_tokens)
        )
    steps = math.ceil(replay_tokens / chunk)
    work = replay_s + window.launch * max(0, steps - 1)
    # Quail may interrupt at any pass. In vLLM a running long prefill
    # consumes the token budget before waiting restores are admitted.
    if steps == 1:
        boundary = work
    elif steps and window.engine == "vllm":
        boundary = work * ((steps - 1) * chunk / replay_tokens)
    elif steps:
        boundary = work / steps
    else:
        boundary = 0.0
    gpu = boundary
    staged = 0
    if not order and not window.pending:
        return {
            "makespan_s": max(io, work + fixed),
            "gpu_s": work + fixed,
            "io_s": io,
            "buffer_gap_s": 0.0,
            "read_stops_s": [],
            "staged": 0,
            "last_step_restores": 0,
            "chunks": steps,
            "chunk_tokens": chunk,
        }
    tail = work - boundary
    # The final vLLM prefill step can also install completed loads. Restored
    # prefix tokens do not consume its token budget, their suffixes do.
    join_last = window.engine == "vllm" and steps > 1 and bool(window.suffix_tokens)
    room = steps * chunk - replay_tokens
    joined = 0
    # Carry the persistent queue into every candidate, including zero new
    # reads. A partially read file needs its full reservation, only its
    # unread suffix needs bandwidth, and landed files need no second DMA.
    pending_work = 0.0
    # Already uploaded files own HBM at the snapshot, before any new DMA.
    pending = [job for job in window.pending if not job.uploaded]
    for job in window.pending:
        if not job.uploaded:
            continue
        if join_last and tail > 0:
            if job.suffix_tokens <= room:
                room -= job.suffix_tokens
                joined += 1
            else:
                gpu += tail
                tail = 0.0
        install = max(0.0, job.restore_s - job.size / window.h2d)
        pending_work += install
        gpu += install
        device.hold(aligned(job.size), gpu)
    for j in range(-len(pending), len(order)):
        if j < 0:
            job = pending[j]
            size, cost = job.size, job.restore_s
            suffix = job.suffix_tokens
            lane, service = 0, job.unread / window.bandwidth
            if job.remaining_s is not None:
                lane, service = job.lane, job.remaining_s
            pending_work += cost
        else:
            i = order[j]
            size, cost = sizes[i], restore[i]
            suffix = window.suffix_tokens[i] if join_last else 0
            if window.tier_jobs:
                lane, service = window.tier_jobs[i]
            else:
                lane, service = 0, window.read_latency + size / window.bandwidth
        n = aligned(size)
        # Allocate in queue order even if different drives finish out of order.
        ready = max(frontier, lanes.get(lane, window.initial_io))
        if readers and service:
            ready = max(ready, readers[0])
        start = host.available(n, ready)
        if not math.isfinite(start):
            return None
        frontier = start
        if start > io:
            idle += start - io
            if len(gaps) < 32:
                gaps.append((io, start))
        done = start + service
        if readers and service:
            heapq.heapreplace(readers, done)
        lanes[lane] = done
        io = max(done, io)
        if join_last and tail > 0:
            if io <= boundary and suffix <= room:
                room -= suffix
                joined += 1
            else:
                gpu += tail
                tail = 0.0
        # In-order installation is conservative when tiers finish out of order.
        device.expire(io)
        dma = size / window.h2d
        install = cost if window.landed else max(0.0, cost - dma)
        if device.fits(n):
            copy_end = max(copy_end, io) + dma
            host.hold(n, copy_end)
            gpu = max(gpu, copy_end) + install
            device.hold(n, gpu)
            staged += 1
        else:
            gpu = max(gpu, io) + dma + install
            host.hold(n, gpu)
        # Model the next runnable prefill chunk interleaved with the restore.
        if tail > 0 and not join_last:
            step = min(tail, work / steps if window.engine == "quail" else tail)
            gpu += step
            tail -= step
    gpu_work = work + fixed + pending_work + sum(restore[i] for i in order)
    return {
        "makespan_s": max(gpu + tail, gpu_work, io + fixed / (len(order) + len(window.pending))),
        "gpu_s": gpu_work,
        "io_s": io,
        "buffer_gap_s": idle,
        "read_stops_s": gaps,
        "staged": staged,
        "last_step_restores": joined,
        "chunks": steps,
        "chunk_tokens": chunk,
    }


def choose(
    lengths,
    sizes,
    prefill,
    restore,
    prior,
    fixed,
    window,
    *,
    parents=None,
    resident=(),
    shared=None,
    force_all=False,
):
    """Score feasible plans including every restorable file and zero reads."""
    available = set(sizes)
    resident = set(resident)
    available -= resident
    if parents is None:
        parents = [None] * len(lengths)
    if shared is None:
        shared = [0] * len(lengths)
    # An unavailable ancestor makes all dependent segments unavailable.
    allowed = set()

    def feasible(i):
        path = set()
        while i is not None and i not in resident and i not in allowed:
            if i in path or i not in available:
                return False
            path.add(i)
            i = parents[i]
        allowed.update(path)
        return True

    full = {i for i in available if feasible(i)}
    tree = any(parents[i] in full for i in full)
    calibrated = set(prior) & full
    # An oversize document must not disqualify all smaller independent jobs.
    fitting = {i for i in full if aligned(sizes[i]) <= window.pinned}
    candidates = [("all", full), ("calibrated", calibrated), ("none", set())]
    if not tree and not force_all:
        rank = sorted(fitting, key=lambda i: (-(prefill[i] - restore[i]) / max(1, sizes[i]), i))
        # Bound planning latency for stages with thousands of anchors.
        n = len(rank)
        cuts = (
            set(range(1, n))
            if n <= 32
            else {
                *range(max(1, len(calibrated) - 3), min(n, len(calibrated) + 4)),
                *[n * j // 8 for j in range(1, 8)],
                n - 1,
            }
        )
        if fitting != full:
            cuts.add(n)
        candidates.extend(("prefix", set(rank[:k])) for k in sorted(cuts))
    seen, scores = set(), {}
    best = None
    active = set(prefill) - resident
    for name, selected in candidates:
        key = frozenset(selected)
        if key in seen or any(parents[i] in full and parents[i] not in key for i in key):
            continue
        seen.add(key)
        if tree:
            from lore.core.kv_store import topological_ancestors_first

            order = topological_ancestors_first(sorted(selected), parents)
        else:
            order = read_order(selected, sizes, lengths, window)
        fresh = sorted(active - selected)
        replay_s = sum(prefill[i] for i in fresh)
        tokens = sum(max(0, lengths[i] - shared[i]) for i in fresh)
        if window.engine == "vllm" and window.suffix_tokens:
            # Fixed already prices these suffixes, but they occupy slots in
            # the running requests before vLLM admits any waiting restores.
            tokens += sum(window.suffix_tokens[i] for i in fresh)
        stats = predict(order, sizes, restore, replay_s, tokens, fixed, window)
        if name == "all" and not tree and window.engine == "vllm":
            # Include the control's unmodified order. Pairing large and small
            # documents can help pinned space but also delay the final DMA.
            control = sorted(selected, key=lambda i: (-lengths[i], i))
            baseline = (stats if order == control else
                        predict(control, sizes, restore, replay_s, tokens, fixed, window))
            scores["all_original_order"] = baseline["makespan_s"] if baseline else None
            if force_all or (baseline and (not stats or baseline["makespan_s"] <= stats["makespan_s"])):
                order, stats = control, baseline
        if not tree and window.schedule and window.local_readers > 1 and not force_all:
            spread = _drive_order(order, window)
            if spread != order:
                trial = predict(spread, sizes, restore, replay_s, tokens, fixed, window)
                if name == "all":
                    scores["all_spread"] = trial["makespan_s"] if trial else None
                if trial and (not stats or trial["makespan_s"] < stats["makespan_s"]):
                    order, stats = spread, trial
                    stats["drive_order"] = True
        if name != "prefix":
            scores[name] = stats["makespan_s"] if stats is not None else None
        if stats is None:
            continue
        if best is None or stats["makespan_s"] < best[0]:
            best = (stats["makespan_s"], name, order, stats)
        if force_all:
            break
    if best is None or (force_all and best[1] != "all"):
        raise ValueError("Load All exceeds the pinned buffer")
    _, name, order, stats = best
    # Distinct plans can coincide, e.g. the existing selector loaded everything.
    if calibrated == full:
        scores["calibrated"] = scores["all"]
    if not calibrated and not force_all:
        scores["none"] = scores["calibrated"]
    if window.local_readers:
        stats["read_devices"] = [window.tier_jobs[i][0] for i in order[:64]]
    stats.update(
        choice=name,
        candidates=len(seen),
        scores_s=scores,
        engine=window.engine,
        pinned_bytes=window.pinned,
        upload_bytes=window.device,
        planned_reads=len(order),
        local_readers=window.local_readers,
        prior_reads=len(window.pending),
        prior_unread_bytes=sum(job.unread for job in window.pending),
        prior_uploaded_bytes=sum(job.size for job in window.pending if job.uploaded),
        prefill_s=sum(prefill[i] for i in active.difference(order)),
        bandwidth_Bps=window.bandwidth,
        h2d_Bps=window.h2d,
    )
    return order, stats
