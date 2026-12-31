"""Independent enumerators for the physical, forest, scheduling and storage problems."""

from dataclasses import replace
from itertools import permutations, product
from random import Random

import pytest

from lore.planner import DocumentCostSpec, HardwareProfile, LOREPlanner, StorageTierProfile
from lore.planner.workload import (
    Action,
    Extent,
    Infeasible,
    Query,
    Task,
    Uncertified,
    materialize,
    plan_reads,
    prefix_task,
    replay,
    schedule,
    transfer_ns,
    tree_frontier,
    volume,
)


def read(name, gpu, io, key, size=1, head=0):
    return Action(name, gpu, io, (Extent(key, 0, size),), head)


def test_coalescing_matches_all_ordered_partitions():
    rng = Random(904)
    for _ in range(100):
        tier = StorageTierProfile(
            "test", 100, 40, rng.choice((0, 0.08, 0.3)), rng.randint(1, 4), rng.randint(2, 8)
        )
        parts = []
        for j in range(rng.randint(1, 7)):
            start = (parts[-1].end if parts else 0) + rng.randint(0, 5)
            parts.append(Extent("A" if j < 4 else "B", start, start + rng.randint(1, 6)))
        best = None
        for bits in product([0, 1], repeat=len(parts) - 1):
            groups = [parts[0]]
            for cut, b in zip(bits, parts[1:]):
                if cut:
                    groups.append(b)
                else:
                    prev = groups.pop()
                    if (
                        prev.object_id != b.object_id
                        or b.start - prev.end > 3
                        or b.end - prev.start > 10
                    ):
                        break
                    groups.append(Extent(b.object_id, prev.start, b.end))
            else:
                q = sum((p.size + tier.chunk_bytes - 1) // tier.chunk_bytes for p in groups)
                b = sum(p.size for p in groups)
                score = (transfer_ns(tier, b, q), b, q)
                best = min(best, score) if best else score
        out = plan_reads(tier, reversed(parts), max_gap=3, max_span=10)
        assert (out.io_ns, out.transferred_bytes, out.requests) == best
        assert len(list(out.chunks(tier))) == out.requests
        assert sum(c.size for c in out.chunks(tier)) == out.transferred_bytes
    assert plan_reads(tier, ()).io_ns == 0
    assert plan_reads(tier, [Extent("a", 0, 5), Extent("a", 2, 8)]).requested_bytes == 8
    with pytest.raises(ValueError):
        transfer_ns(replace(tier, connections=0), 4, 1)


def test_split_uses_compressed_tile_offsets_and_incremental_cost():
    class Layout:
        tokens = 5
        size = 24
        layers = 2
        tile = 3

        def interval(self, layer, x, end):
            assert end == 5 and x in (0, 3)
            return (layer * 12 + (8 if x else 0), layer * 12 + 12, 0, ())

    hw = HardwareProfile("h", 2, 1, 1, per_doc_restore_overhead_s=0)
    tier = StorageTierProfile("t", 1e9, 1e9, 0, 1, 32)
    planner = LOREPlanner(hw, {"t": tier})
    doc = DocumentCostSpec("x", 9, stored_bytes=24, tier="t", shared_tokens=4)
    t = prefix_task(planner, doc, extent=Extent("obj", 10, 34), layout=Layout())
    rec, load, split = t.actions
    assert split.parts == (Extent("obj", 18, 22), Extent("obj", 30, 34))
    assert split.io_ns == 8 and load.io_ns == 24
    assert 0 < split.head_ns < rec.gpu_ns
    assert prefix_task(planner, replace(doc, stored_bytes=None)).actions == (rec,)
    with pytest.raises(ValueError):
        prefix_task(planner, doc, extent=Extent("obj", 0, 23))


def forest_brute(tasks, fixed, tail, strict, available):
    for modes in product(*(v.actions for v in tasks)):
        chosen = {v.key: a for v, a in zip(tasks, modes)}
        if any(
            any(p.object_id not in available for p in a.parts)
            or (strict and a.parts and any(not chosen[j].parts for j in v.parents))
            for v, a in zip(tasks, modes)
        ):
            continue
        yield max(fixed + sum(a.gpu_ns for a in modes), tail + sum(a.io_ns for a in modes))


def random_forest(rng, n):
    tasks = []
    for i in range(n):
        key = str(i)
        parents = (str(rng.randrange(i)),) if i and rng.randint(0, 1) else ()
        actions = (
            Action("replay", rng.randint(1, 25)),
            read("load", rng.randint(0, 8), rng.randint(1, 18), key, 2),
            read("split", rng.randint(0, 16), rng.randint(0, 10), key),
        )
        tasks.append(Task(key, actions, parents))
    rng.shuffle(tasks)
    return tuple(tasks)


def test_forest_random_oracle_and_rounding():
    rng = Random(503)
    for _ in range(100):
        tasks = random_forest(rng, rng.randint(1, 6))
        fixed = rng.randint(0, 13)
        tail = rng.randint(0, fixed)
        keys = {t.key for t in tasks if rng.randint(0, 3)}
        stored = [Extent(k, 0, 2) for k in keys]
        for strict in (True, False):
            expected = min(forest_brute(tasks, fixed, tail, strict, keys))
            for tick in (1, 4):
                q = Query(
                    "t",
                    tasks,
                    fixed_ns=fixed,
                    tail_ns=tail,
                    require_loaded_parent=strict,
                    quantum_ns=tick,
                )
                p = q.solve(stored=stored)
                assert p.lower_ns <= expected <= p.time_ns <= p.lower_ns + len(tasks) * (tick - 1)
                assert replay(q, p.choices, stored).time_ns == p.time_ns


def test_shared_parent_and_missing_ranges():
    root = Task("parent", (Action("compute", 1), read("load", 2, 1, "r")))
    leaves = tuple(
        Task(key, (Action("compute", 12), read("load", 1, 2, key)), ("parent",))
        for key in ("x", "y")
    )
    t = Query("join", (*leaves, root))
    assert t.solve().time_ns == 5
    assert t.solve(stored=[Extent("x", 0, 1), Extent("y", 0, 1)]).time_ns == 25
    assert replace(t, require_loaded_parent=False).solve().time_ns == 4
    with pytest.raises(ValueError):
        tree_frontier([replace(root, parents=("x",)), *leaves])
    with pytest.raises(ValueError):
        tree_frontier([root, *leaves, Task("end", (Action("emit", 0),), ("x", "y"))])
    assert tree_frontier([]).solve().time_ns == 0


def dag_oracle(nodes, budget):
    # Enumerate GPU permutations, mode assignments AND independent I/O orders.
    result = None
    for order in permutations(nodes):
        ids = {t.key: i for i, t in enumerate(order)}
        if any(ids[p] >= ids[t.key] for t in order for p in t.parents):
            continue
        if any(
            t.pages
            + sum(v.pages for v in order[:i] if any(v.key in later.parents for later in order[i:]))
            > budget
            for i, t in enumerate(order)
        ):
            continue
        for modes in product(*(v.actions for v in order)):
            for seq in permutations([i for i, a in enumerate(modes) if a.io_ns]):
                completions = [0] * len(order)
                io = gpu = 0
                for i in seq:
                    io += modes[i].io_ns
                    completions[i] = io
                for i, a in enumerate(modes):
                    gpu = max(gpu, completions[i] - a.head_ns) + a.gpu_ns
                result = min(result, gpu) if result is not None else gpu
    return result


def test_joint_schedule_matches_independent_permutations():
    rng = Random(731)
    for _ in range(60):
        tasks = []
        for i in range(rng.randint(1, 4)):
            key = str(i)
            deps = tuple(str(j) for j in range(i) if rng.randrange(3) == 0)
            g = rng.randint(0, 6)
            tasks.append(
                Task(
                    key,
                    (
                        Action("compute", rng.randint(1, 12)),
                        read("read", g, rng.randint(1, 12), key, head=rng.randint(0, g)),
                    ),
                    deps,
                    rng.randint(0, 3),
                )
            )
        rng.shuffle(tasks)
        limit = rng.randint(1, 9)
        q = Query("dag", tuple(tasks), "dag", page_limit=limit)
        opt = dag_oracle(tasks, limit)
        if opt is None:
            with pytest.raises(Infeasible):
                q.solve()
        else:
            p = q.solve()
            assert p.time_ns == p.lower_ns == opt
            assert p.events == replay(q, p.choices).events
            assert p.peak_pages <= limit
        full = schedule(tasks)
        narrow = schedule(tasks, beam=1)
        assert narrow.lower_ns <= full.time_ns <= narrow.time_ns
    assert schedule([]).time_ns == 0


def test_join_reverses_restore_decision_and_shared_store():
    a = Task("A", (Action("compute", 5), read("load", 0, 8, "a", 8)))
    b = Task("B", (Action("compute", 4), read("load", 0, 7, "b", 7)))
    cases = [Query(k, (a, b, Task("J", (Action("join", 6),), (k,))), "dag") for k in ("A", "B")]
    assert [q.solve().time_ns for q in cases] == [11, 10]
    assert [q.solve().parts[0].object_id for q in cases] == ["b", "a"]
    assert materialize(cases, 0).stored_bytes == 15
    report = materialize(cases, 0.3)
    assert report.minimum_proved and report.stored_bytes == 7
    assert all(x.execution.time_ns <= x.deadline_ns for x in report.witnesses)
    with pytest.raises(Infeasible):
        replay(cases[0], cases[0].solve().choices, stored=[])


def test_materialization_against_direct_store_enumeration():
    rng = Random(201)
    for _ in range(35):
        n = rng.randint(1, 4)
        tasks = random_forest(rng, n)
        cases = [Query("first", tasks), Query("second", tasks, fixed_ns=rng.randint(1, 15))]
        limits = [q.solve().time_ns * 11 // 10 for q in cases]
        best = 2 * n
        for widths in product(range(3), repeat=n):
            # Manually restrict unit and two-unit choices, including non-root reads.
            if sum(widths) >= best:
                continue
            restricted = tuple(
                replace(
                    t, actions=tuple(a for a in t.actions if volume(a.parts) <= widths[int(t.key)])
                )
                for t in tasks
            )
            if all(
                min(forest_brute(restricted, q.fixed_ns, 0, True, {str(i) for i in range(n)}))
                <= deadline
                for q, deadline in zip(cases, limits)
            ):
                best = sum(widths)
        c = materialize(cases, 0.1)
        assert c.minimum_proved and c.stored_bytes == best
        coarse = materialize(cases, 0.1, exact_limit=0)
        assert coarse.storage_lower_bytes <= best <= coarse.stored_bytes
    tricky = Query("coarse", (Task("t", (Action("x", 5), read("y", 1, 4, "f"))),), quantum_ns=5)
    with pytest.raises(Uncertified):
        materialize([tricky], 0)


def test_anchor_reduction_and_dual_tail_against_dag():
    from lore.planner.workload import schedule_anchors

    rng = Random(402)
    for _ in range(100):
        tasks = []
        for i in range(rng.randint(1, 4)):
            key = f"root-{i}"
            gpu = rng.randrange(0, 16)
            root = Task(
                key,
                (
                    Action("rec", rng.randrange(1, 25)),
                    read("load", rng.randrange(5), rng.randrange(1, 21), key, 3),
                    read("split", gpu, rng.randrange(1, 15), key, 1, rng.randrange(gpu + 1)),
                ),
                pages=rng.randrange(3),
            )
            tasks.append(root)
            for j in range(rng.randrange(3)):
                tasks.append(
                    Task(f"{key}-leaf-{j}", (Action("probe", rng.randrange(10)),), (key,), 1)
                )
        rng.shuffle(tasks)
        q = Query("join", tuple(tasks), "anchors", page_limit=4)
        fast = q.solve()
        independent = schedule(tasks, page_limit=4)
        assert fast.exact and fast.time_ns == independent.time_ns
        assert fast.events == replay(q, fast.choices).events
        for limit in (1, 4, 10):
            bounded = schedule_anchors(tasks, max_vectors=limit)
            assert bounded.lower_ns <= fast.time_ns <= bounded.time_ns
    assert schedule_anchors(()).time_ns == 0
    root = Task("r", (Action("r", 3),), pages=1)
    leaf = Task("j", (Action("x", 1),), ("r",), pages=2)
    with pytest.raises(Infeasible):
        schedule_anchors((root, leaf), page_limit=2)
    with pytest.raises(ValueError):
        schedule_anchors((root, leaf, Task("t", (Action("x", 1),), ("j",))))


def test_branch_adapter_and_bandwidth():
    from types import SimpleNamespace

    from lore.planner.workload import branch_tasks, fit_bandwidth

    p = LOREPlanner(HardwareProfile("h", 2, 1, 1))
    tree = SimpleNamespace(
        page_tokens=16,
        segments=[
            SimpleNamespace(node_id=i, parent_id=parent, start_tok=a, end_tok=b)
            for i, parent, a, b in [(1, 0, 16, 48), (0, None, 0, 16), (2, 0, 16, 20)]
        ],
    )
    nodes = branch_tasks(p, tree, tier="s3", extents={1: Extent("id", 40, 190)})
    assert nodes[0].parents == ("0",) and nodes[0].pages == 2
    assert not tree_frontier(nodes).solve().parts
    tier = StorageTierProfile("x", 10, 5, 0.5, 4)
    assert fit_bandwidth(tier, [(30, 2, 5.5), (100, 1, 11)]).agg_bps == 6
    assert fit_bandwidth(tier, [(30, 1, 4)]) == tier
    with pytest.raises(ValueError):
        fit_bandwidth(tier, [(0, 0, 0)])


def test_packed_payload_round_trip_and_unmaterialized_ranges():
    import io

    from lore.planner.workload import pack_ranges

    media = {"blob": b"0123456789abcdef", "blob2": b"abcdefghijklmnop"}

    def read_slice(p):
        return media[p.object_id][p.start : p.end]

    tasks = [
        Task(key, [Action("rec", 100), Action("read", 0, 1, (span,))])
        for key, span in zip(
            "abc", [Extent("blob", 2, 8), Extent("blob", 6, 10), Extent("blob2", 9, 16)]
        )
    ]
    cert = materialize([Query("read", tasks)], 0)
    dest = io.BytesIO()
    store = pack_ranges(cert, read_slice, dest, block_bytes=3)
    assert dest.getvalue() == b"23456789jklmnop"
    assert len(dest.getvalue()) == cert.stored_bytes == 15
    for _, a in cert.witnesses[0].execution.choices:
        for p in a.parts:
            start, length = store.locate(p)
            dest.seek(start)
            assert dest.read(length) == read_slice(p)
    with pytest.raises(Infeasible):
        store.locate(Extent("blob", 0, 3))
    with pytest.raises(OSError):
        pack_ranges(cert, lambda p: b"", io.BytesIO())
    with pytest.raises(ValueError):
        pack_ranges(cert, read_slice, io.BytesIO(b"old"))
