"""Replay aggregate measurements and modeled queries. No inference or network calls."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, replace
from pathlib import Path
from statistics import median
from types import SimpleNamespace

from lore.planner import DocumentCostSpec, HardwareProfile, LOREPlanner, StorageTierProfile
from lore.planner.workload import (
    Action,
    Extent,
    Query,
    Task,
    Uncertified,
    branch_tasks,
    fit_bandwidth,
    materialize,
    ns,
    plan_reads,
    prefix_task,
    replay,
    schedule_anchors,
    transfer_ns,
    tree_frontier,
    volume,
)


def profiles(data):
    p = data["hardware"]
    tt, tp, pp, ty, py = (p[k] for k in ("tt", "tp", "pp", "ty", "py"))
    det = tt * pp - tp**2
    a1 = (ty * pp - py * tp) / det
    a2 = (py * tt - ty * tp) / det / 2
    hw = HardwareProfile(
        "H100-Qwen3-14B",
        40,
        8,
        128,
        compression_ratio=1.45,
        prefill_a1_ms_per_tok=1000 * a1,
        prefill_a2_ms_per_tok2=1000 * a2,
        restore_decode_us_per_tok=1e6 * p["restore_s"] / p["restore_tokens"],
        per_doc_restore_overhead_s=p["restore_host_s"] / p["restore_docs"],
    )
    s = data["s3"]
    tier = StorageTierProfile(
        "s3", s["beta_agg_Bps"], s["beta_conn_Bps"], s["alpha_s"], s["connections"], s["chunk"]
    )
    return LOREPlanner(hw, {"s3": tier})


def io_experiment(data, tier):
    comparisons = []
    for name, idx, b, q, y in data["reads"]:
        # Keep every row of the held-out query outside both calibrations.
        train = [
            (u, v, w)
            for other, _, u, v, w in data["reads"]
            if other != name and other.split("-")[0] == name.split("-")[0]
        ]
        fitted = fit_bandwidth(tier, train)
        raw_rate = median(u / w for u, v, w in train) if train else tier.agg_bps
        comparisons.append(
            {
                "query": name,
                "row": idx,
                "bytes": b,
                "requests": q,
                "observed_s": y,
                "fitted_bytes_only_s": b / raw_rate,
                "fitted_physical_s": transfer_ns(fitted, b, q) / 1e9,
                "bytes_only_s": b / tier.agg_bps,
                "physical_s": transfer_ns(tier, b, q) / 1e9,
            }
        )

    def error(rows, key):
        delta = [abs(t[key] - t["observed_s"]) for t in rows]
        return {
            "median_abs_pct": 100 * median(x / t["observed_s"] for x, t in zip(delta, rows)),
            "wape_pct": 100 * sum(delta) / sum(t["observed_s"] for t in rows),
        }

    groups = {
        "all": comparisons,
        "CUAD": [t for t in comparisons if t["query"].startswith("CUAD-")],
    }
    hist = {
        name: {
            "n": len(rows),
            **{
                k: error(rows, k)
                for k in ("bytes_only_s", "physical_s", "fitted_bytes_only_s", "fitted_physical_s")
            },
        }
        for name, rows in groups.items()
    }
    # Independent 4B physical layout. Run the read DP without projecting time to a 14B GPU.
    ranges = [Extent(slab, i, i + n) for _, slab, i, n in data["extents4b"]]
    out = {}
    for name, items in [
        ("full", ranges),
        ("shortest_6", [x for _, x in sorted(zip((e[0] for e in data["extents4b"]), ranges))[:6]]),
    ]:
        pick = plan_reads(tier, items)
        out[name] = {
            "before": len(items),
            "after": len(pick.spans),
            "bytes": pick.requested_bytes,
            "overread": pick.transferred_bytes - pick.requested_bytes,
            "requests": pick.requests,
            "predicted_s": pick.io_ns / 1e9,
        }
    # Stress a single connection and a dense set of small disjoint segments.
    small = [Extent("synthetic", j * 65536, j * 65536 + 49152) for j in range(64)]
    for opt, t in [("one", replace(tier, connections=1)), ("many", tier)]:
        grouped = plan_reads(t, small)
        out["synthetic_" + opt] = {
            "before": 64,
            "after": len(grouped.spans),
            "unmerged_ms": transfer_ns(t, volume(small), 64) / 1e6,
            "predicted_ms": grouped.io_ns / 1e6,
            "overread": grouped.transferred_bytes - grouped.requested_bytes,
        }
    return {"errors": hist, "excluded": data["excluded"], "predictions": comparisons, "ranges": out}


def flat(data, planner, step):
    hw = planner.hardware
    return tuple(
        prefix_task(
            planner,
            DocumentCostSpec(
                str(i),
                n,
                tier="s3",
                stored_bytes=round(n * hw.raw_kv_bytes_per_token / hw.compression_ratio),
            ),
            tile_tokens=step,
            pages=(n + 15) // 16,
        )
        for i, (n, *_) in enumerate(data["extents4b"])
    )


def branches(data, planner, step):
    tree = SimpleNamespace(
        segments=[
            SimpleNamespace(node_id=i, parent_id=p, start_tok=a, end_tok=b)
            for i, p, a, b in data["segments"]
        ],
        page_tokens=data["page_tokens"],
    )
    hw = planner.hardware
    ext = {
        i: Extent(f"tree/{i}", 0, round((b - a) * hw.raw_kv_bytes_per_token / hw.compression_ratio))
        for i, _, a, b in data["segments"]
    }
    return branch_tasks(planner, tree, tier="s3", extents=ext, tile_tokens=step)


def suffixes(data, hw):
    lengths = [n for n, *_ in data["extents4b"]]
    return {
        k: ns(
            sum(
                (hw.prefill_a1_ms_per_tok * s + hw.prefill_a2_ms_per_tok2 * (u + 2 * n * s)) * 1e-3
                for n in lengths
            )
        )
        for k, (s, u) in data["suffixes"].items()
    }


def summary(plan):
    return {
        "lower_s": plan.lower_ns / 1e9,
        "time_s": plan.time_ns / 1e9,
        "exact": plan.exact,
        "reads": sum(bool(a.parts) for _, a in plan.choices),
        "split": sum(a.name.startswith("split:") for _, a in plan.choices),
        "volume": volume(plan.parts),
        "peak_pages": plan.peak_pages,
    }


def describe_store(cert):
    return {
        "full_bytes": cert.full_bytes,
        "stored_bytes": cert.stored_bytes,
        "reduction_pct": (1 - cert.stored_bytes / cert.full_bytes) * 100,
        "minimum_proved": cert.minimum_proved,
        "storage_lower_bytes": cert.storage_lower_bytes,
        "stored": [asdict(p) for p in cert.stored],
        "queries": {
            w.name: {
                "full": summary(w.reference),
                "deadline_ns": w.deadline_ns,
                "actual_ns": w.execution.time_ns,
                "upper_gap_pct": 100 * (w.execution.time_ns / w.reference.lower_ns - 1),
                "choices": [(key, a.name) for key, a in w.execution.choices],
            }
            for w in cert.witnesses
        },
    }


def storage_experiment(data, planner, quantum):
    # All frequencies are distinct finite obligations. No averaging of losses.
    costs = suffixes(data, planner.hardware)
    queries = []
    for speed in (1.0, 0.5):
        p = LOREPlanner(
            planner.hardware,
            {"s3": replace(planner.tiers["s3"], agg_bps=speed * planner.tiers["s3"].agg_bps)},
        )
        tasks = branches(data, p, 512)
        for name, q in costs.items():
            queries.append(Query(f"{name}@{speed}", tasks, fixed_ns=q, quantum_ns=quantum))
    # Reuse the same segment IDs on a changed subset of anchors.
    active = {key for i, key in enumerate(data["leaf_ids"]) if i % 2 == 0}
    for i, p, _, _ in reversed(data["segments"]):
        if i in active and p is not None:
            active.add(p)
    subset = tuple(t for t in queries[0].tasks if int(t.key) in active)
    fixed = ns(
        sum(
            planner.hardware.suffix_seconds(d[0], 47)
            for d, leaf in zip(data["extents4b"], data["leaf_ids"])
            if leaf in active
        )
    )
    queries.append(Query("filter-even-index", subset, fixed_ns=fixed, quantum_ns=quantum))
    reports = {}
    for eps in (0.01, 0.05, 0.1):
        try:
            cert = materialize(queries, eps)
            report = describe_store(cert)
            # Winner is an executable witness, even if rounded replanning chooses another label.
            for q, w in zip(queries, cert.witnesses):
                assert replay(q, w.execution.choices, cert.stored).time_ns <= w.deadline_ns
            reports[str(eps)] = report
        except Uncertified as exc:
            reports[str(eps)] = {"error": str(exc)}
    return reports


def join_case(tasks, hw, lengths, probes, ids, *, beam=None, limit=None, max_vectors=None):
    selected = tuple(tasks[i] for i in ids)
    consumers = tuple(
        Task(
            "join-" + str(i),
            (Action("probes", ns(sum(hw.suffix_seconds(lengths[i], p) for p in probes))),),
            (tasks[i].key,),
        )
        for i in ids
    )
    pipeline = Query("join", selected + consumers, "dag", page_limit=limit, beam=beam)
    stats = {}
    joint = schedule_anchors(pipeline.tasks, page_limit=limit, max_vectors=max_vectors, stats=stats)
    generic = pipeline.solve() if max_vectors is None else None
    if beam is None and generic is not None:
        assert generic.time_ns == joint.time_ns
    fixed = sum(v.actions[0].gpu_ns for v in consumers)
    # Give both baselines the same DAG scheduler after mode selection.
    tree = tree_frontier(selected, quantum_ns=1 if len(ids) < 7 else 1_000_000)
    result = {
        "anchors": len(selected),
        "probe_pairs": len(selected) * len(probes),
        "joint": summary(joint),
        "order_search": stats,
        "generic": summary(generic) if generic else None,
        "beam": beam,
        "page_limit": limit,
        "events": [
            {
                "key": e.key,
                "mode": e.action.name,
                "io_start": e.io_start_ns,
                "io_end": e.io_start_ns + e.action.io_ns,
                "gpu_start": e.gpu_start_ns,
                "gpu_end": e.end_ns,
            }
            for e in joint.events
        ],
    }
    for tag, suffix in [("restore_only", 0), ("fixed_suffix", fixed)]:
        picks = dict(tree.solve(suffix).choices)
        forced = tuple(replace(t, actions=(picks[t.key],)) for t in selected) + consumers
        result[tag] = summary(schedule_anchors(forced, page_limit=limit))
        if joint.exact:
            assert result[tag]["time_s"] >= joint.time_ns / 1e9
    assert replay(pipeline, joint.choices).time_ns == joint.time_ns
    return result


def dag_experiment(data, planner):
    hw = planner.hardware
    lengths = [n for n, *_ in data["extents4b"]]
    ids = sorted(range(len(lengths)), key=lambda i: -lengths[i])
    # Whole-document modes isolate join ordering from split granularity.
    tasks = flat(data, planner, None)
    probes = data["probe_lengths"]
    small = join_case(tasks, hw, lengths, probes, [ids[i] for i in (0, 5, 12, 21, 33)])
    wide = join_case(tasks, hw, lengths, probes, ids, beam=16, limit=6103)
    tiled = flat(data, planner, 512)
    split = join_case(tiled, hw, lengths, probes, ids, limit=6103, max_vectors=4000)
    split_queries = []
    for label, group in [("33", probes), ("12", probes[:12])]:
        jobs = tuple(
            Task(
                f"probe-{t.key}",
                (Action("run", ns(sum(hw.suffix_seconds(lengths[int(t.key)], p) for p in group))),),
                (t.key,),
            )
            for t in tiled
        )
        split_queries.append(
            Query(label, tiled + jobs, "anchors", page_limit=6103, max_vectors=4000)
        )
    joint_store = materialize(split_queries, 0.01)
    a = Task(
        "A", (Action("compute", 5_000_000), Action("load", 0, 8_000_000, (Extent("a", 0, 8),)))
    )
    b = Task(
        "B", (Action("compute", 4_000_000), Action("load", 0, 7_000_000, (Extent("b", 0, 7),)))
    )
    cases = [
        Query(k, (a, b, Task("join", (Action("probe", 6_000_000),), (k,))), "dag")
        for k in ("A", "B")
    ]
    # A shared collection of four real-length anchors and three downstream task shapes.
    sub = tuple(tasks[ids[j]] for j in (0, 5, 12, 21))
    joint_queries = []
    for label, selected in [("leading", sub[:2]), ("trailing", sub[2:]), ("all", sub)]:
        jobs = tuple(
            Task(
                f"probe-{t.key}",
                (
                    Action(
                        "run", ns(sum(hw.suffix_seconds(lengths[int(t.key)], p) for p in probes))
                    ),
                ),
                (t.key,),
            )
            for t in selected
        )
        joint_queries.append(Query(label, sub + jobs, "dag"))
    return {
        "exact_slice": small,
        "whole_full": wide,
        "tiled_full": split,
        "join_store_1pct": describe_store(joint_store),
        "two_anchor_storage": {str(e): describe_store(materialize(cases, e)) for e in (0, 0.3)},
        "four_anchor_storage": describe_store(materialize(joint_queries, 0.01)),
    }


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("--output", type=Path, default=Path("workload-results.json"))
    cli.add_argument("--quantum-ns", type=int, default=1_000_000)
    cli.add_argument(
        "--fixture", type=Path, default=Path(__file__).with_name("data") / "workload_cuad.json"
    )
    args = cli.parse_args()
    data = json.loads(args.fixture.read_text())
    p = profiles(data)
    costs = suffixes(data, p.hardware)
    n = sum(d[0] for d in data["extents4b"])
    count = sum(b - a for _, _, a, b in data["segments"])
    out = {
        "historical_and_ranges": io_experiment(data, p.tiers["s3"]),
        "quantum_ns": args.quantum_ns,
        "suffix_ns": costs,
        "tokens_before": n,
        "tokens_after": count,
        "variants": {},
    }
    print("I/O", out["historical_and_ranges"]["errors"], flush=True)
    for name, tasks, closure in [
        ("flat_whole", flat(data, p, None), True),
        ("flat_tiled", flat(data, p, 512), True),
        ("tree_whole", branches(data, p, None), True),
        ("tree_tiled", branches(data, p, 512), True),
        ("tree_resident", branches(data, p, 512), False),
    ]:
        f = tree_frontier(tasks, quantum_ns=args.quantum_ns, require_loaded_parent=closure)
        out["variants"][name] = {k: summary(f.solve(q)) for k, q in costs.items()}
        print(name, len(f.labels), out["variants"][name]["CUAD-5"], flush=True)
    out["semantic"] = dag_experiment(data, p)
    print("DAG", out["semantic"]["whole_full"]["joint"], flush=True)
    out["storage"] = storage_experiment(data, p, args.quantum_ns)
    for eps, r in out["storage"].items():
        print("Storage", eps, r.get("stored_bytes"), r.get("error"), flush=True)
    args.output.write_text(json.dumps(out, indent=2) + "\n")


if __name__ == "__main__":
    main()
