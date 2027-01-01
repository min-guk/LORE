"""QUAIL-B SF 0.1 conditional join runner. Only calibrate, build and run can start vLLM."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from importlib.metadata import version
from pathlib import Path

from quail_b import get_query
from quail_b.substrait import output_name
from tokenizers import Tokenizer

from benchmarks.conditional_joins.quail import CATALOG, tables_for, truth_for
from lore.core import kv_store
from lore.integrations.conditional_joins import (
    ARMS,
    SINGLES,
    STARS,
    Executor,
    Query,
    aliases,
    default_arm,
    evidence,
)
from lore.vllm.conditional.inference import Prompts

from .extract import archive_hash
from .stages import data, profile

MODEL = "Qwen/Qwen3-14B"
REVISION = "40c069824f4251a91eefaf281ebe4c544efd3e18"
MODEL_SPEC = MODEL + "@" + REVISION
SMALL_SPEC = "Qwen/Qwen3-4B@1cfa9a7208912126459214e8b04321603b3df60c"
MODEL_LAYERS = {MODEL_SPEC: 40, SMALL_SPEC: 36}
CAT = {r["id"]: r for r in CATALOG["queries"]}
SUITES = {"smoke": ("FEV-7",), "single": SINGLES, "multi": STARS, "all": SINGLES + STARS}
COMPARISONS = {
    True: (
        "cf",
        "stats",
        "cf_gate",
        "cf_resume",
        "stats_resume",
        "ordered_resume",
        "matched_resume",
        "joint_gate",
        "joint_resume",
    ),
    False: ("cf", "stats", "ordered", "matched", "joint", "online", "mean", "risk"),
}


def write(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, allow_nan=False, sort_keys=True, indent=2) + "\n")
    tmp.replace(path)


def digest(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True).encode()).hexdigest()


class Tokens:
    """Use the pinned JSON for both replay and token-ID generation."""

    def __init__(self, path):
        self.tok = Tokenizer.from_file(str(path))

    def encode(self, text, add_special_tokens=False):
        return self.tok.encode(text, add_special_tokens=add_special_tokens).ids

    def __call__(self, text, **kw):
        return {"input_ids": self.encode(text, **kw)}


class Labels:
    def __init__(self, spec, truth):
        self.lookup = {
            op.id: truth.predicates[truth.key_for_template(op.prompt)].answer
            for op in spec.info.operators
        }

    def __call__(self, op, keys, hints, phase):
        answer = self.lookup[op.id]
        return [answer(*k) for k in keys]


def reference(executor, result):
    """Independent comparisons against the archived QUAIL-B oracle for full scans."""
    import pandas as pd

    spec = executor.q.spec
    expected = CAT[spec.id]
    many = len(spec.info.joins) > 1
    digests = []
    for op in spec.info.joins:
        columns = op.relations if many else [output_name(f"{a}.id") for a in op.relations]
        frame = pd.DataFrame(list(executor.edges[op.id]), columns=columns, dtype="string")
        digests.append(archive_hash(frame))
    if (
        digests != (expected["expected_edge_digests"] if many else [expected["expected_sha256"]])
        or result["rows"] != expected["rows"]
        or result["calls"] != expected["calls"]
    ):
        raise RuntimeError(f"{spec.id}: full scan differs from archived results, {digests}")


def arms(args, q):
    many = q in STARS
    if args.arms:
        names = args.arms
    elif getattr(args, "paired", False):
        names = (
            ("cf", "cf_resume", "matched_resume", "joint_resume")
            if many
            else ("cf", "matched", "joint")
        )
    elif args.compare:
        names = (
            ("cf", "cf_resume", "matched_resume", "joint_resume")
            if args.smoke
            else COMPARISONS[many]
        )
    else:
        names = [default_arm(q)]
    if len(set(names)) != len(names) or (len(names) > 1 and "cf" not in names):
        raise ValueError("Comparisons require unique arms including cf")
    for name in names:
        a = ARMS[name]
        if (not many and a.route != "full") or (many and a.online):
            raise ValueError(f"{name} is unsupported for {q}")
        if a.route == "priced" and not args.resume_us > 0:
            raise ValueError("Provide --resume-us from an independent calibration")
    return list(names)


def audit_modes(groups):
    controls = any(ARMS[name].mode != "cuts" for names in groups.values() for name in names)
    return ("read", "mixed", "cf") if controls else ("read", "mixed")


def replay(args, queries, truth):
    p = profile(data(), 1, layers=MODEL_LAYERS[args.spec])
    totals = {}
    report = {}
    for q, query in queries.items():
        many = q in STARS
        names = arms(args, q)
        if args.compare and many and not args.smoke:
            names += ["ordered_pilot", "joint_pilot"]
        label = Labels(query.spec, truth)
        records = {}
        for name in dict.fromkeys(["cf", *names]):
            ex = Executor(query, p, label, arm=ARMS[name], resume_us=args.resume_us)
            r = ex.run()
            for key in ("planning_s", "evidence_s"):
                r.pop(key)
            records[name] = r
            if name == "cf":
                if args.sample_rows:
                    from itertools import product

                    # Independent exhaustive oracle for a bounded prefix of each table.
                    domains = {a: list(docs) for a, docs in query.docs.items()}
                    for op in query.spec.info.filters:
                        ids = domains[op.relation]
                        domains[op.relation] = [i for i in ids if label.lookup[op.id](i)]
                    edges = []
                    for op in query.spec.info.joins:
                        left, right = (domains[a] for a in op.relations)
                        edges.append({k for k in product(left, right) if label.lookup[op.id](*k)})
                    if evidence(edges)["support_sha256"] != r["support_sha256"]:
                        raise RuntimeError("Incorrect smoke full scan")
                else:
                    reference(ex, r)
            if (
                r["support_sha256"] != records["cf"]["support_sha256"]
                or r["rows"] != records["cf"]["rows"]
            ):
                raise RuntimeError(f"ID multiset mismatch in {q}/{name}")
            if many:
                totals[name] = totals.get(name, 0) + r["pairs"]
        report[q] = records
        print(
            q,
            records["cf"]["rows"],
            "rows",
            {k: r["pairs"] for k, r in records.items()},
            flush=True,
        )
    if not args.sample_rows and set(STARS) <= queries.keys():
        for name, pairs in totals.items():
            route = ARMS[name].route
            expected = {"full": 1610803, "gate": 1457310, "resume": 1415775}.get(route)
            if expected is not None and expected != pairs:
                raise RuntimeError(f"{name}: expected {expected} probes, observed {pairs}")
    return {
        "queries": report,
        "multi_pairs": totals,
        "kind": "cpu_replay",
        "source": data()["source"],
    }


def inputs(args):
    pinned = data()["source"]
    if version("quail-b") != pinned["version"]:
        raise ValueError("Install quail-b==0.7.0")
    tok = args.model / "tokenizer.json"
    if hashlib.sha256(tok.read_bytes()).hexdigest() != pinned["tokenizer"]:
        raise ValueError("Tokenizer does not match the fixture")
    prompts = Prompts(Tokens(tok))
    specs = [get_query(q) for q in args.queries]
    tables = tables_for(specs, args.tables)
    if args.sample_rows:
        tables = {name: table.slice(0, args.sample_rows) for name, table in tables.items()}
    queries = {s.id: Query(s, tables, prompts) for s in specs}
    if max(q.maximum for q in queries.values()) >= 32768:
        raise ValueError("Prompt would exceed max_model_len with one generated token")
    prefixes = {}
    for q in queries.values():
        for a in sorted({aliases(o)[0] for o in q.spec.info.operators}):
            for doc in q.docs[a].values():
                ids = prompts.prefix(doc)
                ids = ids[: len(ids) // 16 * 16]
                if not ids:
                    raise ValueError("Expected a full page")
                prefixes.setdefault(kv_store.key_of(ids, args.spec), ids)
    layers = MODEL_LAYERS[args.spec]
    budget = sum(layers * 4096 * len(ids) + kv_store.HEADER_BYTES for ids in prefixes.values())
    summary = {
        "smoke": args.smoke,
        "queries": args.queries,
        "max_prompt": {k: q.maximum for k, q in queries.items()},
        "bf16_bytes": budget,
        "documents": len(prefixes),
        "prefixes_sha256": digest(sorted(prefixes)),
        "model": args.spec,
        "layers": layers,
        "sample_rows": args.sample_rows,
        "tokenizer_sha256": pinned["tokenizer"],
    }
    print(json.dumps(summary), flush=True)
    truth = None
    if args.action == "replay" or (args.action == "run" and args.mode == "controlled"):
        truth = truth_for(specs, args.cache)
    return prompts, queries, truth, prefixes, summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "action", choices=["check", "replay", "calibrate", "build", "run", "report"]
    )
    parser.add_argument(
        "--model",
        type=Path,
        default=os.getenv("JOIN_MODEL"),
    )
    parser.add_argument(
        "--tables",
        type=Path,
        default=Path(os.getenv("JOIN_TABLES", "/tmp/quailb_sf01_cache/sf0.1")),
    )
    parser.add_argument(
        "--cache",
        type=Path,
        default=Path(os.getenv("JOIN_LABELS", str(Path.home() / ".cache/quail-b"))),
    )
    subset = parser.add_mutually_exclusive_group()
    subset.add_argument("--suite", choices=SUITES, default="smoke")
    subset.add_argument("--queries", nargs="+", choices=SINGLES + STARS)
    selection = parser.add_mutually_exclusive_group()
    parser.add_argument(
        "--checkpoint",
        choices=("14b", "4b"),
        default="14b",
        help="Explicit 4B replication or the primary 14B checkpoint. Both require BF16.",
    )
    parser.add_argument(
        "--sample-rows",
        type=int,
        help="Diagnostic only. Use the first N rows of each verified input table.",
    )
    selection.add_argument(
        "--paired",
        action="store_true",
        help="Run cf, matched and joint controls, with resume for stars",
    )
    selection.add_argument("--arms", nargs="+", choices=ARMS)
    selection.add_argument(
        "--compare", action="store_true", help="Run the comparison matrix in the selected mode"
    )
    parser.add_argument(
        "--work", type=Path, required=True, help="Dedicated output directory for one set of queries"
    )
    parser.add_argument("--mode", choices=("controlled", "live"), default="live")
    parser.add_argument("--trials", type=int)
    parser.add_argument(
        "--cpu-offload-gb",
        type=float,
        default=0.0,
        help="vLLM weight offload in GiB for memory-constrained diagnostics. Default is GPU-only.",
    )
    parser.add_argument("--resume-us", type=float, default=0)
    parser.add_argument("--tag", default="main", help="Run identifier within this work directory")
    args = parser.parse_args()
    if not math.isfinite(args.cpu_offload_gb) or args.cpu_offload_gb < 0:
        parser.error("--cpu-offload-gb must be finite and nonnegative")
    args.work = args.work.resolve()
    args.smoke = args.queries is None and args.suite == "smoke"
    args.spec = MODEL_SPEC if args.checkpoint == "14b" else SMALL_SPEC
    if args.model is None:
        repo, revision = args.spec.split("@")
        args.model = (
            Path.home()
            / ".cache/huggingface/hub"
            / ("models--" + repo.replace("/", "--"))
            / "snapshots"
            / revision
        )
    if args.smoke:
        if args.sample_rows not in (None, 32):
            parser.error("The smoke fixture always uses 32 rows per input table")
        args.sample_rows = 32
    if args.sample_rows is not None and args.sample_rows < 1:
        parser.error("--sample-rows must be positive")
    if args.trials is None:
        args.trials = 3 if args.compare or args.paired or (args.arms and len(args.arms) > 1) else 1
    args.queries = list(args.queries or SUITES[args.suite])
    if (
        len(set(args.queries)) != len(args.queries)
        or args.trials < 1
        or not args.tag.replace("-", "").isalnum()
    ):
        parser.error("Unique queries, positive trials and an alphanumeric tag are required")
    if args.action in ("calibrate", "build", "run"):
        visible = os.environ.get("CUDA_VISIBLE_DEVICES", "")
        if not visible or visible == "-1" or "," in visible:
            parser.error("Set CUDA_VISIBLE_DEVICES to exactly one allocated GPU")
    if args.action == "report":
        from .report import summarize

        return summarize(args.work / args.mode / args.tag)
    for q in args.queries:
        arms(args, q)
    prompts, queries, truth, prefixes, summary = inputs(args)
    if args.action == "check":
        from .gpu import check

        return check(args, summary, require_weights=False)
    if args.action == "replay":
        prior = args.work / "cpu.json"
        if prior.is_file() and json.loads(prior.read_bytes())["inputs"] != summary:
            raise ValueError("Keep one input selection per work directory")
        output = replay(args, queries, truth)
        write(args.work / "cpu.json", dict(**output, inputs=summary))
        print("Verified", output["multi_pairs"])
        return
    from .gpu import execute

    return execute(args, prompts, queries, truth, prefixes, summary)


if __name__ == "__main__":
    main()
