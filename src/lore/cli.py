"""Command-line interface (`lore`) for standalone inspection, `explain`, `verify`, and quickstart `demo`."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import lore
from lore.audit import explain_batch_plan, verify_outputs
from lore.planner import DocumentCostSpec, HardwareProfile, LOREPlanner, StorageTierProfile
from lore.vllm.plugin import build_lore_kv_transfer_config


def _cmd_info(_args: argparse.Namespace) -> int:
    import torch
    from lore.sglang.hicache import build_sglang_hicache_args

    info = {
        "package": "lore-kv",
        "version": lore.__version__,
        "quail_loaded": "quail" in sys.modules,
        "torch_version": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "modules": [
            "lore.config",
            "lore.planner (zero-torch)",
            "lore.format (QKV3Store, QCOL2Dataset)",
            "lore.clore (Standalone CLOREEngine)",
            "lore.vllm (LOREKVConnectorV1, CLOREKVConnectorV1, CLOREWorker)",
            "lore.sglang (LOREHiCacheStorage)",
            "lore.integrations (BatchAdmissionRouter, CLORESemanticBackend)",
            "lore.runtime (DuckDB PyArrow 5-Operator SQL)",
            "lore.audit (lore explain, lore verify)",
        ],
        "vllm_connector_config": build_lore_kv_transfer_config("lore", as_dict=True),
        "vllm_clore_connector_config": build_lore_kv_transfer_config("clore", as_dict=True),
        "sglang_hicache_args": build_sglang_hicache_args("/tmp/lore_hicache"),
    }
    print(json.dumps(info, indent=2))
    return 0


def _cmd_codecs(_args: argparse.Namespace) -> int:
    from lore.core import kv_codec, kv_store

    rows = []
    for dt_id, elem_b in sorted(kv_codec.DTYPE_ELEMENT_BYTES.items()):
        rows.append(
            {
                "dtype_id": int(dt_id),
                "dtype_name": kv_codec.DTYPE_NAMES.get(dt_id, str(dt_id)),
                "element_bytes": elem_b,
                "expected_compression_ratio": kv_codec.EXPECTED_COMPRESSION_RATIO.get(dt_id, 1.0),
            }
        )
    print(json.dumps({"codecs": list(kv_store.CODECS.keys()), "dtypes": rows}, indent=2))
    return 0


def _cmd_explain(args: argparse.Namespace) -> int:
    hw = HardwareProfile.h100_qwen3_8b_fp8(available_kv_hbm_gb=args.hbm_gb)
    planner = LOREPlanner(hw)
    if args.input:
        raw = json.loads(Path(args.input).read_text())
        docs = [DocumentCostSpec(**item) for item in raw["documents"]]
        has_qcol2 = bool(raw.get("has_qcol2", args.qcol2))
        sfx_tok = int(raw.get("suffix_tokens", args.suffix_tokens))
    else:
        # Built-in synthetic multimodal + text batch over S3 under tight HBM
        docs = [
            DocumentCostSpec(
                doc_id=f"vlm_doc_{i:03d}",
                prefix_tokens=2048 if i < 40 else 192,
                encoder_s=0.045 if i < 40 else 0.0,
                stored_bytes=(2048 if i < 40 else 192) * hw.stored_kv_bytes_per_token,
                tier=args.tier,
            )
            for i in range(64)
        ]
        has_qcol2 = bool(args.qcol2)
        sfx_tok = int(args.suffix_tokens)

    plan = planner.plan_batch(
        docs,
        suffix_tokens=sfx_tok,
        has_qcol2=has_qcol2,
        layer_slab_gb=args.slab_gb,
        allow_early_exit=True,
    )
    if args.json:
        print(json.dumps(plan.to_dict(), indent=2))
    else:
        print(explain_batch_plan(plan))
    return 0


def _read_report(path: str):
    def unique(pairs):
        if len(dict(pairs)) != len(pairs):
            raise ValueError(f"Duplicate JSON key in {path}")
        return dict(pairs)
    return json.loads(Path(path).read_text(), object_pairs_hook=unique)


def _cmd_verify(args: argparse.Namespace) -> int:
    ref_raw = _read_report(args.reference)
    cand_raw = _read_report(args.candidate)
    report = verify_outputs(
        ref_raw,
        cand_raw,
        min_agreement=args.min_agreement,
        min_positive_f1=args.min_f1,
    )
    if args.json:
        print(json.dumps(report.to_dict(), indent=2))
    else:
        print(report.format_text())
    return 0 if report.passed else 1


def _cmd_demo(_args: argparse.Namespace) -> int:
    """10-second end-to-end demo covering beneficial reuse, harmful reuse detection,
    standalone `CLOREEngine` over `QCOL2` (`bf16zc`), DuckDB SQL, and `lore verify`.
    """
    import tempfile
    import torch
    import torch.nn as nn
    from lore.audit import explain_batch_plan, verify_outputs
    from lore.clore import CLOREEngine, StandaloneCLOREPipeline
    from lore.integrations import CLORESemanticBackend
    from lore.runtime import LORESQLSession

    hw = HardwareProfile.h100_qwen3_8b_fp8(available_kv_hbm_gb=2.0)
    planner = LOREPlanner(hw, tiers={"s3": StorageTierProfile.aws_s3_standard(gbps=1.8)})

    print("[1/4] Cost Optimizer (`lore explain`) — Beneficial Case vs Net-Loss Case:")
    # Case A: Short text docs on slow S3 -> Reuse is a NET LOSS (LMCache Load-All is much slower!)
    short_docs = [
        DocumentCostSpec(f"short_{i}", prefix_tokens=128, stored_bytes=128 * hw.stored_kv_bytes_per_token, tier="s3")
        for i in range(32)
    ]
    loss_plan = planner.plan_batch(short_docs, suffix_tokens=24, has_qcol2=False)
    print(f"  • Case A (32x 128-tok text on 1.8 GB/s S3): recommended={loss_plan.recommended_engine!r}, "
          f"reuse_beneficial={loss_plan.reuse_is_beneficial} "
          f"(Recompute={loss_plan.t_recompute_all_s:.3f}s vs Load-All={loss_plan.t_load_all_s:.3f}s)")

    # Case B: Multimodal + long docs under tight 2 GiB HBM -> CLORE 2-Layer QCOL2 wins decisively!
    heavy_docs = [
        DocumentCostSpec(
            f"mm_{i:02d}",
            prefix_tokens=3072,
            encoder_s=0.035,
            stored_bytes=3072 * hw.stored_kv_bytes_per_token,
            tier="s3",
        )
        for i in range(48)
    ]
    win_plan = planner.plan_batch(heavy_docs, suffix_tokens=32, has_qcol2=True, layer_slab_gb=1.0, allow_early_exit=True)
    print(explain_batch_plan(win_plan, max_docs_shown=2))

    print("\n[2/4] Standalone `CLOREEngine` over `QCOL2Dataset` (`bf16zc` Zstd + 2-Layer Slab):")
    torch.manual_seed(17)

    class _RMS(nn.Module):
        def __init__(self, d: int) -> None:
            super().__init__()
            self.weight = nn.Parameter(torch.ones(d))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            xf = x.float()
            return (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + 1e-6) * self.weight).to(x.dtype)

    class _Blk(nn.Module):
        def __init__(self, h: int) -> None:
            super().__init__()
            self.input_layernorm = _RMS(h)
            self.self_attn = nn.Module()
            self.self_attn.q_proj = nn.Linear(h, h, bias=False)
            self.self_attn.k_proj = nn.Linear(h, h // 2, bias=False)
            self.self_attn.v_proj = nn.Linear(h, h // 2, bias=False)
            self.self_attn.o_proj = nn.Linear(h, h, bias=False)
            self.post_attention_layernorm = _RMS(h)
            self.mlp = nn.Sequential(nn.Linear(h, h * 2, bias=False), nn.SiLU(), nn.Linear(h * 2, h, bias=False))

    toy = nn.Module()
    toy.model = nn.Module()
    toy.model.embed_tokens = nn.Embedding(256, 32)
    toy.model.layers = nn.ModuleList([_Blk(32) for _ in range(6)])
    toy.model.norm = _RMS(32)
    toy.lm_head = nn.Linear(32, 256, bias=False)
    toy = toy.to(torch.bfloat16).eval()

    pipe = StandaloneCLOREPipeline.from_model(toy, num_q_heads=4, num_kv_heads=2, head_dim=8)
    corpus = [[10 + ((i * 11 + j) % 200) for j in range(32)] for i in range(8)]
    queries = [[[220, 221, 222]] for _ in range(8)]

    with tempfile.TemporaryDirectory() as td:
        engine = CLOREEngine(pipe)
        ds = engine.materialize(corpus, td, codec="bf16zc", row_group_tokens=64)
        clore_out = engine.execute(corpus, queries, candidate_token_ids=[1, 2])
        ref_logits = torch.stack([
            pipe.forward_full_sequence(doc + suffix[0], candidate_token_ids=[1, 2])
            for doc, suffix in zip(corpus, queries)
        ])
        max_error = (ref_logits - clore_out.logits).abs().max().item()
        ref_preds = {f"doc_{i}": pred == 0 for i, pred in enumerate(ref_logits.argmax(-1).tolist())}
        cand_preds = {f"doc_{i}": (clore_out.predictions[i] == 0) for i in range(8)}
        print(f"  • QCOL2 stored={ds.summary()['stored_bytes']} B ({ds.summary()['compression_ratio']}x), "
              f"max absolute logit difference vs recompute={max_error:.6f}")

        print("\n[3/4] Output Equivalence Audit (`lore verify`):")
        report = verify_outputs(ref_preds, cand_preds, min_agreement=1.0, min_positive_f1=1.0)
        print(report.format_text())
        if not report.passed or not torch.isfinite(clore_out.logits).all():
            return 1

        print("\n[4/4] DuckDB SQL (`LORESQLSession`) wired directly to `CLOREEngine`:")
        clore_backend = CLORESemanticBackend(
            engine,
            encode_tokens=lambda s: [10 + (ord(c) % 200) for c in s[:32]] or [10],
            choice_token_map={"TRUE": 1, "FALSE": 2, "HIGH": 3, "LOW": 4},
        )
        sql_sess = LORESQLSession(clore_backend)
        sql_sess.register_table("tickets", [{"id": 1, "body": "Policy violation A"}, {"id": 2, "body": "Normal record B"}])
        tbl, _ = sql_sess.sql("SELECT id, sem_classify(body, 'Risk?', 'HIGH,LOW') AS risk FROM tickets")
        print(f"  • DuckDB -> CLOREEngine result: {tbl.to_pylist()}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="lore",
        description="LORE & CLORE standalone Transformer KV state optimizer and columnar engine",
    )
    sub = parser.add_subparsers(dest="cmd")
    sub.add_parser("info", help="Show standalone architecture and plugin configurations")
    sub.add_parser("codecs", help="List supported multi-dtype lossless KV codecs")
    sub.add_parser("demo", help="Run 10-second end-to-end demo (explain, CLOREEngine, verify, DuckDB)")

    p_exp = sub.add_parser("explain", help="Explain counterfactual batch/columnar KV plan")
    p_exp.add_argument("--input", type=str, default="", help="Optional JSON batch spec file")
    p_exp.add_argument("--tier", type=str, default="s3", choices=["dram", "nvme", "s3", "s3express"])
    p_exp.add_argument("--hbm-gb", type=float, default=4.0, help="Available KV HBM budget in GiB")
    p_exp.add_argument("--slab-gb", type=float, default=1.0, help="Per-slot CLORE 2-layer slab GiB")
    p_exp.add_argument("--suffix-tokens", type=int, default=32)
    p_exp.add_argument("--qcol2", action="store_true", default=False, help="Assume QCOL2 dataset is available")
    p_exp.add_argument("--no-qcol2", action="store_false", dest="qcol2")
    p_exp.add_argument("--json", action="store_true", help="Emit machine-readable JSON")

    p_ver = sub.add_parser("verify", help="Verify candidate outputs against reference ground truth")
    p_ver.add_argument("reference", type=str, help="Path to reference JSON {row_id: decision}")
    p_ver.add_argument("candidate", type=str, help="Path to candidate JSON {row_id: decision}")
    p_ver.add_argument("--min-agreement", type=float, default=0.98)
    p_ver.add_argument("--min-f1", type=float, default=0.98)
    p_ver.add_argument("--json", action="store_true")

    p_cmp = sub.add_parser("compare", help="Compare matched, repeated inference measurements")
    p_cmp.add_argument("reference")
    p_cmp.add_argument("candidate")

    args = parser.parse_args(argv)
    if args.cmd in {"compare", "verify"}:
        from lore.audit.parity import compare_runs

        try:
            if args.cmd == "verify":
                return _cmd_verify(args)
            comparison = compare_runs(_read_report(args.reference), _read_report(args.candidate))
        except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
            print(f"Invalid input: {exc}", file=sys.stderr)
            return 2
        print(json.dumps(comparison, indent=2, allow_nan=False))
        return 0 if comparison["passed"] else 1
    if args.cmd == "codecs":
        return _cmd_codecs(args)
    if args.cmd == "demo":
        return _cmd_demo(args)
    if args.cmd == "explain":
        return _cmd_explain(args)
    return _cmd_info(args)


if __name__ == "__main__":
    raise SystemExit(main())
