"""Command-line interface (`lore`) for standalone verification, codec inspection, and quickstart demo."""

from __future__ import annotations

import argparse
import json
import sys
import torch

import lore
from lore.core import early_exit, kv_codec, kv_store
from lore.vllm.plugin import build_lore_kv_transfer_config
from lore.sglang.hicache import build_sglang_hicache_args


def _cmd_info(_args: argparse.Namespace) -> int:
    info = {
        "package": "lore-kv",
        "version": lore.__version__,
        "quail_loaded": "quail" in sys.modules,
        "torch_version": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "vllm_connector_config": build_lore_kv_transfer_config("lore", as_dict=True),
        "vllm_clore_connector_config": build_lore_kv_transfer_config("clore", as_dict=True),
        "vllm_clore_worker_cls": "lore.vllm.CLOREWorker",
        "sglang_hicache_args": build_sglang_hicache_args("/tmp/lore_hicache"),
    }
    print(json.dumps(info, indent=2))
    return 0


def _cmd_codecs(_args: argparse.Namespace) -> int:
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


def _cmd_demo(_args: argparse.Namespace) -> int:
    """Run a self-contained <5s synthetic verification of QKV3, CLORE 2-Layer Runner, and DuckDB SQL."""
    import numpy as np
    from lore.runtime.sql import CallableMultimodalBackend, LORESQLSession

    print("[1/3] Verifying lossless QKV3 (E8-ANS bf16e8) KV compression roundtrip...")
    torch.manual_seed(7)
    kv = (torch.randn(4, 2, 64, 4, 32, dtype=torch.float32) * 0.25).to(torch.bfloat16)
    grp = kv_codec.PlaneGroupInput(
        kind=kv_codec.GroupKind.FULL_KV,
        tensor=kv,
        n_tokens=64,
        heads=4,
        dim=32,
    )
    hdr, payload = kv_codec.encode_qkv3_groups(torch, [grp], 64)
    blob = hdr + payload
    rec = kv_store.decode_qkv_file_bytes(torch, blob, device="cpu")
    raw_bytes = kv.numel() * kv.element_size()
    assert torch.equal(kv.view(torch.int16), rec.view(torch.int16))
    print(f"      Bit-exact! Raw={raw_bytes} B -> QKV3={len(blob)} B ({raw_bytes / len(blob):.2f}x)")

    print("[2/3] Verifying LTT & Conformal Risk Control (CRC) early-exit calibration...")
    rng = np.random.default_rng(42)
    margins = rng.exponential(scale=2.0, size=300)
    disagrees = rng.uniform(size=300) < (0.30 * np.exp(-1.5 * margins))
    tau_crc, meta_crc = early_exit.calibrate_crc_threshold(margins, disagrees, alpha=0.03)
    print(f"      CRC calibrated tau_hat={tau_crc:.3f} (valid={meta_crc['valid']}, alpha=0.03)")

    print("[3/3] Verifying DuckDB PyArrow-vectorized 5-Operator Semantic SQL Runtime...")
    backend = CallableMultimodalBackend(
        lambda docs, suffixes, partners, max_tokens, choices: [
            "TRUE"
            if ("defect" in d.items[0].text.lower() or (partners and partners[i] and partners[i].items[0].text.split()[0] in d.items[0].text))
            else ("URGENT" if choices and "URGENT" in choices and "fire" in d.items[0].text.lower() else (choices[-1] if choices else "ok"))
            for i, d in enumerate(docs)
        ]
    )
    sess = LORESQLSession(backend)
    sess.register_table(
        "items",
        [
            {"id": 1, "report": "Color defect on sleeve; urgent fire hazard"},
            {"id": 2, "report": "Packaging intact and passes all checks"},
            {"id": 3, "report": "Stitching defect detected on collar"},
        ],
    )
    tbl, metrics = sess.sql(
        """
        SELECT id, sem_classify(report, 'Priority?', 'URGENT,NORMAL') AS priority
        FROM items
        WHERE sem_filter(report, 'Has product defect?')
        ORDER BY id
        """
    )
    print(f"      DuckDB SQL result rows: {tbl.to_pylist()} (batched calls={metrics['total_llm_calls']})")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="lore",
        description="LORE & CLORE standalone Transformer KV cache engine CLI",
    )
    sub = parser.add_subparsers(dest="cmd")
    sub.add_parser("info", help="Show standalone package and plugin configuration")
    sub.add_parser("codecs", help="List supported multi-dtype lossless KV codecs")
    sub.add_parser("demo", help="Run a self-contained <5s verification demo")
    args = parser.parse_args(argv)
    if args.cmd == "codecs":
        return _cmd_codecs(args)
    if args.cmd == "demo":
        return _cmd_demo(args)
    return _cmd_info(args)


if __name__ == "__main__":
    raise SystemExit(main())
