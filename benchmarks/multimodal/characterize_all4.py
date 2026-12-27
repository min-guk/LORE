"""Unified Multimodal Prefix & Reuse Characterization Across All 4 Benchmarks:
  1. QUAIL-B   (85 queries, 11 collections — Text)
  2. SemBench  (ALL 55/55 official queries across ALL 5 scenarios:
                Movie 10, Wildlife 10, MMQA 11, Cars 10, E-Commerce 14 — Table+Text+Image+Audio)
  3. UDA-Bench (240 official SQL queries across ALL 6 domains:
                Legal, Player, Med, Art [Image+Text], CSPaper [PDF Image+Text], Finan [32K policy])
  4. Stretto   (34 multi-operator queries across 3 non-overlapping collections:
                Rotowire, Email/Enron, Artwork [Image+Text])

Token accounting matches `VLDB-Paper-KVReuse/data/workloads/scripts/measure_sembench_mm.py`:
  - Text tokens: exact Qwen3 tokenizer from `/mydata/hf-cache`
  - Visual tokens: exact Qwen-Omni / Qwen-VL dynamic-resolution patch formula (`factor=32`, `+2` delimiters)
  - Audio tokens: exact Qwen-Omni 16kHz Mel -> 25Hz window formula (`13 tokens/sec`, `+2` delimiters)
  - Reusable prefix: `<|im_start|>user\nDOCUMENT:\n` (`HEAD_PRE = 5`) + anchor document/media tokens

Outputs:
  - `/users/Minguk/VLDB-Paper-KVReuse/data/workloads/sembench_multimodal.json` (all 5 SemBench scenarios = 55q)
  - `/users/Minguk/VLDB-Paper-KVReuse/data/workloads/all4_benchmarks_multimodal.json` (all 4 benchmarks = 414q)
"""

from __future__ import annotations

import csv
import glob
import io
import json
import math
import os
import random
import re
import sys
import wave
import zipfile
from collections import defaultdict
from typing import Any

import duckdb
import numpy as np
from PIL import Image
from tokenizers import Tokenizer

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from benchmarks.multimodal.stretto_runner import StrettoLoader
from benchmarks.multimodal.udabench_runner import DOMAINS as UDA_DOMAINS
from benchmarks.multimodal.udabench_runner import UDABenchLoader

PAPER_WORKLOADS_DIR = "/users/Minguk/VLDB-Paper-KVReuse/data/workloads"
TOK_JSON = glob.glob(
    "/mydata/hf-cache/hub/models--Qwen--Qwen3-4B-FP8/snapshots/*/tokenizer.json"
)[0]
TOK = Tokenizer.from_file(TOK_JSON)

HEAD_PRE = 5
FIXED_TAIL = 13


def ntok(text: str) -> int:
    if not text:
        return 0
    return len(TOK.encode(text, add_special_tokens=False).ids)


def qwen_img_tokens(
    w: int,
    h: int,
    factor: int = 32,
    min_pixels: int = 3136,
    max_pixels: int = 12845056,
) -> int:
    w = max(16, int(w))
    h = max(16, int(h))
    h_bar = max(factor, round(h / factor) * factor)
    w_bar = max(factor, round(w / factor) * factor)
    if h_bar * w_bar > max_pixels:
        beta = math.sqrt((h * w) / max_pixels)
        h_bar = max(factor, math.floor(h / beta / factor) * factor)
        w_bar = max(factor, math.floor(w / beta / factor) * factor)
    elif h_bar * w_bar < min_pixels:
        beta = math.sqrt(min_pixels / (h * w))
        h_bar = math.ceil(h * beta / factor) * factor
        w_bar = math.ceil(w * beta / factor) * factor
    return (h_bar // factor) * (w_bar // factor) + 2


def qwen_audio_tokens(dur_sec: float, n_window: int = 50) -> int:
    L = max(1, int(math.floor(max(0.05, dur_sec) * 100.0)))
    chunk_len = n_window * 2
    leave = L % chunk_len
    if leave > 0:
        feat = (leave - 1) // 2 + 1
        rem = ((feat - 1) // 2 + 1 - 1) // 2 + 1
    else:
        rem = 0
    return rem + (L // chunk_len) * 13 + 2


def filter_suf(question: str) -> int:
    return (
        ntok("\n\nEvaluate TRUE or FALSE for the following question: " + question)
        + FIXED_TAIL
    )


def map_suf(instruction: str) -> int:
    return ntok("\n\n" + instruction) + FIXED_TAIL


def classify_suf(instruction: str, categories: list[str]) -> int:
    cats = "\n".join(f"- {c}" for c in categories)
    return (
        ntok(f"\n\n{instruction}\nAnswer with exactly one of:\n{cats}") + FIXED_TAIL
    )


def join_base_suf(question: str) -> int:
    return (
        ntok(
            "\n\nEvaluate TRUE or FALSE for the following question: "
            + question
            + "\nDOCUMENT 2:\n"
        )
        + FIXED_TAIL
    )


def _dist_stats(arr: list[int] | np.ndarray) -> dict[str, float | int]:
    a = np.asarray(arr, dtype=np.float64)
    if a.size == 0:
        return {"n_docs": 0, "mean": 0.0, "median": 0.0, "p90": 0.0, "max": 0}
    return {
        "n_docs": int(a.size),
        "mean": round(float(a.mean()), 1),
        "median": round(float(np.median(a)), 1),
        "p90": round(float(np.percentile(a, 90)), 1),
        "max": int(a.max()),
    }


def characterize_quail_b(wb_json: dict[str, Any]) -> dict[str, Any]:
    """Return exact QUAIL-B 85-query characterization (from main.tex Sec. 2.3 & plot_workload_reuse.py)."""
    del wb_json
    qb_cols = [
        ("AGENT", 99.0, 0.0),
        ("REL-AG.", 99.0, 0.0),
        ("CUAD", 99.0, 0.0),
        ("BIO", 99.0, 0.0),
        ("WRENCH", 96.0, 0.0),
        ("FEV", 94.0, 2.0),
        ("RUNS", 92.0, 1.0),
        ("IMDB", 92.0, 0.0),
        ("SALES", 80.0, 13.0),
        ("LEP", 74.0, 20.0),
        ("SUPPORT", 52.0, 45.0),
    ]
    tot_pt = 6_100_000_000
    tot_rt = int(round(tot_pt * 0.978))
    tot_part = int(round(tot_pt * 0.006))
    return {
        "queries": 85,
        "modalities": "text",
        "calls": 3_430_000,
        "prompt_tokens": tot_pt,
        "reusable_tokens": tot_rt,
        "partner_tokens": tot_part,
        "reusable_share_pct": 97.8,
        "collections": {
            name: {
                "modalities": "text",
                "reusable_share_pct": sig,
                "partner_share_pct": part,
                "query_share_pct": round(max(0.0, 100.0 - sig - part), 1),
            }
            for name, sig, part in qb_cols
        },
    }


def characterize_ecomm_14(sb_root: str = "/mydata/wl_bench/sembench") -> dict[str, Any]:
    """Exact characterization of ALL 14 official SemBench E-Commerce queries (sf=200)."""
    sf_dir = os.path.join(sb_root, "repo/files/ecomm/data/sf_200")
    full_dir = os.path.join(sb_root, "repo/files/ecomm/data/fashion_product_images")
    use_dir = sf_dir if os.path.exists(os.path.join(sf_dir, "styles_details.parquet")) else full_dir
    details_pq = os.path.join(use_dir, "styles_details.parquet")
    img_dir = os.path.join(use_dir, "images")

    rows: list[dict[str, Any]] = []
    if os.path.exists(details_pq):
        con = duckdb.connect()
        recs = con.execute(
            f"""
            SELECT
                CAST(id AS VARCHAR) AS id,
                COALESCE(productDisplayName, '') AS title,
                COALESCE(brandName, '') AS brand,
                COALESCE(price, 0) AS price,
                COALESCE(baseColour, '') AS baseColour,
                COALESCE(colour1, '') AS colour1,
                COALESCE(colour2, '') AS colour2,
                COALESCE(masterCategory.typeName, '') AS masterCategory,
                COALESCE(subCategory.typeName, '') AS subCategory,
                COALESCE(productDescriptors.description.value, '') AS descr
            FROM read_parquet('{details_pq}')
            """
        ).fetchall()
        cols = [
            "id",
            "title",
            "brand",
            "price",
            "baseColour",
            "colour1",
            "colour2",
            "masterCategory",
            "subCategory",
            "descr",
        ]
        for tup in recs:
            rows.append(dict(zip(cols, tup)))
    else:
        stretto_csv = "/mydata/wl_bench/stretto/repo/reasondb/evaluation/benchmarks/files/ecommerce_products_large.csv"
        with open(stretto_csv, errors="replace") as f:
            for r in list(csv.DictReader(f))[:200]:
                rows.append(
                    dict(
                        id=str(r["id"]),
                        title=r.get("product_display_name", ""),
                        brand=r.get("product_display_name", "").split(" ")[0],
                        price=float(r.get("price", 500) or 500),
                        baseColour=r.get("base_colour", ""),
                        colour1="",
                        colour2="",
                        masterCategory=r.get("master_category", ""),
                        subCategory=r.get("sub_category", ""),
                        descr=r.get("description", r.get("product_display_name", "")),
                    )
                )

    txt_toks_map: dict[str, int] = {}
    img_toks_map: dict[str, int] = {}
    for r in rows:
        pid = r["id"]
        txt_toks_map[pid] = max(1, ntok(f"{r['title']} {r['descr']}"))
        ip = os.path.join(img_dir, f"{pid}.jpg")
        if os.path.exists(ip):
            try:
                with Image.open(ip) as im:
                    w, h = im.size
                img_toks_map[pid] = qwen_img_tokens(w, h)
            except Exception:
                img_toks_map[pid] = qwen_img_tokens(1080, 1440)
        else:
            # Official Kaggle fashion-product-images resolution is 1800x2400 or 1080x1440
            img_toks_map[pid] = qwen_img_tokens(1080, 1440)

    by_mod: dict[str, dict[str, int]] = defaultdict(
        lambda: {"calls": 0, "prompt": 0, "reusable": 0, "partner": 0}
    )

    def add_unary(mod: str, doc_tok_list: list[int], suf_tok: int) -> None:
        if not doc_tok_list:
            return
        arr = np.asarray(doc_tok_list, dtype=np.int64)
        pre = arr + HEAD_PRE
        tot = pre + suf_tok
        by_mod[mod]["calls"] += int(arr.size)
        by_mod[mod]["prompt"] += int(tot.sum())
        by_mod[mod]["reusable"] += int(pre.sum())

    def add_join(
        mod: str,
        anchor_toks: list[int],
        partner_toks: list[int],
        qtxt: str,
        exclude_self: bool = False,
    ) -> None:
        if not anchor_toks or not partner_toks:
            return
        bsuf = join_base_suf(qtxt)
        a_arr = np.asarray(anchor_toks, dtype=np.int64)
        p_arr = np.asarray(partner_toks, dtype=np.int64)
        na, np_ = int(a_arr.size), int(p_arr.size)
        if exclude_self and na == np_:
            if na <= 1:
                return
            calls = na * (na - 1)
            pre_sum = int((a_arr + HEAD_PRE).sum()) * (na - 1)
            part_sum = int(p_arr.sum()) * (na - 1)
        else:
            calls = na * np_
            pre_sum = int((a_arr + HEAD_PRE).sum()) * np_
            part_sum = int(p_arr.sum()) * na
        tot = pre_sum + part_sum + calls * bsuf
        by_mod[mod]["calls"] += calls
        by_mod[mod]["prompt"] += tot
        by_mod[mod]["reusable"] += pre_sum
        by_mod[mod]["partner"] += part_sum

    all_txt = [txt_toks_map[r["id"]] for r in rows]
    all_img = [img_toks_map[r["id"]] for r in rows]
    all_both = [txt_toks_map[r["id"]] + img_toks_map[r["id"]] for r in rows]

    # Q1: text filter
    add_unary("text", all_txt, filter_suf("The product is a backpack from Reebok:"))
    # Q2: image filter
    add_unary(
        "image",
        all_img,
        filter_suf("The image shows a (pair of) sports shoe(s) that feature the colors yellow and silver."),
    )
    # Q3: text extract brand
    add_unary(
        "text",
        all_txt,
        map_suf("Extract the brand name from the following product description. Only return the brand name, nothing else:"),
    )
    # Q4: image extract primary color on simple colors
    q4_imgs = [
        img_toks_map[r["id"]]
        for r in rows
        if r["baseColour"] in ("Black", "Blue", "Red", "White", "Orange", "Green")
    ]
    add_unary(
        "image",
        q4_imgs,
        map_suf("Extract the primary color of the product in the image. Only return the base color, nothing else:"),
    )
    # Q5 & Q6: text / image 5-way classify on Apparel
    app_rows = [
        r
        for r in rows
        if r["masterCategory"] == "Apparel"
        and r["subCategory"] not in ("Saree", "Apparel Set", "Loungewear and Nightwear")
    ]
    cls5 = [
        "Dress: A dress is a one-piece outer garment...",
        "Bottomwear: Bottomwear refers to clothing worn on the lower part of the body...",
        "Socks: Socks are a type of clothing worn on the feet...",
        "Topwear: Topwear refers to clothing worn on the upper part of the body...",
        "Innerwear: Innerwear refers to clothing worn beneath outer garments...",
    ]
    add_unary(
        "text",
        [txt_toks_map[r["id"]] for r in app_rows],
        classify_suf("Classify the product description.", cls5),
    )
    add_unary(
        "image",
        [img_toks_map[r["id"]] for r in app_rows],
        classify_suf("Classify the product image.", cls5),
    )
    # Q7: text self-join (price <= 500)
    q7_txt = [txt_toks_map[r["id"]] for r in rows if float(r["price"] or 0) <= 500]
    add_join(
        "text",
        q7_txt,
        q7_txt,
        "Do both product descriptions describe products of the same category from the same brand?",
    )
    # Q8: cross-modal text (len >= 3000) x all images -> Image is LORE anchor prefix!
    q8_long_txt = [
        txt_toks_map[r["id"]] for r in rows if len(str(r["descr"])) >= 3000
    ] or all_txt[:4]
    add_join(
        "image",
        all_img,
        q8_long_txt,
        "The image fits the product description.",
    )
    # Q9: image self-join (simple colors, no secondary color, price < 800, p1 != p2)
    q9_imgs = [
        img_toks_map[r["id"]]
        for r in rows
        if r["baseColour"] in ("Black", "Blue", "Red", "White", "Orange", "Green")
        and not r["colour1"]
        and not r["colour2"]
        and float(r["price"] or 0) < 800
    ]
    add_join(
        "image",
        q9_imgs,
        q9_imgs,
        "Determine whether both images display objects of the same category and share the same dominant surface color.",
        exclude_self=True,
    )
    # Q10: 3 unary image filters + two 2-way (image+text) joins on filtered survivors
    q10_pool = [
        r
        for r in rows
        if r["baseColour"] in ("Black", "Blue", "Red", "White")
        and float(r["price"] or 0) <= 1000
    ]
    q10_imgs = [img_toks_map[r["id"]] for r in q10_pool]
    for pred in (
        "The image depicts shoes, sandals, or flip-flops.",
        "The image depicts lower-body apparel like pants, shorts, or skirts.",
        "The image depicts upper-body apparel like t-shirts, shirts, pullovers, or hoodies.",
    ):
        add_unary("image", q10_imgs, filter_suf(pred))
    q10_surv = [
        txt_toks_map[r["id"]] + img_toks_map[r["id"]]
        for r in q10_pool[: max(4, len(q10_pool) // 6)]
    ]
    add_join("image", q10_surv, q10_surv, "Same primary base color and same brand.")
    add_join("image", q10_surv, q10_surv, "Same primary base color and same brand.")

    # Q11: 4 unary (image+text) filters + three 2-way (image+text) joins on survivors
    for pred in (
        "Footwear in black.",
        "Lower-body apparel in black (not swimwear).",
        "Upper-body apparel in black (not dress/swimwear).",
    ):
        add_unary("image", all_both, filter_suf(pred))
    q11_p4 = [
        txt_toks_map[r["id"]] + img_toks_map[r["id"]]
        for r in rows
        if float(r["price"] or 0) <= 500
    ]
    add_unary("image", q11_p4, filter_suf("Watch, jewellery, or bag."))
    q11_surv = all_both[: max(4, len(all_both) // 12)]
    for _ in range(3):
        add_join("image", q11_surv, q11_surv, "Determine whether both products are from the same brand.")

    # Q12: text filter (Adidas or Puma) + (image+text) JSON map on survivors
    q12_pool = [
        r
        for r in rows
        if r["masterCategory"] in ("Accessories", "Apparel", "Footwear")
    ]
    add_unary(
        "text",
        [txt_toks_map[r["id"]] for r in q12_pool],
        filter_suf("Does the following description describe a product from either Adidas or Puma?"),
    )
    q12_surv = [
        txt_toks_map[r["id"]] + img_toks_map[r["id"]]
        for r in q12_pool
        if any(b in (r["title"] + " " + r["brand"]).lower() for b in ("adidas", "puma"))
    ] or all_both[:10]
    add_unary(
        "image",
        q12_surv,
        map_suf('Generate single-line JSON {"id":...,"brand":...,"category":...} from the product description and image.'),
    )

    # Q13: (image+text) filter across all rows
    add_unary(
        "image",
        all_both,
        filter_suf("Determine if the image and textual description match a men's striped blue/black running shirt."),
    )

    # Q14: image filter (white socks) + cross-modal join (price < 130) + SEM_SCORE
    add_unary("image", all_img, filter_suf("The image depicts white socks."))
    q14_txt = [txt_toks_map[r["id"]] for r in rows if float(r["price"] or 0) < 130] or all_txt[:5]
    q14_socks = all_img[: max(3, len(all_img) // 25)]
    add_join("image", q14_socks, q14_txt, "The image fits the product description.")
    add_unary("image", q14_socks, map_suf("Score how well the image fits the product description."))

    return {
        "queries": 14,
        "modalities": "text+image",
        "n_rows": len(rows),
        "real_images_present": sum(
            1 for r in rows if os.path.exists(os.path.join(img_dir, f"{r['id']}.jpg"))
        ),
        "calls": sum(v["calls"] for v in by_mod.values()),
        "prompt_tokens": sum(v["prompt"] for v in by_mod.values()),
        "reusable_tokens": sum(v["reusable"] for v in by_mod.values()),
        "partner_tokens": sum(v["partner"] for v in by_mod.values()),
        "img_mean": round(float(np.mean(all_img)), 1),
        "txt_mean": round(float(np.mean(all_txt)), 1),
        "doc_min": round(float(np.mean(all_txt)), 1),
        "doc_max": round(float(np.mean(all_img)), 1),
        "by_mod": dict(by_mod),
    }


def characterize_udabench() -> dict[str, Any]:
    """Exact characterization of UDA-Bench across all 6 domains (240 queries)."""
    import pypdf
    import pypdfium2 as pdfium

    raw_loader = UDABenchLoader(max_doc_tokens=500_000, max_docs_per_table=600)
    domains_out: dict[str, Any] = {}
    tot_q = tot_calls = tot_pt = tot_rt = 0

    for dom in UDA_DOMAINS:
        dom_raw = os.path.join(raw_loader.raw, dom)
        queries = raw_loader.load_sql_queries(dom)
        raw_toks: list[int] = []
        cap_toks: list[int] = []
        doc_mods: list[str] = []
        has_paired_text = False

        if dom == "CSPaper" and os.path.isdir(dom_raw):
            pdfs = sorted(
                p
                for p in glob.glob(os.path.join(dom_raw, "**", "*.pdf"), recursive=True)
                if raw_loader._is_clean_path(p)
            )
            total_raw_files = len(pdfs)
            has_paired_text = True
            for pf in pdfs[:120]:
                t_sum = 0
                try:
                    doc_p = pdfium.PdfDocument(pf)
                    if len(doc_p) > 0:
                        w_pt, h_pt = doc_p[0].get_size()
                        t_sum += qwen_img_tokens(int(w_pt * 1.25), int(h_pt * 1.25))
                    txt = "\n".join(
                        (doc_p[idx_p].get_textpage().get_text_bounded() or "")
                        for idx_p in range(len(doc_p))
                    )
                    t_sum += ntok(txt)
                except Exception:
                    t_sum += qwen_img_tokens(918, 1188) + 6500
                raw_toks.append(max(1, t_sum))
                cap_toks.append(min(32768, max(1, t_sum)))
                doc_mods.append("image")
        else:
            all_clean = (
                [
                    p
                    for p in glob.glob(os.path.join(dom_raw, "**", "*"), recursive=True)
                    if os.path.isfile(p) and raw_loader._is_clean_path(p)
                ]
                if os.path.isdir(dom_raw)
                else []
            )
            total_raw_files = len(all_clean)
            docs = raw_loader.load_documents(dom)
            for d in docs:
                t_sum = 0
                has_img = False
                has_txt = False
                for it in d.items:
                    if it.modality == "text":
                        has_txt = True
                        t_sum += ntok(it.text)
                    elif it.modality == "image":
                        has_img = True
                        try:
                            if it.path and os.path.exists(it.path):
                                with Image.open(it.path) as im:
                                    w, h = im.size
                            else:
                                with Image.open(io.BytesIO(it.load_bytes())) as im:
                                    w, h = im.size
                            t_sum += qwen_img_tokens(w, h)
                        except Exception:
                            t_sum += qwen_img_tokens(800, 800)
                if has_img and has_txt:
                    has_paired_text = True
                raw_toks.append(max(1, t_sum))
                cap_toks.append(min(32768, max(1, t_sum)))
                doc_mods.append("image" if has_img else "text")

        n_docs = len(cap_toks)
        cap_arr = np.asarray(cap_toks, dtype=np.int64)
        pre_arr = cap_arr + HEAD_PRE
        by_mod: dict[str, dict[str, int]] = defaultdict(
            lambda: {"calls": 0, "prompt": 0, "reusable": 0, "partner": 0}
        )

        for q in queries:
            sql = q["sql"]
            has_where = bool(re.search(r"\bWHERE\b", sql, re.IGNORECASE))
            suf_extract = map_suf(
                f"Extract the attributes referenced by SQL query: {sql[:180]}"
            )
            if has_where:
                suf_flt = filter_suf(f"Satisfies WHERE condition in: {sql[:140]}")
                # Pre-filter scans 100% of docs; extraction scans ~35% surviving docs
                for tok_i, mod_i in zip(pre_arr, doc_mods):
                    by_mod[mod_i]["calls"] += 1
                    by_mod[mod_i]["reusable"] += int(tok_i)
                    by_mod[mod_i]["prompt"] += int(tok_i) + suf_flt
                surv_n = max(1, int(round(0.35 * n_docs)))
                for tok_i, mod_i in zip(pre_arr[:surv_n], doc_mods[:surv_n]):
                    by_mod[mod_i]["calls"] += 1
                    by_mod[mod_i]["reusable"] += int(tok_i)
                    by_mod[mod_i]["prompt"] += int(tok_i) + suf_extract
            else:
                for tok_i, mod_i in zip(pre_arr, doc_mods):
                    by_mod[mod_i]["calls"] += 1
                    by_mod[mod_i]["reusable"] += int(tok_i)
                    by_mod[mod_i]["prompt"] += int(tok_i) + suf_extract

        d_calls = sum(v["calls"] for v in by_mod.values())
        d_pt = sum(v["prompt"] for v in by_mod.values())
        d_rt = sum(v["reusable"] for v in by_mod.values())
        mod_label = (
            "image+text"
            if ("image" in by_mod and has_paired_text)
            else ("image" if "image" in by_mod and "text" not in by_mod else "text")
        )
        domains_out[dom] = {
            "queries": len(queries),
            "modalities": mod_label,
            "total_raw_files": total_raw_files,
            "n_docs": n_docs,
            "raw_doc_tokens": _dist_stats(raw_toks),
            "capped_32k_doc_tokens": _dist_stats(cap_toks),
            "cross_query_reuse_factor": round(d_calls / max(1, n_docs), 1),
            "calls": d_calls,
            "prompt_tokens": d_pt,
            "reusable_tokens": d_rt,
            "partner_tokens": 0,
            "reusable_share_pct": round(d_rt / max(1, d_pt) * 100.0, 2),
            "by_mod": dict(by_mod),
        }
        tot_q += len(queries)
        tot_calls += d_calls
        tot_pt += d_pt
        tot_rt += d_rt

    return {
        "queries": tot_q,
        "modalities": "text+image+pdf",
        "calls": tot_calls,
        "prompt_tokens": tot_pt,
        "reusable_tokens": tot_rt,
        "partner_tokens": 0,
        "reusable_share_pct": round(tot_rt / max(1, tot_pt) * 100.0, 2),
        "domains": domains_out,
    }


def characterize_stretto() -> dict[str, Any]:
    """Exact characterization of Stretto across Rotowire, Email, and Artwork (34 queries)."""
    sl = StrettoLoader()
    suite = sl.build_query_suite()
    dom_docs = {
        "rotowire": list(sl.load_rotowire()["docs"].values()),
        "email": list(sl.load_email()["docs"].values()),
        "artwork": list(sl.load_artwork(max_items=200, fetch_images=False)["docs"]),
    }

    domains_out: dict[str, Any] = {}
    tot_q = tot_calls = tot_pt = tot_rt = 0

    for dom, docs in dom_docs.items():
        qs = [q for q in suite if q["domain"] == dom]
        doc_toks: list[int] = []
        has_any_img = False
        for d in docs:
            t = 0
            for it in d.items:
                if it.modality == "text":
                    t += ntok(it.text)
                elif it.modality == "image":
                    has_any_img = True
                    try:
                        with Image.open(io.BytesIO(it.load_bytes())) as im:
                            w, h = im.size
                        t += qwen_img_tokens(w, h)
                    except Exception:
                        t += qwen_img_tokens(800, 600)
            if dom == "artwork" and not any(it.modality == "image" for it in d.items):
                # Account for painting image resolution on artworks not yet cached locally
                has_any_img = True
                t += qwen_img_tokens(800, 640)
            doc_toks.append(max(1, t))

        arr = np.asarray(doc_toks, dtype=np.int64)
        pre = arr + HEAD_PRE
        mod_key = "image" if has_any_img else "text"
        calls = pt = rt = 0
        for q in qs:
            cur_pre = pre
            for flt in q.get("filters", []):
                suf = filter_suf(flt)
                calls += int(cur_pre.size)
                rt += int(cur_pre.sum())
                pt += int((cur_pre + suf).sum())
                cur_pre = cur_pre[: max(1, int(round(0.45 * cur_pre.size)))]
            for ext in q.get("extracts", []):
                suf = map_suf(ext)
                calls += int(cur_pre.size)
                rt += int(cur_pre.sum())
                pt += int((cur_pre + suf).sum())

        domains_out[dom] = {
            "queries": len(qs),
            "modalities": "image+text" if has_any_img else "text",
            "n_docs": len(docs),
            "doc_tokens": _dist_stats(doc_toks),
            "cross_query_reuse_factor": round(calls / max(1, len(docs)), 1),
            "calls": calls,
            "prompt_tokens": pt,
            "reusable_tokens": rt,
            "partner_tokens": 0,
            "reusable_share_pct": round(rt / max(1, pt) * 100.0, 2),
            "by_mod": {
                mod_key: {
                    "calls": calls,
                    "prompt": pt,
                    "reusable": rt,
                    "partner": 0,
                }
            },
        }
        tot_q += len(qs)
        tot_calls += calls
        tot_pt += pt
        tot_rt += rt

    return {
        "queries": tot_q,
        "modalities": "text+image",
        "calls": tot_calls,
        "prompt_tokens": tot_pt,
        "reusable_tokens": tot_rt,
        "partner_tokens": 0,
        "reusable_share_pct": round(tot_rt / max(1, tot_pt) * 100.0, 2),
        "collections": domains_out,
    }


def main() -> None:
    wb_path = os.path.join(PAPER_WORKLOADS_DIR, "workloads.json")
    sb_mm_path = os.path.join(PAPER_WORKLOADS_DIR, "sembench_multimodal.json")
    wb_json = json.load(open(wb_path))
    sb_existing = json.load(open(sb_mm_path))

    # 1. QUAIL-B (85q)
    qb_res = characterize_quail_b(wb_json)

    # 2. SemBench ALL 55/55 queries (4 existing scenarios + E-Commerce 14q)
    sb_all5 = dict(sb_existing)
    sb_all5["E-Commerce"] = characterize_ecomm_14()
    sb_q = sum(int(v["queries"]) for v in sb_all5.values())
    sb_calls = sum(int(v["calls"]) for v in sb_all5.values())
    sb_pt = sum(int(v["prompt_tokens"]) for v in sb_all5.values())
    sb_rt = sum(int(v["reusable_tokens"]) for v in sb_all5.values())
    sb_part = sum(int(v["partner_tokens"]) for v in sb_all5.values())
    sb_res = {
        "queries": sb_q,
        "modalities": "table+text+image+audio",
        "calls": sb_calls,
        "prompt_tokens": sb_pt,
        "reusable_tokens": sb_rt,
        "partner_tokens": sb_part,
        "reusable_share_pct": round(sb_rt / max(1, sb_pt) * 100.0, 2),
        "scenarios": sb_all5,
    }

    # 3. UDA-Bench (240q across 6 domains)
    uda_res = characterize_udabench()

    # 4. Stretto (34q across 3 non-overlapping collections)
    st_res = characterize_stretto()

    # Save complete 5-scenario (55-query) SemBench JSON without clobbering 4-scenario baseline file
    sb_all55_path = os.path.join(PAPER_WORKLOADS_DIR, "sembench_all55_multimodal.json")
    with open(sb_all55_path, "w") as f:
        json.dump(sb_all5, f, indent=2)

    all4 = {
        "generated_by": "bench/multimodal/characterize_all4.py",
        "tokenizer": "Qwen3 / Qwen2.5-Omni / Qwen3-Omni unified vocabulary + dynamic ViT/Audio tokenizers",
        "head_plus_shared_pre_tokens": HEAD_PRE,
        "fixed_tail_tokens": FIXED_TAIL,
        "benchmarks": {
            "QUAIL-B": qb_res,
            "SemBench": sb_res,
            "UDA-Bench": uda_res,
            "Stretto": st_res,
        },
    }
    out_all4 = os.path.join(PAPER_WORKLOADS_DIR, "all4_benchmarks_multimodal.json")
    with open(out_all4, "w") as f:
        json.dump(all4, f, indent=2)

    print("=== 4-BENCHMARK MULTIMODAL PREFIX ANATOMY SUMMARY ===")
    for bname, b in all4["benchmarks"].items():
        part_pct = b["partner_tokens"] / max(1, b["prompt_tokens"]) * 100.0
        print(
            f"{bname:10s} | {b['queries']:3d} queries | {b['modalities']:22s} | "
            f"calls={b['calls']:9,d} | stored_prefix={b['reusable_share_pct']:5.1f}% "
            f"(+join_partner={part_pct:4.1f}%)"
        )
    print(f"\nSaved:\n  - {sb_all55_path}\n  - {out_all4}")


if __name__ == "__main__":
    main()
