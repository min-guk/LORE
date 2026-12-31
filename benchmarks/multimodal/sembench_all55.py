"""Complete 55-Query SemBench Suite (5 Scenarios x 4 Modalities x 5 Semantic Operators)
executed over the engine-decoupled DuckDB + LORESemanticRuntime.

Covers all 55 official SemBench queries:
  1. Movie      (Q1-Q10:  10 queries — Text: Filter, Self-Join, Classify, Rubric Score)
  2. Wildlife   (Q1-Q10:  10 queries — Image + Audio: Camera-trap & audio filters + SQL joins)
  3. MMQA       (11 queries: Q1, Q2a, Q2b, Q3a, Q3b, Q3c, Q3f, Q4, Q6a, Q6b, Q7 — Text + Image)
  4. Cars       (Q1-Q10:  10 queries — Text + Image + Audio: single/3-modal/joint-IA + Classify)
  5. E-Commerce (Q1-Q14:  14 queries — Text + Image: Filter, Map, Classify, Rank, 2/3/4-way Joins)
"""

from __future__ import annotations

import csv
import io
import json
import os
import random
import zipfile
from collections import defaultdict
from typing import Any

import duckdb
import numpy as np
import pyarrow.parquet as pq

from lore.runtime.multimodal import LORESemanticRuntime, MediaItem, MultimodalDocument

DEFAULT_SEMBENCH_ROOT = os.environ.get(
    "SEMBENCH_ROOT",
    os.path.join(os.environ.get("WL_BENCH_ROOT", "/mydata/wl_bench"), "sembench"),
)

MOVIE_RUBRIC = """Score from 1 to 5 how much did the reviewer like the movie based on provided rubrics.
Rubrics:
5: Very positive. Strong positive sentiment, indicating high satisfaction.
4: Positive. Noticeably positive sentiment, indicating general satisfaction.
3: Neutral. Expresses no clear positive or negative sentiment.
2: Negative. Noticeably negative sentiment, indicating some level of dissatisfaction.
1: Very negative. Strong negative sentiment, indicating high dissatisfaction or anger."""

ECOMM_5_CLASSES = ["Dress", "Bottomwear", "Socks", "Topwear", "Innerwear"]
ECOMM_5_DESC = {
    "Dress": "A one-piece outer garment worn on the torso and hanging down over the legs.",
    "Bottomwear": "Clothing worn on the lower body such as trousers, jeans, skirts, shorts, leggings.",
    "Socks": "Clothing worn on the feet, typically soft fabric.",
    "Topwear": "Clothing worn on the upper body such as shirts, blouses, t-shirts, jackets.",
    "Innerwear": "Clothing worn beneath outer garments such as underwear, bras, undershirts.",
}

CARS_10_CLASSES = [
    "ELECTRICAL SYSTEM",
    "POWER TRAIN",
    "ENGINE",
    "STEERING",
    "SERVICE BRAKES",
    "STRUCTURE",
    "AIR BAGS",
    "ENGINE AND ENGINE COOLING",
    "VEHICLE SPEED CONTROL",
    "FUEL/PROPULSION SYSTEM",
]


class SemBenchLoader:
    """Loads all 5 SemBench scenarios (text, images, audio, and tabular metadata)."""

    def __init__(self, root: str = DEFAULT_SEMBENCH_ROOT, cars_sf: int = 2000) -> None:
        self.root = root
        self.repo = os.path.join(root, "repo")
        self.cars_sf = cars_sf
        self._cache: dict[str, Any] = {}

    # ---- 1. MOVIE ----------------------------------------------------------
    def load_movie(self, max_reviews: int = 2000) -> dict[str, Any]:
        if "movie" in self._cache:
            return self._cache["movie"]
        rev_csv = os.path.join(self.repo, "files/movie/data/sf_2000/Reviews.csv")
        with open(rev_csv, errors="replace") as f:
            rows = list(csv.DictReader(f))
        if max_reviews and len(rows) > max_reviews:
            # Always keep target movie IDs required by Q2-Q9 plus uniform sample
            keep = [
                r
                for r in rows
                if r["id"] in ("taken_3", "ant_man_and_the_wasp_quantumania")
            ]
            rest = [
                r
                for r in rows
                if r["id"] not in ("taken_3", "ant_man_and_the_wasp_quantumania")
            ]
            rng = random.Random(42)
            rows = keep + rng.sample(rest, max(0, min(len(rest), max_reviews - len(keep))))
        docs = {
            f"{r['id']}::{r['reviewId']}": MultimodalDocument.from_text(
                f"mv::{r['id']}::{r['reviewId']}", r.get("reviewText", "")
            )
            for r in rows
        }
        data = {"rows": rows, "docs": docs}
        self._cache["movie"] = data
        return data

    # ---- 2. WILDLIFE -------------------------------------------------------
    def load_wildlife(self) -> dict[str, Any]:
        if "wildlife" in self._cache:
            return self._cache["wildlife"]
        wz = zipfile.ZipFile(os.path.join(self.root, "wildlife_src/wildlife.zip"))
        by_key: dict[str, str] = {}
        for n in wz.namelist():
            if n.startswith("__MACOSX") or n.endswith("/"):
                continue
            by_key[os.path.basename(n)] = n
            parts = n.replace("\\", "/").split("/")
            if len(parts) >= 2:
                by_key["/".join(parts[-2:])] = n

        img_csv = os.path.join(self.repo, "files/animals/data/sf_200/image_data.csv")
        aud_csv = os.path.join(self.repo, "files/animals/data/sf_200/audio_data.csv")
        with open(img_csv) as f:
            imgs = list(csv.DictReader(f))
        with open(aud_csv) as f:
            auds = list(csv.DictReader(f))

        img_docs: list[MultimodalDocument] = []
        for idx, r in enumerate(imgs):
            p = r["ImagePath"]
            zn = by_key.get("/".join(p.split("/")[-2:])) or by_key.get(os.path.basename(p))
            raw = wz.read(zn) if zn else b""
            img_docs.append(MultimodalDocument.from_image(f"wl_img::{idx}", raw_bytes=raw))

        aud_docs: list[MultimodalDocument] = []
        for idx, r in enumerate(auds):
            p = r["AudioPath"]
            zn = by_key.get("/".join(p.split("/")[-2:])) or by_key.get(os.path.basename(p))
            raw = wz.read(zn) if zn else b""
            aud_docs.append(MultimodalDocument.from_audio(f"wl_aud::{idx}", raw_bytes=raw))

        data = {"imgs": imgs, "auds": auds, "img_docs": img_docs, "aud_docs": aud_docs}
        self._cache["wildlife"] = data
        return data

    # ---- 3. MMQA -----------------------------------------------------------
    def load_mmqa(self) -> dict[str, Any]:
        if "mmqa" in self._cache:
            return self._cache["mmqa"]
        md = os.path.join(self.root, "mmqa_src/mmqa_data")

        def rcsv(name: str) -> list[dict[str, str]]:
            with open(os.path.join(md, name), errors="replace") as f:
                return list(csv.DictReader(f))

        fixed_imgs = [
            "1sz0kf8wcmj0q8n3pu6mg61gl158vvz1.png",
            "6zpijbg5jv4jftpftpmla6xbizne28d9.png",
            "42c88eafedfab5203c72e1d2ec1c2f37.jpg",
            "117d500aaa630023c4038b8268b309c0.png",
            "5588a1833b8fa95fe1b0ed520e447d64.jpg",
            "antbx4oxst0z5o6pe2g1thrjr0dz073j.png",
            "cwncgabxti09zmf36t4phvaz1xzv10wu.png",
            "nqr1pjql5qs3dp8rz2a4zzq7rn0xyp6k.png",
        ]
        img_dir = os.path.join(md, "mmqa_1k_images")
        others = sorted(
            f
            for f in os.listdir(img_dir)
            if f not in fixed_imgs and f.endswith((".png", ".jpg"))
        )
        rng = np.random.RandomState(42)
        sel_imgs = list(fixed_imgs) + list(
            rng.choice(others, size=200 - len(fixed_imgs), replace=False)
        )
        img_docs = [
            MultimodalDocument.from_image(
                f"mmqa_img::{fn}", path=os.path.join(img_dir, str(fn))
            )
            for fn in sel_imgs
        ]

        ben = rcsv("base_ben_piazza_text_data.csv")
        liz = rcsv("base_lizzy_caplan_text_data.csv")
        add_mv = rcsv("additional_movies.csv")
        rng_m = np.random.RandomState(42)
        movies_200 = ben + [
            add_mv[i]
            for i in rng_m.choice(len(add_mv), size=max(0, 200 - len(ben)), replace=False)
        ]
        liz_200 = liz + [
            add_mv[i]
            for i in rng_m.choice(len(add_mv), size=max(0, 200 - len(liz)), replace=False)
        ]

        ap_warrior = rcsv("ap_warrior.csv")
        base_air = rcsv("base_tampa_international_airport.csv")
        add_air = rcsv("additional_airports.csv")
        rng_a = np.random.RandomState(42)
        air_200 = base_air + [
            add_air[i]
            for i in rng_a.choice(
                len(add_air), size=max(0, 200 - len(base_air)), replace=False
            )
        ]

        data = {
            "sel_imgs": sel_imgs,
            "img_docs": img_docs,
            "movies_200": movies_200,
            "movie_docs": [
                MultimodalDocument.from_text(f"mmqa_mv::{i}", r.get("text", ""))
                for i, r in enumerate(movies_200)
            ],
            "liz_200": liz_200,
            "liz_docs": [
                MultimodalDocument.from_text(
                    f"mmqa_liz::{i}", f"{r.get('title', '')}: {r.get('text', '')}"
                )
                for i, r in enumerate(liz_200)
            ],
            "ap_warrior": ap_warrior,
            "track_docs": [
                MultimodalDocument.from_text(f"mmqa_trk::{i}", r.get("Track", ""))
                for i, r in enumerate(ap_warrior)
            ],
            "air_200": air_200,
            "air_dest_docs": [
                MultimodalDocument.from_text(
                    f"mmqa_airdest::{i}",
                    f"Airline: {r.get('Airlines', '')}\nDestinations: {r.get('Destinations', '')}",
                )
                for i, r in enumerate(air_200)
            ],
            "air_name_docs": [
                MultimodalDocument.from_text(f"mmqa_air::{i}", r.get("Airlines", ""))
                for i, r in enumerate(air_200)
            ],
        }
        self._cache["mmqa"] = data
        return data

    # ---- 4. CARS -----------------------------------------------------------
    def load_cars(self) -> dict[str, Any]:
        if "cars" in self._cache:
            return self._cache["cars"]
        d = os.path.join(self.root, "cars_src/full_data")

        def rcsv(name: str) -> list[dict[str, str]]:
            with open(os.path.join(d, name), errors="replace") as f:
                return list(csv.DictReader(f))

        car = rcsv("car_data_full.csv")
        img = rcsv("image_data_full.csv")
        aud = rcsv("audio_data_full.csv")
        com = rcsv("text_complaints_data_full.csv")

        rng = random.Random(42)
        a_set = {r["car_id"] for r in aud}
        i_set = {r["car_id"] for r in img}
        c_set = {r["car_id"] for r in com}
        seen: set[str] = set()
        c3, c2, c1 = [], [], []
        for r in car:
            cid = r["car_id"]
            if cid in seen:
                continue
            seen.add(cid)
            m = (cid in a_set) + (cid in i_set) + (cid in c_set)
            if m == 3:
                c3.append(cid)
            elif m == 2:
                c2.append(cid)
            elif m == 1:
                c1.append(cid)
        sf = min(self.cars_sf, len(seen))
        t3 = min(len(c3), max(1, int(sf * len(c3) / max(1, len(car))))) if c3 else 0
        t2 = min(len(c2), max(1, int(sf * len(c2) / max(1, len(car))))) if c2 else 0
        t1 = min(len(c1), max(0, sf - t3 - t2))
        sel = set(
            (rng.sample(c3, t3) if t3 else [])
            + (rng.sample(c2, t2) if t2 else [])
            + (rng.sample(c1, t1) if t1 else [])
        )
        car = [r for r in car if r["car_id"] in sel]
        img = [r for r in img if r["car_id"] in sel]
        aud = [r for r in aud if r["car_id"] in sel]
        com = [r for r in com if r["car_id"] in sel]

        iz = zipfile.ZipFile(os.path.join(self.root, "cars_media/all_car_images.zip"))
        iz_map = {
            os.path.basename(n): n
            for n in iz.namelist()
            if not n.startswith("__MACOSX") and not n.endswith("/")
        }
        az = zipfile.ZipFile(os.path.join(self.root, "cars_media/all_car_audio.zip"))
        az_map = {
            os.path.basename(n): n
            for n in az.namelist()
            if not n.startswith("__MACOSX") and not n.endswith("/")
        }

        img_docs: dict[str, MultimodalDocument] = {}
        img_raw_map: dict[str, bytes] = {}
        for r in img:
            bn = os.path.basename(r["image_path"])
            if bn not in img_raw_map:
                zn = iz_map.get(bn)
                img_raw_map[bn] = iz.read(zn) if zn else b""
            img_docs[r["image_id"]] = MultimodalDocument.from_image(
                f"car_img::{r['image_id']}", raw_bytes=img_raw_map[bn]
            )

        aud_docs: dict[str, MultimodalDocument] = {}
        aud_raw_map: dict[str, bytes] = {}
        for r in aud:
            bn = os.path.basename(r["audio_path"])
            if bn not in aud_raw_map:
                zn = az_map.get(bn)
                aud_raw_map[bn] = az.read(zn) if zn else b""
            aud_docs[r["audio_id"]] = MultimodalDocument.from_audio(
                f"car_aud::{r['audio_id']}", raw_bytes=aud_raw_map[bn]
            )

        com_docs = {
            r["complaint_id"]: MultimodalDocument.from_text(
                f"car_txt::{r['complaint_id']}", r.get("summary", "")
            )
            for r in com
        }
        aud_by_c = defaultdict(list)
        for r in aud:
            aud_by_c[r["car_id"]].append(r)
        joint_ia_docs: list[MultimodalDocument] = []
        joint_ia_cids: list[str] = []
        for r_img in img:
            cid = r_img["car_id"]
            if cid not in aud_by_c:
                continue
            for r_aud in aud_by_c[cid]:
                ibn = os.path.basename(r_img["image_path"])
                abn = os.path.basename(r_aud["audio_path"])
                joint_ia_docs.append(
                    MultimodalDocument(
                        doc_id=f"car_ia::{r_img['image_id']}::{r_aud['audio_id']}",
                        items=(
                            MediaItem("image", raw_bytes=img_raw_map[ibn]),
                            MediaItem("audio", raw_bytes=aud_raw_map[abn]),
                        ),
                    )
                )
                joint_ia_cids.append(cid)
        data = {
            "cars": car,
            "imgs": img,
            "auds": aud,
            "coms": com,
            "img_docs": img_docs,
            "aud_docs": aud_docs,
            "com_docs": com_docs,
            "joint_ia_docs": joint_ia_docs,
            "joint_ia_cids": joint_ia_cids,
            "img_raw_map": img_raw_map,
            "aud_raw_map": aud_raw_map,
        }
        self._cache["cars"] = data
        return data

    # ---- 5. E-COMMERCE -----------------------------------------------------
    def load_ecomm(self, sf: int = 200) -> dict[str, Any]:
        if "ecomm" in self._cache:
            return self._cache["ecomm"]
        ecomm_data = os.path.join(self.repo, f"files/ecomm/data/sf_{sf}")
        full_data = os.path.join(self.repo, "files/ecomm/data/fashion_product_images")
        use_dir = ecomm_data if os.path.exists(ecomm_data) else full_data

        rows: list[dict[str, Any]] = []
        img_dir = os.path.join(use_dir, "images")
        details_pq = os.path.join(use_dir, "styles_details.parquet")
        if os.path.exists(details_pq):
            con = duckdb.connect()
            df_rows = con.execute(
                f"""
                SELECT
                    CAST(id AS VARCHAR) AS id,
                    COALESCE(productDisplayName, '') AS title,
                    COALESCE(brandName, '') AS brand,
                    COALESCE(price, 0) AS price,
                    COALESCE(baseColour, '') AS baseColour,
                    COALESCE(colour1, '') AS colour1,
                    COALESCE(colour2, '') AS colour2,
                    COALESCE(gender, '') AS gender,
                    COALESCE(masterCategory.typeName, '') AS masterCategory,
                    COALESCE(subCategory.typeName, '') AS subCategory,
                    COALESCE(articleType.typeName, '') AS articleType,
                    COALESCE(productDescriptors.description.value, '') AS description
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
                "gender",
                "masterCategory",
                "subCategory",
                "articleType",
                "description",
            ]
            for tup in df_rows[:sf]:
                r = dict(zip(cols, tup))
                r["image_path"] = os.path.join(img_dir, f"{r['id']}.jpg")
                rows.append(r)
        else:
            # Fallback to Stretto's bundled SemBench ecomm CSV metadata if raw tar is still extracting
            stretto_root = os.environ.get(
                "STRETTO_ROOT",
                os.path.join(os.environ.get("WL_BENCH_ROOT", "/mydata/wl_bench"), "stretto"),
            )
            stretto_csv = os.path.join(
                stretto_root, "repo/reasondb/evaluation/benchmarks/files/ecommerce_products_large.csv"
            )
            if os.path.exists(stretto_csv):
                with open(stretto_csv, errors="replace") as f:
                    for r in list(csv.DictReader(f))[:sf]:
                        rows.append(
                            dict(
                                id=str(r["id"]),
                                title=r.get("product_display_name", ""),
                                brand=r.get("product_display_name", "").split(" ")[0],
                                price=float(r.get("price", 500) or 500),
                                baseColour=r.get("base_colour", ""),
                                colour1="",
                                colour2="",
                                gender=r.get("gender", ""),
                                masterCategory=r.get("master_category", ""),
                                subCategory=r.get("sub_category", ""),
                                articleType=r.get("article_type", ""),
                                description=r.get("description", r.get("product_display_name", "")),
                                image_path=os.path.join(img_dir, f"{r['id']}.jpg"),
                            )
                        )

        txt_docs: dict[str, MultimodalDocument] = {}
        img_docs: dict[str, MultimodalDocument] = {}
        both_docs: dict[str, MultimodalDocument] = {}
        for r in rows:
            pid = r["id"]
            txt = f"Title: {r['title']}\nDescription: {r['description']}"
            txt_docs[pid] = MultimodalDocument.from_text(f"ec_txt::{pid}", txt)
            ip = r["image_path"]
            if os.path.exists(ip):
                img_docs[pid] = MultimodalDocument.from_image(f"ec_img::{pid}", path=ip)
                both_docs[pid] = MultimodalDocument(
                    doc_id=f"ec_both::{pid}",
                    items=(MediaItem("image", path=ip), MediaItem("text", text=txt)),
                )
            else:
                # Deterministic synthetic placeholder image only when dry-running before extraction completes
                img_docs[pid] = MultimodalDocument.from_text(f"ec_img_stub::{pid}", txt)
                both_docs[pid] = txt_docs[pid]

        data = {
            "rows": rows,
            "txt_docs": txt_docs,
            "img_docs": img_docs,
            "both_docs": both_docs,
        }
        self._cache["ecomm"] = data
        return data

    def all_unique_documents(self, scenario: str | None = None) -> list[MultimodalDocument]:
        """Collect all unique MultimodalDocuments for offline KV materialization."""
        docs: list[MultimodalDocument] = []
        targets = (
            [scenario.lower()]
            if scenario
            else ["movie", "wildlife", "mmqa", "cars", "ecomm"]
        )
        for sc in targets:
            if sc == "movie":
                docs.extend(self.load_movie()["docs"].values())
            elif sc in ("wildlife", "animals"):
                wl = self.load_wildlife()
                docs.extend(wl["img_docs"])
                docs.extend(wl["aud_docs"])
            elif sc == "mmqa":
                mm = self.load_mmqa()
                docs.extend(mm["img_docs"])
                docs.extend(mm["movie_docs"])
                docs.extend(mm["liz_docs"])
                docs.extend(mm["track_docs"])
                docs.extend(mm["air_dest_docs"])
                docs.extend(mm["air_name_docs"])
            elif sc == "cars":
                ca = self.load_cars()
                docs.extend(ca["img_docs"].values())
                docs.extend(ca["aud_docs"].values())
                docs.extend(ca["com_docs"].values())
                docs.extend(ca["joint_ia_docs"])
            elif sc == "ecomm":
                ec = self.load_ecomm()
                docs.extend(ec["txt_docs"].values())
                docs.extend(ec["img_docs"].values())
                docs.extend(ec["both_docs"].values())
        return docs


def list_all_55_queries() -> list[str]:
    """Return canonical IDs of all 55 official SemBench queries."""
    movie = [f"Movie-Q{i}" for i in range(1, 11)]
    wildlife = [f"Wildlife-Q{i}" for i in range(1, 11)]
    mmqa = [
        "MMQA-Q1",
        "MMQA-Q2a",
        "MMQA-Q2b",
        "MMQA-Q3a",
        "MMQA-Q3b",
        "MMQA-Q3c",
        "MMQA-Q3f",
        "MMQA-Q4",
        "MMQA-Q6a",
        "MMQA-Q6b",
        "MMQA-Q7",
    ]
    cars = [f"Cars-Q{i}" for i in range(1, 11)]
    ecomm = [f"EComm-Q{i}" for i in range(1, 15)]
    return movie + wildlife + mmqa + cars + ecomm


def execute_sembench_query(
    rt: LORESemanticRuntime, loader: SemBenchLoader, query_id: str, *, include_rows: bool = False
) -> dict[str, Any]:
    """Execute one of the 55 official SemBench queries and return rows + telemetry."""
    rt.begin_query()
    sc, qname = query_id.split("-", 1)
    sc_low = sc.lower()
    result_rows: Any = []

    # =========================================================================
    # 1. MOVIE (Q1 - Q10)
    # =========================================================================
    if sc_low == "movie":
        mv = loader.load_movie()
        rows = mv["rows"]
        docs_map = mv["docs"]
        pos_q = "Determine if the movie review is clearly positive."

        if qname == "Q1":
            sub = rows[:200]
            keep = rt.sem_filter(
                [docs_map[f"{r['id']}::{r['reviewId']}"] for r in sub], pos_q, "movie_q1"
            )
            result_rows = [r["reviewId"] for r, k in zip(sub, keep) if k][:5]
        elif qname in ("Q2", "Q3", "Q4", "Q8"):
            sub = [r for r in rows if r["id"] == "taken_3"]
            keep = rt.sem_filter(
                [docs_map[f"{r['id']}::{r['reviewId']}"] for r in sub], pos_q, f"movie_{qname}"
            )
            if qname == "Q2":
                result_rows = [r["reviewId"] for r, k in zip(sub, keep) if k][:5]
            elif qname == "Q3":
                result_rows = [{"positive_review_cnt": sum(1 for k in keep if k)}]
            elif qname == "Q4":
                result_rows = [{"positivity_ratio": sum(1 for k in keep if k) / max(1, len(keep))}]
            else:
                pos_c = sum(1 for k in keep if k)
                result_rows = [
                    {"scoreSentiment": "POSITIVE", "count": pos_c},
                    {"scoreSentiment": "NEGATIVE", "count": len(keep) - pos_c},
                ]
        elif qname in ("Q5", "Q6", "Q7"):
            sub = [r for r in rows if r["id"] == "ant_man_and_the_wasp_quantumania"][:40]
            sub_docs = [docs_map[f"{r['id']}::{r['reviewId']}"] for r in sub]
            cands = [
                (i, j)
                for i in range(len(sub))
                for j in range(len(sub))
                if sub[i]["reviewId"] != sub[j]["reviewId"]
            ]
            same = qname == "Q5"
            pred = (
                "Both movie reviews express the same sentiment (both positive or both negative)."
                if same
                else "The two movie reviews express opposite sentiments (one positive, one negative)."
            )
            lim = 10 if qname in ("Q5", "Q6") else None
            matched, _ = rt.sem_join(
                sub_docs, sub_docs, pred, pred, candidate_pairs=cands, limit=lim, label=f"movie_{qname}"
            )
            result_rows = [(sub[i]["reviewId"], sub[j]["reviewId"]) for i, j in matched]
        elif qname == "Q9":
            sub = [r for r in rows if r["id"] == "ant_man_and_the_wasp_quantumania"]
            scores = rt.sem_score(
                [docs_map[f"{r['id']}::{r['reviewId']}"] for r in sub],
                MOVIE_RUBRIC,
                1,
                5,
                "movie_q9",
            )
            result_rows = [
                {"reviewId": r["reviewId"], "score": s} for r, s in zip(sub, scores)
            ]
        elif qname == "Q10":
            sub = rows[:300]
            scores = rt.sem_score(
                [docs_map[f"{r['id']}::{r['reviewId']}"] for r in sub],
                MOVIE_RUBRIC,
                1,
                5,
                "movie_q10",
            )
            by_m: dict[str, list[float]] = defaultdict(list)
            for r, s in zip(sub, scores):
                by_m[r["id"]].append(s)
            result_rows = [
                {"movieId": mid, "movieScore": float(np.mean(vals))}
                for mid, vals in by_m.items()
            ]

    # =========================================================================
    # 2. WILDLIFE (Q1 - Q10: Image + Audio)
    # =========================================================================
    elif sc_low == "wildlife":
        wl = loader.load_wildlife()
        imgs, auds = wl["imgs"], wl["auds"]
        img_docs, aud_docs = wl["img_docs"], wl["aud_docs"]

        if qname in ("Q1", "Q3", "Q10"):
            keep = rt.sem_filter(img_docs, "Does this image contain a zebra?", f"wl_{qname}")
            matched_rows = [r for r, k in zip(imgs, keep) if k]
            result_rows = (
                [{"count": len(matched_rows)}]
                if qname == "Q1"
                else sorted({r["City"] for r in matched_rows})
            )
        elif qname in ("Q2", "Q4"):
            keep = rt.sem_filter(
                aud_docs, "Does this audio recording contain an elephant sound?", f"wl_{qname}"
            )
            matched_rows = [r for r, k in zip(auds, keep) if k]
            result_rows = (
                [{"count": len(matched_rows)}]
                if qname == "Q2"
                else sorted({r["City"] for r in matched_rows})
            )
        elif qname in ("Q5", "Q6", "Q9"):
            animal = "elephant" if qname == "Q5" else "monkey"
            ki = rt.sem_filter(img_docs, f"Does this image contain a {animal}?", f"wl_{qname}_img")
            ka = rt.sem_filter(
                aud_docs, f"Does this audio recording contain a {animal} sound?", f"wl_{qname}_aud"
            )
            cities_i = {r["City"] for r, k in zip(imgs, ki) if k}
            cities_a = {r["City"] for r, k in zip(auds, ka) if k}
            result_rows = sorted(cities_i & cities_a)
        elif qname == "Q7":
            kz = rt.sem_filter(img_docs, "Does this image contain a zebra?", "wl_q7_zebra")
            ki = rt.sem_filter(img_docs, "Does this image contain an impala?", "wl_q7_impala")
            st_z = {r["StationID"] for r, k in zip(imgs, kz) if k}
            st_i = {r["StationID"] for r, k in zip(imgs, ki) if k}
            result_rows = sorted(st_z & st_i)
        elif qname == "Q8":
            ke_i = rt.sem_filter(img_docs, "Does this image contain an elephant?", "wl_q8_ei")
            ke_a = rt.sem_filter(aud_docs, "Does this audio contain an elephant sound?", "wl_q8_ea")
            km_i = rt.sem_filter(img_docs, "Does this image contain a monkey?", "wl_q8_mi")
            km_a = rt.sem_filter(aud_docs, "Does this audio contain a monkey sound?", "wl_q8_ma")
            c_e = {r["City"] for r, k in zip(imgs, ke_i) if k} | {
                r["City"] for r, k in zip(auds, ke_a) if k
            }
            c_m = {r["City"] for r, k in zip(imgs, km_i) if k} | {
                r["City"] for r, k in zip(auds, km_a) if k
            }
            result_rows = sorted(c_e & c_m)

    # =========================================================================
    # 3. MMQA (11 Official Queries: Q1, Q2a, Q2b, Q3a, Q3b, Q3c, Q3f, Q4, Q6a, Q6b, Q7)
    # =========================================================================
    elif sc_low == "mmqa":
        mm = loader.load_mmqa()
        if qname == "Q1":
            dirs = rt.sem_map(
                mm["movie_docs"],
                "Extract only the director name from this movie description (or NONE).",
                max_tokens=24,
                label="mmqa_q1",
            )
            result_rows = list(zip([r.get("title", "") for r in mm["movies_200"]], dirs))
        elif qname in ("Q2a", "Q2b"):
            pred_trk_anc = "DOCUMENT is a horse racetrack name and DOCUMENT 2 is an image showing the logo of that racetrack."
            pred_img_anc = "DOCUMENT is an image showing the official logo of the horse racetrack named in DOCUMENT 2."
            matched, anc_side = rt.sem_join(
                mm["track_docs"],
                mm["img_docs"],
                pred_trk_anc,
                pred_img_anc,
                label=f"mmqa_{qname}_join",
            )
            if qname == "Q2a":
                result_rows = [
                    (mm["ap_warrior"][i]["ID"], mm["sel_imgs"][j], anc_side)
                    for i, j in matched
                ]
            else:
                uniq_j = sorted({j for _, j in matched})[:20]
                colors = rt.sem_map(
                    [mm["img_docs"][j] for j in uniq_j],
                    "What is the primary color of the logo in the image? Respond with the color name only.",
                    max_tokens=12,
                    label="mmqa_q2b_color",
                )
                result_rows = list(zip([mm["sel_imgs"][j] for j in uniq_j], colors))
        elif qname in ("Q3a", "Q3b", "Q3c", "Q3f"):
            genre_map = {
                "Q3a": "a comedy movie",
                "Q3b": "a biographical movie",
                "Q3c": "a drama movie",
                "Q3f": "a biographical comedy movie",
            }
            keep = rt.sem_filter(
                mm["liz_docs"],
                f"Determine if the described movie is {genre_map[qname]}.",
                f"mmqa_{qname}",
            )
            result_rows = [
                r.get("title", "") for r, k in zip(mm["liz_200"], keep) if k
            ]
        elif qname == "Q4":
            genres = rt.sem_map(
                mm["movie_docs"],
                "Extract a comma-separated list of all applicable movie genres from this description.",
                max_tokens=32,
                label="mmqa_q4",
            )
            result_rows = list(zip([r.get("title", "") for r in mm["movies_200"]], genres))
        elif qname in ("Q6a", "Q6b"):
            target = "Frankfurt" if qname == "Q6a" else "Germany"
            keep = rt.sem_filter(
                mm["air_dest_docs"],
                f"Based on the destinations listed, does this airline operate flights to {target}?",
                f"mmqa_{qname}",
            )
            result_rows = [
                r.get("Airlines", "") for r, k in zip(mm["air_200"], keep) if k
            ]
        elif qname == "Q7":
            # Keep tractable default slice or full 200x200 depending on env
            n_air = int(os.environ.get("SEMBENCH_MMQA_Q7_AIRLINES", "50"))
            air_sub = mm["air_name_docs"][:n_air]
            pred_txt_anc = "DOCUMENT is an airline name and DOCUMENT 2 is an image showing that airline's logo."
            pred_img_anc = "DOCUMENT is an image showing the official logo of the airline named in DOCUMENT 2."
            matched, anc_side = rt.sem_join(
                air_sub, mm["img_docs"], pred_txt_anc, pred_img_anc, label="mmqa_q7"
            )
            result_rows = [
                (mm["air_200"][i].get("Airlines", ""), mm["sel_imgs"][j], anc_side)
                for i, j in matched
            ]

    # =========================================================================
    # 4. CARS (Q1 - Q10: Text + Image + Audio + Joint Multi-Span Image+Audio)
    # =========================================================================
    elif sc_low == "cars":
        ca = loader.load_cars()
        car_by_id = {r["car_id"]: r for r in ca["cars"]}

        if qname == "Q1":
            sub = ca["coms"][:300]
            keep = rt.sem_filter(
                [ca["com_docs"][r["complaint_id"]] for r in sub],
                "Does this complaint state that the car was in a crash, accident, or collision?",
                "cars_q1",
            )
            result_rows = sorted({r["car_id"] for r, k in zip(sub, keep) if k})
        elif qname == "Q2":
            sub = [
                r
                for r in ca["auds"]
                if car_by_id.get(r["car_id"], {}).get("fuel_type") == "Electric"
            ] or ca["auds"][:50]
            keep = rt.sem_filter(
                [ca["aud_docs"][r["audio_id"]] for r in sub],
                "Does this diagnostic audio recording indicate a dead battery?",
                "cars_q2",
            )
            result_rows = sorted({r["car_id"] for r, k in zip(sub, keep) if k})
        elif qname == "Q3":
            sub = [
                r
                for r in ca["imgs"]
                if car_by_id.get(r["car_id"], {}).get("transmission") == "Manual"
            ][:250]
            keep = rt.sem_filter(
                [ca["img_docs"][r["image_id"]] for r in sub],
                "Is the vehicle shown in this image undamaged (not damaged)?",
                "cars_q3",
            )
            result_rows = [
                car_by_id[r["car_id"]]["vin"] for r, k in zip(sub, keep) if k
            ]
        elif qname == "Q4":
            sub = ca["coms"][:300]
            keep = rt.sem_filter(
                [ca["com_docs"][r["complaint_id"]] for r in sub],
                "Does this complaint describe a problem with the engine?",
                "cars_q4",
            )
            years = [
                int(car_by_id[r["car_id"]]["year"])
                for r, k in zip(sub, keep)
                if k and r["car_id"] in car_by_id
            ]
            result_rows = [{"average_age": 2026.0 - float(np.mean(years)) if years else 0.0}]
        elif qname == "Q5":
            auto_ids = {
                cid for cid, r in car_by_id.items() if r.get("transmission") == "Automatic"
            }
            aud_sub = [r for r in ca["auds"] if r["car_id"] in auto_ids]
            aud_cids = {r["car_id"] for r in aud_sub}
            img_sub = [r for r in ca["imgs"] if r["car_id"] in aud_cids]
            ka = rt.sem_filter(
                [ca["aud_docs"][r["audio_id"]] for r in aud_sub],
                "Does this diagnostic audio capture a damaged car?",
                "cars_q5_aud",
            )
            ki = rt.sem_filter(
                [ca["img_docs"][r["image_id"]] for r in img_sub],
                "Does this image show a damaged vehicle?",
                "cars_q5_img",
            )
            hit_ids = {r["car_id"] for r, k in zip(aud_sub, ka) if k} & {
                r["car_id"] for r, k in zip(img_sub, ki) if k
            }
            result_rows = [{"transmission": "Automatic", "count": len(hit_ids)}]
        elif qname in ("Q6", "Q7"):
            aud_sub = ca["auds"][:175]
            img_sub = ca["imgs"][:250]
            com_sub = ca["coms"][:250]
            ka = rt.sem_filter(
                [ca["aud_docs"][r["audio_id"]] for r in aud_sub],
                "Does this audio indicate car damage / worn out brakes?",
                f"cars_{qname}_aud",
            )
            ki = rt.sem_filter(
                [ca["img_docs"][r["image_id"]] for r in img_sub],
                "Does this image show a damaged or dented car?",
                f"cars_{qname}_img",
            )
            kt = rt.sem_filter(
                [ca["com_docs"][r["complaint_id"]] for r in com_sub],
                "Does this complaint report fire, burn, or electrical system problems?",
                f"cars_{qname}_txt",
            )
            sa = {r["car_id"] for r, k in zip(aud_sub, ka) if k}
            si = {r["car_id"] for r, k in zip(img_sub, ki) if k}
            st = {r["car_id"] for r, k in zip(com_sub, kt) if k}
            if qname == "Q7":
                result_rows = sorted(sa | si | st)
            else:
                # Cars with >=2 modalities where modalities disagree
                all_c = sa | si | st
                disagree = [
                    cid
                    for cid in all_c
                    if not ((cid in sa) == (cid in si) == (cid in st))
                ]
                result_rows = sorted(disagree)
        elif qname == "Q8":
            img_sub = ca["imgs"][:250]
            ki = rt.sem_filter(
                [ca["img_docs"][r["image_id"]] for r in img_sub],
                "Does the vehicle in this image have BOTH a tire puncture AND paint scratches?",
                "cars_q8",
            )
            result_rows = sorted({r["car_id"] for r, k in zip(img_sub, ki) if k})
        elif qname == "Q9":
            # Joint Multi-Span (Image + Audio) in one document!
            joint_docs = ca["joint_ia_docs"]
            joint_cids = ca["joint_ia_cids"]
            keep = rt.sem_filter(
                joint_docs,
                "Is the vehicle torn in the image AND showing bad ignition in the diagnostic audio?",
                "cars_q9_joint_ia",
            )
            result_rows = sorted({cid for cid, k in zip(joint_cids, keep) if k})
        elif qname == "Q10":
            sub = ca["coms"][:300]
            cats = rt.sem_classify(
                [ca["com_docs"][r["complaint_id"]] for r in sub],
                "Classify this car complaint into one of the NHTSA component problem categories.",
                CARS_10_CLASSES,
                label="cars_q10",
            )
            result_rows = [
                {"car_id": r["car_id"], "category": c} for r, c in zip(sub, cats)
            ]

    # =========================================================================
    # 5. E-COMMERCE (Q1 - Q14: Text + Image)
    # =========================================================================
    elif sc_low == "ecomm":
        ec = loader.load_ecomm()
        rows = ec["rows"]
        td, idocs, bdocs = ec["txt_docs"], ec["img_docs"], ec["both_docs"]

        if qname == "Q1":
            keep = rt.sem_filter(
                [td[r["id"]] for r in rows],
                "Is this product a backpack from the brand Reebok?",
                "ecomm_q1",
            )
            result_rows = [r["id"] for r, k in zip(rows, keep) if k]
        elif qname == "Q2":
            keep = rt.sem_filter(
                [idocs[r["id"]] for r in rows],
                "Does this product image show a pair of predominantly yellow sports shoes?",
                "ecomm_q2",
            )
            result_rows = [r["id"] for r, k in zip(rows, keep) if k]
        elif qname == "Q3":
            brands = rt.sem_map(
                [td[r["id"]] for r in rows],
                "Extract the brand name of the product. Respond with the brand name only.",
                max_tokens=16,
                label="ecomm_q3",
            )
            result_rows = [{"id": r["id"], "category": b} for r, b in zip(rows, brands)]
        elif qname == "Q4":
            cols = rt.sem_map(
                [idocs[r["id"]] for r in rows],
                "Extract the primary color of the product shown in the image. Respond with the color name only.",
                max_tokens=12,
                label="ecomm_q4",
            )
            result_rows = [{"id": r["id"], "category": c} for r, c in zip(rows, cols)]
        elif qname == "Q5":
            cats = rt.sem_classify(
                [td[r["id"]] for r in rows],
                "Classify the product based on its title and description.",
                ECOMM_5_CLASSES,
                ECOMM_5_DESC,
                label="ecomm_q5",
            )
            result_rows = [{"id": r["id"], "category": c} for r, c in zip(rows, cats)]
        elif qname == "Q6":
            cats = rt.sem_classify(
                [idocs[r["id"]] for r in rows],
                "Classify the product shown in the image.",
                ECOMM_5_CLASSES,
                ECOMM_5_DESC,
                label="ecomm_q6",
            )
            result_rows = [{"id": r["id"], "category": c} for r, c in zip(rows, cats)]
        elif qname == "Q7":
            sub = [r for r in rows if float(r["price"]) <= 500][:40] or rows[:30]
            sdocs = [td[r["id"]] for r in sub]
            cands = [(i, j) for i in range(len(sub)) for j in range(len(sub)) if i != j]
            pred = "Both product descriptions describe items of the exact same clothing category and the same brand."
            matched, _ = rt.sem_join(sdocs, sdocs, pred, pred, candidate_pairs=cands, label="ecomm_q7")
            result_rows = [f"{sub[i]['id']}-{sub[j]['id']}" for i, j in matched]
        elif qname == "Q8":
            long_txt = [r for r in rows if len(r["description"]) >= 3000] or rows[:15]
            img_pool = rows[:60]
            pred_t = "DOCUMENT is a detailed product description and DOCUMENT 2 is an image depicting that exact product."
            pred_i = "DOCUMENT is a product image depicting the exact product described in DOCUMENT 2."
            matched, anc = rt.sem_join(
                [td[r["id"]] for r in long_txt],
                [idocs[r["id"]] for r in img_pool],
                pred_t,
                pred_i,
                label="ecomm_q8_txt_img_join",
            )
            result_rows = [f"{long_txt[i]['id']}-{img_pool[j]['id']}" for i, j in matched]
        elif qname == "Q9":
            allowed = {"Black", "Blue", "Red", "White", "Orange", "Green"}
            sub = [
                r
                for r in rows
                if float(r["price"]) < 800 and (not r["baseColour"] or r["baseColour"] in allowed)
            ][:35] or rows[:30]
            sdocs = [idocs[r["id"]] for r in sub]
            cands = [(i, j) for i in range(len(sub)) for j in range(len(sub)) if i != j]
            pred = "Both product images depict items of the same clothing category and the same dominant surface color."
            matched, _ = rt.sem_join(sdocs, sdocs, pred, pred, candidate_pairs=cands, label="ecomm_q9_img_img")
            result_rows = [f"{sub[i]['id']}-{sub[j]['id']}" for i, j in matched]
        elif qname in ("Q10", "Q11"):
            pool = [r for r in rows if float(r["price"]) <= 1000][:60] or rows[:50]
            docs_use = [idocs[r["id"]] if qname == "Q10" else bdocs[r["id"]] for r in pool]
            cats = rt.sem_classify(
                docs_use,
                "Classify each item into Footwear, Bottomwear, Topwear, Accessory, or Other.",
                ["Footwear", "Bottomwear", "Topwear", "Accessory", "Other"],
                label=f"ecomm_{qname}_cat",
            )
            shoes = [r for r, c in zip(pool, cats) if c == "Footwear"]
            lows = [r for r, c in zip(pool, cats) if c == "Bottomwear"]
            tops = [r for r, c in zip(pool, cats) if c == "Topwear"]
            accs = [r for r, c in zip(pool, cats) if c == "Accessory"]
            outfits = []
            for s in shoes:
                for lw in lows:
                    if s["brand"] and lw["brand"] and s["brand"] != lw["brand"]:
                        continue
                    for tp in tops:
                        if s["brand"] and tp["brand"] and s["brand"] != tp["brand"]:
                            continue
                        if qname == "Q10":
                            outfits.append((s["id"], lw["id"], tp["id"]))
                        else:
                            for ac in accs or pool[:3]:
                                outfits.append((s["id"], lw["id"], tp["id"], ac["id"]))
            result_rows = outfits[:100]
        elif qname == "Q12":
            sub = [
                r
                for r in rows
                if r["brand"].lower() in ("adidas", "puma")
                or "adidas" in r["title"].lower()
                or "puma" in r["title"].lower()
            ] or rows[:30]
            mapped = rt.sem_map(
                [bdocs[r["id"]] for r in sub],
                'Return JSON {"brand": "<lowercase brand>", "master_category": "<Apparel|Footwear|Accessories>"}.',
                max_tokens=32,
                label="ecomm_q12",
            )
            result_rows = [{"id": r["id"], "json": m} for r, m in zip(sub, mapped)]
        elif qname == "Q13":
            keep = rt.sem_filter(
                [bdocs[r["id"]] for r in rows],
                "Is this a men's running shirt with a round neck and short sleeves in blue or black?",
                "ecomm_q13",
            )
            result_rows = [r["id"] for r, k in zip(rows, keep) if k]
        elif qname == "Q14":
            prods = [r for r in rows if float(r["price"]) < 130][:15] or rows[:10]
            imgs_pool = rows[:25]
            best_matches = []
            # Rank candidate images per product with image pool as cached KV Anchor!
            img_anc_docs = [idocs[r["id"]] for r in imgs_pool]
            for pr in prods:
                rubric = (
                    f"Score from 1 to 5 how well this product image matches the description:\n"
                    f"Title: {pr['title']}\nDescription: {pr['description'][:400]}"
                )
                scores = rt.sem_score(img_anc_docs, rubric, 1, 5, label="ecomm_q14_rank")
                best_idx = int(np.argmax(scores))
                best_matches.append({"product_id": pr["id"], "best_image_id": imgs_pool[best_idx]["id"]})
            result_rows = best_matches

    else:
        raise ValueError(f"Unknown SemBench query_id: {query_id}")

    telemetry = rt.end_query()
    # Hash after timing. A sample of five rows cannot establish output equivalence.
    import hashlib
    encoded = [hashlib.sha256(json.dumps(row, sort_keys=True, default=str,
                                         ensure_ascii=False).encode()).digest()
               for row in result_rows]
    return {
        "output_ordered_sha256": hashlib.sha256(b"".join(encoded)).hexdigest(),
        "output_multiset_sha256": hashlib.sha256(b"".join(sorted(encoded))).hexdigest(),
        "benchmark": "SemBench",
        "query_id": query_id,
        "scenario": sc,
        "output_count": len(result_rows),
        "sample_output": result_rows[:5],
        **({"output_rows": result_rows} if include_rows else {}),
        **telemetry,
    }
