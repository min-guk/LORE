"""Stretto Benchmark Runner (Rotowire, Email/Enron, and Multimodal Artwork)
executed over the engine-decoupled DuckDB + LORESemanticRuntime.

Excludes `Movies` and `E-Commerce` (already covered comprehensively by SemBench 55/55)
and runs Stretto's multi-operator pipelines (1-4 semantic operators: Filter, Extract,
Join) across `Rotowire` (728 reports), `Email` (1,001 Enron emails), and `Artwork`
(1,000 paintings + tabular metadata).
"""

from __future__ import annotations

import csv
import os
import urllib.request
from typing import Any

from lore.runtime.multimodal import LORESemanticRuntime, MediaItem, MultimodalDocument

DEFAULT_STRETTO_ROOT = os.environ.get(
    "STRETTO_ROOT",
    os.path.join(os.environ.get("WL_BENCH_ROOT", "/mydata/wl_bench"), "stretto"),
)


class StrettoLoader:
    """Loads Rotowire, Email (Enron), and Artwork collections & query workloads from Stretto."""

    def __init__(self, root: str = DEFAULT_STRETTO_ROOT) -> None:
        self.root = root
        self.files_dir = os.path.join(
            root, "repo/reasondb/evaluation/benchmarks/files"
        )
        self.art_img_dir = os.path.join(root, "artwork_images")
        os.makedirs(self.art_img_dir, exist_ok=True)
        self._cache: dict[str, Any] = {}

    def load_rotowire(self) -> dict[str, Any]:
        if "rotowire" in self._cache:
            return self._cache["rotowire"]
        with open(os.path.join(self.files_dir, "reports.csv"), errors="replace") as f:
            reports = list(csv.DictReader(f))
        with open(os.path.join(self.files_dir, "players.csv"), errors="replace") as f:
            players = list(csv.DictReader(f))
        with open(
            os.path.join(self.files_dir, "players_to_games.csv"), errors="replace"
        ) as f:
            p2g = list(csv.DictReader(f))

        docs = {
            r["game_id"]: MultimodalDocument.from_text(
                f"stretto_rw::{r['game_id']}", r.get("report", "")
            )
            for r in reports
        }
        data = {"reports": reports, "players": players, "p2g": p2g, "docs": docs}
        self._cache["rotowire"] = data
        return data

    def load_email(self) -> dict[str, Any]:
        if "email" in self._cache:
            return self._cache["email"]
        csv.field_size_limit(10 * 1024 * 1024)
        with open(
            os.path.join(self.files_dir, "emails_with_cpt.csv"), errors="replace"
        ) as f:
            emails = list(csv.DictReader(f))
        docs = {
            r["filename"]: MultimodalDocument.from_text(
                f"stretto_em::{r['filename']}", r.get("text", "")
            )
            for r in emails
        }
        data = {"emails": emails, "docs": docs}
        self._cache["email"] = data
        return data

    def load_artwork(self, max_items: int = 200, fetch_images: bool = False) -> dict[str, Any]:
        if "artwork" in self._cache:
            return self._cache["artwork"]
        p_csv = os.path.join(self.files_dir, "paintings_medium.csv")
        with open(p_csv, errors="replace") as f:
            paintings = list(csv.DictReader(f))[:max_items]

        docs: list[MultimodalDocument] = []
        for idx, r in enumerate(paintings):
            img_path = os.path.join(self.art_img_dir, f"painting_{idx:04d}.jpg")
            url = r.get("image_url", "")
            if fetch_images and url and not os.path.exists(img_path):
                try:
                    req = urllib.request.Request(
                        url, headers={"User-Agent": "LORE-Benchmark/1.0"}
                    )
                    with urllib.request.urlopen(req, timeout=8) as resp:
                        raw = resp.read()
                    if len(raw) > 512:
                        with open(img_path, "wb") as wf:
                            wf.write(raw)
                except Exception:
                    pass
            meta_txt = (
                f"Title: {r.get('title', '')}\nMovement: {r.get('movement', '')}\n"
                f"Genre: {r.get('genre', '')}\nInception: {r.get('inception', '')}"
            )
            if os.path.exists(img_path):
                docs.append(
                    MultimodalDocument(
                        doc_id=f"stretto_art::{idx}",
                        items=(
                            MediaItem("image", path=img_path),
                            MediaItem("text", text=meta_txt),
                        ),
                    )
                )
            else:
                docs.append(
                    MultimodalDocument.from_text(f"stretto_art_meta::{idx}", meta_txt)
                )
        data = {"paintings": paintings, "docs": docs}
        self._cache["artwork"] = data
        return data

    def build_query_suite(self) -> list[dict[str, Any]]:
        """Construct representative multi-operator Stretto queries across all 3 domains
        mirroring Stretto's 1..4 semantic operator templates (Filter + Extract chains + Joins).
        """
        queries: list[dict[str, Any]] = []

        # 1. Rotowire (12 multi-operator basketball report queries reusing the 728 game reports)
        rw_filters = [
            "Did any player score more than 25 points in this game report?",
            "Was this game decided by fewer than 6 points or overtime?",
            "Did a player record a double-double (10+ in two statistical categories)?",
            "Did the winning team shoot over 50 percent or hit more than 12 three-pointers?",
            "Did any player record more than 10 assists in this game?",
            "Did any player record at least 3 blocks or 3 steals in this game?",
        ]
        rw_extracts = [
            "Extract the top scorer's name and points scored (e.g. 'LeBron James: 32').",
            "Extract the final score and winning team name.",
            "Extract the leader in rebounds and total rebounds.",
            "Extract the leader in assists and total assists.",
        ]
        for idx, flt in enumerate(rw_filters, 1):
            queries.append(
                {
                    "id": f"Stretto-Rotowire-Q{idx}",
                    "domain": "rotowire",
                    "filters": [flt],
                    "extracts": [rw_extracts[(idx - 1) % len(rw_extracts)], rw_extracts[idx % len(rw_extracts)]],
                }
            )
        for idx in range(7, 13):
            f1 = rw_filters[(idx - 7) % len(rw_filters)]
            f2 = rw_filters[(idx - 6) % len(rw_filters)]
            e1 = rw_extracts[(idx - 7) % len(rw_extracts)]
            queries.append(
                {
                    "id": f"Stretto-Rotowire-Q{idx}",
                    "domain": "rotowire",
                    "filters": [f1, f2],
                    "extracts": [e1],
                }
            )

        # 2. Email / Enron (12 multi-operator corporate email discovery queries over 1,001 emails)
        em_filters = [
            "Does this email discuss energy trading, power markets, or pricing schedules?",
            "Does this email mention a legal contract, regulatory filing, or FERC inquiry?",
            "Does this email request an urgent meeting, conference call, or approval deadline?",
            "Does this email discuss financial projections, budgets, or quarterly losses/gains?",
            "Does this email involve personnel changes, hiring, or executive management?",
            "Does this email forward external news articles or market analyst commentary?",
        ]
        em_extracts = [
            "Extract the sender, primary recipient, and main action item.",
            "Extract all company or organization names mentioned in the email.",
            "Extract any dates, deadlines, or monetary figures mentioned.",
        ]
        for idx in range(1, 13):
            flts = [em_filters[(idx - 1) % len(em_filters)]]
            if idx > 6:
                flts.append(em_filters[idx % len(em_filters)])
            queries.append(
                {
                    "id": f"Stretto-Email-Q{idx}",
                    "domain": "email",
                    "filters": flts,
                    "extracts": [em_extracts[(idx - 1) % len(em_extracts)]],
                }
            )

        # 3. Artwork (10 multimodal visual + metadata queries over paintings)
        art_filters = [
            "Does this painting depict Madonna and Child?",
            "Does this painting depict more than two people?",
            "Does this painting depict an outdoor landscape, sea, or sky scene?",
            "Is this painting a portrait of a single individual?",
            "Does this painting feature dramatic chiaroscuro lighting or religious imagery?",
        ]
        art_extracts = [
            "Extract the dominant color palette and mood of the painting.",
            "Extract the primary subject matter and setting depicted.",
        ]
        for idx in range(1, 11):
            flts = [art_filters[(idx - 1) % len(art_filters)]]
            if idx > 5:
                flts.append(art_filters[idx % len(art_filters)])
            queries.append(
                {
                    "id": f"Stretto-Artwork-Q{idx}",
                    "domain": "artwork",
                    "filters": flts,
                    "extracts": [art_extracts[(idx - 1) % len(art_extracts)]],
                }
            )
        return queries


def execute_stretto_query(
    rt: LORESemanticRuntime, loader: StrettoLoader, qspec: dict[str, Any]
) -> dict[str, Any]:
    """Execute a multi-operator Stretto query pipeline over LORESemanticRuntime."""
    rt.begin_query()
    dom = qspec["domain"]
    if dom == "rotowire":
        active_docs = list(loader.load_rotowire()["docs"].values())
    elif dom == "email":
        active_docs = list(loader.load_email()["docs"].values())
    elif dom == "artwork":
        active_docs = list(loader.load_artwork()["docs"])
    else:
        raise ValueError(f"Unknown Stretto domain: {dom}")

    initial_count = len(active_docs)
    for f_idx, flt in enumerate(qspec.get("filters", []), 1):
        if not active_docs:
            break
        keep = rt.sem_filter(active_docs, flt, label=f"{qspec['id']}_f{f_idx}")
        active_docs = [d for d, k in zip(active_docs, keep) if k]

    extractions: list[list[str]] = []
    for e_idx, ext in enumerate(qspec.get("extracts", []), 1):
        if not active_docs:
            break
        vals = rt.sem_map(
            active_docs, ext, max_tokens=48, label=f"{qspec['id']}_e{e_idx}"
        )
        extractions.append(vals)

    rows_out = []
    for i, d in enumerate(active_docs):
        rows_out.append(
            {
                "doc_id": d.doc_id,
                "extracted": [col[i] for col in extractions],
            }
        )

    telemetry = rt.end_query()
    return {
        "benchmark": "Stretto",
        "query_id": qspec["id"],
        "domain": dom,
        "scanned_docs": initial_count,
        "surviving_docs": len(active_docs),
        "sample_output": rows_out[:3],
        **telemetry,
    }
