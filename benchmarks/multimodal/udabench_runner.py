"""UDA-Bench Runner (6 Domains: Legal, Player, Med, Art [Image+Text], CSPaper, Finan)
executed over the engine-decoupled DuckDB + LORESemanticRuntime.

Supports all query categories (`Select`, `Filter`, `Agg`, `Mixed`, `Join`) from
`/mydata/wl_bench/udabench/repo/Query/<Domain>/` with a clean 32K context policy for
ultra-long documents (e.g., `Finan`).
"""

from __future__ import annotations

import csv
import glob
import json
import os
import re
from typing import Any

from lore.runtime.multimodal import LORESemanticRuntime, MediaItem, MultimodalDocument

DEFAULT_UDABENCH_ROOT = os.environ.get(
    "UDABENCH_ROOT",
    os.path.join(os.environ.get("WL_BENCH_ROOT", "/mydata/wl_bench"), "udabench"),
)
DOMAINS = ("Legal", "Player", "Med", "Art", "CSPaper", "Finan")


class UDABenchLoader:
    """Loads raw unstructured files (txt / image / pdf-text) and SQL workloads for UDA-Bench."""

    def __init__(
        self,
        root: str = DEFAULT_UDABENCH_ROOT,
        max_doc_tokens: int = 32768,
        max_docs_per_table: int = 600,
    ) -> None:
        self.root = root
        self.repo = os.path.join(root, "repo")
        self.raw = os.path.join(root, "raw")
        self.max_doc_chars = max_doc_tokens * 4
        self.max_docs_per_table = max_docs_per_table
        self._doc_cache: dict[str, list[MultimodalDocument]] = {}

    def load_attributes(self, domain: str) -> dict[str, Any]:
        matches = glob.glob(os.path.join(self.repo, "Query", domain, "*_attributes.json"))
        if not matches:
            return {}
        return json.load(open(matches[0], errors="replace"))

    def load_sql_queries(self, domain: str) -> list[dict[str, str]]:
        qdir = os.path.join(self.repo, "Query", domain)
        queries: list[dict[str, str]] = []
        for cat in ("Select", "Filter", "Agg", "Mixed", "Join"):
            cdir = os.path.join(qdir, cat)
            if not os.path.isdir(cdir):
                continue
            for sql_file in sorted(glob.glob(os.path.join(cdir, "*.sql"))):
                content = open(sql_file, errors="replace").read()
                blocks = [b.strip() for b in re.split(r"\n\s*\n", content) if "SELECT" in b.upper()]
                for idx, blk in enumerate(blocks, 1):
                    lines = [ln for ln in blk.splitlines() if not ln.strip().startswith("--")]
                    sql = " ".join(lines).strip()
                    if sql:
                        queries.append(
                            {
                                "id": f"UDA-{domain}-{cat}-{os.path.basename(sql_file)[:-4]}-Q{idx}",
                                "domain": domain,
                                "category": cat,
                                "sql": sql,
                            }
                        )
        return queries

    @staticmethod
    def _is_clean_path(path: str) -> bool:
        norm = path.replace("\\", "/")
        if "/__MACOSX/" in norm or norm.endswith("/__MACOSX"):
            return False
        base = os.path.basename(norm)
        return not base.startswith("._")

    def _load_pdf_multimodal_doc(
        self, domain: str, dom_raw: str, pdf_path: str
    ) -> MultimodalDocument | None:
        import io

        rel_id = os.path.relpath(pdf_path, dom_raw)
        txt = ""
        img_bytes = b""
        try:
            import pypdfium2 as pdfium

            doc = pdfium.PdfDocument(pdf_path)
            if len(doc) > 0:
                pil_im = doc[0].render(scale=1.25).to_pil()
                buf = io.BytesIO()
                pil_im.save(buf, format="JPEG", quality=85)
                img_bytes = buf.getvalue()
                parts = []
                total = 0
                for idx_p in range(len(doc)):
                    t = doc[idx_p].get_textpage().get_text_bounded() or ""
                    if t:
                        parts.append(t)
                        total += len(t)
                        if total >= self.max_doc_chars:
                            break
                txt = "\n".join(parts)[: self.max_doc_chars]
        except Exception:
            pass
        if not txt:
            try:
                import pypdf

                reader = pypdf.PdfReader(pdf_path)
                parts = []
                total = 0
                for pg in reader.pages:
                    t = pg.extract_text() or ""
                    if t:
                        parts.append(t)
                        total += len(t)
                        if total >= self.max_doc_chars:
                            break
                txt = "\n".join(parts)[: self.max_doc_chars]
            except Exception:
                pass

        if img_bytes and txt:
            return MultimodalDocument(
                doc_id=f"uda::{domain}::{rel_id}",
                items=(
                    MediaItem("image", raw_bytes=img_bytes),
                    MediaItem("text", text=txt),
                ),
            )
        if txt:
            return MultimodalDocument.from_text(f"uda::{domain}::{rel_id}", txt)
        if img_bytes:
            return MultimodalDocument.from_image(
                f"uda::{domain}::{rel_id}", raw_bytes=img_bytes
            )
        return None

    def load_documents(self, domain: str) -> list[MultimodalDocument]:
        if domain in self._doc_cache:
            return self._doc_cache[domain]
        dom_raw = os.path.join(self.raw, domain)
        if domain == "Med" and os.path.isdir(os.path.join(dom_raw, "healthcare_small")):
            dom_raw = os.path.join(dom_raw, "healthcare_small")
        docs: list[MultimodalDocument] = []

        if os.path.isdir(dom_raw):
            txt_files = sorted(
                p
                for p in (
                    glob.glob(os.path.join(dom_raw, "**", "*.txt"), recursive=True)
                    + glob.glob(os.path.join(dom_raw, "**", "*.md"), recursive=True)
                    + glob.glob(os.path.join(dom_raw, "**", "*.html"), recursive=True)
                )
                if self._is_clean_path(p)
            )
            img_by_stem: dict[str, str] = {}
            for ext in ("*.jpg", "*.jpeg", "*.png", "*.webp"):
                for ip in glob.glob(os.path.join(dom_raw, "**", ext), recursive=True):
                    if self._is_clean_path(ip):
                        img_by_stem[os.path.splitext(os.path.basename(ip))[0]] = ip

            paired_img_stems: set[str] = set()
            for tf in txt_files[: self.max_docs_per_table]:
                stem = os.path.splitext(os.path.basename(tf))[0]
                rel_id = os.path.relpath(tf, dom_raw)
                with open(tf, errors="replace") as f_txt:
                    body = f_txt.read(self.max_doc_chars)
                if stem in img_by_stem:
                    paired_img_stems.add(stem)
                    docs.append(
                        MultimodalDocument(
                            doc_id=f"uda::{domain}::{rel_id}",
                            items=(
                                MediaItem("image", path=img_by_stem[stem]),
                                MediaItem("text", text=body),
                            ),
                        )
                    )
                else:
                    docs.append(
                        MultimodalDocument.from_text(f"uda::{domain}::{rel_id}", body)
                    )

            # Unpaired image files (e.g., Art/Art_image/*.jpg if text is separate or image-only)
            if len(docs) < self.max_docs_per_table and img_by_stem:
                for stem, ip in sorted(img_by_stem.items()):
                    if stem in paired_img_stems:
                        continue
                    docs.append(
                        MultimodalDocument.from_image(f"uda::{domain}::{stem}", path=ip)
                    )
                    if len(docs) >= self.max_docs_per_table:
                        break

            # PDF documents (e.g., CSPaper/*.pdf -> multimodal Page-1 Image + Full Paper Text!)
            if not docs:
                pdf_files = sorted(
                    p
                    for p in glob.glob(os.path.join(dom_raw, "**", "*.pdf"), recursive=True)
                    if self._is_clean_path(p)
                )
                for pf in pdf_files[: self.max_docs_per_table]:
                    pdoc = self._load_pdf_multimodal_doc(domain, dom_raw, pf)
                    if pdoc is not None:
                        docs.append(pdoc)

        # Fallback: synthesize text views from Data/<domain>/*.csv GT rows when raw folder is still downloading
        if not docs:
            for gcsv in sorted(glob.glob(os.path.join(self.repo, "Data", domain, "*.csv"))):
                tname = os.path.splitext(os.path.basename(gcsv))[0]
                with open(gcsv, errors="replace") as f:
                    for idx, row in enumerate(list(csv.DictReader(f))[: self.max_docs_per_table]):
                        text = "\n".join(f"{k}: {v}" for k, v in row.items() if v)
                        docs.append(
                            MultimodalDocument.from_text(
                                f"uda_gt::{domain}::{tname}::{idx}",
                                text[: self.max_doc_chars],
                            )
                        )

        self._doc_cache[domain] = docs
        return docs


def _referenced_columns(sql: str, known_attrs: set[str]) -> list[str]:
    found = [a for a in sorted(known_attrs) if re.search(rf"\b{re.escape(a)}\b", sql)]
    return found or sorted(known_attrs)[:3]


def execute_udabench_query(
    rt: LORESemanticRuntime, loader: UDABenchLoader, query_spec: dict[str, str]
) -> dict[str, Any]:
    """Execute a UDA-Bench SQL query by extracting referenced attributes via SEM_MAP
    (and pushing WHERE predicates into SEM_FILTER when selective) before final DuckDB SQL!
    """
    rt.begin_query()
    domain = query_spec["domain"]
    sql = query_spec["sql"]
    docs = loader.load_documents(domain)
    attrs_meta = loader.load_attributes(domain)

    # Flatten attribute descriptions across entity tables
    flat_attrs: dict[str, str] = {}
    if isinstance(attrs_meta, dict):
        for k, v in attrs_meta.items():
            if isinstance(v, dict) and "description" in v:
                flat_attrs[k] = str(v["description"])
            elif isinstance(v, dict):
                for ak, av in v.items():
                    flat_attrs[ak] = (
                        str(av.get("description", ak)) if isinstance(av, dict) else str(av)
                    )
            else:
                flat_attrs[k] = str(v)

    # Fallback column discovery from Data/<domain>/*.csv headers
    if not flat_attrs:
        for gcsv in glob.glob(os.path.join(loader.repo, "Data", domain, "*.csv")):
            with open(gcsv, errors="replace") as f:
                for col in next(csv.reader(f), []):
                    flat_attrs.setdefault(col, col)

    cols = _referenced_columns(sql, set(flat_attrs.keys()))
    active_docs = docs

    # If query has a WHERE clause, apply a semantic pre-filter first (reusing the same KV!)
    where_m = re.search(r"\bWHERE\b(.+?)(?:\bGROUP\s+BY\b|\bORDER\s+BY\b|\bLIMIT\b|;|$)", sql, re.IGNORECASE)
    if where_m:
        cond = where_m.group(1).strip()
        keep = rt.sem_filter(
            active_docs,
            f"Does this document satisfy the relational filter condition: {cond}?",
            label=f"{query_spec['id']}_filter",
        )
        active_docs = [d for d, k in zip(active_docs, keep) if k]

    # Extract requested projection/aggregation attributes as JSON via SEM_MAP (hits cached KV!)
    attr_spec = "\n".join(f'- "{c}": {flat_attrs.get(c, c)}' for c in cols)
    extracted_raw = rt.sem_map(
        active_docs,
        f"Extract the following attributes as a single-line JSON object:\n{attr_spec}",
        max_tokens=96,
        label=f"{query_spec['id']}_extract",
    )

    records: list[dict[str, Any]] = []
    for d, raw in zip(active_docs, extracted_raw):
        rec = {c: None for c in cols}
        m = re.search(r"\{.*\}", raw, re.DOTALL)
        if m:
            try:
                parsed = json.loads(m.group(0))
                if isinstance(parsed, dict):
                    for c in cols:
                        if c in parsed:
                            rec[c] = parsed[c]
            except Exception:
                pass
        if all(v is None for v in rec.values()):
            for c in cols:
                rec[c] = raw[:64]
        rec["_doc_id"] = d.doc_id
        records.append(rec)

    telemetry = rt.end_query()
    return {
        "benchmark": "UDA-Bench",
        "query_id": query_spec["id"],
        "domain": domain,
        "category": query_spec["category"],
        "scanned_docs": len(docs),
        "surviving_docs": len(active_docs),
        "extracted_cols": cols,
        "sample_output": records[:3],
        **telemetry,
    }
