"""Part A Step 1 — Domain data collection & cleaning pipeline.

PDF -> page-by-page text -> boilerplate removal -> length filter -> exact dedup
-> near-dup dedup (MinHash) -> language filter -> doc-level length filter
-> domain_corpus/<doc>.txt

Every step logs before/after statistics so the notebook can show which step
removed the most. The same functions are imported by the notebook.

Usage:  python scripts/corpus_pipeline.py
"""
from __future__ import annotations

import hashlib
import json
import re
from collections import Counter
from dataclasses import dataclass, asdict
from pathlib import Path

import fitz  # PyMuPDF
import pandas as pd
from datasketch import MinHash, MinHashLSH
from langdetect import DetectorFactory, detect_langs

DetectorFactory.seed = 0  # langdetect is non-deterministic without a seed
fitz.TOOLS.mupdf_display_errors(False)  # silence harmless 'ExtGState' warnings in Ubuntu PDF

# ---------------- thresholds (justified in the notebook) ----------------
MIN_PAGE_WORDS = 50        # below this a page is a TOC/title/legal/blank page
MIN_DOC_WORDS = 2000       # a document must still have ~5+ pages of real content
NEAR_DUP_JACCARD = 0.85    # MinHash Jaccard threshold for near-duplicate pages
SHINGLE = 5                # word 5-gram shingles
NUM_PERM = 128
BOILERPLATE_FRAC = 0.3     # a header/footer line repeated on >30% of a doc's pages (RHEL alternates title/chapter footers on even/odd pages, ~50% each)
EN_MIN_PROB = 0.80         # keep page if P(en) >= 0.80
BLOCK_MIN_RUN = 5          # >=5 consecutive lines shared by >=3 docs = boilerplate block
BLOCK_MIN_DOCS = 3
TOC_DOT_FRAC = 0.15        # >15% of a front-matter page's chars are dot leaders = TOC


@dataclass
class Page:
    doc: str
    page: int        # 1-based page number in the original PDF
    text: str

    @property
    def words(self) -> int:
        return len(self.text.split())


# ---------------- extraction ----------------
def extract_pages(pdf_path: Path) -> list[Page]:
    doc_name = pdf_path.stem
    with fitz.open(pdf_path) as pdf:
        return [Page(doc_name, i + 1, p.get_text("text")) for i, p in enumerate(pdf)]


# ---------------- normalisation / boilerplate ----------------
def _line_key(line: str) -> str:
    return re.sub(r"\d+", "#", line.strip().lower())


def strip_boilerplate(pages: list[Page], edge: int = 5) -> tuple[list[Page], list[str]]:
    """Remove running headers/footers: lines in the first/last `edge` (5) lines of a
    page whose digit-normalised form repeats on > BOILERPLATE_FRAC of the doc's pages."""
    counts: Counter[str] = Counter()
    for p in pages:
        lines = [l for l in p.text.splitlines() if l.strip()]
        for l in set(lines[:edge] + lines[-edge:]):
            counts[_line_key(l)] += 1
    thresh = BOILERPLATE_FRAC * len(pages)
    boiler = {k for k, c in counts.items() if c > thresh and k}
    out = []
    for p in pages:
        lines = [l for l in p.text.splitlines() if l.strip()]
        n = len(lines)
        kept = [l for i, l in enumerate(lines)
                if not ((i < edge or i >= n - edge) and _line_key(l) in boiler)]
        text = "\n".join(l.rstrip() for l in kept)
        text = re.sub(r"[ \t]+", " ", text)
        text = re.sub(r"\n{3,}", "\n\n", text).strip()
        out.append(Page(p.doc, p.page, text))
    return out, sorted(boiler)


def strip_cross_doc_blocks(pages: list[Page]) -> tuple[list[Page], int]:
    """Remove publisher front-matter *blocks*: >= BLOCK_MIN_RUN consecutive lines where
    every line appears in >= BLOCK_MIN_DOCS different documents AND exactly once per
    document (e.g. Red Hat's Legal Notice and 'Providing feedback' page).
    Repeated procedure steps (e.g. 'Run the playbook', which occur dozens of times
    inside one guide) fail the once-per-document test and are kept on purpose."""
    line_docs: dict[str, set[str]] = {}
    line_count: Counter[str] = Counter()
    for p in pages:
        for l in p.text.splitlines():
            if l.strip():
                line_docs.setdefault(l.strip(), set()).add(p.doc)
                line_count[l.strip()] += 1

    def is_boiler(l: str) -> bool:
        k = l.strip()
        n_docs = len(line_docs.get(k, ()))
        return n_docs >= BLOCK_MIN_DOCS and line_count[k] == n_docs

    removed = 0
    out = []
    for p in pages:
        lines = p.text.splitlines()
        flag = [is_boiler(l) for l in lines]
        drop = [False] * len(lines)
        i = 0
        while i < len(lines):
            j = i
            while j < len(lines) and flag[j]:
                j += 1
            if j - i >= BLOCK_MIN_RUN:
                drop[i:j] = [True] * (j - i)
                removed += j - i
            i = max(j, i + 1)
        out.append(Page(p.doc, p.page, "\n".join(l for l, d in zip(lines, drop) if not d).strip()))
    return out, removed


def toc_filter(pages: list[Page]) -> tuple[list[Page], list[Page]]:
    """Drop table-of-contents pages: dot-leader characters > TOC_DOT_FRAC of the page
    AND the page lies in the document's front matter (first 5% or first 15 pages).
    The position check protects body pages with dotted CLI output (e.g. targetcli)."""
    n_pages: Counter[str] = Counter(p.doc for p in pages)
    keep, drop = [], []
    for p in pages:
        dots = sum(len(x) for x in re.findall(r"(?:\. ?){5,}", p.text))
        front = p.page <= max(15, int(0.05 * n_pages[p.doc]))
        is_toc = front and dots / max(1, len(p.text)) > TOC_DOT_FRAC
        (drop if is_toc else keep).append(p)
    return keep, drop


# ---------------- filters ----------------
def length_filter(pages: list[Page]) -> tuple[list[Page], list[Page]]:
    keep = [p for p in pages if p.words >= MIN_PAGE_WORDS]
    drop = [p for p in pages if p.words < MIN_PAGE_WORDS]
    return keep, drop


def _norm_for_hash(t: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"\d+", "", t.lower())).strip()


def exact_dedup(pages: list[Page]) -> tuple[list[Page], list[Page]]:
    seen: set[str] = set()
    keep, drop = [], []
    for p in pages:
        h = hashlib.sha256(_norm_for_hash(p.text).encode()).hexdigest()
        (drop if h in seen else keep).append(p)
        seen.add(h)
    return keep, drop


def _minhash(text: str) -> MinHash:
    toks = re.findall(r"\w+", text.lower())
    m = MinHash(num_perm=NUM_PERM, seed=42)
    for i in range(max(1, len(toks) - SHINGLE + 1)):
        m.update(" ".join(toks[i:i + SHINGLE]).encode())
    return m


def near_dedup(pages: list[Page]) -> tuple[list[Page], list[tuple[Page, str]]]:
    """Keep the first occurrence; drop later pages whose estimated Jaccard >= threshold."""
    lsh = MinHashLSH(threshold=NEAR_DUP_JACCARD, num_perm=NUM_PERM)
    keep, drop = [], []
    for p in pages:
        key = f"{p.doc}#{p.page}"
        m = _minhash(p.text)
        hits = lsh.query(m)
        if hits:
            drop.append((p, hits[0]))
        else:
            lsh.insert(key, m)
            keep.append(p)
    return keep, drop


def language_filter(pages: list[Page]) -> tuple[list[Page], list[tuple[Page, str]]]:
    keep, drop = [], []
    for p in pages:
        try:
            langs = detect_langs(p.text)
            p_en = next((l.prob for l in langs if l.lang == "en"), 0.0)
            top = langs[0].lang
        except Exception:
            p_en, top = 0.0, "unknown"
        if p_en >= EN_MIN_PROB:
            keep.append(p)
        else:
            drop.append((p, f"{top} (P(en)={p_en:.2f})"))
    return keep, drop


def doc_length_filter(pages: list[Page]) -> tuple[list[Page], list[str]]:
    totals = Counter()
    for p in pages:
        totals[p.doc] += p.words
    small = {d for d, w in totals.items() if w < MIN_DOC_WORDS}
    return [p for p in pages if p.doc not in small], sorted(small)


# ---------------- stats ----------------
def stats(step: str, pages: list[Page]) -> dict:
    return {
        "step": step,
        "docs": len({p.doc for p in pages}),
        "pages": len(pages),
        "words": sum(p.words for p in pages),
        "chars": sum(len(p.text) for p in pages),
    }


def write_corpus(pages: list[Page], out_dir: Path) -> None:
    out_dir.mkdir(exist_ok=True)
    for f in out_dir.glob("*.txt"):
        f.unlink()
    by_doc: dict[str, list[Page]] = {}
    for p in pages:
        by_doc.setdefault(p.doc, []).append(p)
    for doc, ps in by_doc.items():
        body = "\n\n".join(f"=== Page {p.page} ===\n{p.text}" for p in ps)
        (out_dir / f"{doc}.txt").write_text(body + "\n", encoding="utf-8")


# ---------------- driver ----------------
def run(raw_dir: str = "raw_pdfs", out_dir: str = "domain_corpus",
        report_dir: str = "reports") -> pd.DataFrame:
    raw, out, rep = Path(raw_dir), Path(out_dir), Path(report_dir)
    rep.mkdir(exist_ok=True)
    pdfs = sorted(raw.glob("*.pdf"))
    log: dict = {"thresholds": {
        "MIN_PAGE_WORDS": MIN_PAGE_WORDS, "MIN_DOC_WORDS": MIN_DOC_WORDS,
        "NEAR_DUP_JACCARD": NEAR_DUP_JACCARD, "SHINGLE": SHINGLE, "NUM_PERM": NUM_PERM,
        "BOILERPLATE_FRAC": BOILERPLATE_FRAC, "EN_MIN_PROB": EN_MIN_PROB}}

    pages = [pg for f in pdfs for pg in extract_pages(f)]
    rows = [stats("0. raw extraction", pages)]

    by_doc: dict[str, list[Page]] = {}
    for p in pages:
        by_doc.setdefault(p.doc, []).append(p)
    cleaned, boiler_lines = [], {}
    for doc, ps in by_doc.items():
        c, b = strip_boilerplate(ps)
        cleaned += c
        boiler_lines[doc] = b
    pages = cleaned
    rows.append(stats("1. header/footer removal", pages))
    log["boilerplate_lines"] = boiler_lines

    pages, dropped = toc_filter(pages)
    rows.append(stats("2. table-of-contents filter", pages))
    log["toc_dropped"] = [f"{p.doc}#{p.page}" for p in dropped]

    pages, n_lines = strip_cross_doc_blocks(pages)
    rows.append(stats("3. cross-doc boilerplate blocks", pages))
    log["cross_doc_block_lines_removed"] = n_lines

    pages, dropped = length_filter(pages)
    rows.append(stats("4. page length filter (<50 words)", pages))
    log["length_dropped"] = [f"{p.doc}#{p.page} ({p.words}w)" for p in dropped]

    pages, dropped = exact_dedup(pages)
    rows.append(stats("5. exact dedup (SHA-256)", pages))
    log["exact_dup_dropped"] = [f"{p.doc}#{p.page}" for p in dropped]

    pages, dropped = near_dedup(pages)
    rows.append(stats("6. near-dup dedup (MinHash J>=0.85)", pages))
    log["near_dup_dropped"] = [f"{p.doc}#{p.page} ~ {k}" for p, k in dropped]

    pages, dropped = language_filter(pages)
    rows.append(stats("7. language filter (langdetect)", pages))
    log["lang_dropped"] = [f"{p.doc}#{p.page}: {why}" for p, why in dropped]

    pages, small_docs = doc_length_filter(pages)
    rows.append(stats("8. doc length filter (<2000 words)", pages))
    log["small_docs_dropped"] = small_docs

    write_corpus(pages, out)

    df = pd.DataFrame(rows)
    df["pages_removed"] = (-df["pages"].diff()).fillna(0).astype(int)
    df["words_removed"] = (-df["words"].diff()).fillna(0).astype(int)
    df.to_csv(rep / "corpus_stats.csv", index=False)

    per_doc = pd.DataFrame(
        [{"doc": d, "pages": sum(1 for p in pages if p.doc == d),
          "words": sum(p.words for p in pages if p.doc == d)}
         for d in sorted({p.doc for p in pages})])
    per_doc.to_csv(rep / "corpus_per_doc.csv", index=False)
    (rep / "cleaning_log.json").write_text(json.dumps(log, indent=1))
    return df


if __name__ == "__main__":
    pd.set_option("display.width", 160)
    df = run()
    print(df.to_string(index=False))
    print()
    print(pd.read_csv("reports/corpus_per_doc.csv").to_string(index=False))
