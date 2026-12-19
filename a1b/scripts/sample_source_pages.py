"""Phase 2 step 1 — choose source pages for instruction-pair generation.

Stratified, seeded sampling so every document is represented regardless of size
(the Ubuntu guide is 54% of corpus words; per-word sampling would drown the rest):
  * each document gets a fixed page quota (PAIRS_PER_DOC / 2 pairs per page)
  * a document's prose-rich pages are split into equal-width bins and one page is
    drawn per bin -> coverage from the start to the end of every guide
  * "prose-rich" = >= 180 words and >= 60% of lines look like sentences, so pages
    that are mostly YAML/CLI output are not chosen as sources

Output: data/source_pages.jsonl  ({doc, page, words, text})

The page *selection* is frozen once drawn, because instruction pairs cite these
pages. Re-running only refreshes each page's text from the current corpus (so
later cleaning fixes flow through); pass --resample to draw a new selection.
"""
from __future__ import annotations

import json
import random
import re
from pathlib import Path

SEED = 42
PAIRS_PER_DOC = {            # ~150 pairs total; 2 pairs per sampled page
    "ubuntu_server_guide": 34,
    "rhel9_configuring_and_managing_networking": 24,
    "rhel9_security_hardening": 20,
    "rhel9_managing_storage_devices": 20,
    "rhel9_configuring_basic_system_settings": 18,
    "nist_sp800-61r2_incident_handling": 20,
    "nist_sp800-40r4_patch_management": 14,
}
PAIRS_PER_PAGE = 2
MIN_WORDS = 180
MIN_PROSE_RATIO = 0.6

PAGE_RE = re.compile(r"=== Page (\d+) ===\n(.*?)(?=\n=== Page |\Z)", re.S)


def load_pages(corpus_dir: Path, doc: str) -> list[tuple[int, str]]:
    text = (corpus_dir / f"{doc}.txt").read_text(encoding="utf-8")
    return [(int(m.group(1)), m.group(2).strip()) for m in PAGE_RE.finditer(text)]


def prose_ratio(text: str) -> float:
    lines = [l for l in text.splitlines() if l.strip()]
    prose = [l for l in lines if len(l.split()) >= 6 and re.search(r"[A-Za-z]{3}", l)]
    return len(prose) / max(1, len(lines))


def refresh(corpus_dir: str, out: str) -> None:
    rows = [json.loads(l) for l in open(out, encoding="utf-8")]
    cache: dict[str, dict[int, str]] = {}
    for r in rows:
        if r["doc"] not in cache:
            cache[r["doc"]] = dict(load_pages(Path(corpus_dir), r["doc"]))
        if r["page"] not in cache[r["doc"]]:
            raise SystemExit(f"{r['doc']}#{r['page']} no longer in corpus; use --resample")
        r["text"] = cache[r["doc"]][r["page"]]
        r["words"] = len(r["text"].split())
    with open(out, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"refreshed text of {len(rows)} frozen pages in {out}")


def main(corpus_dir: str = "domain_corpus", out: str = "data/source_pages.jsonl") -> None:
    rng = random.Random(SEED)
    rows = []
    for doc, n_pairs in PAIRS_PER_DOC.items():
        pages = [(p, t) for p, t in load_pages(Path(corpus_dir), doc)
                 if len(t.split()) >= MIN_WORDS and prose_ratio(t) >= MIN_PROSE_RATIO]
        k = -(-n_pairs // PAIRS_PER_PAGE)
        bins = [pages[i * len(pages) // k:(i + 1) * len(pages) // k] for i in range(k)]
        for b in bins:
            p, t = rng.choice(b)
            rows.append({"doc": doc, "page": p, "words": len(t.split()), "text": t})
        print(f"{doc:45s} eligible={len(pages):4d} sampled={k}")
    Path(out).parent.mkdir(exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"{len(rows)} pages -> {out}")


if __name__ == "__main__":
    import sys
    if Path("data/source_pages.jsonl").exists() and "--resample" not in sys.argv:
        refresh("domain_corpus", "data/source_pages.jsonl")
    else:
        main()
