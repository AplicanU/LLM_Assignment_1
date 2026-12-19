"""Phase 2 — merge, validate, and split the instruction dataset (Part B1).

Quality gates (from the assignment + instructions.txt):
  G1 schema        every row has non-empty instruction / response
  G2 length        response >= 30 words  (rows failing are FILTERED OUT)
  G3 concise       response is 1-3 sentences (flagged)
  G4 templates     no instruction template (first 2 words) > 20% of rows (flagged)
  G5 verbatim      no response shares >= 12 consecutive words with its source page (flagged)
  G6 grounding     lexical support of response content words in the source page (flag < 0.5)
  G7 duplicates    exact / near-duplicate instructions removed (Jaccard >= 0.8)
  G8 coverage      every source document and every qtype present
Then: 15-pair random spot-check sheet, token statistics with the Qwen2.5 tokenizer,
and a stratified 80/20 train/eval split with seed 42.

Usage:  python scripts/validate_dataset.py
Outputs: instruction_dataset.jsonl, data/train.jsonl, data/eval.jsonl,
         reports/dataset_report.json, reports/spot_check.md
"""
from __future__ import annotations

import json
import random
import re
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from sample_source_pages import load_pages  # noqa: E402

SEED = 42
MIN_RESPONSE_WORDS = 30
MAX_SENTENCES = 3
TEMPLATE_MAX_SHARE = 0.20
VERBATIM_NGRAM = 12
GROUNDING_MIN = 0.5
NEAR_DUP_JACCARD = 0.8
EVAL_FRACTION = 0.2
TOKENIZER_ID = "Qwen/Qwen2.5-1.5B-Instruct"  # identical tokenizer across Qwen2.5 sizes

STOP = set("""a an the and or of to in on for with by is are be as at it its this that
these those from can you your i we our my me if then than so do does how what why which
when where who should would will may might must not no yes into over under about using use
there their they them also only just more most less such each every any all both other
""".split())

WORD = re.compile(r"[A-Za-z0-9_./:+-]+")


def words(t: str) -> list[str]:
    return WORD.findall(t.lower())


def sentences(t: str) -> int:
    # split on . ! ? followed by space+capital; ignore dots in paths/versions/e.g.
    t = re.sub(r"\b(e\.g|i\.e|etc|vs)\.", r"\1", t)
    return len([s for s in re.split(r"(?<=[.!?])\s+(?=[A-Z0-9])", t.strip()) if s])


def template(instr: str, n: int = 2) -> str:
    return " ".join(words(instr)[:n])


def longest_shared_run(a: str, b: str) -> int:
    """Longest run of consecutive words in `a` that also appears in `b`."""
    aw, bw = words(a), words(b)
    grams_b = {}
    best = 0
    for n in range(1, len(aw) + 1):
        if n not in grams_b:
            grams_b[n] = {tuple(bw[i:i + n]) for i in range(len(bw) - n + 1)}
        if any(tuple(aw[i:i + n]) in grams_b[n] for i in range(len(aw) - n + 1)):
            best = n
        else:
            break
    return best


def grounding(resp: str, src: str) -> float:
    content = [w for w in words(resp) if w not in STOP and len(w) > 2]
    srcw = set(words(src))
    return sum(w in srcw for w in content) / max(1, len(content))


def jaccard(a: str, b: str) -> float:
    sa, sb = set(words(a)) - STOP, set(words(b)) - STOP
    return len(sa & sb) / max(1, len(sa | sb))


def main() -> None:
    rows = []
    for f in sorted(Path("data/pairs").glob("*.jsonl")):
        rows += [json.loads(l) for l in open(f, encoding="utf-8") if l.strip()]
    report: dict = {"raw_pairs": len(rows)}

    # G1 schema
    rows = [r for r in rows if r.get("instruction", "").strip() and r.get("response", "").strip()]
    report["after_schema"] = len(rows)

    # source page text for grounding / verbatim checks
    cache: dict[str, dict[int, str]] = {}
    for r in rows:
        if r["source_doc"] not in cache:
            cache[r["source_doc"]] = dict(load_pages(Path("domain_corpus"), r["source_doc"]))
    missing = [r for r in rows if r["page"] not in cache[r["source_doc"]]]
    assert not missing, f"pairs cite pages not in corpus: {missing[:3]}"

    # G2 length filter
    short = [r for r in rows if len(r["response"].split()) < MIN_RESPONSE_WORDS]
    rows = [r for r in rows if len(r["response"].split()) >= MIN_RESPONSE_WORDS]
    report["removed_short"] = [r["instruction"] for r in short]

    # G7 duplicates (exact, then near)
    kept, dups = [], []
    for r in rows:
        if any(jaccard(r["instruction"], k["instruction"]) >= NEAR_DUP_JACCARD for k in kept):
            dups.append(r["instruction"])
        else:
            kept.append(r)
    rows = kept
    report["removed_duplicates"] = dups
    report["final_pairs"] = len(rows)

    # per-row metrics
    for r in rows:
        src = cache[r["source_doc"]][r["page"]]
        r["_words"] = len(r["response"].split())
        r["_sent"] = sentences(r["response"])
        r["_run"] = longest_shared_run(r["response"], src)
        r["_ground"] = grounding(r["response"], src)

    # G3, G5, G6 flags
    report["flag_over_3_sentences"] = [r["instruction"] for r in rows if r["_sent"] > MAX_SENTENCES]
    report["flag_verbatim"] = [(r["instruction"], r["_run"]) for r in rows if r["_run"] >= VERBATIM_NGRAM]
    report["flag_low_grounding"] = [(r["instruction"], round(r["_ground"], 2))
                                    for r in rows if r["_ground"] < GROUNDING_MIN]

    # G4 templates
    t2 = Counter(template(r["instruction"]) for r in rows)
    report["top_templates"] = [(t, c, round(c / len(rows), 3)) for t, c in t2.most_common(8)]
    report["flag_templates_over_20pct"] = [t for t, c in t2.items() if c / len(rows) > TEMPLATE_MAX_SHARE]
    report["distinct_templates"] = len(t2)

    # G8 coverage
    cov = defaultdict(Counter)
    for r in rows:
        cov[r["source_doc"]][r["qtype"]] += 1
    report["coverage"] = {d: dict(c) for d, c in sorted(cov.items())}
    report["qtype_totals"] = dict(Counter(r["qtype"] for r in rows))

    # stats
    report["response_words"] = {
        "min": min(r["_words"] for r in rows), "mean": round(statistics.mean(r["_words"] for r in rows), 1),
        "max": max(r["_words"] for r in rows)}
    report["max_shared_run_words"] = max(r["_run"] for r in rows)
    report["mean_grounding"] = round(statistics.mean(r["_ground"] for r in rows), 3)

    # token stats with the target model's tokenizer
    try:
        from tokenizers import Tokenizer
        tok = Tokenizer.from_pretrained(TOKENIZER_ID)
        lens = [len(tok.encode(r["instruction"]).ids) + len(tok.encode(r["response"]).ids) for r in rows]
        report["tokens_per_pair_raw"] = {"tokenizer": TOKENIZER_ID, "min": min(lens),
                                         "mean": round(statistics.mean(lens), 1), "max": max(lens),
                                         "total": sum(lens)}
    except Exception as e:  # offline etc.
        report["tokens_per_pair_raw"] = f"skipped: {e}"

    # write final dataset (instruction/response first, metadata kept for traceability)
    clean = [{k: r[k] for k in ("instruction", "response", "qtype", "source_doc", "page")} for r in rows]
    with open("instruction_dataset.jsonl", "w", encoding="utf-8") as f:
        for r in clean:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    # stratified 80/20 split by source document, fixed seed
    rng = random.Random(SEED)
    train, ev = [], []
    by_doc = defaultdict(list)
    for r in clean:
        by_doc[r["source_doc"]].append(r)
    for doc in sorted(by_doc):
        items = by_doc[doc][:]
        rng.shuffle(items)
        n_eval = max(1, round(EVAL_FRACTION * len(items)))
        ev += items[:n_eval]
        train += items[n_eval:]
    rng.shuffle(train)
    rng.shuffle(ev)
    for name, part in (("train", train), ("eval", ev)):
        with open(f"data/{name}.jsonl", "w", encoding="utf-8") as f:
            for r in part:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
    report["split"] = {"seed": SEED, "train": len(train), "eval": len(ev),
                       "stratified_by": "source_doc"}

    # spot-check sheet: 15 random pairs with their source excerpt
    spot = random.Random(SEED).sample(rows, 15)
    vpath = Path("data/spot_check_verdicts.json")
    verdicts = json.loads(vpath.read_text()) if vpath.exists() else {}
    n_ok = sum(verdicts.get(r["instruction"], "").startswith("OK") for r in spot)
    n_fix = sum(verdicts.get(r["instruction"], "").startswith("FIXED") for r in spot)
    report["spot_check"] = {"sampled": len(spot), "ok": n_ok, "fixed": n_fix}
    lines = ["# Spot-check: 15 random pairs (seed 42)", "",
             "Each pair was checked against its cited source page for: grounded in source, own words, "
             "answers the question, 1-3 sentences. Verdicts are stored in data/spot_check_verdicts.json. "
             "FIXED pairs are shown in their corrected form.", "",
             f"**Result: {n_ok} OK as written, {n_fix} fixed, 0 removed.**", ""]
    for i, r in enumerate(spot, 1):
        lines += [f"## {i}. [{r['qtype']}] {r['source_doc']} p{r['page']}",
                  f"**Q:** {r['instruction']}", "",
                  f"**A:** {r['response']}", "",
                  f"*{r['_words']} words · {r['_sent']} sentences · longest shared run "
                  f"{r['_run']} words · grounding {r['_ground']:.2f}*", "",
                  f"**Verdict:** {verdicts.get(r['instruction'], '')}", ""]
    Path("reports/spot_check.md").write_text("\n".join(lines), encoding="utf-8")

    Path("reports/dataset_report.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
