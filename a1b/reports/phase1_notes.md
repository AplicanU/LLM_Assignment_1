# Phase 1 — Domain corpus: results & inferences (Part A Step 1)

Regenerate with: `python scripts/download_pdfs.py && python scripts/corpus_pipeline.py`
Machine-readable outputs: `reports/sources.csv`, `reports/corpus_stats.csv`,
`reports/corpus_per_doc.csv`, `reports/cleaning_log.json` (every removed page with its reason).

## Sources (Variant 5 — IT Helpdesk & Incident Resolution)
| File | Pages | Role in the helpdesk domain |
|---|---|---|
| rhel9_configuring_basic_system_settings | 116 | Users, services (systemd), time, logs, sosreport for support tickets |
| rhel9_managing_storage_devices | 203 | Disks, partitions, LVM, iSCSI/NVMe, encryption |
| rhel9_configuring_and_managing_networking | 423 | NetworkManager/nmcli, bonding, VPN, DNS, firewalld |
| rhel9_security_hardening | 254 | Crypto policies, auditing, SELinux-adjacent hardening, LUKS |
| ubuntu_server_guide | 1221 | Ubuntu Server administration end to end |
| nist_sp800-61r2_incident_handling | 80 | Incident lifecycle (detect → contain → recover → lessons learned) |
| nist_sp800-40r4_patch_management | 28 | Patch/vulnerability management process |
| **Total** | **2,325** | 7 PDFs (requirement: ≥5 PDFs, ≥300 pages) |

ITIL 4 practice guides (axelos) are paid publications, so the ITSM/incident-process
side uses the public-domain NIST guides instead. The Intune docs no longer offer PDF export.
The ServiceNow documentation is web-based product documentation for the ServiceNow platform itself; its IT-operations process content (incident handling, patching) is covered vendor-neutrally by the two NIST guides.

The **2,200-page cleaned corpus** (requirement: ≥ 300 pages) is the source for the instruction dataset. The 161 pairs are drawn from a sample of **75 of those pages** (see B1), which is why the `page` field in `instruction_dataset.jsonl` has 75 distinct values.

## Cleaning pipeline and statistics
| Step | Docs | Pages | Words | Pages removed | Words removed |
|---|---|---|---|---|---|
| 0. Raw extraction (PyMuPDF, page by page) | 7 | 2,325 | 602,949 | – | – |
| 1. Running header/footer removal | 7 | 2,325 | 593,073 | 0 | 9,876 |
| 2. Table-of-contents filter | 7 | 2,299 | 570,577 | 26 | **22,496** |
| 3. Cross-document boilerplate blocks | 7 | 2,299 | 569,589 | 0 | 988 |
| 4. Page length filter (< 50 words) | 7 | 2,227 | 568,066 | **72** | 1,523 |
| 5. Exact dedup (SHA-256) | 7 | 2,212 | 564,703 | 15 | 3,363 |
| 6. Near-dup dedup (MinHash, J ≥ 0.85) | 7 | 2,203 | 562,717 | 9 | 1,986 |
| 7. Language filter (langdetect, P(en) ≥ 0.80) | 7 | 2,200 | 562,392 | 3 | 325 |
| 8. Doc length filter (< 2,000 words) | 7 | 2,200 | 562,392 | 0 | 0 |
| **Final** | **7** | **2,200** | **562,392** | 125 (5.4%) | 40,557 (6.7%) |

## Thresholds and justification
- **Header/footer:** a line in the top or bottom 5 lines of a page whose digit-normalised form appears on more than 30% of that document's pages. This catches page numbers ("# of #") and running titles without touching body text.
  - A first version (top/bottom 3 lines, > 50%) missed two cases, which were found while reading pages during dataset creation (B1). Red Hat alternates its running footer between the guide title on even pages and the chapter title on odd pages, so each appears on about 50% of pages and slipped under the cutoff. NIST SP 800-40's running header is 3 lines deep, which pushed its page number and URL line out of a 3-line window.
  - Every line the final rule removes is listed in `cleaning_log.json`. All of them are genuine running headers or footers.
- **TOC filter:** dot-leader characters make up more than 15% of the page AND the page is in the front matter (first 5% of pages or the first 15). The position check is needed because body pages with dotted CLI output (targetcli trees, keyboard-shortcut tables) also score above 10%.
- **Cross-document blocks:** 5 or more consecutive lines where every line appears in at least 3 documents *and exactly once per document*. This removes publisher front matter (Red Hat Legal Notice, "Providing feedback" page) but keeps repeated procedure steps. A first version without the once-per-document test removed 867 lines, including the closing steps of Ansible procedures, so that test was added.
- **Page length < 50 words:** below this a page is a title page, chapter divider, blank page or leftover figure caption. 50 words is about 3–4 sentences, the least a page needs to support a grounded Q&A pair.
- **Doc length < 2,000 words:** guards against a PDF that is almost all images or scanned. No document came close (the smallest is 9,437 words).
- **Exact dedup:** SHA-256 of the lower-cased page with digits and whitespace normalised, so pages that differ only in page or figure numbers still match.
- **Near-dup:** MinHash LSH with 128 permutations, word 5-gram shingles and a Jaccard threshold of 0.85, keeping the first occurrence.
  - The LUKS disk-encryption chapter that Security Hardening reprints from Managing Storage Devices (pages 135–148 vs 132–144) is removed by these two dedup steps together.
  - Once running footers are stripped, most of those reprinted pages become *exact* duplicates and are caught by SHA-256. The rest differ slightly and are caught by MinHash.
- **Language:** `langdetect` 1.0.9 with a fixed seed (it is non-deterministic otherwise).

## Inferences
- **Which step reduced the corpus most?** By *pages*, the **length filter** (72 pages: title pages, part dividers and the near-empty last pages of chapters). By *words*, the **TOC filter** (22.5k words, 3.7% of the corpus), because Red Hat guides open with 5–8 dense contents pages each. Both are structural PDF artefacts, not domain content, which is why removing them costs no useful information.
- **Dedup found little** (24 pages), which is expected: the guides cover different subsystems. The duplicates that did exist were real, since Red Hat reuses whole chapters across guides.
- **The language filter removed no actual foreign-language prose.** All sources are English by construction. Its 3 removals are pages that are almost entirely non-prose: a `/dev/disk/by-id` path table, Ubuntu installer TUI screenshots and `lstopo` hardware output, which langdetect misread as Danish, French and Catalan. These pages are useless for Q&A anyway, but this is a known langdetect limitation on code-heavy text and is reported here as a false positive rather than a real language detection.
- **Corpus balance:** the Ubuntu guide is 54% of the words. When creating the instruction dataset (B1), pairs are sampled per document, not per word, so the smaller NIST and RHEL guides stay represented.
