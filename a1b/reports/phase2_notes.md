# Phase 2 — Instruction dataset: method, results & inferences (Part B1)

Regenerate with:
`python scripts/sample_source_pages.py && python scripts/validate_dataset.py`
Outputs: `instruction_dataset.jsonl` (161 pairs), `data/train.jsonl` (129), `data/eval.jsonl` (32),
`reports/dataset_report.json`, `reports/spot_check.md`.

## 1. Source: only the cleaned corpus
- **Page selection** (`scripts/sample_source_pages.py`, seed 42). Each document gets a fixed pair quota, and its prose-rich pages are split into equal-width bins with one page drawn per bin. That gives **75 source pages** spread from the start to the end of every guide. "Prose-rich" means ≥ 180 words with ≥ 60% sentence-like lines, so pages that are mostly YAML or CLI output are skipped.
  - Sampling is per document, not per word. The Ubuntu guide is 54% of the corpus words, and per-word sampling would have drowned the NIST and RHEL guides.
  - The selection is **frozen** once drawn, because every pair cites its page. Re-running only refreshes the page text, so later cleaning fixes still flow through.
- Every pair stores `source_doc` and `page`. The validator checks that the cited page exists in `domain_corpus/` and measures grounding against that page.

## 2. Generation method: synthetic, LLM-written (Claude), one source page at a time
**Generator:** the pairs were written by **Claude** (Anthropic's LLM), one source page at a time, using the prompt below. Every pair was then checked by the automated gates and a manual spot-check.

**Exact prompt template** (applied to each source page):

```
Read the text below and generate 2 instruction-response pairs in JSON format based ONLY on
this text. Each entry must have instruction and response keys.
Each response must be a concise 1–3 sentence answer in your own words. Do not copy text verbatim.
Do not add any fact that is not stated in the text.
Mix question types across the dataset: factual (what/which/why), procedural (how do I…, or a
user-reported symptom asking for a fix), and comparative (X vs Y, when to use which).
Vary the instruction phrasing — do not start every question the same way — and write the
instruction the way a helpdesk user or junior admin would actually ask it.

Source document: {source_doc}   Page: {page}
---
{page_text}
---
```

The template asks for 2 pairs per page, but the final counts differ because pairs were added, removed or rewritten during review: of the 75 pages, 8 have 1 pair, 49 have 2, 17 have 3 and 1 has 4, giving 161 pairs.

## 3. Quality gates (`scripts/validate_dataset.py`)

| Gate | Rule | Result |
|---|---|---|
| G1 Schema | non-empty `instruction` and `response` | 161 / 161 pass |
| G2 Length filter | response ≥ 30 words, otherwise removed | **caught 2 pairs on the first run** (28 words each). Both were expanded with content from their source page and now pass. Final: 0 removed. |
| G3 Concise | 1–3 sentences | 0 over 3 sentences |
| G4 Template share | no instruction template (first 2 words) > 20% | most common: "how do" 12.4%, "how can" 7.5%, "what is" 7.5%. **96 distinct templates.** |
| G5 Verbatim | no run of ≥ 12 consecutive words shared with the source page | **caught 4 pairs on the first run** (12–14-word runs). They were rewritten, and the longest shared run is now 11 words. |
| G6 Grounding | lexical support of response content words in the source page; < 0.5 flagged for manual review | mean 0.64. 15 flagged pairs were all checked by hand against their pages and are supported. They score low because of paraphrasing. One rewrite had added an inference not in the source, and it was removed. |
| G7 Duplicates | instruction Jaccard ≥ 0.8 | 0 duplicates |
| G8 Coverage | every doc × every qtype | all 7 docs have all 3 question types (table below) |

### Coverage (pairs)
| Source document | factual | procedural | comparative | total |
|---|---|---|---|---|
| nist_sp800-40r4_patch_management | 9 | 2 | 4 | 15 |
| nist_sp800-61r2_incident_handling | 11 | 6 | 4 | 21 |
| rhel9_configuring_and_managing_networking | 9 | 13 | 3 | 25 |
| rhel9_configuring_basic_system_settings | 8 | 8 | 4 | 20 |
| rhel9_managing_storage_devices | 7 | 7 | 6 | 20 |
| rhel9_security_hardening | 8 | 11 | 3 | 22 |
| ubuntu_server_guide | 17 | 12 | 9 | 38 |
| **Total** | **69 (43%)** | **59 (37%)** | **33 (20%)** | **161** |

The procedural share includes about 15 symptom-style "ticket" questions (e.g. "A user gets 'user NOT in sudoers'…", "swapoff keeps failing…", "DNSSEC fails with 'RRSIG validity period has not begun'…"). These match the V5 helpdesk use case.

## 4. Size justification (Qwen2.5 tokenizer, the same one used for training)
- Response length: 32–70 words, mean 46.0.
- Tokens per pair (instruction + response, before the chat template): min 51, **mean 76.4**, max 125. That is 12.3k tokens in total. The chat-template wrapper adds about 20–30 tokens per example, so **max_seq_length = 256 covers every example with headroom**. 512 is unnecessary and would only waste padding/compute.
- Why about 160 pairs:
  - The guideline asks for at least 40–50 *quality* pairs. 161 is about 3× that while keeping every pair hand-reviewable.
  - At about 85 tokens per example, 4 epochs over 129 training examples is roughly 44k training tokens. That's seconds to minutes per epoch on a T4 for 1.5B, and similar on an A100 for 7B, so the dataset size is not the bottleneck.
  - QLoRA with Adapter B (r=16, q_proj/v_proj) is intended to teach *format and domain style* (concise, grounded, procedure-first answers), not to memorise 560k words of corpus. A few hundred high-quality examples is the regime where LoRA is known to work well. A much larger, noisier synthetic set mostly adds repetitive templates.
- **Split:** 80/20 stratified by `source_doc`, seed 42, giving **129 train / 32 eval**. Every document appears in the eval set.

## 5. Five sample pairs
1. **[procedural, ticket-style — rhel9_configuring_basic_system_settings p58]**
   *Q:* A user gets 'user NOT in sudoers' when running an admin command. What does that mean and where is it fixed?
   *A:* The system logs that message to the journal whenever someone uses sudo for a command they are not authorized to run. Authorizations are defined in /etc/sudoers and in drop-in files under /etc/sudoers.d/, where an administrator can add a rule for that user or for one of their groups.
2. **[procedural — rhel9_configuring_and_managing_networking p65]**
   *Q:* How do I create an active-backup bond using the RHEL web console?
   *A:* On the Networking tab click Add bond, name it, select the member interfaces, choose Active backup and pick the preferred Primary device, set link monitoring, and click Apply. The bond uses DHCP by default, so edit its IPv4 settings and choose Manual if you need a static address, gateway and DNS servers.
3. **[factual — rhel9_managing_storage_devices p17]**
   *Q:* What are persistent naming attributes in RHEL 9 storage, and why do they matter?
   *A:* Persistent naming attributes are identifiers that keep storage device names consistent across reboots, hardware changes and reconfiguration. They let administrators reliably reference both file systems and block devices even when disks are added, removed or rearranged in the system.
4. **[comparative — ubuntu_server_guide p467]**
   *Q:* Is unattended-upgrades enough to keep a large Ubuntu fleet patched, or do I need something like Landscape?
   *A:* unattended-upgrades reliably installs updates on individual machines and even sends reports, but it is not designed to replace fleet management. Large estates need tools such as Landscape for compliance reporting, per-system maintenance windows, and canary rollouts that gradually widen the set of updated machines.
5. **[procedural — nist_sp800-40r4_patch_management p21]**
   *Q:* How can we roll out routine patches across the company while limiting disruption?
   *A:* Use a phased deployment in which a small set of canary assets gets the patch first, revealing problems and likely impact before the rollout expands. For large user-facing rollouts, run several rounds, such as a few days with system administrators followed by a few weeks with early adopters who report issues.

## 6. Inferences
- **The automated gates caught real problems, and that is the evidence they work.** The length filter caught 2 under-length answers and the verbatim check caught 4 near-copies. Both kinds were fixed at the source rather than silently dropped. Grounding review caught 1 inference that wasn't in the source.
- **Lexical grounding is a review trigger, not a verdict.** Paraphrasing "in your own words" deliberately *lowers* word overlap. The lowest scores came from the NIST guides, whose abstract policy language ("functional impact", "recoverability") gets restated in plainer helpdesk wording. Manual review of every flagged pair is the real check.
- **Templates are diverse.** 96 distinct openings, with the most common ("how do") at 12.4%, so the model sees varied phrasings rather than 2–3 cycling templates. Openings are counted by their first **two** words because the first word alone mostly encodes the question type rather than a template: by first word, "how" is 24.2% and "what" 21.1%, which simply reflects the mix of procedural and factual questions. The two-word opening ("how do" vs "how can" vs "how does") is what separates a repeated template from a different phrasing.
- **Known imbalance:** NIST SP 800-40 is a policy document with few concrete procedures, so it has only 2 procedural pairs. Forcing more would mean inventing steps that are not in the text, which would break the grounding rule.
- **Manual spot-check (15 random pairs, seed 42, `reports/spot_check.md`): 12 OK as written, 3 fixed, 0 removed.** Each pair was read against its cited page. All 3 fixes were the same kind of failure: a small embellishment added on top of a correct core answer. One added 'problem solving' to a NIST skills list, one misstated *why* synchronized clocks help evidence, and one gave a VRF justification that is not on the cited page. None was a wrong core fact. This is the failure mode to expect from LLM-written pairs, and it is invisible to lexical metrics: all three scored ≥ 0.57 grounding and had no verbatim flag. That is why a human or manual read is required on top of the automated gates. Verdicts are stored in `data/spot_check_verdicts.json`.
