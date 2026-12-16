# Assignment 1B — Work Plan (Variant 5: IT Helpdesk & Incident Resolution Bot)

## 0. Key decisions

| Decision | Choice | Why |
|---|---|---|
| Domain | **V5 IT Helpdesk**: RHEL / Ubuntu Server admin guides, ITIL 4 overview, Intune/Endpoint docs | Large, free, clean English PDFs, so 300+ pages is easy. Procedural Q&A suits instruction tuning well. The data gets reused in 2A/2B/2C. |
| Model family | **Qwen2.5-Instruct** (not gated, one tokenizer for every size) | The draft and target share a tokenizer, which speculative decoding needs. No HF token approval required. |
| Target model | `MODEL_ID` set by detected VRAM: **T4 → Qwen2.5-1.5B-Instruct**, **≥22 GB (A100/L40S/L4) → Qwen2.5-7B-Instruct** | 7B in bf16 needs about 15.2 GB, which doesn't fit on a T4 |
| Draft model | **Qwen2.5-0.5B-Instruct** | Smaller than the target and uses the same tokenizer. Target and draft fit in VRAM together. |
| Adapter | **Adapter B (r=16, α=32, q_proj/v_proj)** | We only have about 150 pairs. Adapter C risks overfitting, and Adapter A may underfit procedural answers. |
| GPU rate | Set from `torch.cuda.get_device_name()`: T4 ₹3.50/hr, A100 ₹12/hr | Cost formula in Part C3 |
| Dataset generation | Claude writes the pairs locally from the cleaned corpus. The exact prompt template goes in the notebook. | Requirement B1 |

**One notebook, two runs.** Every cell reads from a single `CONFIG` cell (MODEL_ID, DRAFT_ID, RATE, SEED=42). The T4 run is a dry run to prove the structure works. The university-GPU run is the one we submit. Don't mix outputs from the two runs, because Part A2, B3 and C all have to use the same base model.

## 1. Repo layout

```
LLM_Assignment_1/
├── raw_pdfs/                     # downloaded source PDFs (not submitted)
├── domain_corpus/*.txt           # DELIVERABLE 4: cleaned, one .txt per PDF, page markers kept
├── instruction_dataset.jsonl     # DELIVERABLE 3: instruction, response (+ source, page, qtype)
├── data/train.jsonl, eval.jsonl  # 80/20 split, seed 42
├── scripts/download_pdfs.py      # fetch sources
├── scripts/corpus_pipeline.py    # Part A Step 1 cleaning (imported by the notebook)
├── scripts/validate_dataset.py   # quality gates (see Phase 2)
├── reports/                      # sources.csv, corpus_stats.csv, cleaning_log.json, phase1_notes.md
├── Assignment_1B.ipynb           # DELIVERABLE 1
└── Assignment_1B.html            # DELIVERABLE 2 (jupyter nbconvert --to html)
```

## Phase 1 — Corpus (Part A Step 1, 1 mark). Runs locally on CPU. ✅ DONE

1. ✅ **DONE: 7 PDFs, 2,325 raw pages → 2,200 clean pages / 562k words.** The sources are 4 RHEL 9 guides, the Ubuntu Server guide, NIST SP 800-61r2 (incident handling) and NIST SP 800-40r4 (patch management). ITIL is paywalled, so NIST replaced it. Results and inferences are in `reports/phase1_notes.md`.
2. **Extract page by page** with `pypdf` / `pymupdf`. Write one `.txt` per document with `=== Page N ===` markers.
3. **Cleaning, logging stats before and after every step** (#PDFs, #pages, #words, #chars):
   - Normalise: strip headers and footers that repeat on more than 50% of pages, fix hyphenation, collapse whitespace.
   - **Length filter:** drop pages under 50 words (TOC, legal notice and blank pages) and documents under 2,000 words. Justification: a page that short has no Q&A-worthy content.
   - **Dedup:** exact SHA-256 on normalised pages, then near-duplicate detection with MinHash LSH (`datasketch`, 5-word shingles, Jaccard ≥ 0.85). Repeated legal notices and "Providing feedback" pages are shared across RHEL docs.
   - **Language filter:** `langdetect` (seeded) per page, keep `en`, and report the count removed.
4. A stats table plus an inference cell naming the step that removed the most. We expect the length filter (TOC/index pages) or dedup (Red Hat boilerplate) to win. Assert that cleaned pages ≥ 300.

## Phase 2 — Instruction dataset (Part B1, 2 marks). Runs locally. ✅ DONE (161 pairs → 129 train / 32 eval; see `reports/phase2_notes.md`)

1. **Size:** about **150 pairs**. The minimum is 40–50, and this count is still cheap for QLoRA on any GPU. Justify it with the measured average token count per example from the Qwen tokenizer.
2. **Generation:** Claude reads sampled cleaned chunks from **every** source document and writes grounded pairs. Every pair gets `source_doc`, `page` and `qtype` metadata. Exact prompt template:
   > "Read the text below and generate N instruction-response pairs in JSON format based ONLY on this text. Each entry must have instruction and response keys. Each response must be a concise 1–3 sentence answer in your own words. Do not copy text verbatim. Mix factual, procedural and comparative questions and vary the phrasing."
3. **Mix of question types:** about 40% procedural ("How do I…", plus symptom-style tickets such as "User reports X…"), 35% factual, 25% comparative ("X vs Y", "When should I use…"). Vary the openers.
4. **`validate_dataset.py` gates (also re-run in the notebook):**
   - Response length ≥ 30 words, and ≤ 3 sentences give or take.
   - **Template check:** cluster instructions by their first 3 tokens or a regex pattern, and flag any template above 20%.
   - **Verbatim check:** longest common substring with the source page under about 12 words, or ROUGE-L under a threshold.
   - Exact and near-duplicate instructions removed.
   - Coverage table of qtype × source doc. Every doc must appear.
   - **Spot-check 15 random pairs** (seed 42), printed with a manual verdict column.
5. **80/20 split with seed 42.** Report the counts (e.g. 120 / 30). Show 5 sample pairs in the notebook.

## Phase 3 — Notebook on GPU ✅ BUILT (`scripts/build_notebook.py` → `Assignment_1B.ipynb`; every code cell smoke-tested on CPU with Qwen2.5-0.5B; run steps in `RUN_ON_GPU.md`)

**Part A Step 2: Baseline (1 mark)**
- Load the target in bf16 and print total params, `num_hidden_layers`, `hidden_size`, `vocab_size`.
- Use 3 fixed V5 prompts, e.g. (1) disk at 98% on RHEL, find large directories; (2) ITIL incident vs problem management; (3) unlocking an account / Intune device-compliance failure.
- **Gotcha:** Qwen's chat template injects a default system prompt when none is given. To meet the "no system prompt" requirement, build the prompt manually (`<|im_start|>user…<|im_end|><|im_start|>assistant`) and state this in the notebook.
- Greedy decoding with a fixed `max_new_tokens`. Save the outputs to `baseline_outputs.csv`.

**Part B2: QLoRA (2 marks)**
- `BitsAndBytesConfig` (nf4, double quant, bf16 compute), `prepare_model_for_kbit_training`, LoRA r=16/α=32/dropout 0.05 on q_proj and v_proj.
- TRL `SFTTrainer` with the chat template and completion-only loss. Settings: max_seq_len 256 (longest example ≈125 tokens plus the template), lr 2e-4, cosine schedule, warmup 0.03, 3–5 epochs, per-device batch 4 × grad accum 4, `paged_adamw_8bit`, gradient checkpointing, eval every epoch.
- Report the hyperparameter table, trainable parameter %, train/eval loss curve, training time and peak VRAM. Save the adapter.

**Part B3: Comparison (1 mark)**
- Same 3 prompts and same decoding settings. Build a side-by-side DataFrame of baseline vs adapter.
- Write up correctness, terminology, completeness and hallucinations, and check them against the source pages.

**Part C1: Decoding (3 marks).** Base model, the 3 prompts, `max_new_tokens=150`, seeded:
- Greedy; Beam (num_beams=4); Top-K (k=50); Top-P (p=0.9); Temperature 0.3 / 0.7 / 1.2.
- Record text, tokens generated, time and tok/s. Fill the 3×7 table.
- **100-word analysis.** The expected pick for IT runbooks is greedy or low temperature, citing concrete rows from the table.

**Part C2: Speculative decoding (2 marks)**
- `generate(..., assistant_model=draft)` on the same prompts and best strategy, with warm-up runs and averages over 3 repeats.
- Report tok/s, latency and speedup vs. the plain target. Check that greedy output is identical, which proves lossless decoding, and report the acceptance rate if available.
- **Risk:** Qwen2.5-7B (embedding vocab 152064) and 0.5B (151936) have different padded vocab sizes. Verify on the first A100 run. Fallback: pass `tokenizer=` and `assistant_tokenizer=` (universal assisted decoding).

**Part C3: 4-bit and cost (3 marks).** 10 domain prompts, best strategy:
- Measure bf16, NF4 (the exact config given in the spec) and NF4 + speculative decoding. Use `torch.cuda.reset_peak_memory_stats()` and `max_memory_allocated`.
- Cost per 1M tokens = (1e6 / tok_s) / 3600 × rate. Fill the table.
- Write the 2–3 sentence recommendation. Note that NF4 often lowers VRAM but *also* throughput at batch size 1, so it can cost more per token.

**Optional:** adapter + NF4 + speculative decoding, the realistic production configuration.

## Phase 4 — Write-up and submission
- Add a markdown "Inference" cell after every result, since the rubric says detailed inferences are mandatory. Include final prompts, hyperparameters and benchmark settings.
- Restart and run all on the university GPU, then export HTML with outputs.
- Check: notebook, HTML, `instruction_dataset.jsonl`, `domain_corpus/*.txt`.

## Order of execution
1. Phase 1 locally: download, clean, `domain_corpus/` (Claude)
2. Phase 2 locally: write the pairs, validate, split (Claude, with a spot-check review by you)
3. Build the notebook skeleton (Claude) and run it on a Colab T4 (you), then fix issues
4. Final run on the university GPU (you), then fill in the inferences from the real numbers (Claude)
5. Export and submit
