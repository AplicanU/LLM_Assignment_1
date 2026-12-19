"""Build Assignment_1B.ipynb from the project scripts + the cell sources below.

The corpus pipeline and dataset validator are embedded verbatim from scripts/ so the
notebook is self-contained and the code graders see is exactly the code that ran.

Usage:  python scripts/build_notebook.py   ->  Assignment_1B.ipynb
"""
from __future__ import annotations

import re
from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parent.parent
cells: list = []


def md(s: str) -> None:
    cells.append(nbf.v4.new_markdown_cell(s.strip("\n")))


def code(s: str) -> None:
    cells.append(nbf.v4.new_code_cell(s.strip("\n")))


def script_body(name: str) -> str:
    """Script source without its module docstring and __main__ block."""
    src = (ROOT / "scripts" / name).read_text()
    src = re.sub(r'^""".*?"""\n', "", src, count=1, flags=re.S)
    src = src.split('\nif __name__ == "__main__":')[0]
    return src.replace("from __future__ import annotations\n", "").strip()


def notes_section(name: str, header: str) -> str:
    """Return one '## header' section of a reports/*.md file (without the heading)."""
    txt = (ROOT / "reports" / name).read_text()
    m = re.search(rf"^## {re.escape(header)}\n(.*?)(?=^## |\Z)", txt, flags=re.S | re.M)
    assert m, f"section {header!r} not in {name}"
    return m.group(1).strip()


# =====================================================================================
md(r"""
# Assignment 1B — Domain LLM Adaptation & Production Optimization
## Variant 5 — IT Helpdesk & Incident Resolution Bot

### Team Members
| Name | BITS ID |
|------|------|
| Ashutosh Joshi | 2025aa05402 |
| Vishal Kumar Pandey  | 2025aa05774 |
| Ashish Upadhyay | 2025AA05001 |
| Anugrah Kumar | 2025AA05470 |

**Pipeline:** domain PDFs → cleaned corpus → instruction dataset → QLoRA fine-tuning → decoding strategies → speculative decoding → 4-bit quantization → cost per 1M tokens.

| Part | What |
|---|---|
| A1 | Domain corpus collection and cleaning (7 PDFs, 2,325 pages) |
| A2 | Baseline model output (bf16, 3 prompts, no system prompt) |
| B1 | Instruction dataset (161 grounded pairs, 80/20 split) |
| B2 | QLoRA fine-tuning, Adapter B (r=16, α=32, q_proj/v_proj) |
| B3 | Baseline vs adapter comparison |
| C1 | Decoding strategies (greedy, beam, top-k, top-p, 3 temperatures) |
| C2 | Speculative decoding (draft Qwen2.5-0.5B-Instruct) |
| C3 | 4-bit NF4 quantization and production cost |

**Model family: Qwen2.5-Instruct.** One tokenizer is shared by every size, which speculative decoding needs, and the models are not gated. The target model is chosen from the available VRAM in the config cell: **Qwen2.5-7B-Instruct** on an A100/L40S-class GPU, **Qwen2.5-1.5B-Instruct** on a T4. The same base model and tokenizer are used in every part.

Every random step uses `SEED = 42`.

**Hardware.** The college GPU lab (Prayogshala) was unavailable: the notebook server could not be scheduled because no GPU node was free (screenshot below). The notebook was therefore run on a Google Colab T4 (16 GB), and the config cell chose Qwen2.5-1.5B-Instruct for that GPU. Every part (A2, B, C) uses this same model.

![Prayogshala notebook unschedulable: insufficient nvidia.com/gpu](attachment:prayogshala.jpeg)

**Supporting files.** Besides `instruction_dataset.jsonl` and `domain_corpus/`, re-running the notebook needs the `scripts/`, `data/` and `reports/` folders (for example `data/eval.jsonl`, `data/pairs/` and the saved corpus statistics). They are provided in `Assignment_1B_supporting_files.zip`; unzip it next to the notebook. `outputs/` is created by the run.
""")

# ---------------------------------------------------------------- setup
md("## 0. Setup")
code(r"""
print("install cell v2 (separate installs)")
import subprocess, sys
def pip(*args):
    return subprocess.run([sys.executable, "-m", "pip", "install", "-q", *args]).returncode == 0

assert pip("transformers>=4.46", "peft>=0.13", "bitsandbytes>=0.44", "accelerate>=0.34",
           "tokenizers", "pandas", "matplotlib"), "model-stack install failed (see pip output above)"
for spec in ["datasketch==1.6.5", "langdetect==1.0.9"]:
    if not pip(spec):
        print(f"WARNING: {spec} failed -> retrying latest"); pip(spec.split("==")[0])
if not pip("--only-binary=:all:", "pymupdf==1.24.10"):
    print("PyMuPDF 1.24.10 unavailable for this Python -> installing latest (A1 will use saved stats)")
    pip("pymupdf")
import importlib.util
print({m: importlib.util.find_spec(m) is not None for m in ["bitsandbytes", "peft", "accelerate", "fitz", "datasketch", "langdetect"]})
""")
code(r"""
import gc, json, os, random, sys, time, textwrap, warnings
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import transformers
from packaging import version
from IPython.display import display, Markdown

warnings.filterwarnings("ignore", category=UserWarning)
transformers.logging.set_verbosity_error()
pd.set_option("display.max_colwidth", None)
pd.set_option("display.width", 200)

if "google.colab" in sys.modules and not os.environ.get("PROJECT_DIR"):
    import zipfile
    if not Path("/content/a1b/instruction_dataset.jsonl").exists() and Path("/content/a1b.zip").exists():
        zipfile.ZipFile("/content/a1b.zip").extractall("/content/a1b")
    if Path("/content/a1b/instruction_dataset.jsonl").exists():
        os.environ["PROJECT_DIR"] = "/content/a1b"

PROJECT_DIR = Path(os.environ.get("PROJECT_DIR", ".")).resolve()
os.chdir(PROJECT_DIR)
assert Path("instruction_dataset.jsonl").exists(), f"run from the project folder (cwd={PROJECT_DIR})"
OUT = Path("outputs"); OUT.mkdir(exist_ok=True)

SEED = 42
def seed_all(s: int = SEED) -> None:
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)
seed_all()
""")
md(r"""
### Configuration
Every later cell reads these values.
- `MODEL_ID` is chosen from the GPU's VRAM. Override it with the `MODEL_ID` environment variable if needed.
- The hourly rate comes from the assignment's cost formula: ₹3.50/hr for a T4 and ₹12.00/hr for an A100.
""")
code(r"""
assert torch.cuda.is_available(), "a CUDA GPU is required"
GPU_NAME = torch.cuda.get_device_name(0)
VRAM_GB = torch.cuda.get_device_properties(0).total_memory / 1e9
CC = torch.cuda.get_device_capability(0)

MODEL_ID = os.environ.get("MODEL_ID") or (
    "Qwen/Qwen2.5-7B-Instruct" if VRAM_GB >= 22 else "Qwen/Qwen2.5-1.5B-Instruct")
DRAFT_ID = "Qwen/Qwen2.5-0.5B-Instruct"          # same tokenizer, ~3-14x smaller than the target

RATES = {"T4": 3.50, "A100": 12.00}              # INR per GPU-hour (assignment)
RATE_KEY = next((k for k in RATES if k in GPU_NAME), None)
HOURLY_RATE = RATES[RATE_KEY] if RATE_KEY else float(os.environ.get("HOURLY_RATE", 12.00))

# generation settings
EVAL_MAX_NEW_TOKENS = 256      # Part A2 / B3 (same for baseline and adapter)
C_MAX_NEW_TOKENS = 150         # Part C (assignment)
BENCH_REPEATS = 3              # timed repeats per prompt in C2/C3 (after a warm-up run)

# QLoRA Adapter B
LORA = dict(r=16, lora_alpha=32, lora_dropout=0.05, target_modules=["q_proj", "v_proj"])
TRAIN = dict(epochs=4, lr=2e-4, per_device_batch=4, grad_accum=2, max_seq_len=256,
             warmup_frac=0.05, weight_decay=0.0, scheduler="cosine", optim="paged_adamw_8bit")
ADAPTER_DIR = OUT / "adapter_B"

BF16_NATIVE = CC[0] >= 8       # Ampere+; a T4 (sm75) only emulates bf16
DTYPE_KW = "dtype" if version.parse(transformers.__version__) >= version.parse("4.56") else "torch_dtype"

import peft, accelerate, bitsandbytes
print(pd.Series({
    "GPU": GPU_NAME, "VRAM (GB)": round(VRAM_GB, 1), "compute capability": CC,
    "native bf16": BF16_NATIVE, "MODEL_ID (target)": MODEL_ID, "DRAFT_ID": DRAFT_ID,
    "hourly rate (INR)": f"{HOURLY_RATE} ({RATE_KEY or 'not T4/A100: A100 rate used, override with HOURLY_RATE'})",
    "torch": torch.__version__, "transformers": transformers.__version__, "peft": peft.__version__,
    "bitsandbytes": bitsandbytes.__version__, "accelerate": accelerate.__version__,
}).to_string())
""")

md(r"""
### Prompt format: no system prompt
The assignment asks for **no system prompt**. However, Qwen2.5's chat template inserts a default one ("You are Qwen, created by Alibaba Cloud…") whenever the messages contain no system turn. The next cell proves this. We therefore build the ChatML prompt by hand with only a user turn. The **same** `build_prompt` is used for the baseline, for QLoRA training, for adapter evaluation and for every benchmark, so the prompt format never changes between parts.
""")
code(r"""
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig, GenerationConfig

tok = AutoTokenizer.from_pretrained(MODEL_ID)
IM_END = tok.convert_tokens_to_ids("<|im_end|>")
EOS_IDS = [IM_END, tok.convert_tokens_to_ids("<|endoftext|>")]
assert tok.pad_token_id is not None

def build_prompt(question: str) -> str:
    return f"<|im_start|>user\n{question}<|im_end|>\n<|im_start|>assistant\n"

demo = "How do I unlock a user account?"
print("tokenizer.apply_chat_template (default) ->")
print(tok.apply_chat_template([{"role": "user", "content": demo}], tokenize=False, add_generation_prompt=True))
print("build_prompt (used everywhere) ->")
print(build_prompt(demo))
""")

code(r"""
def free(*names):
    # delete globals by name and release GPU memory
    for n in names:
        if n in globals():
            del globals()[n]
    gc.collect(); torch.cuda.empty_cache()

def gpu_gb(x): return round(x / 1e9, 2)

def clean_gen_config(model):
    # Qwen ships do_sample=True, temperature=0.7, top_p=0.8, top_k=20, repetition_penalty=1.05 as
    # defaults. Replace them with a neutral config so each strategy is exactly what we pass in.
    model.generation_config = GenerationConfig(
        eos_token_id=EOS_IDS, pad_token_id=tok.pad_token_id, do_sample=False,
        temperature=1.0, top_p=1.0, top_k=0, repetition_penalty=1.0)
    return model

def load_model(model_id=MODEL_ID, quant=None):
    kw = {DTYPE_KW: torch.bfloat16, "device_map": {"": 0}}
    if quant is not None:
        kw["quantization_config"] = quant
    m = AutoModelForCausalLM.from_pretrained(model_id, **kw)
    m.eval()
    return clean_gen_config(m)

class ForwardCounter:
    # counts forward passes of a model (= target verification steps in speculative decoding)
    def __init__(self, model):
        inner = model.get_base_model() if hasattr(model, "get_base_model") else model   # PeftModel -> base
        self.n = 0; self.h = inner.register_forward_hook(self._hook)
    def _hook(self, *a): self.n += 1
    def close(self): self.h.remove()

@torch.inference_mode()
def generate(model, question, max_new_tokens=EVAL_MAX_NEW_TOKENS, assistant=None,
             assistant_tokenizer=None, seed=SEED, count_forwards=False, **gen_kw):
    enc = tok(build_prompt(question), return_tensors="pt", add_special_tokens=False).to(model.device)
    kw = dict(max_new_tokens=max_new_tokens, **gen_kw)
    if assistant is not None:
        kw["assistant_model"] = assistant
        if assistant_tokenizer is not None:          # universal assisted decoding fallback
            kw.update(tokenizer=tok, assistant_tokenizer=assistant_tokenizer)
    counter = ForwardCounter(model) if count_forwards else None
    seed_all(seed)
    torch.cuda.synchronize(); t0 = time.perf_counter()
    out = model.generate(**enc, **kw)
    torch.cuda.synchronize(); dt = time.perf_counter() - t0
    if counter: counter.close()
    new = out[0, enc["input_ids"].shape[1]:]
    n_new = int(sum(1 for t in new.tolist() if t != tok.pad_token_id))
    text = tok.decode(new, skip_special_tokens=True).strip()
    hit_eos = any(t in EOS_IDS for t in new.tolist())
    res = dict(text=text, new_tokens=n_new, seconds=dt, tok_s=n_new / dt, stopped=hit_eos)
    if counter: res["target_forwards"] = counter.n
    return res

def _lcs(a, b):
    prev = [0] * (len(b) + 1)
    for x in a:
        cur = [0]
        for j, y in enumerate(b):
            cur.append(prev[j] + 1 if x == y else max(prev[j + 1], cur[j]))
        prev = cur
    return prev[-1]

def rouge_l(pred: str, ref: str) -> float:
    # word-level ROUGE-L F1 (no external dependency)
    p, r = pred.lower().split(), ref.lower().split()
    if not p or not r: return 0.0
    l = _lcs(p, r);
    if l == 0: return 0.0
    prec, rec = l / len(p), l / len(r)
    return 2 * prec * rec / (prec + rec)

def distinct2(text: str) -> float:
    w = text.lower().split(); bg = list(zip(w, w[1:]))
    return len(set(bg)) / max(1, len(bg))

def show_text_table(df, cols):
    # render long generations readably (wrapping, left aligned) in notebook + HTML export
    sty = df[cols].style.set_properties(**{"white-space": "pre-wrap", "text-align": "left",
                                           "vertical-align": "top"})
    display(sty.hide(axis="index") if hasattr(sty, "hide") else sty)
""")

md(r"""
### Fixed evaluation prompts
All prompts come from the **held-out evaluation split** (`data/eval.jsonl`, built in B1), so the adapter never saw these questions during training (most of them do share a source page with a training pair; see B3). Each one has a reference answer grounded in a cited corpus page, which lets B3 and Part C measure quality as well as speed.

- **3 domain prompts** for A2, B3, C1 and C2: one helpdesk ticket (procedural), one ITSM / incident-record question (factual) and one patch-policy trade-off (comparative). This covers the three question types in the dataset.
- **10 domain prompts** for C3: the 3 above plus 7 more covering storage, networking, security, web and proxy servers, and Ubuntu updates.
""")
code(r"""
EVAL = [json.loads(l) for l in open("data/eval.jsonl", encoding="utf-8")]
REF = {r["instruction"]: r for r in EVAL}

PROMPTS = [
    "A user gets 'user NOT in sudoers' when running an admin command. What does that mean and where is it fixed?",
    "What information should an issue tracking system hold for each security incident?",
    "What separates proactive patching from reactive patching?",
]
PROMPTS_10 = PROMPTS + [
    "GNOME users keep getting 'Authentication is required to access the PC/SC daemon' even though they never use smart cards. What causes this?",
    "I only want clients from 192.168.42.0/24 to use our Squid proxy. What configuration is needed?",
    "Where does Apache2 write its logs by default, and how can I change that per site?",
    "How can I add an extra IP address to the loopback interface using NetworkManager?",
    "After I ran chmod g-w on a file with ACLs, a user I had granted rwx with setfacl can no longer write to it. Why?",
    "How do RAID 0, RAID 1 and the parity-based RAID levels differ?",
    "How can I let users postpone automatic updates on Ubuntu 25.04 or later?",
]
assert all(p in REF for p in PROMPTS_10), "prompts must come from the eval split"
display(pd.DataFrame([{"#": i + 1, "prompt": p, "qtype": REF[p]["qtype"],
                       "source": f'{REF[p]["source_doc"]} p{REF[p]["page"]}', "in": "A2/B3/C1/C2/C3" if i < 3 else "C3"}
                      for i, p in enumerate(PROMPTS_10)]))
""")

# =====================================================================================
md(r"""
---
# Part A — Domain Data Collection & Instruction Dataset
## A1. Domain data collection and cleaning
### Sources
Seven public PDFs for an internal IT helpdesk.
""")
md(notes_section("phase1_notes.md", "Sources (Variant 5 — IT Helpdesk & Incident Resolution)"))
code(r"""
# ---- scripts/download_pdfs.py (embedded) ----
""" + script_body("download_pdfs.py") + r"""

download_main = main           # alias: validate_dataset.py (B1) also defines main()
# Re-run the pipeline only with the exact PyMuPDF version that produced the submitted corpus:
# text extraction differs slightly between PyMuPDF releases (e.g. 1.26 gives 2,202 pages, not 2,200),
# and the instruction pairs cite page numbers in this corpus.
import fitz
PYMUPDF_OK = fitz.VersionBind == "1.24.10"
RUN_CORPUS_PIPELINE = PYMUPDF_OK   # otherwise only display the saved statistics in reports/
print("PyMuPDF", fitz.VersionBind, "-> re-run pipeline:", RUN_CORPUS_PIPELINE)
""")
md(r"""
### Cleaning pipeline
The code below is embedded verbatim from `scripts/corpus_pipeline.py`. Text is extracted **page by page** with PyMuPDF and written as one `.txt` per document to `domain_corpus/`, with `=== Page N ===` markers. The cleaning steps run in order, and statistics are recorded after **every** step.

**Note on this run:** the corpus and its statistics were produced locally with **PyMuPDF 1.24.10**. Colab's Python 3.13 has no package for that version, so this run installed PyMuPDF 2.2 and printed `re-run pipeline: False`. The tables below are therefore loaded from the saved files in `reports/`, not re-computed. Text extraction differs slightly between PyMuPDF versions, and the instruction pairs cite page numbers in the 1.24.10 corpus, so the pipeline is deliberately not re-run with another version.
""")
code(r"""
# ---- scripts/corpus_pipeline.py (embedded) ----
""" + script_body("corpus_pipeline.py"))
code(r"""
if RUN_CORPUS_PIPELINE:
    try:
        download_main("raw_pdfs")        # download (skips files that already exist) + manifest
        corpus_df = run("raw_pdfs", "domain_corpus", "reports")
    except Exception as e:               # e.g. no internet on the GPU node
        print(f"pipeline not re-run ({type(e).__name__}: {e}); showing the saved run")
        corpus_df = pd.read_csv("reports/corpus_stats.csv")
else:
    corpus_df = pd.read_csv("reports/corpus_stats.csv")

display(pd.read_csv("reports/sources.csv")[["file", "pages", "bytes", "url"]])
print("Corpus statistics after each cleaning step:")
display(corpus_df)
per_doc = pd.read_csv("reports/corpus_per_doc.csv")
per_doc["share_of_words"] = (per_doc.words / per_doc.words.sum()).round(3)
display(per_doc)

steps = corpus_df.iloc[1:]
top_p = steps.loc[steps.pages_removed.idxmax()]; top_w = steps.loc[steps.words_removed.idxmax()]
print(f"Largest reduction by pages: {top_p.step} (-{top_p.pages_removed} pages)")
print(f"Largest reduction by words: {top_w.step} (-{top_w.words_removed:,} words)")
print(f"Total: {corpus_df.pages.iloc[0]:,} -> {corpus_df.pages.iloc[-1]:,} pages, "
      f"{corpus_df.words.iloc[0]:,} -> {corpus_df.words.iloc[-1]:,} words; "
      f"{len(list(Path('domain_corpus').glob('*.txt')))} .txt files in domain_corpus/")
assert corpus_df.pages.iloc[-1] >= 300
""")
code(r"""
log = json.loads(Path("reports/cleaning_log.json").read_text())
print("Examples of removed items (full list in reports/cleaning_log.json)")
for k in ["toc_dropped", "length_dropped", "exact_dup_dropped", "near_dup_dropped", "lang_dropped"]:
    print(f"- {k} ({len(log[k])}): {log[k][:4]}")
print("- header/footer lines stripped per doc:", {d: len(v) for d, v in log["boilerplate_lines"].items()})
""")
md("### Thresholds and justification\n" + notes_section("phase1_notes.md", "Thresholds and justification"))
md("### Inference — A1\n" + notes_section("phase1_notes.md", "Inferences"))

# ---------------------------------------------------------------- A2
md(r"""
## A2. Baseline model output
The base model is loaded in **bfloat16** and run on the 3 fixed prompts with **no system prompt**.
- Decoding is greedy, with `max_new_tokens=256` and Qwen's sampling defaults switched off (see `clean_gen_config`). This makes the run deterministic, so B3 can reuse these outputs as-is.
- The outputs are saved to `outputs/baseline_outputs.csv` and reused in B3.
""")
code(r"""
model = load_model()
cfg = model.config
total_params = sum(p.numel() for p in model.parameters())
arch = pd.Series({
    "model": MODEL_ID,
    "total parameters": f"{total_params:,} ({total_params/1e9:.2f} B)",
    "decoder layers (num_hidden_layers)": cfg.num_hidden_layers,
    "hidden size": cfg.hidden_size,
    "vocab size (config / embedding rows)": cfg.vocab_size,
    "tokenizer size (len(tok))": len(tok),
    "attention heads / KV heads": f"{cfg.num_attention_heads} / {cfg.num_key_value_heads} (GQA)",
    "intermediate (MLP) size": cfg.intermediate_size,
    "max position embeddings": cfg.max_position_embeddings,
    "tied input/output embeddings": cfg.tie_word_embeddings,
    "dtype": str(next(model.parameters()).dtype),
    "weights in memory (GB)": gpu_gb(model.get_memory_footprint()),
})
print(arch.to_string())
""")
code(r"""
baseline = []
for i, p in enumerate(PROMPTS, 1):
    r = generate(model, p, max_new_tokens=EVAL_MAX_NEW_TOKENS, do_sample=False)
    baseline.append({"prompt_id": i, "prompt": p, "baseline_output": r["text"],
                     "new_tokens": r["new_tokens"], "stopped_naturally": r["stopped"],
                     "tok_s": round(r["tok_s"], 1)})
baseline_df = pd.DataFrame(baseline)
baseline_df.to_csv(OUT / "baseline_outputs.csv", index=False)
show_text_table(baseline_df, ["prompt_id", "prompt", "baseline_output", "new_tokens", "stopped_naturally"])
""")
md(r"""
### Inference — A2
- **Architecture:** Qwen2.5-1.5B-Instruct is a decoder-only transformer with 1.54 B parameters, 28 layers and a hidden size of 1,536. It uses grouped-query attention with 12 query heads sharing 2 KV heads (6:1), which cuts the KV cache six-fold; this matters for the decoding benchmarks in Part C. Input and output embeddings are tied. The embedding matrix has 151,936 rows but the tokenizer has 151,665 tokens: the vocabulary is padded for efficient GPU matmuls, and the 271 extra rows are never produced. In bf16 the weights take 3.09 GB.
- **Baseline answers are long and generic.** Two of the three answers hit the 256-token cap without finishing. Across the 32 held-out questions (B3) only 12.5% stopped on their own, at a mean of 177 words against 46 in the references. Every answer falls back on numbered lists and headings.
- **Generic, not RHEL/NIST-specific.** Prompt 1 correctly names `/etc/sudoers` and `visudo`, but it misses the fact the reference centres on: the denial is logged to the journal, and rules can go in drop-in files under `/etc/sudoers.d/`. Prompt 2 lists a generic ticket schema (ID, location, severity) and misses most of what NIST SP 800-61 asks for: indicators, chain of custody, evidence, handler comments and next steps.
- **Inaccuracies.** Prompt 1 calls mode `0440` "read-only for the owner" (it is read for owner *and* group) and invents a per-user `/etc/sudoers.d/username` location. Prompt 3 defines reactive patching as patching after *the organization itself* has been compromised. The source frames it as rushing out a fix once a vulnerability is being widely exploited, and the baseline misses the trade-off the reference makes: up-front effort against fixing on your own schedule.
""")
code(r"""free("model")""")

# =====================================================================================
md(r"""
---
# Part B — Instruction Fine-Tuning with QLoRA
## B1. Instruction dataset creation
""")
md(notes_section("phase2_notes.md", "1. Source: only the cleaned corpus"))
md("### Generation method and exact prompt template\n" +
   notes_section("phase2_notes.md", "2. Generation method: synthetic, LLM-written (Claude), one source page at a time"))
md(r"""
### Validation, split and statistics
The code below is embedded from `scripts/validate_dataset.py`. It merges the per-document pair files, applies quality gates G1–G8 and counts tokens with the Qwen2.5 tokenizer. It then writes `instruction_dataset.jsonl` and the stratified **80/20 split (seed 42)**.
""")
code(r"""
import re
# ---- scripts/sample_source_pages.py: load_pages() (embedded) ----
PAGE_RE = re.compile(r"=== Page (\d+) ===\n(.*?)(?=\n=== Page |\Z)", re.S)
def load_pages(corpus_dir: Path, doc: str) -> list[tuple[int, str]]:
    text = (Path(corpus_dir) / f"{doc}.txt").read_text(encoding="utf-8")
    return [(int(n), t.strip()) for n, t in PAGE_RE.findall(text)]

# ---- scripts/validate_dataset.py (embedded) ----
""" + script_body("validate_dataset.py").replace(
    "sys.path.insert(0, str(Path(__file__).parent))\nfrom sample_source_pages import load_pages  # noqa: E402\n", ""))
code(r"""
import contextlib, io
validate_main = main
with contextlib.redirect_stdout(io.StringIO()):
    validate_main()
rep = json.loads(Path("reports/dataset_report.json").read_text())
ds = pd.read_json("instruction_dataset.jsonl", lines=True)
train_rows = pd.read_json("data/train.jsonl", lines=True); eval_rows = pd.read_json("data/eval.jsonl", lines=True)

print(f"pairs: raw {rep['raw_pairs']} -> final {rep['final_pairs']} "
      f"(removed short: {len(rep['removed_short'])}, duplicates: {len(rep['removed_duplicates'])})")
print(f"split (seed {rep['split']['seed']}, stratified by source_doc): train {len(train_rows)} / eval {len(eval_rows)}")
print(f"response words: {rep['response_words']} | max verbatim run with source: {rep['max_shared_run_words']} words "
      f"| mean lexical grounding {rep['mean_grounding']}")
print(f"tokens per pair (Qwen2.5 tokenizer, before template): {rep['tokens_per_pair_raw']}")
print(f"templates: {rep['distinct_templates']} distinct; top {rep['top_templates'][:4]}; "
      f"over 20%: {rep['flag_templates_over_20pct'] or 'none'}")
print(f"flags: >3 sentences {len(rep['flag_over_3_sentences'])}, verbatim {len(rep['flag_verbatim'])}, "
      f"low grounding (manually reviewed) {len(rep['flag_low_grounding'])}")
print(f"spot-check: {rep['spot_check']}")

cov = pd.crosstab(ds.source_doc, ds.qtype, margins=True, margins_name="total")
display(cov)
split_tbl = pd.DataFrame({"train": train_rows.source_doc.value_counts(), "eval": eval_rows.source_doc.value_counts()})
display(split_tbl)
""")
md("### Quality gates\n" + notes_section("phase2_notes.md", "3. Quality gates (`scripts/validate_dataset.py`)"))
md("### Dataset size justification\n" + notes_section("phase2_notes.md", "4. Size justification (Qwen2.5 tokenizer, the same one used for training)"))
md("### Five sample instruction–response pairs\n" + notes_section("phase2_notes.md", "5. Five sample pairs"))
code(r"""
# the spot-check sheet (15 random pairs, seed 42), each verified against its cited page
print(Path("reports/spot_check.md").read_text()[:2500], "\n...")
""")
_sc = re.sub(r"^## ", "#### ", re.sub(r"^# .*\n", "", (ROOT / "reports/spot_check.md").read_text(encoding="utf-8"), count=1), flags=re.M)
md("### Spot-check sheet: all 15 pairs\nThe cell above prints only the start of the sheet. The full sheet, with every pair and its verdict, is reproduced here from `reports/spot_check.md`.\n" + _sc)
md("### Inference — B1\n" + notes_section("phase2_notes.md", "6. Inferences"))

# ---------------------------------------------------------------- B2
md(r"""
## B2. QLoRA fine-tuning: Adapter B (balanced)
**Why Adapter B (r=16, α=32, q_proj + v_proj):** we have 129 training examples. Adapter C (r=32 plus o_proj) has twice the rank and an extra projection, which mostly adds capacity to memorise 129 short answers. Adapter A (r=8) has the least capacity for the procedure-heavy answers (exact commands, file paths, option names). Adapter B is the assignment's "good quality / cost trade-off", and α/r = 2 is the usual LoRA scaling.

**SFT setup**
- **Model:** 4-bit NF4 base with double quantisation, loaded via `transformers` + `bitsandbytes`, prepared with `peft.prepare_model_for_kbit_training`.
- **Sequence format:** `build_prompt(instruction) + response + <|im_end|>`, i.e. the model's own ChatML format. The `<|im_end|>` target teaches the model to stop.
- **Completion-only loss:** prompt tokens get the label `-100`, so the loss covers only the answer and the stop token.
- **Trainer:** a plain `transformers.Trainer` plus a padding collator. We avoid TRL's `SFTTrainer` because its API changes between versions, so the run is reproducible on whatever transformers version the GPU node has.
""")
code(r"""
from transformers import Trainer, TrainingArguments, DataCollatorForSeq2Seq
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training, PeftModel

def encode(r):
    p_ids = tok(build_prompt(r["instruction"]), add_special_tokens=False)["input_ids"]
    a_ids = tok(r["response"] + "<|im_end|>", add_special_tokens=False)["input_ids"]
    ids = p_ids + a_ids
    return {"input_ids": ids, "attention_mask": [1] * len(ids), "labels": [-100] * len(p_ids) + a_ids}

train_set = [encode(r) for r in train_rows.to_dict("records")]
eval_set = [encode(r) for r in eval_rows.to_dict("records")]
lens = pd.Series([len(x["input_ids"]) for x in train_set + eval_set])
ans = pd.Series([sum(l != -100 for l in x["labels"]) for x in train_set + eval_set])
print(f"train {len(train_set)} / eval {len(eval_set)} examples")
print(f"full sequence tokens (template + Q + A): min {lens.min()}, mean {lens.mean():.1f}, max {lens.max()}; "
      f"answer (loss) tokens: mean {ans.mean():.1f}")
assert lens.max() <= TRAIN["max_seq_len"], "an example would be truncated"
print(f"max_seq_len={TRAIN['max_seq_len']} -> no example truncated")
""")
code(r"""
TRAIN_DTYPE = torch.bfloat16 if BF16_NATIVE else torch.float16   # T4: fp16 AMP (no native bf16)
bnb_train = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                               bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=TRAIN_DTYPE)
qmodel = AutoModelForCausalLM.from_pretrained(MODEL_ID, quantization_config=bnb_train,
                                              device_map={"": 0}, **{DTYPE_KW: TRAIN_DTYPE})
qmodel.config.use_cache = False
qmodel = prepare_model_for_kbit_training(qmodel, use_gradient_checkpointing=True)
qmodel = get_peft_model(qmodel, LoraConfig(task_type="CAUSAL_LM", bias="none", **LORA))
trainable = sum(p.numel() for p in qmodel.parameters() if p.requires_grad)
allp = sum(p.numel() for p in qmodel.parameters())
print(f"trainable params: {trainable:,} / {allp:,} stored params ({100*trainable/allp:.3f}%)")
print("(4-bit weights are packed two per byte, so the stored count understates the 16-bit total; "
      f"relative to the {total_params/1e9:.2f}B base: {100*trainable/total_params:.3f}%)")
""")
code(r"""
steps_per_epoch = -(-len(train_set) // (TRAIN["per_device_batch"] * TRAIN["grad_accum"]))
total_steps = steps_per_epoch * TRAIN["epochs"]
args = TrainingArguments(
    output_dir=str(OUT / "qlora_ckpt"), seed=SEED, data_seed=SEED,
    num_train_epochs=TRAIN["epochs"], learning_rate=TRAIN["lr"],
    per_device_train_batch_size=TRAIN["per_device_batch"], per_device_eval_batch_size=8,
    gradient_accumulation_steps=TRAIN["grad_accum"],
    lr_scheduler_type=TRAIN["scheduler"], warmup_steps=max(1, round(TRAIN["warmup_frac"] * total_steps)),
    weight_decay=TRAIN["weight_decay"], optim=TRAIN["optim"], max_grad_norm=1.0,
    bf16=BF16_NATIVE, fp16=not BF16_NATIVE,
    gradient_checkpointing=True, gradient_checkpointing_kwargs={"use_reentrant": False},
    eval_strategy="epoch", save_strategy="epoch", logging_steps=2,
    load_best_model_at_end=True, metric_for_best_model="eval_loss", greater_is_better=False,
    save_total_limit=2, report_to="none", remove_unused_columns=False,
)
trainer = Trainer(model=qmodel, args=args, train_dataset=train_set, eval_dataset=eval_set,
                  data_collator=DataCollatorForSeq2Seq(tok, padding=True, label_pad_token_id=-100))

hp = pd.Series({
    "adapter": "B (balanced)", "r / alpha / dropout": f"{LORA['r']} / {LORA['lora_alpha']} / {LORA['lora_dropout']}",
    "target modules": ", ".join(LORA["target_modules"]), "base quantization": "NF4 + double quant, 4-bit",
    "epochs": TRAIN["epochs"], "steps per epoch / total": f"{steps_per_epoch} / {total_steps}",
    "per-device batch x grad accum = effective batch": f"{TRAIN['per_device_batch']} x {TRAIN['grad_accum']} = {TRAIN['per_device_batch']*TRAIN['grad_accum']}",
    "learning rate / schedule / warmup": f"{TRAIN['lr']} / {TRAIN['scheduler']} / {args.warmup_steps} steps",
    "optimizer": TRAIN["optim"], "max sequence length": TRAIN["max_seq_len"],
    "precision": "bf16" if BF16_NATIVE else "fp16 (T4)", "gradient checkpointing": True,
    "best checkpoint": "lowest eval loss (load_best_model_at_end)", "seed": SEED})
print(hp.to_string())

torch.cuda.reset_peak_memory_stats()
t0 = time.perf_counter()
train_out = trainer.train()
train_time = time.perf_counter() - t0
train_peak = torch.cuda.max_memory_allocated()
print(f"training time {train_time/60:.1f} min | peak VRAM {gpu_gb(train_peak)} GB | final train loss {train_out.training_loss:.4f}")
""")
code(r"""
import matplotlib.pyplot as plt
hist = pd.DataFrame(trainer.state.log_history)
tr = hist.dropna(subset=["loss"])[["step", "epoch", "loss"]]
ev = hist.dropna(subset=["eval_loss"])[["step", "epoch", "eval_loss"]]
ev = ev.assign(eval_perplexity=np.exp(ev.eval_loss).round(2))
display(ev.reset_index(drop=True))
fig, ax = plt.subplots(figsize=(8, 4))
ax.plot(tr.step, tr.loss, label="train loss", marker=".")
ax.plot(ev.step, ev.eval_loss, label="eval loss", marker="o")
ax.set_xlabel("optimizer step"); ax.set_ylabel("loss (answer tokens only)"); ax.grid(alpha=.3); ax.legend()
ax.set_title(f"QLoRA Adapter B on {MODEL_ID.split('/')[-1]}")
plt.show()
best = trainer.state.best_model_checkpoint
print("best checkpoint:", best, "| best eval loss:", round(trainer.state.best_metric, 4))
trainer.model.save_pretrained(ADAPTER_DIR)
print("adapter saved to", ADAPTER_DIR, "| size on disk:",
      round(sum(f.stat().st_size for f in ADAPTER_DIR.glob('*')) / 1e6, 1), "MB")
""")
md(r"""
### Inference — B2
- **Trainable parameters:** 2,179,072, which is 0.141% of the 1.54 B base. Only the LoRA A/B matrices on q_proj/v_proj are trained, and the NF4 base stays frozen. The saved adapter is 8.7 MB, against 3.09 GB for the bf16 model.
- **Loss curve:** eval loss fell every epoch, from 2.657 to 2.546, 2.516 and 2.512 (perplexity 14.3 → 12.3), so the best checkpoint is the last one (step 68). The gains shrink quickly (−0.111, −0.030, −0.004), so the curve has flattened by epoch 4. Eval loss never turned up, so there is no sign of overfitting within 4 epochs, and a 5th epoch would add almost nothing. Train loss is noisy per step, because each step sees only 8 examples, and stays in the same 2.3–2.7 band as eval loss, so the train/eval gap is small.
- **Why the loss stays near 2.5:** the references are free-text paraphrases. Many correct wordings exist for each answer, so per-token loss cannot approach zero. The real test is the output comparison in B3.
- **Cost of training:** 1.2 minutes and 3.2 GB peak VRAM on a T4. That is under ₹0.10 at ₹3.50/hr, negligible next to inference, because the whole dataset is about 7.8k answer tokens (129 × 60.6).
""")
code(r"""free("trainer", "qmodel", "train_out")""")

# ---------------------------------------------------------------- B3
md(r"""
## B3. Evaluation and comparative analysis
The adapter is applied to the **same bf16 base model** that produced the A2 baseline, with the same prompts and the same greedy decoding. The adapter is therefore the only thing that differs. As a control, `disable_adapter()` must reproduce the A2 baseline.

Besides the 3 side-by-side prompts, we score **all 32 held-out eval questions** against their grounded reference answers. The metrics are ROUGE-L F1, answer length, and whether generation stops on its own.
""")
code(r"""
model = load_model()
model = PeftModel.from_pretrained(model, str(ADAPTER_DIR))
model.eval()

rows = []
for i, p in enumerate(PROMPTS):
    r = generate(model, p, max_new_tokens=EVAL_MAX_NEW_TOKENS, do_sample=False)
    with model.disable_adapter():
        ctrl = generate(model, p, max_new_tokens=EVAL_MAX_NEW_TOKENS, do_sample=False)
    rows.append({"prompt_id": i + 1, "prompt": p,
                 "baseline (A2)": baseline_df.baseline_output[i], "adapter B": r["text"],
                 "reference (grounded)": REF[p]["response"],
                 "baseline tokens": baseline_df.new_tokens[i], "adapter tokens": r["new_tokens"],
                 "RL baseline": round(rouge_l(baseline_df.baseline_output[i], REF[p]["response"]), 3),
                 "RL adapter": round(rouge_l(r["text"], REF[p]["response"]), 3),
                 "control == A2": ctrl["text"] == baseline_df.baseline_output[i]})
cmp_df = pd.DataFrame(rows)
cmp_df.to_csv(OUT / "b3_comparison.csv", index=False)
show_text_table(cmp_df, ["prompt_id", "prompt", "baseline (A2)", "adapter B", "reference (grounded)"])
display(cmp_df[["prompt_id", "baseline tokens", "adapter tokens", "RL baseline", "RL adapter", "control == A2"]])
""")
code(r"""
# all 32 held-out questions: base vs adapter (greedy)
full = []
for r in EVAL:
    a = generate(model, r["instruction"], max_new_tokens=EVAL_MAX_NEW_TOKENS, do_sample=False)
    with model.disable_adapter():
        b = generate(model, r["instruction"], max_new_tokens=EVAL_MAX_NEW_TOKENS, do_sample=False)
    full.append({"qtype": r["qtype"], "source_doc": r["source_doc"],
                 "RL_base": rouge_l(b["text"], r["response"]), "RL_adapter": rouge_l(a["text"], r["response"]),
                 "words_base": len(b["text"].split()), "words_adapter": len(a["text"].split()),
                 "stopped_base": b["stopped"], "stopped_adapter": a["stopped"],
                 "instruction": r["instruction"], "base": b["text"], "adapter": a["text"]})
full_df = pd.DataFrame(full)
full_df.to_csv(OUT / "b3_eval32.csv", index=False)
summary = full_df[["RL_base", "RL_adapter", "words_base", "words_adapter", "stopped_base", "stopped_adapter"]].mean().round(3)
summary["reference words (mean)"] = round(np.mean([len(r["response"].split()) for r in EVAL]), 1)
print("Held-out eval set (n=32), means:"); print(summary.to_string())
print("\nROUGE-L by question type:")
display(full_df.groupby("qtype")[["RL_base", "RL_adapter"]].mean().round(3))
print("adapter better on", int((full_df.RL_adapter > full_df.RL_base).sum()), "of 32 questions")
""")
md(r"""
### Inference — B3
- **Overall (32 held-out questions):** mean ROUGE-L rose from 0.108 to 0.175 (+62%), and the adapter scored higher on 29 of 32 questions. The gain holds for every question type: comparative 0.105 → 0.198, factual 0.112 → 0.193, procedural 0.105 → 0.147. Procedural questions gain least, because they need exact commands and paths that 129 examples cannot teach.
- **Format was learned more than facts.** The adapter matches the training style almost exactly: 42.6 words on average against 45.6 in the references (baseline: 177), and 93.8% of answers stop on their own (baseline: 12.5%). ROUGE-L is an F1 score, so part of the gain comes simply from no longer being 4× too long. The three prompts show that the content improved much less.
- **Correctness, per prompt.** Prompt 1: concise and correctly names `/etc/sudoers`, but it still misses the journal message and `/etc/sudoers.d/`. Prompt 2: it swaps the baseline's generic schema for an attack-centric list (vector, payload, attribution) that is still not NIST's list, and repeats "the attack …" eight times in one sentence. Prompt 3: it keeps the baseline's misconception and is circular ("a proactive approach to patching").
- **Domain terminology:** the register moved towards the helpdesk style (short, declarative, no headings), but NIST-specific terms such as indicators and chain of custody did not appear. Adapter B changes q/v attention projections at rank 16, which shapes *how* the model answers more than *what* it knows.
- **Hallucinations:** the adapter invents a "sudoers command, which is usually located in /usr/bin/sudo"; there is no such command, and `/usr/bin/sudo` is the sudo binary. The baseline invented the `/etc/sudoers.d/username` path and misstated the `0440` mode.
- **Held-out by question, not by page (disclosure).** The 80/20 split is stratified by document, so the eval questions are new but their pages are not always new: **27 of the 32 eval questions come from a page that also has a training pair**, including all three side-by-side prompts (sudoers, issue tracking, proactive patching). B3 therefore measures generalisation to new questions on mostly seen pages, not to unseen documentation. The adapter still misses facts from those very pages (the journal message, NIST's record fields), which supports the "format more than facts" reading above.
- **Degradations:** the baseline told the user how to fix the problem (`sudo visudo`, add the user), but the adapter only explains the cause. Its 30–70-word budget drops the actionable step a helpdesk user needs most.
""")

# =====================================================================================
md(r"""
---
# Part C — Inference Optimization & Production Metrics
All of Part C uses the **same base model as Part A2** (bf16, no adapter), the same no-system-prompt format, and the same fixed prompts. Any difference between runs therefore comes from the inference settings alone.
""")
code(r"""
model = model.unload()           # strip the LoRA layers -> the plain bf16 base model again
model = clean_gen_config(model); model.eval()
assert not any("lora" in n for n, _ in model.named_modules())
_ = generate(model, "warm-up", max_new_tokens=8)    # CUDA kernels / allocator warm-up, not timed
""")
md(r"""
## C1. Decoding strategies and sampling
Every run uses `max_new_tokens=150`. Sampled runs are seeded with `SEED=42`.
- **Greedy:** `do_sample=False`.
- **Beam search:** `num_beams=4`, `early_stopping=True`.
- **Top-K:** `top_k=50`, temperature 1.0.
- **Top-P:** `top_p=0.9`, temperature 1.0, top-k off.
- **Temperature:** 0.3, 0.7 and 1.2, pure temperature sampling with top-k and top-p off, so only the temperature changes.

Qwen's shipped generation defaults (top_k=20, top_p=0.8, repetition_penalty=1.05) were cleared in `clean_gen_config`, so each strategy is applied on its own.

**Recorded per run:**
- The generated text.
- New tokens, wall-clock time and tokens/s.
- Quality and diversity proxies: ROUGE-L against the grounded reference answer, and distinct-2 (the fraction of unique bigrams; low means repetitive).
""")
code(r"""
STRATEGIES = {
    "Greedy":        dict(do_sample=False),
    "Beam (n=4)":    dict(do_sample=False, num_beams=4, early_stopping=True),
    "Top-K (k=50)":  dict(do_sample=True, top_k=50, top_p=1.0, temperature=1.0),
    "Top-P (p=0.9)": dict(do_sample=True, top_p=0.9, top_k=0, temperature=1.0),
    "Temp 0.3":      dict(do_sample=True, temperature=0.3, top_k=0, top_p=1.0),
    "Temp 0.7":      dict(do_sample=True, temperature=0.7, top_k=0, top_p=1.0),
    "Temp 1.2":      dict(do_sample=True, temperature=1.2, top_k=0, top_p=1.0),
}
c1 = []
for pi, p in enumerate(PROMPTS, 1):
    for name, kw in STRATEGIES.items():
        r = generate(model, p, max_new_tokens=C_MAX_NEW_TOKENS, **kw)
        c1.append({"prompt": f"Domain Prompt {pi}", "strategy": name, "text": r["text"],
                   "new_tokens": r["new_tokens"], "seconds": round(r["seconds"], 2), "tok_s": round(r["tok_s"], 1),
                   "stopped": r["stopped"], "rougeL_vs_ref": round(rouge_l(r["text"], REF[p]["response"]), 3),
                   "distinct2": round(distinct2(r["text"]), 3)})
c1_df = pd.DataFrame(c1)
c1_df.to_csv(OUT / "c1_decoding.csv", index=False)

order = list(STRATEGIES)
cell = c1_df.assign(cell=c1_df.apply(lambda r: f"{r.tok_s} tok/s · {r.new_tokens} tok · {r.seconds}s", axis=1))
print("Comparison table: speed (tokens/s · tokens generated · time)")
display(cell.pivot(index="prompt", columns="strategy", values="cell")[order])
print("Quality / diversity: ROUGE-L vs reference | distinct-2")
q = c1_df.assign(cell=c1_df.apply(lambda r: f"RL {r.rougeL_vs_ref:.2f} | d2 {r.distinct2:.2f}", axis=1))
display(q.pivot(index="prompt", columns="strategy", values="cell")[order])
agg = c1_df.groupby("strategy")[["tok_s", "new_tokens", "rougeL_vs_ref", "distinct2"]].mean().round(3).loc[order]
display(agg)
""")
code(r"""
# full generated text for every cell of the table
for pi in range(1, 4):
    display(Markdown(f"#### Domain Prompt {pi}: {PROMPTS[pi-1]}"))
    show_text_table(c1_df[c1_df.prompt == f"Domain Prompt {pi}"], ["strategy", "text", "new_tokens", "tok_s"])
""")
md(r"""
### Analysis: which decoding strategy to deploy
**Deploy greedy decoding.** A helpdesk bot must give the same command, path or policy step every time, and greedy is deterministic at full speed (22.8 tok/s). Beam search scored only slightly higher on ROUGE-L (0.147 vs 0.124) but ran 2.5× slower. Sampling is unsafe: Top-K invented a multiple-choice quiz on Prompt 2, and Temperature 1.2 collapsed into mixed-script gibberish on Prompts 2 and 3 despite the highest distinct-2 (0.98). Temperature 0.3 stays close to greedy (ROUGE-L 0.130) and is the fallback if some variety is wanted.
""")
code(r"""BEST = "Greedy"   # set from the C1 analysis; used in C2 and C3
BEST_KW = STRATEGIES[BEST]""")

# ---------------------------------------------------------------- C2
md(r"""
## C2. Speculative decoding
- **Draft model:** `Qwen2.5-0.5B-Instruct`. It is smaller than the target and uses the same tokenizer, and both models stay in VRAM together.
- **How it works:** the draft proposes several tokens and the target checks them all in **one** forward pass. With greedy decoding the output is provably identical to the target's own greedy output, so the method is lossless. We test this as well.
- **Benchmark:** the 3 C1 prompts with the best strategy (greedy) and `max_new_tokens=150`. There is one untimed warm-up, then 3 timed repeats per prompt, and the mean is reported.
- **Extra metric:** *tokens per target forward pass*, counted with a forward hook on the target. This equals 1.0 without speculation. It rises above 1 as more draft tokens are accepted, and it explains any speed-up.
""")
code(r"""
draft = load_model(DRAFT_ID)
print(f"target vocab rows {model.config.vocab_size} | draft vocab rows {draft.config.vocab_size} | "
      f"draft weights {gpu_gb(draft.get_memory_footprint())} GB")

SPEC_MODE = "assistant_model (same tokenizer)"
try:
    _ = generate(model, "warm-up", max_new_tokens=16, assistant=draft, **BEST_KW)
except Exception as e:      # e.g. vocab-size mismatch on some transformers versions
    print("standard assisted generation failed:", repr(e)[:200], "-> universal assisted decoding")
    draft_tok = AutoTokenizer.from_pretrained(DRAFT_ID)
    SPEC_MODE = "universal assisted decoding (tokenizer + assistant_tokenizer)"
    _ = generate(model, "warm-up", max_new_tokens=16, assistant=draft, assistant_tokenizer=draft_tok, **BEST_KW)
print("speculative mode:", SPEC_MODE)
ASSIST_TOK = None if SPEC_MODE.startswith("assistant_model") else AutoTokenizer.from_pretrained(DRAFT_ID)

def bench(m, prompts, assistant=None, repeats=BENCH_REPEATS, **kw):
    # mean over `repeats` timed runs per prompt; one untimed warm-up per configuration
    generate(m, prompts[0], max_new_tokens=16, assistant=assistant, assistant_tokenizer=ASSIST_TOK if assistant else None, **kw)
    rows = []
    for i, p in enumerate(prompts, 1):
        runs = [generate(m, p, max_new_tokens=C_MAX_NEW_TOKENS, assistant=assistant,
                         assistant_tokenizer=ASSIST_TOK if assistant else None, count_forwards=True, **kw)
                for _ in range(repeats)]
        rows.append({"prompt_id": i, "text": runs[0]["text"],
                     "new_tokens": np.mean([r["new_tokens"] for r in runs]),
                     "latency_s": np.mean([r["seconds"] for r in runs]),
                     "latency_std": np.std([r["seconds"] for r in runs]),
                     "target_forwards": np.mean([r["target_forwards"] for r in runs])})
    df = pd.DataFrame(rows)
    df["tok_s"] = df.new_tokens / df.latency_s
    df["tokens_per_target_forward"] = df.new_tokens / df.target_forwards
    return df

base_c2 = bench(model, PROMPTS, **BEST_KW)
spec_c2 = bench(model, PROMPTS, assistant=draft, **BEST_KW)
c2 = pd.DataFrame({
    "prompt": [f"Domain Prompt {i}" for i in base_c2.prompt_id],
    "target tok/s": base_c2.tok_s.round(1), "spec tok/s": spec_c2.tok_s.round(1),
    "target latency (s)": base_c2.latency_s.round(2), "spec latency (s)": spec_c2.latency_s.round(2),
    "speed-up": (spec_c2.tok_s / base_c2.tok_s).round(2),
    "tokens / target forward (spec)": spec_c2.tokens_per_target_forward.round(2),
    "identical output": base_c2.text == spec_c2.text,
})
tot = lambda d: d.new_tokens.sum() / d.latency_s.sum()
print(f"Aggregate: target {tot(base_c2):.1f} tok/s -> speculative {tot(spec_c2):.1f} tok/s "
      f"(x{tot(spec_c2)/tot(base_c2):.2f}); mean latency {base_c2.latency_s.mean():.2f}s -> {spec_c2.latency_s.mean():.2f}s")
display(c2)
c2.to_csv(OUT / "c2_speculative.csv", index=False)
for i in range(len(PROMPTS)):
    if base_c2.text[i] != spec_c2.text[i]:
        display(Markdown(f"**Prompt {i+1} differs.** Target-only:\n\n> {base_c2.text[i]}\n\nSpeculative:\n\n> {spec_c2.text[i]}"))
""")
md(r"""
### Observations — C2
- **No speed-up; a slow-down.** Speculative decoding ran at 11.8 tok/s against 22.9 tok/s for the target alone (×0.52), and mean latency rose from 6.54 s to 12.68 s. Every prompt was slower (×0.44–0.64).
- **This is not a drafting failure.** The draft was accepted well: each target forward pass produced 3.4–4.1 tokens instead of 1. Speculation therefore cut the number of target passes about 3.7-fold, as intended.
- **Why it is still slower: every step costs about the same on this setup.** 22.9 tok/s is about 44 ms per token. Reading 3.09 GB of weights at the T4's ~320 GB/s would take only about 10 ms. Step time is therefore dominated by fixed per-step costs (kernel launches, Python/`generate` overhead), and the T4 has no native bf16, which adds to them. None of those costs shrink with model size, so a 0.5B draft step costs almost as much as a 1.5B target step. The draft also makes one pass per proposed token, so each round spends several draft passes to save a few target passes. When draft and target steps cost about the same, that trade loses.
- **Quality:** prompts 1 and 2 were identical. Prompt 3 matched for about 140 tokens and then diverged at a near-tie ("The main difference…" vs "In summary, the main…"). Greedy speculative decoding is lossless in exact arithmetic. Verifying several tokens in one pass changes matmul shapes and reduction order, and in bf16 that can flip an almost-tied argmax.
- **When it helps:** the gain needs a target step that is far more expensive than a draft step. That means a large target/draft ratio (7B/0.5B ≈ 14×, against 3× here) on hardware where weight reads dominate. With a 1.5B target on a T4, the 3× ratio is not enough to cover the draft's cost, and the result is negative, as measured.
""")

# ---------------------------------------------------------------- C3
md(r"""
## C3. 4-bit quantization and production cost
- **Benchmark:** 10 fixed domain prompts, best strategy (greedy), `max_new_tokens=150`, batch size 1, one warm-up and then 3 timed repeats per prompt.
- **Peak VRAM:** `torch.cuda.max_memory_allocated()` after `reset_peak_memory_stats()`, with only that configuration's models resident. It covers weights plus KV cache and activations.
- **Throughput:** total generated tokens ÷ total generation time.
- **Quantization config** (assignment): `BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type='nf4', bnb_4bit_compute_dtype=torch.bfloat16)`.
- **Cost per 1M tokens:** `(1,000,000 ÷ tok/s) ÷ 3600 × hourly_rate`.
""")
code(r"""
def measure(label, m, assistant=None):
    gc.collect(); torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
    d = bench(m, PROMPTS_10, assistant=assistant, **BEST_KW)
    peak = torch.cuda.max_memory_allocated()
    tps = d.new_tokens.sum() / d.latency_s.sum()
    d["rougeL"] = [rouge_l(t, REF[p]["response"]) for t, p in zip(d.text, PROMPTS_10)]
    return {"Configuration": label, "Peak VRAM (GB)": gpu_gb(peak),
            "Weights (GB)": gpu_gb(m.get_memory_footprint() + (assistant.get_memory_footprint() if assistant else 0)),
            "Throughput (tok/s)": round(tps, 1), "Mean latency / prompt (s)": round(d.latency_s.mean(), 2),
            "Cost / 1M tokens (INR)": round(1e6 / tps / 3600 * HOURLY_RATE, 2),
            "ROUGE-L vs ref": round(d.rougeL.mean(), 3)}, d

free("draft")                                   # bf16 row: target only
row_bf16, out_bf16 = measure("bfloat16 (Part A baseline)", model)
free("model")

bnb_c3 = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16)
model4 = load_model(quant=bnb_c3)
row_nf4, out_nf4 = measure("4-bit NF4 quantized", model4)

draft = load_model(DRAFT_ID)                     # draft stays bf16 (~1 GB)
row_spec, out_spec = measure("4-bit + Speculative Decoding (Step 2)", model4, assistant=draft)

c3 = pd.DataFrame([row_bf16, row_nf4, row_spec])
c3.to_csv(OUT / "c3_cost.csv", index=False)
print(f"GPU: {GPU_NAME} | rate: INR {HOURLY_RATE}/hr | strategy: {BEST} | prompts: {len(PROMPTS_10)} "
      f"| repeats: {BENCH_REPEATS} | max_new_tokens: {C_MAX_NEW_TOKENS} | speculative mode: {SPEC_MODE}")
display(c3)
same = lambda a, b: int((a.text == b.text).sum())
print(f"identical outputs (of 10): bf16 vs NF4 {same(out_bf16, out_nf4)} | NF4 vs NF4+spec {same(out_nf4, out_spec)}")
print(f"mean tokens per target forward with speculation: {out_spec.tokens_per_target_forward.mean():.2f}")
""")
code(r"""
fig, axes = plt.subplots(1, 3, figsize=(14, 3.6))
for ax, col in zip(axes, ["Peak VRAM (GB)", "Throughput (tok/s)", "Cost / 1M tokens (INR)"]):
    ax.bar(["bf16", "NF4", "NF4+spec"], c3[col], color=["#4C72B0", "#DD8452", "#55A868"])
    ax.set_title(col); ax.grid(axis="y", alpha=.3)
    for i, v in enumerate(c3[col]): ax.text(i, v, f"{v}", ha="center", va="bottom")
plt.tight_layout(); plt.show()
# one prompt where bf16 and NF4 differ, if any (quality effect of quantization)
diff = [i for i in range(10) if out_bf16.text[i] != out_nf4.text[i]]
if diff:
    i = diff[0]
    show_text_table(pd.DataFrame([{"prompt": PROMPTS_10[i], "bf16": out_bf16.text[i], "NF4": out_nf4.text[i],
                                   "reference": REF[PROMPTS_10[i]]["response"]}]), ["prompt", "bf16", "NF4", "reference"])
""")
md(r"""
### Recommendation — C3
**Deploy the plain bf16 model on the T4:** it is both the fastest and the cheapest configuration (23.1 tok/s, ₹42.03 per 1M tokens), and its 4.05 GB peak fits easily in 16 GB. NF4 cuts peak VRAM by 46% (4.05 → 2.20 GB) with no measurable quality loss (ROUGE-L 0.122 vs 0.113), but dequantisation at batch size 1 makes it 26% slower and 34% more expensive (₹56.49), so it is worth using only when memory is the constraint. Speculative decoding should not be added on this hardware, because it doubles the cost (₹84.41) for the same output.
""")

# ---------------------------------------------------------------- optional
md(r"""
## Optional extension: fine-tuned adapter + 4-bit + speculative decoding
This is the realistic production configuration: the Adapter B fine-tuned model served on the NF4 base and accelerated by the 0.5B draft. The draft is the *un-tuned* base model, so its proposals now match the target less well. Comparing the tokens-per-forward value with C3 shows what fine-tuning costs speculative decoding.
""")
code(r"""
model4 = PeftModel.from_pretrained(model4, str(ADAPTER_DIR)); model4.eval()
row_ext, out_ext = measure("4-bit + Adapter B + Speculative", model4, assistant=draft)
ext = pd.concat([c3, pd.DataFrame([row_ext])], ignore_index=True)
ext["tokens / target forward"] = [round(o.tokens_per_target_forward.mean(), 2)
                                  for o in (out_bf16, out_nf4, out_spec, out_ext)]
display(ext)
ext.to_csv(OUT / "optional_extension.csv", index=False)
""")
md(r"""
### Observation — optional extension
- **Acceptance fell, as expected.** Tokens per target forward dropped from 3.45 to 2.57, because the un-tuned 0.5B draft predicts the fine-tuned model's wording less well than the base model's.
- **Per-token metrics look bad; per-request cost does not.** Throughput is the lowest of all rows (7.6 tok/s, ₹127.69 per 1M tokens). The fine-tuned answers, however, are only about 52 tokens long instead of about 150. Latency per request is 6.79 s, almost the same as bf16's 6.48 s, so the cost per answer is also almost the same (about ₹0.0066 vs ₹0.0063). Cost per 1M tokens is the wrong metric when the configurations produce answers of different lengths.
- **Quality held on the NF4 base:** ROUGE-L 0.180, against 0.175 for the adapter on the bf16 base in B3. QLoRA trained the adapter on an NF4 base, so serving it on NF4 matches its training conditions.
- **Takeaway:** for production, serve the fine-tuned model *without* the speculative draft. The draft's lower acceptance, combined with C2's per-step overhead, only adds cost.

---
## Final summary

| Item | Setting / result |
|---|---|
| Domain / variant | V5 IT Helpdesk & Incident Resolution |
| Hardware | Colab Tesla T4 (16 GB, no native bf16), ₹3.50/hr |
| Corpus | 7 PDFs, 2,325 → 2,200 pages, 562k words |
| Dataset | 161 pairs, 129 train / 32 eval (seed 42) |
| Base model / draft | Qwen2.5-1.5B-Instruct (bf16) / Qwen2.5-0.5B-Instruct |
| Adapter | B: r=16, α=32, dropout 0.05, q_proj+v_proj, NF4 double-quant base; 2.18M trainable (0.141%), 8.7 MB |
| Training | 4 epochs (best eval-loss checkpoint = epoch 4), lr 2e-4 cosine, effective batch 8, max_seq_len 256; 1.2 min, 3.2 GB peak; eval loss 2.657 → 2.512 |
| B3 result | ROUGE-L 0.108 → 0.175, adapter better on 29/32; answers 177 → 43 words |
| C1 choice | Greedy (beam +0.02 ROUGE-L at 2.5× the time; Temp 1.2 and Top-K hallucinate) |
| C2 result | ×0.52 (slower) despite 3.4–4.1 tokens per target forward: per-step overhead dominates on T4 at 1.5B |
| C3 choice | bf16: ₹42.03 / 1M tokens; NF4 +34%, NF4 + speculative +101% |
| Decoding benchmarks | max_new_tokens 150, seed 42, batch size 1, warm-up + 3 repeats |
""")

nb = nbf.v4.new_notebook()
nb["cells"] = cells
nb["metadata"] = {"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
                  "language_info": {"name": "python"}, "accelerator": "GPU"}
out = ROOT / "Assignment_1B.ipynb"
nbf.write(nb, out)
print(f"wrote {out} ({len(cells)} cells)")
