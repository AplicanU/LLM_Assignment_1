# Running the notebook on the GPU (Phase 4)

## 1. What to upload
Zip and upload the project **without** `.venv/` and `raw_pdfs/`. The notebook re-downloads the PDFs; if the node has no internet, it falls back to the saved statistics.

```bash
cd LLM_Assignment_1/a1b
rm -f a1b.zip && zip -r a1b.zip Assignment_1B.ipynb scripts data domain_corpus reports instruction_dataset.jsonl -x '*.DS_Store' '*__pycache__*'
```

## 2. Run
- **University GPU (Jupyter):** unzip, open `Assignment_1B.ipynb` from that folder, then *Kernel → Restart & Run All*.
- **Colab:** *File → Upload notebook* → `Assignment_1B.ipynb`; set *Runtime → Change runtime type → T4 GPU*; upload `a1b.zip` to `/content` (Files panel); *Runtime → Run all*. The setup cell unzips it to `/content/a1b` automatically (also after a session restart). Outputs in `/content` are lost when the runtime disconnects: download `outputs/` and the notebook before closing.
- PyMuPDF 1.24.10 has no wheel for newer Pythons (Colab): the install cell then falls back to the latest PyMuPDF and A1 shows the saved corpus stats. This is expected.

The model is chosen automatically:

| GPU | Target model | Rate |
|---|---|---|
| ≥ 22 GB (A100, L40S, H100, L4/A10 24 GB) | Qwen2.5-7B-Instruct | ₹12/hr |
| T4 (16 GB) | Qwen2.5-1.5B-Instruct | ₹3.50/hr |

To force a model, set `os.environ["MODEL_ID"]` before the config cell. For a GPU that isn't a T4 or an A100, the A100 rate is used. Override it with `os.environ["HOURLY_RATE"]`.

Expected runtime on an A100: about 25–40 minutes in total.
- Model downloads: 7B ≈ 15 GB, 0.5B ≈ 1 GB.
- Training: a few minutes.
- Part B3's 32-question evaluation and C3's 10 prompts × 3 configs × 3 repeats are the slowest parts.

## 3. After the run
1. Save the notebook with its outputs and send it back, together with the `outputs/` folder (CSVs). The *"To be finalised"* inference cells then get written from the real numbers.
2. Export the HTML with `uv run --with nbconvert python scripts/export_html.py`. Plain `nbconvert` leaves wide tables and long code lines cut off at the page edge; this script adds the CSS fixes.

## Deliverables checklist
- [ ] `Assignment_1B.ipynb` (with outputs)
- [ ] `Assignment_1B.html`
- [ ] `instruction_dataset.jsonl`
- [ ] `domain_corpus/*.txt`

## If something fails
| Symptom | Fix |
|---|---|
| C2 prints "standard assisted generation failed" | Handled automatically: falls back to universal assisted decoding (7B and 0.5B have different embedding row counts). |
| CUDA OOM in B2 on a 16 GB card with 7B | Set `MODEL_ID` to Qwen2.5-1.5B-Instruct, or lower `per_device_batch` to 2 and raise `grad_accum` to 4. |
| `bitsandbytes` import error | `pip install -U bitsandbytes`, then restart the kernel. |
| No internet for PDFs | Fine: A1 shows the saved stats from `reports/`. |
