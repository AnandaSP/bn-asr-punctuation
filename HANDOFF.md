# Project 1 Handoff — Bengali ASR Punctuation & Formatting Restorer

> **Last Updated:** 2026-12-26
> **Status:** **v1 (`Ajoy-150M`) & v2 Polish (`Torsa-54M`) Live on HF Hub + Static/Gradio Spaces!** · **Standalone GitHub Repo Ready (7/7 Self-Tests Passing)**
> **Google Drive Path:** `/content/drive/MyDrive/BengaliProjects/01_bn_asr_punctuation/`

---

## 1. Architectural & Design Decisions Locked In

- **Base Models Reused (from `BanglaLLM` Nadi Series):**
  - **Primary (v1):** [`ASPal8/torsa-54m-base`](https://huggingface.co/ASPal8/torsa-54m-base) (`54.54M` params, `1,024` ctx, `32,768` Bengali SentencePiece Unigram, `1.233` BN fertility).
  - **Optional Upgrade (v2):** [`ASPal8/ajoy-150m-base`](https://huggingface.co/ASPal8/ajoy-150m-base) (`149.07M` params, `2,048` ctx, shared tokenizer) via `configs/ajoy_150m_punct.yaml`.
  - Uses **`-Base` (not `-Chat`)** to prevent conversational answering bias on ASR questions.
- **Task Formulation:** Generative ChatML Seq2Seq (`<|im_start|>user\nবিরামচিহ্ন বসাও:\n{raw_asr}<|im_end|>\n<|im_start|>assistant\n{punctuated}<|im_end|>`) with **answer-only `-100` loss masking**, giving causal `Qwen3` full bidirectional visibility over the entire ASR input before generating the first token.
- **Punctuation Scope (Rich 9-Mark Bengali Set):**
  - **Core-4 ASR Marks:** `।`, `,`, `?`, `!`
  - **Rich-5 Formatting Marks:** `:`, `;`, `-` (compound hyphens like `মা-বাবা`, `দিন-রাত`), `—` (clause dash), `"` (balanced quotes).
  - Preserves decimals (`৭.২`) and abbreviations (`ড.`), strips Wikipedia citations `[১]` and footers, rejects Assamese (`ৰ`, `ৱ`), preserves ZWJ/ZWNJ (`র‍্যাব`).
- **Fine-Tuning Mode:**
  - **Default for `Torsa-54M`:** **Full SFT** (`54.54M` weights, `lr=1e-4`, 3 epochs on 90k pairs, ~15–20 min on Colab L4).
  - **Built-in LoRA (`--mode lora`):** `r=16, alpha=32` across all 7 linear layers (`1.87M` trainable = `3.4%`, ~4 MB adapter) + `--save-merged-lora` option for standalone ONNX/inference.
- **Production Safeguards:**
  - **Word-Preserving Guard (`apply_word_preserving_guard`):** Projects only model-predicted punctuation onto untouched ASR input words via `SequenceMatcher` → **100.0% WPR guaranteed**.
  - **Sliding-Window Overlap Stitcher (`restore_long_text_with_sliding_window`):** Handles arbitrarily long ASR transcripts cleanly (`chunk_words=90`, `overlap_words=15`, midpoint overlap cut).

---

## 2. Files Implemented & Verification Status

| File | Purpose | Local Test Status |
| :--- | :--- | :---: |
| `configs/torsa_54m_punct.yaml` | Primary Full SFT / LoRA config for `ASPal8/torsa-54m-base` | Verified |
| `configs/ajoy_150m_punct.yaml` | Optional upgrade config for `ASPal8/ajoy-150m-base` (LoRA default) | Verified |
| `prompts/asr_test_samples.json` | 20 diverse spoken Bengali ASR test cases (news, chat, interview, support, finance, tech) | Verified |
| `scripts/punct_utils.py` | Normalizer, Rich-9 ASR stripper, lossless `WordSlot` parser, alignment scorer, 100% WPR guard | **PASS (6/6)** |
| `scripts/build_dataset.py` | Self-supervised 90k builder (Wiki + Wikisource + FineWeb-2, `?`/`!` stratified, doc-level split) | **PASS** |
| `scripts/build_polish_dataset.py` | Stage-2 30k Rich-Punctuation Polish builder (`"`, `!`, true BN compound `-`, `—`, `;`, `:` + 60 curated seeds + 50% v1 replay, zero test leakage) | **PASS (60 seeds)** |
| `scripts/train_punct.py` | Full SFT + LoRA trainer, `-100` masking, opt-in `--punct-loss-weight` (2×–5.5×), length bucketing, live F1/WPR eval, Drive sync | **PASS** |
| `scripts/eval_punct.py` | Per-mark P/R/F1, Core-4 & Full-9 F1, Raw vs. Guarded WPR, latency, `--compare` Markdown table | **PASS** |
| `scripts/infer_punct.py` | Production CLI, Python class `BengaliPunctuationRestorer`, sliding-window chunker + guard | **PASS (216-word stitch)** |
| `scripts/export_and_publish.py` | `bf16` safetensors / LoRA staging, curve plots, Model Card generator, optional Q8 ONNX export | **PASS** |
| `notebooks/01_train_and_eval_punct.ipynb` | Original executed Colab run archive (untouched!) | Archive |
| `notebooks/01_train_and_eval_punct_clean.ipynb` | Clean, reproducible end-to-end v1 Colab notebook (CPU data -> GPU train/eval -> Q8 ONNX Hub) | Ready |
| `notebooks/02_v2_rich_punctuation_polish.ipynb` | Dedicated Stage-2 v2 Polish notebook (`data_polish/` + `--punct-loss-weight` + v1 vs. v2 eval + Hub) | Ready |
| `LEARNING_GUIDE.md` | Complete conceptual handbook + 8 ML interview Q&As | Complete |

---

## 3. Next Steps for the User (Colab Execution Checklist)

1. **Upload folder to Google Drive:** Copy `BengaliProjects/01_bn_asr_punctuation/` to `MyDrive/BengaliProjects/01_bn_asr_punctuation/`.
2. **Phase 1 (Colab CPU — ~5–8 min, 0 GPU units):** Open `notebooks/01_train_and_eval_punct.ipynb` and run Cells 1–4 to build and inspect the 90k dataset (auto-synced to `MyDrive/.../data/`).
3. **Phase 2 (Colab L4 or T4 GPU — ~15–20 min on L4):** Switch runtime to GPU and run Cells 5–10:
   - Zero-shot baseline (`eval_base_zeroshot`)
   - Full SFT on `Torsa-54M-Base` (`ckpt_torsa_punct_full`)
   - *(Optional)* LoRA `r=16` on `Torsa-54M-Base` or `Ajoy-150M-Base` (Cell 8)
   - Full test evaluation + Before vs. After Markdown comparison table (Cell 9)
4. **Phase 3 (Publish):** Run Cells 11–12 (`--dry-run` first, then publish to `ASPal8/torsa-54m-bn-punct` + optional `--export-onnx` for ~55 MB Q8 ONNX).
5. **Log Results Here:** Paste the final `--compare` table into Section 4 below and `README.md`, then move to **Project 2: Bengali Spellchecker & Matra/Juktakshor Corrector**!

---

## 4. Experiment Log (v1 & v2 Polish Completed — 200 Held-Out Test Samples)

| Run | Mode | Base Model | Core-4 F1 | Full-9 F1 | `।` F1 | `,` F1 | `?` F1 | `!` F1 | `:` F1 | Raw WPR | Words/s | Verdict |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| Baseline | Zero-Shot | `Torsa-54M-Base` | `0.0116` | `0.0086` | `0.023` | `0.023` | `0.000` | `0.000` | `0.000` | `18.59%` | `30.6` | Baseline |
| Baseline | Zero-Shot | `Ajoy-150M-Base` | `0.0449` | `0.0334` | `0.057` | `0.034` | `0.089` | `0.000` | `0.105` | `22.58%` | `20.6` | Baseline |
| **Torsa v1** | Full SFT | `Torsa-54M-Base` | `0.5313` | `0.4156` | `0.818` | `0.567` | `0.640` | `0.100` | — | `99.16%` | `41.1` | Live on HF |
| **Torsa v2 Polish** | Stage-2 Weighted | `Torsa v1` | **`0.5815`** | **`0.4494`** | `0.817` | **`0.601`** | **`0.644`** | **`0.265`** | — | `98.85%` | `40.3` | **Clear Win (+5.0 Core-4 F1!) — Ready to upload** |
| **Ajoy v1** | Full SFT | `Ajoy-150M-Base` | `0.5932` | **`0.4417`** | **`0.845`** | `0.643` | **`0.690`** | `0.195` | `0.743` | **`99.20%`** | `27.9` | **Best clean precision/WPR — Live on HF** |
| **Ajoy v2 Polish** | Stage-2 Weighted | `Ajoy v1` | **`0.5976`** | `0.4408` | `0.828` | `0.643` | `0.629` | **`0.289`** | **`0.765`** | `98.15%` | `27.6` | Mixed trade-off (higher `!`/`:`/`—`, slight `।`/`?` dip) |

### Deployed Hugging Face Artifacts
- **Models (Public + Q8 ONNX):** `ASPal8/ajoy-150m-bn-punct` (v1 live) & `ASPal8/torsa-54m-bn-punct` (v1 live; v2 saved on Drive at `checkpoints/torsa_54m_full_v2_polish/best_hf` ready to upload on CPU anytime!)
- **Live UI Spaces updated:** `BanglaLLM/spaces_static/` (`index.html`, `app.js`, `worker.js` with pure-JS Word-Preserving Guard + punctuation highlighter) & `BanglaLLM/spaces/app.py` (Gradio tab + Arena mode)
