# Bengali ASR Punctuation & Formatting Restorer

[![License: Apache-2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Models on HF](https://img.shields.io/badge/HuggingFace-ASPal8%2Fajoy--150m--bn--punct-yellow)](https://huggingface.co/ASPal8/ajoy-150m-bn-punct)
[![Fast Model on HF](https://img.shields.io/badge/HuggingFace-ASPal8%2Ftorsa--54m--bn--punct-orange)](https://huggingface.co/ASPal8/torsa-54m-bn-punct)

Restores rich Bengali punctuation and formatting (**`।`, `,`, `?`, `!`, `:`, `;`, `-`, `—`, `"`**) on raw unpunctuated Speech-to-Text (ASR) transcripts from Whisper, IndicConformer, or Google STT — fine-tuned from the from-scratch **BanglaLLM Nadi Series** ([`ASPal8/torsa-54m-base`](https://huggingface.co/ASPal8/torsa-54m-base) & [`ASPal8/ajoy-150m-base`](https://huggingface.co/ASPal8/ajoy-150m-base)).

Both models include **`bf16` PyTorch safetensors** AND **dynamic Q8 ONNX (`onnx/model_quantized.onnx`)** (~55 MB for Torsa-54M, ~150 MB for Ajoy-150M) for fast CPU or 100% in-browser `Transformers.js` deployment!

---

## Live Example

- **Raw ASR Input:**
  `আজ সকালে কলকাতায় প্রবল বৃষ্টি হয়েছে তবে বিকেলে রোদ উঠবে বলে আবহাওয়া দপ্তর জানিয়েছে আপনি কি ছাতা নিয়ে বেরিয়েছেন`
- **Restored Output:**
  `আজ সকালে কলকাতায় প্রবল বৃষ্টি হয়েছে, তবে বিকেলে রোদ উঠবে বলে আবহাওয়া দপ্তর জানিয়েছে। আপনি কি ছাতা নিয়ে বেরিয়েছেন?`

---

## Pretrained Models on Hugging Face Hub

| Model | Params | Size (`bf16` / `Q8 ONNX`) | Training Recipe | Recommended Use |
| :--- | :---: | :---: | :--- | :--- |
| **[`ASPal8/ajoy-150m-bn-punct`](https://huggingface.co/ASPal8/ajoy-150m-bn-punct)** | `149.1M` | `298 MB` / `~150 MB` | Full SFT (2 epochs, 90k pairs) | **Highest precision & cleanest `।` / `?` / WPR** |
| **[`ASPal8/torsa-54m-bn-punct`](https://huggingface.co/ASPal8/torsa-54m-bn-punct)** | `54.5M` | `109 MB` / **`~55 MB`** | Full SFT + Stage-2 Weighted Polish | **Ultra-fast CPU / Browser WASM (`40+ words/s`)** |

---

## Benchmark Results (200 Held-Out Bengali Test Paragraphs)

| Model / Experiment | Params | Core-4 Macro-F1 (`।,? !`) | Full-9 Macro-F1 | `।` F1 | `,` F1 | `?` F1 | `!` F1 | `:` F1 | Raw WPR | Guarded WPR | Speed (L4) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `torsa-54m-base` *(Zero-Shot)* | `54.5M` | `0.0116` | `0.0086` | `0.023` | `0.023` | `0.000` | `0.000` | `0.000` | `18.59%` | `99.99%` | `30.6 w/s` |
| `ajoy-150m-base` *(Zero-Shot)* | `149.1M` | `0.0449` | `0.0334` | `0.057` | `0.034` | `0.089` | `0.000` | `0.105` | `22.58%` | `99.99%` | `20.6 w/s` |
| `torsa-54m-punct` *(v1 Full SFT)* | `54.5M` | `0.5313` | `0.4156` | `0.818` | `0.567` | `0.640` | `0.100` | — | `99.16%` | `99.99%` | `41.1 w/s` |
| **`torsa-54m-bn-punct` *(v2 Polish — Live)*** | `54.5M` | **`0.5815`** | **`0.4494`** | `0.817` | **`0.601`** | **`0.644`** | **`0.265`** | — | `98.85%` | `99.99%` | **`40.3 w/s`** |
| **`ajoy-150m-bn-punct` *(v1 Full SFT — Live)*** | `149.1M` | `0.5932` | **`0.4417`** | **`0.845`** | `0.643` | **`0.690`** | `0.195` | `0.743` | **`99.20%`** | **`99.99%`** | `27.9 w/s` |
| `ajoy-150m-v2-polish` *(Stage-2 Ablation)* | `149.1M` | **`0.5976`** | `0.4408` | `0.828` | `0.643` | `0.629` | **`0.289`** | **`0.765`** | `98.15%` | `99.99%` | `27.6 w/s` |

**Key Engineering Findings:**
- **Full SFT vs. LoRA (`r=16`):** On 90k pairs, Full SFT outperformed LoRA (`r=16`) on `Torsa-54M` by `+7.2` Full-9 F1 points (`0.556` vs. `0.484` val) and `+2.5%` Raw WPR (`99.45%` vs. `96.89%`).
- **Stage-2 Punctuation-Weighted Polish (`--punct-loss-weight`):** Lifted `Torsa-54M` by **`+5.0` Core-4 F1** (`0.531 → 0.582`) and **`+3.4` Full-9 F1** — nearly matching 150M Ajoy at 3× smaller size! On 150M Ajoy, weighted loss boosted `!` (`+9.4` pts) and `:` (`+2.2` pts) with a small precision trade-off on `।`/`?`, so `Ajoy v1` remains the cleanest live 150M release.

---

## Key Engineering Features

1. **100% Free Self-Supervised Data (`scripts/build_dataset.py` & `scripts/build_polish_dataset.py`):**
   - Streams clean Bengali Wikipedia + FineWeb-2 (`ben_Beng`) with Bengali-safe NFC (preserves ZWJ/ZWNJ like `র‍্যাব`), explicit Assamese (`ৰ`, `ৱ`) removal, Wikipedia footer/citation stripping, and decimal/abbreviation protection (`৭.২`, `ড.`).
   - Replaces compound hyphens with spaces (`মা-বাবা` → `মা বাবা`) to match real Whisper/IndicConformer output.
   - Splits `train / val / test` at the **document level** (zero article leakage!).
2. **Causal Seq2Seq + Answer-Only `-100` Masking + Optional Punctuation-Weighted Loss (`scripts/train_punct.py`):**
   - Gives decoder-only `Qwen3` full bidirectional visibility over the entire unpunctuated prompt before generating the first token.
   - Supports both `--mode full` and `--mode lora` (`r=16`), length-bucketed batching, live greedy Core-4/Full-9 F1 & WPR checkpointing, and opt-in `--punct-loss-weight` (`2.0×–5.5×` on rare punctuation pieces).
3. **Production-Safe Long-Transcript Inference (`scripts/infer_punct.py`):**
   - **Word-Preserving Guard (`apply_word_preserving_guard`):** Projects *only* predicted punctuation onto untouched ASR input words via `SequenceMatcher` — guaranteeing **100.0% verbatim word preservation**!
   - **Midpoint Sliding-Window Overlap Stitcher:** Punctuates arbitrarily long ASR transcripts (5,000+ words) cleanly on a `1,024`-token model with zero dropped or duplicated words.

---

## Quickstart

### 1. Install & Verify Locally (No GPU Needed)
```bash
git clone https://github.com/AnandaSP/bn-asr-punctuation.git
cd bn-asr-punctuation
pip install -r requirements.txt

# Run all 7 offline unit self-tests
python scripts/punct_utils.py
python scripts/build_dataset.py --self-test
python scripts/build_polish_dataset.py --self-test
python scripts/train_punct.py --self-test
python scripts/eval_punct.py --self-test
python scripts/infer_punct.py --self-test
python scripts/export_and_publish.py --self-test
```

### 2. Restore Bengali Text Directly From Hugging Face Hub
```bash
# Flagship 150M model (highest accuracy)
python scripts/infer_punct.py \
  --model ASPal8/ajoy-150m-bn-punct \
  --text "আজ সকালে কলকাতায় প্রবল বৃষ্টি হয়েছে তবে বিকেলে রোদ উঠবে আপনি কি ছাতা নিয়ে বেরিয়েছেন"

# Ultra-fast 54M model (great on CPU!)
python scripts/infer_punct.py \
  --model ASPal8/torsa-54m-bn-punct \
  --interactive
```

### 3. Reproduce Training End-to-End on Google Colab
- **v1 End-to-End (CPU Data Build → GPU Train/Eval → Q8 ONNX Hub):** [`notebooks/01_train_and_eval_punct_clean.ipynb`](notebooks/01_train_and_eval_punct_clean.ipynb)
- **v2 Stage-2 Rich-Punctuation Polish:** [`notebooks/02_v2_rich_punctuation_polish.ipynb`](notebooks/02_v2_rich_punctuation_polish.ipynb)

---

## Repository Structure

```text
01_bn_asr_punctuation/
├── README.md                                  # Overview, benchmarks & quickstart
├── LEARNING_GUIDE.md                          # Deep conceptual handbook + 8 ML interview Q&As
├── HANDOFF.md                                 # Architecture decisions & experiment log
├── LICENSE                                    # Apache-2.0
├── requirements.txt
├── configs/
│   ├── torsa_54m_punct.yaml                   # Torsa-54M-Base config (54.5M, Full SFT default)
│   └── ajoy_150m_punct.yaml                   # Ajoy-150M-Base config (149.1M, 2 epochs)
├── prompts/
│   └── asr_test_samples.json                  # 20 diverse spoken Bengali ASR test cases
├── scripts/
│   ├── punct_utils.py                         # Normalizer, Rich-9 stripper, WordSlot scorer & 100% WPR guard
│   ├── build_dataset.py                       # Self-supervised 90k v1 dataset builder
│   ├── build_polish_dataset.py                # Leak-free 30k Stage-2 rich-punctuation polish builder
│   ├── train_punct.py                         # Full SFT / LoRA trainer + opt-in --punct-loss-weight
│   ├── eval_punct.py                          # Per-mark P/R/F1, Core-4/Full-9 F1, WPR & --compare
│   ├── infer_punct.py                         # Production CLI + sliding-window chunker + guard
│   └── export_and_publish.py                  # HF Hub uploader + Model Card + Q8 ONNX export
└── notebooks/
    ├── 01_train_and_eval_punct_clean.ipynb    # Clean reproducible v1 Colab notebook
    └── 02_v2_rich_punctuation_polish.ipynb    # Dedicated Stage-2 v2 Polish notebook
```

---

## License

Released under the **Apache-2.0** license. Built on top of the open-source [BanglaLLM (Nadi Series)](https://github.com/AnandaSP/BanglaLLM).
