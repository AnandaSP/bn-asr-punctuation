# Learning Guide — Project 1: Bengali ASR Punctuation & Formatting Restorer

> **Goal:** Understand every ML, NLP, data-engineering, and production systems decision behind this project — with zero assumed knowledge — so you can explain, defend, and adapt it in interviews and real-world apps.

---

## 1. Why Build a 54M Specialist Model Instead of Prompting GPT-4 / Gemini?

Speech-to-Text (ASR) systems like Whisper, IndicConformer, or live call-center pipelines often emit raw walls of text with **no punctuation**:
> `আজ সকালে কলকাতায় প্রবল বৃষ্টি হয়েছে তবে বিকেলে রোদ উঠবে আপনি কি ছাতা নিয়ে বেরিয়েছেন`

Why don't companies just send every live ASR stream to a giant 70B+ LLM?
1. **Latency:** Real-time captions or voice assistants need punctuation in **< 50–150 ms**, not 2 seconds over a network API.
2. **Cost & Privacy:** Running `Torsa-54M` locally on a cheap CPU (or even **inside the user's browser** at ~55 MB Q8 ONNX!) costs **$0 per token** and keeps sensitive voice transcripts (medical, customer support, personal voice notes) completely private.
3. **Predictability:** A narrow specialist model trained purely on `(raw_asr -> punctuated)` doesn't get chatty, doesn't add `"অবশ্যই! এখানে বিরামচিহ্ন দেওয়া হলো:"`, and preserves the exact spoken words.

**Key Portfolio Takeaway:** Giant LLMs win on open-ended reasoning; **54M–150M specialist models win on narrow, high-volume production pipelines!**

---

## 2. Why Start From `Torsa-54M-Base` (Not `Torsa-54M-Chat`)?

Both models share the exact same pretraining knowledge (`1.31B` Bengali+English tokens), **but**:
- `Torsa-54M-Chat` was instruction-tuned to **answer questions**. When an ASR transcript ends with `"আপনি কি ছাতা নিয়ে বেরিয়েছেন"`, a chat model has a strong prior to *reply* `"হ্যাঁ, আমি ছাতা নিয়েছি"` instead of copying the sentence and appending `?`.
- `Torsa-54M-Base` has pure Bengali grammar, clause structure, and punctuation priors without conversational bias — making it the cleanest foundation for any Track B specialist task!

---

## 3. Architecture Choice: Causal Seq2Seq vs. Token Classification (Classic Interview Question!)

Normally, punctuation restoration is framed in two ways:

### Option A: Encoder Token Classification (e.g., BERT / XLM-R)
- Each word gets a classification label `{NONE, ।, ,, ?, !}` in **1 single forward pass**.
- Works great on **bidirectional encoders** (BERT sees both left AND right words simultaneously).
- **Why it does NOT work naively on `Torsa-54M` / `Ajoy-150M`:**
  - `Torsa` and `Ajoy` are **causal (decoder-only) transformers** (`Qwen3ForCausalLM`).
  - With causal attention, token $t$ can only attend to tokens $0 \dots t$ — it **cannot see word $t+1$**!
  - In `"তুমি যাবে তবে আমাকে জানিও"`, deciding whether to put `,` after `যাবে` depends heavily on seeing `তবে` right after it!

### Option B: Generative Seq2Seq via ChatML (What We Built!)
```text
<|im_start|>user
বিরামচিহ্ন বসাও:
{raw_asr}<|im_end|>
<|im_start|>assistant
{punctuated}<|im_end|>
```
- **Why this solves the causal visibility problem completely:**
  - Before generating the **very first** assistant token, the model processes the **entire user prompt**!
  - Therefore, every generated token has **full attention over the entire unpunctuated sentence (both left and right context)**!
- **Extra bonuses:**
  1. Handles **rich formatting** beyond single trailing tags — compound hyphens (`মা বাবা` → `মা-বাবা`), paired quotes (`"..."`), and clause dashes (`—`).
  2. Zero architecture changes — plugs straight into your existing `Qwen3` PyTorch, LoRA, and Q8 ONNX web pipeline!

---

## 4. Self-Supervised Data Engineering (Where Real Models Win or Lose)

You don't need expensive human annotators to build a punctuation dataset — clean published Bengali text **already has human-written punctuation!** You simply strip the punctuation to synthesize the input `X` and keep the original clean text as target `Y`.

However, **naive stripping fails in production**. Here are the 5 traps we solved in `scripts/build_dataset.py` and `scripts/punct_utils.py`:

1. **The Wikipedia `?` / `!` Scarcity Trap:**
   - Wikipedia is ~95% declarative (`।` and `,`) and almost zero `?` or `!`.
   - **Fix:** Mix 3 complementary sources — **Wikipedia** (clean prose) + **Bengali Wikisource** (dialogues rich in `?`, `!`, `—`, `"`) + **FineWeb-2 `ben_Beng`** (modern web/news/Q&A) — AND **stratify** the 90k training split so at least **22%** of chunks have `?`, **12%** have `!`, and **20%** have rich formatting (`:`, `;`, `-`, `—`, `"`).
2. **Compound Hyphen Restoration (`দিন-রাত` → `দিন রাত`):**
   - If you just deleted `-`, `"দিন-রাত"` would turn into `"দিনরাত"` (one mashed word), which is NOT what ASR produces!
   - **Fix:** `strip_punctuation_for_asr()` replaces compound hyphens with a **space** (`"দিন রাত"`), matching real Whisper/IndicConformer output so the model learns to re-join compound Bengali words!
3. **Preserving Real Decimals & Abbreviations:**
   - Converting every ASCII `.` blindly into `।` would destroy `"৭.২ শতাংশ"` → `"৭।২ শতাংশ"` and `"ড. সেন"` → `"ড। সেন"`!
   - **Fix:** `_normalize_ascii_periods()` only maps stray sentence-ending `.` after multi-character Bengali words to `।`, while protecting decimals (`[0-9০-৯]\.[0-9০-৯]`) and abbreviations (`ড.`, `মো.`, `Dr.`).
4. **Blocking Wikipedia Markup Hallucinations:**
   - Citations (`[১]`, `[২]`) are stripped cleanly; paragraphs with parentheses `(১৮৬১-১৯৪১)`, unbalanced quotes, or Assamese `[ৰৱ]` are dropped so the model never hallucinates brackets on spoken audio.
5. **Document-Level Hash Splitting (`doc_split_bucket`):**
   - Splitting paragraphs randomly puts paragraph 1 of an article in `train` and paragraph 2 in `test` (data leakage!).
   - Hashing each document (`md5(source:first_400_chars) % 100`) guarantees **all chunks from the same article stay in the exact same split** (`92% train / 4% val / 4% test`).

---

## 5. Training Mechanics: `-100` Masking, Context Budget & Full SFT vs. LoRA

### A. Answer-Only `-100` Loss Masking
In PyTorch `nn.CrossEntropyLoss(ignore_index=-100)`:
- Prompt tokens (`<|im_start|>user\nবিরামচিহ্ন বসাও:\n...<|im_end|>\n<|im_start|>assistant\n`) get label **`-100`** → zero gradient, zero wasted capacity!
- Only the restored Bengali output tokens + `<|im_end|>` get real token IDs as labels.
- **Subtle safety rule in `train_punct.py`:** Unlike chat SFT (where truncating a long answer might still be okay), **we DROP any example whose `prompt + target > max_seq_len` (`768`)** instead of slicing it — because slicing off the final `।` or `?` teaches the model to stop mid-sentence without punctuation!

### B. Exact Context-Window Math
- `Torsa-54M` has `max_position_embeddings = 1,024`, and Bengali fertility is **`1.233` tokens/word**.
- For a `120`-word ASR chunk:
  - Prompt overhead ≈ `20` tokens
  - Input (`120` words × `1.233`) ≈ `148` tokens
  - Output (`120` words + ~15 punctuation tokens) ≈ `165` tokens
  - **Total ≈ `333` tokens** — fits easily inside `768` (`1,024` max) with plenty of safety margin!

### C. Full SFT vs. LoRA (`r=16`) Math
In **LoRA (Low-Rank Adaptation)**, for every frozen weight matrix $W \in \mathbb{R}^{d_{\text{out}} \times d_{\text{in}}}$, we learn two tiny matrices $A \in \mathbb{R}^{r \times d_{\text{in}}}$ and $B \in \mathbb{R}^{d_{\text{out}} \times r}$:

$$W_{\text{effective}} = W_{\text{frozen}} + \frac{\alpha}{r} \, B A$$

For `Torsa-54M` (`12` layers, $h=512$, $d_{kv}=256$, $d_{\text{mlp}}=1536$) with $r=16$ across all 7 linear layers:
- Per layer: $16 \times [(512+512)\times 2 + (512+256)\times 2 + (512+1536)\times 3] = 155{,}648$ params
- Across 12 layers: **`1,867,776` trainable params (`1.87M` = `3.4%` of `54.54M`)** → **`~3.7 MB` in `bf16`**!
- **Why Full SFT is default for `Torsa-54M`:** 54M is tiny (~110 MB) and 90k pairs is plenty of data to tune all 54.5M weights for maximum F1.
- **Why LoRA is default for `Ajoy-150M` (and supported via `--mode lora` on Torsa):** Keeps adapter size tiny (~4–11 MB) for multi-adapter serving, prevents overfitting on smaller datasets, and can still be fused via `merge_and_unload()` with **zero inference latency overhead**!

---

## 6. Evaluation Rigor: Why Perplexity Alone Is NOT Enough!

A model can have low token perplexity (`val_ppl = 1.15`) simply because 90% of tokens are easy word copies — **while still getting `?` and `!` completely wrong!**

That's why `eval_punct.py` evaluates **real end-to-end greedy generations** with two task-specific metrics:

### 1. Word-Aligned Per-Mark Precision, Recall & F1
Using `WordSlot(word, pre, post)` and `difflib.SequenceMatcher`:
- Every punctuated sentence is parsed losslessly into `(word, leading_marks, trailing_marks)` (splitting `মা-বাবা` into `('মা', '', '-')` + `('বাবা', '', '')`).
- Aligning `ref_words` vs `pred_words` gives exact **TP / FP / FN** for every mark even if the model accidentally inserted or dropped a word!
- We report **TWO macro summaries**:
  - **Core-4 Macro-F1 (`। , ? !`)** — industry-standard ASR benchmark.
  - **Full-9 Macro-F1 (`। , ? ! : ; - — "`)** — full rich-formatting benchmark.

### 2. Word Preservation Rate (WPR)
$$\text{WPR} = \frac{2 \times \text{Matched Words}}{|\text{Ref Words}| + |\text{Pred Words}|}$$

- Measures whether the generative model faithfully preserved every spoken ASR word without dropping, repeating, or hallucinating names.
- Target for **Raw Generation:** `>= 99.0%`.
- With our **Word-Preserving Guard:** **`100.0%` guaranteed!**

---

## 7. Production Systems Tricks You Built Here

### Trick 1: The Word-Preserving Guard (`apply_word_preserving_guard`)
Even a `99.5%` WPR model will misspell 1 rare person/place name every 200 words — unacceptable in legal, medical, or news ASR!
- **How our guard fixes it in ~20 lines:**
  1. Align `raw_asr_words` against `model_pred_words` via `SequenceMatcher`.
  2. Keep **100% of the untouched `raw_asr_words`**.
  3. Copy **only the predicted `pre` / `post` punctuation marks** onto the aligned raw words, and drop any orphan unbalanced quote.
- **Result:** Best of both worlds — generative bidirectional intelligence **AND** mathematically guaranteed zero word mutation!

### Trick 2: Midpoint Sliding-Window Overlap Stitching (`infer_punct.py`)
What happens when a podcast ASR transcript is **2,500 words** long, but `Torsa-54M` fits ~350 words per chunk?
- **Naive non-overlapping chunking (`[0..90]`, `[90..180]`) fails at boundaries:** word #89 has zero right-context and word #90 has zero left-context!
- **Midpoint overlap stitching (`chunk_words=90`, `overlap_words=15`):**
  - Window 1 processes `[0 .. 90]`; Window 2 processes `[75 .. 165]`.
  - On the overlap `[75 .. 90]`, we take Window 1's punctuation up to the midpoint (`82`) and Window 2's punctuation from `82` onward.
  - Every single word gets rich left AND right context — and because each window is guarded 1-to-1 to exact word indices, stitching is **100% lossless**!

### Trick 3: Dynamic Q8 ONNX Quantization (`~55 MB`)
- Converts `fp32` linear weights (4 bytes) → `QUInt8` (1 byte + scale/zero-point) with dynamic activation quantization.
- Shrinks `Torsa-54M` from `219 MB → 55.5 MB` (~4× smaller) with negligible logit error (`~3e-5` measured in Stage 3!), making free browser (`Transformers.js`) or cheap CPU serving effortless.

---

## 8. Stage-2 v2 Polish: Solving Rare-Mark Recall With Punctuation-Weighted Loss

After deploying v1 (`Ajoy-150M-bn-punct`), live testing revealed a classic real-world ML pattern:
- Frequent marks were strong: `।` F1 = **`0.845`**, `:` F1 = **`0.743`**, `?` F1 = **`0.690`**, `,` F1 = **`0.643`**, Raw WPR = **`99.20%`**.
- Rare marks (`"`, `!`, `—`, `;`) and **spoken Bengali compound hyphens** (`মা-বাবা`, `দিন-রাত`) had low recall (`!` recall = `0.12`).

**Why did this happen?**
1. **Token-Loss Dilution:** In a 45-word output (~55 tokens), ~50 tokens are easy verbatim word copies and `< 0.2%` of total tokens are `"` or `!`. Under standard unweighted Cross-Entropy, omitting a rare mark incurs tiny loss compared to risking a false positive.
2. **Noisy Hyphen Proxy:** Regex `[\u0980-\u09FF]` includes Bengali digits `০-৯` (`\u09E6-\u09EF`), so web hyphens were mostly date ranges (`১৯৭১-১৯৭৫`) or scraped list bullets (`-এখন`), not spoken Bengali dwandwa compounds (`[\u0981-\u09E3]{2,}-[\u0981-\u09E3]{2,}`).

**The 3-Part Stage-2 Polish Fix (`build_polish_dataset.py` + `--punct-loss-weight`):**
1. **Per-Token Punctuation-Weighted Loss:** Weight regular word tokens at `1.0×`, `। / ,` at `2.0×`, `? / : / -` at `3.5×`, and rare `! / " / — / ;` at `5.5×` — steering gradient updates directly onto punctuation boundaries without breaking verbatim copying!
2. **Targeted Rich-Mark Mining + 60 Curated Spoken Seeds:** Mine fresh leak-free chunks containing paired `"..."`, true Bengali-letter compound hyphens (`[\u0981-\u09E3]{2,}-[\u0981-\u09E3]{2,}`), `!`, `—`, `;`, `:` + 60 upsampled spoken Bengali seeds (100% disjoint from `val`, `test`, and `asr_test_samples.json`).
3. **50% v1 Replay + Gentle 1-Epoch Polish (`lr=1.5e-5`):** Start directly from v1 `best_hf/` and mix 50% v1 `punct_train.jsonl` replay so v1's strong `।`, `,`, `?`, `:` F1 never regresses!

---

## 9. Eight Interview Questions & Strong Answers (From This Project!)

1. **Q: Why didn't you attach a token-classification head to `Torsa-54M` instead of using generative Seq2Seq?**
   - *A:* `Torsa-54M` is a causal decoder (`Qwen3`), so token `t` cannot attend to token `t+1`. Punctuation heavily depends on right-context (e.g., seeing `তবে` or `কি` after a word). Generative ChatML Seq2Seq lets the model read the entire unpunctuated input before emitting the first output token, giving full bidirectional context while reusing the exact Qwen3 + ONNX + LoRA stack.
2. **Q: Generative models can hallucinate or alter spoken words in ASR. How did you prevent that in production?**
   - *A:* Three layers: (1) greedy decoding (`do_sample=False`), (2) tracking Word Preservation Rate (WPR) explicitly during training/eval, and (3) a deterministic `SequenceMatcher` Word-Preserving Guard that projects only predicted punctuation slots onto the untouched ASR words — guaranteeing `100.0%` WPR!
3. **Q: How did you handle extreme class imbalance for `?` and `!` in self-supervised punctuation data?**
   - *A:* Bengali Wikipedia is ~95% declarative (`।`, `,`). I mixed in Bengali Wikisource (dialogues) and FineWeb-2 (`ben_Beng`), and stratified the 90k training pool with explicit minimums (`>=22%` `?`, `>=12%` `!`, `>=20%` rich marks) while keeping document-level MD5 splitting so no article leaks across splits.
4. **Q: Why do you evaluate with both `Core-4 Macro-F1` and `Full-9 Macro-F1` instead of just perplexity or BLEU?**
   - *A:* Perplexity and BLEU are dominated by copying the 85–90% unchanged words, hiding poor punctuation recall. Word-aligned per-mark Precision/Recall/F1 isolates exact punctuation accuracy, `Core-4` gives an apples-to-apples standard ASR benchmark, and `Full-9` tracks rich formatting marks (`:`, `;`, `-`, `—`, `"`).
5. **Q: How does your `1,024`-context `54M` model punctuate a 5,000-word podcast transcript?**
   - *A:* Midpoint-cut sliding-window chunking (`90` words/window, `15`-word overlap). Each window is aligned 1-to-1 to its input words via the Word-Preserving Guard and stitched at `overlap // 2`, so boundary words always have both left and right context with zero word duplication or drops.
6. **Q: When would you pick Full SFT vs. LoRA (`r=16`) for a specialist model?**
   - *A:* For a tiny `54M` model with 90k training pairs, Full SFT updates all weights safely in ~15 min on an L4 for maximum F1. For larger models (`150M+`), smaller datasets (5k–20k), or multi-task serving (one shared base model + multiple ~4 MB adapters on a free HF Space), LoRA (`r=16` on all 7 linear layers) is ideal — and can still be merged via `merge_and_unload()` for zero-overhead ONNX export.
7. **Q: Why keep compound hyphens as spaces (`মা-বাবা` → `মা বাবা`) during synthetic ASR stripping?**
   - *A:* Real ASR engines don't output hyphens — they output space-separated words. Replacing `-` with a space (instead of deleting it into `মাবাবা`) makes synthetic training inputs match real Whisper/IndicConformer output distribution, teaching the model true Bengali compound restoration!
8. **Q: Why did you choose Q8 (`QUInt8`) ONNX instead of 4-bit (`Q4`) for `Torsa-54M`?**
   - *A:* Small models (54M) have much less parameter redundancy than 7B+ models, so aggressive 4-bit quantization degrades accuracy noticeably. Dynamic Q8 already shrinks `Torsa-54M` to `~55 MB` with max logit drift `~3e-5`, giving nearly lossless greedy punctuation predictions on CPU and in-browser WASM.
