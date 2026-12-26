"""Production CLI & Python API for Bengali ASR Punctuation Restoration.

Features:
  1. Sliding-Window Long-Transcript Chunker:
       Handles arbitrarily long ASR transcripts (even 5,000+ words!) on Torsa-54M's
       1,024-token context by splitting into overlapping windows (`chunk_words=90`,
       `overlap_words=15`) and stitching at the midpoint of each overlap with ZERO
       dropped or duplicated words!
  2. Word-Preserving Guard (enabled by default):
       Guarantees 100.0% verbatim preservation of every ASR input word while applying
       all 9 Bengali punctuation & formatting marks (। , ? ! : ; - — ").
  3. Supports Full SFT checkpoints, LoRA adapters, Hugging Face repos, interactive REPL,
     single-line `--text`, or batch `--file`.

Usage:
    python scripts/infer_punct.py --self-test
    python scripts/infer_punct.py --model ckpt_torsa_punct/best_hf --text "আজ সকালে বৃষ্টি হয়েছে আপনি কি ছাতা নিয়েছেন"
    python scripts/infer_punct.py --model ASPal8/torsa-54m-base --adapter ckpt_torsa_lora/best_adapter --interactive
    python scripts/infer_punct.py --model ckpt_torsa_punct/best_hf --file transcript.txt --out restored.txt
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Callable

import torch

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from punct_utils import (
    DEFAULT_INSTRUCTION,
    WordSlot,
    apply_word_preserving_guard,
    extract_word_slots,
    format_inference_prompt,
    render_word_slots,
    resolve_spm_path,
)


def restore_long_text_with_sliding_window(
    raw_asr: str,
    restore_chunk_fn: Callable[[str], str],
    chunk_words: int = 90,
    overlap_words: int = 15,
    use_guard: bool = True,
) -> str:
    """Restore punctuation on arbitrarily long Bengali ASR text with overlapping windows.

    Why midpoint overlap stitching works cleanly:
      - Window 1 processes words [0 .. 90].
      - Window 2 processes words [75 .. 165].
      - On the 15-word overlap [75 .. 90], Window 1 loses right-context near word 89,
        while Window 2 loses left-context near word 75.
      - Splitting the overlap at the midpoint (keep Window 1 up to 82, Window 2 from 82)
        ensures EVERY word is punctuated with rich left AND right context!
      - Because Word-Preserving Guard aligns each window 1-to-1 with its input words,
        the merged word sequence is 100% exact with zero duplication or drift.
    """
    words = raw_asr.strip().split()
    if not words:
        return ""

    if len(words) <= chunk_words:
        pred = restore_chunk_fn(" ".join(words))
        return apply_word_preserving_guard(" ".join(words), pred) if use_guard else pred

    stride = max(1, chunk_words - overlap_words)
    half_ov = overlap_words // 2

    merged_slots: list[WordSlot] = []
    start = 0
    window_idx = 0

    while start < len(words):
        end = min(len(words), start + chunk_words)
        chunk_words_slice = words[start:end]
        chunk_text = " ".join(chunk_words_slice)

        pred = restore_chunk_fn(chunk_text)
        # Always align chunk words 1-to-1 before stitching so overlap boundaries match exact word indices
        guarded = apply_word_preserving_guard(chunk_text, pred)
        chunk_slots = extract_word_slots(guarded)

        # Determine exact slice [keep_lo : keep_hi] inside this window to append
        keep_lo = 0 if window_idx == 0 else min(half_ov, len(chunk_slots))
        keep_hi = len(chunk_slots) if end == len(words) else max(keep_lo, len(chunk_slots) - (overlap_words - half_ov))

        merged_slots.extend(chunk_slots[keep_lo:keep_hi])
        if end == len(words):
            break
        start += stride
        window_idx += 1

    # Re-balance quotes globally if an odd quote survived across a window boundary
    quote_positions = []
    for idx, sl in enumerate(merged_slots):
        if '"' in sl.pre:
            quote_positions.append((idx, "pre"))
        if '"' in sl.post:
            quote_positions.append((idx, "post"))
    if len(quote_positions) % 2 == 1:
        last_idx, side = quote_positions[-1]
        if side == "pre":
            merged_slots[last_idx].pre = merged_slots[last_idx].pre.replace('"', "")
        else:
            merged_slots[last_idx].post = merged_slots[last_idx].post.replace('"', "")

    return render_word_slots(merged_slots)


class BengaliPunctuationRestorer:
    """Reusable inference wrapper for Torsa-54M / Ajoy-150M punctuation models."""

    def __init__(
        self,
        model_path: str,
        adapter_path: str | None = None,
        tokenizer_path: str | None = None,
        instruction: str = DEFAULT_INSTRUCTION,
        device: str | None = None,
        chunk_words: int = 90,
        overlap_words: int = 15,
        use_guard: bool = True,
    ):
        import sentencepiece as spm
        from transformers import AutoModelForCausalLM

        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.instruction = instruction
        self.chunk_words = chunk_words
        self.overlap_words = overlap_words
        self.use_guard = use_guard

        tok_src = tokenizer_path
        if tok_src is None and adapter_path and (Path(adapter_path) / "spm.model").is_file():
            tok_src = str(Path(adapter_path) / "spm.model")
        spm_path = resolve_spm_path(model_path, tok_src)
        self.sp = spm.SentencePieceProcessor(model_file=str(spm_path))
        self.im_end_id = self.sp.piece_to_id("<|im_end|>")

        self.dtype = (
            torch.bfloat16
            if (self.device == "cuda" and torch.cuda.is_bf16_supported())
            else (torch.float16 if self.device == "cuda" else torch.float32)
        )
        model = AutoModelForCausalLM.from_pretrained(model_path, torch_dtype=self.dtype).to(self.device)
        if adapter_path:
            from peft import PeftModel

            model = PeftModel.from_pretrained(model, adapter_path).merge_and_unload()
        model.eval()
        model.config.use_cache = True
        self.model = model

    @torch.no_grad()
    def _restore_chunk(self, chunk_text: str) -> str:
        prompt = format_inference_prompt(chunk_text, instruction=self.instruction)
        prompt_ids = self.sp.encode(prompt)
        raw_len = max(1, len(self.sp.encode(chunk_text)))
        max_new = min(512, max(24, int(raw_len * 1.30) + 16))
        x = torch.tensor([prompt_ids], dtype=torch.long, device=self.device)

        with torch.autocast("cuda", dtype=self.dtype, enabled=(self.device == "cuda")):
            y = self.model.generate(
                x,
                max_new_tokens=max_new,
                do_sample=False,
                eos_token_id=[self.im_end_id, self.sp.eos_id()],
                pad_token_id=self.sp.pad_id(),
            )
        reply_ids = y[0, x.shape[1] :].tolist()
        for stop_id in (self.im_end_id, self.sp.eos_id()):
            if stop_id in reply_ids:
                reply_ids = reply_ids[: reply_ids.index(stop_id)]
        return self.sp.decode(reply_ids).strip()

    def restore(self, raw_asr: str) -> str:
        # Preserve explicit paragraph breaks if input has multiple lines
        paragraphs = raw_asr.split("\n")
        out_paras = []
        for para in paragraphs:
            stripped = para.strip()
            if not stripped:
                out_paras.append("")
                continue
            out_paras.append(
                restore_long_text_with_sliding_window(
                    stripped,
                    self._restore_chunk,
                    chunk_words=self.chunk_words,
                    overlap_words=self.overlap_words,
                    use_guard=self.use_guard,
                )
            )
        return "\n".join(out_paras)


def run_self_test() -> None:
    print("Running infer_punct.py sliding-window self-tests...")
    # Build a synthetic 230-word Bengali ASR transcript and verify 100% lossless stitching!
    base_sent = "আজ সকালে কলকাতায় প্রবল বৃষ্টি হয়েছে তবে বিকেলে রোদ উঠবে বলে আবহাওয়া দপ্তর জানিয়েছে আপনি কি ছাতা নিয়েছেন"
    long_raw = " ".join([base_sent] * 12)  # 12 * 19 = 228 words
    expected_words = long_raw.split()

    # Mock chunk restorer that adds commas every 5th word and dari every 10th word (and even mutates word #3!)
    def mock_chunk_fn(chunk: str) -> str:
        ws = chunk.split()
        out = []
        for idx, w in enumerate(ws):
            w_mut = "ভুলশব্দ" if idx == 3 else w  # Simulate a rare model hallucination
            if (idx + 1) % 10 == 0:
                out.append(w_mut + "।")
            elif (idx + 1) % 5 == 0:
                out.append(w_mut + ",")
            else:
                out.append(w_mut)
        return " ".join(out)

    restored = restore_long_text_with_sliding_window(
        long_raw, mock_chunk_fn, chunk_words=60, overlap_words=12, use_guard=True
    )
    restored_words = [s.word for s in extract_word_slots(restored)]
    assert restored_words == expected_words, f"Word mismatch! {len(restored_words)} vs {len(expected_words)}"
    assert "ভুলশব্দ" not in restored, "Word-Preserving Guard should have blocked the hallucinated word!"
    assert "।" in restored and "," in restored, "Expected restored punctuation marks!"
    print(f"All infer_punct.py self-tests PASSED! ({len(expected_words)} words stitched with 100.0% WPR)")


def main() -> None:
    parser = argparse.ArgumentParser(description="Restore Bengali punctuation & formatting on raw ASR text.")
    parser.add_argument("--model", default=None, help="HF repo ID or local checkpoint directory.")
    parser.add_argument("--adapter", default=None, help="Optional LoRA adapter directory.")
    parser.add_argument("--tokenizer", default=None, help="Optional explicit spm.model path.")
    parser.add_argument("--text", default=None, help="Raw unpunctuated Bengali text to restore.")
    parser.add_argument("--file", default=None, help="Path to UTF-8 text file of raw ASR transcript.")
    parser.add_argument("--out", default=None, help="Optional output file path (when using --file).")
    parser.add_argument("--interactive", action="store_true", help="Interactive REPL mode.")
    parser.add_argument("--chunk-words", type=int, default=90)
    parser.add_argument("--overlap-words", type=int, default=15)
    parser.add_argument("--no-guard", action="store_true", help="Disable Word-Preserving Guard (show raw model output).")
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()

    if args.self_test:
        run_self_test()
        return

    if not args.model:
        raise SystemExit("Please pass --model (or --self-test).")

    restorer = BengaliPunctuationRestorer(
        model_path=args.model,
        adapter_path=args.adapter,
        tokenizer_path=args.tokenizer,
        chunk_words=args.chunk_words,
        overlap_words=args.overlap_words,
        use_guard=not args.no_guard,
    )

    if args.text:
        print(restorer.restore(args.text))
    elif args.file:
        raw = Path(args.file).read_text(encoding="utf-8")
        restored = restorer.restore(raw)
        if args.out:
            Path(args.out).write_text(restored, encoding="utf-8")
            print(f"Saved restored transcript to {args.out}")
        else:
            print(restored)
    elif args.interactive:
        print("=== Bengali ASR Punctuation Restorer (type 'quit' to exit) ===")
        while True:
            try:
                line = input("\nRaw ASR > ").strip()
            except EOFError:
                break
            if not line or line.lower() in ("quit", "exit", "/quit"):
                break
            print("Restored>", restorer.restore(line))
    else:
        raise SystemExit("Provide --text, --file, or --interactive.")


if __name__ == "__main__":
    main()
