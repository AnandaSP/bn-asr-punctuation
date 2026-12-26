"""Shared Bengali ASR punctuation utilities (normalization, stripping, alignment, scoring, guard).

Supports the Rich 9-Mark Bengali Punctuation Inventory:
  - Core-4 ASR marks : '।' (dari), ',' (comma), '?' (question), '!' (exclamation)
  - Rich-5 formatting: ':' (colon), ';' (semicolon), '-' (compound hyphen),
                       '—' (clause dash), '"' (normalized balanced quotes)

Key guarantees:
  1. Preserves Bengali ZWJ (U+200D) and ZWNJ (U+200C) (e.g., 'র‍্যাব') while applying NFC.
  2. Rejects Assamese-only characters ('ৰ', 'ৱ') from Bengali corpus streams.
  3. Preserves real decimal points ('৩.৫', '3.14') and abbreviations ('ড.', 'মো.') while
     normalizing stray sentence-ending ASCII '.' -> '।'.
  4. Provides 100% lossless word-slot parsing for:
       - Per-mark Precision / Recall / F1 via word-sequence alignment
       - Word Preservation Rate (WPR)
       - Production Word-Preserving Guard (guarantees 100.0% verbatim ASR words!)
"""

from __future__ import annotations

import difflib
import re
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

# ---------------------------------------------------------------------------
# Punctuation Inventory
# ---------------------------------------------------------------------------
CORE_MARKS: tuple[str, ...] = ("।", ",", "?", "!")
EXTRA_MARKS: tuple[str, ...] = (":", ";", "-", "—", '"')
ALL_MARKS: tuple[str, ...] = CORE_MARKS + EXTRA_MARKS
ALL_MARKS_SET: frozenset[str] = frozenset(ALL_MARKS)

DEFAULT_INSTRUCTION = "বিরামচিহ্ন বসাও:"

# Unicode ranges & cleaning regexes (matching BanglaLLM/scripts/clean_data.py)
BN_LO, BN_HI = 0x0980, 0x09FF
ASSAMESE_RE = re.compile(r"[\u09f0\u09f1]")  # ৰ and ৱ
URL_RE = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)
HTML_TAG_RE = re.compile(r"<[^>]{1,120}>")
JUNK_INVISIBLE_RE = re.compile(r"[\ufeff\u200b\u00ad]")  # Keeps ZWJ (200d) & ZWNJ (200c)!
WIKI_CITATION_RE = re.compile(r"\[\s*[০-৯0-9a-zA-Zক-হ,\-–\s]{1,16}\s*\]")
MULTI_SPACE_RE = re.compile(r"[ \t\f\v]+")

WIKI_FOOTER_RE = re.compile(
    r"^(আরও দেখুন|তথ্যসূত্র|বহিঃসংযোগ|পাদটীকা|গ্রন্থপঞ্জি|সহায়ক গ্রন্থপঞ্জি|"
    r"বহিঃসংযোগসমূহ|বিষয়শ্রেণী|See also|References|External links|Notes)\s*:?\s*$",
    re.IGNORECASE,
)

# Common short Bengali / English titles where a trailing '.' is an abbreviation, NOT a full stop
ABBREV_WORDS: frozenset[str] = frozenset(
    {
        "ড", "ডা", "মো", "মোঃ", "মি", "মিসেস", "প্র", "প্রো", "অধ্যা", "খ্রি", "খ্রিস্টপূর্ব",
        "নং", "সং", "পৃ", "অধ", "ইং", "বাং", "ডঃ", "জন", "সে", "কি",
        "Dr", "Mr", "Mrs", "Ms", "Prof", "St", "vs", "etc", "Jr", "Sr", "No",
    }
)

# Leading/trailing mark sets on whitespace tokens
LEADING_PUNCT = frozenset({'"', "—"})
TRAILING_PUNCT = frozenset({"।", ",", "?", "!", ":", ";", '"', "—"})

# Bengali letters/digits for stray ASCII period -> dari detection
BN_CHAR_CLASS = r"[\u0980-\u09FF]"
STRAY_ASCII_PERIOD_RE = re.compile(rf"({BN_CHAR_CLASS}{{2,}}|\u0980-\u09FF)\.(?=\s|$|[\"'])")
ELLIPSIS_RE = re.compile(r"(?:\.{2,}|…+|।{2,})")


# ---------------------------------------------------------------------------
# ChatML Prompt Helpers (shared by build_dataset, train, eval, infer)
# ---------------------------------------------------------------------------
def format_punct_messages(
    raw_asr: str,
    punctuated: str | None = None,
    instruction: str = DEFAULT_INSTRUCTION,
) -> list[dict[str, str]]:
    msgs = [{"role": "user", "content": f"{instruction}\n{raw_asr}"}]
    if punctuated is not None:
        msgs.append({"role": "assistant", "content": punctuated})
    return msgs


def format_inference_prompt(raw_asr: str, instruction: str = DEFAULT_INSTRUCTION) -> str:
    return f"<|im_start|>user\n{instruction}\n{raw_asr}<|im_end|>\n<|im_start|>assistant\n"


# ---------------------------------------------------------------------------
# Tokenizer Loader (works with local path OR Hugging Face repo ID!)
# ---------------------------------------------------------------------------
def resolve_spm_path(model_or_path: str, explicit_tokenizer: str | None = None) -> Path:
    """Locate `spm.model` locally or download it from a Hugging Face model repo."""
    if explicit_tokenizer:
        p = Path(explicit_tokenizer)
        if p.is_file():
            return p
        if (p / "spm.model").is_file():
            return p / "spm.model"
        raise FileNotFoundError(f"Tokenizer not found at {explicit_tokenizer}")

    local = Path(model_or_path)
    for cand in (local / "spm.model", local / "best_hf" / "spm.model", local / "hf" / "spm.model", local.parent / "spm.model"):
        if cand.is_file():
            return cand

    # Fall back to downloading spm.model from Hugging Face Hub (e.g., ASPal8/torsa-54m-base)
    from huggingface_hub import hf_hub_download

    downloaded = hf_hub_download(repo_id=model_or_path, filename="spm.model")
    return Path(downloaded)


# ---------------------------------------------------------------------------
# Text Cleaning & Canonical Bengali Punctuation Normalization
# ---------------------------------------------------------------------------
def strip_wiki_footers(text: str) -> str:
    kept = []
    for line in text.split("\n"):
        if WIKI_FOOTER_RE.match(line.strip()):
            break
        kept.append(line)
    return "\n".join(kept).strip()


def has_assamese(text: str) -> bool:
    return bool(ASSAMESE_RE.search(text))


def bengali_alpha_ratio(text: str) -> tuple[float, int]:
    """Return (bn_alpha_ratio, bn_alpha_count) over all alphabetic characters."""
    total_alpha = 0
    bn_alpha = 0
    for ch in text:
        if ch.isalpha():
            total_alpha += 1
            code = ord(ch)
            if BN_LO <= code <= BN_HI:
                bn_alpha += 1
    return (bn_alpha / max(total_alpha, 1)), bn_alpha


def _normalize_ascii_periods(text: str) -> str:
    """Convert stray sentence-ending ASCII '.' after Bengali words into '।', keeping decimals & abbreviations."""
    out_tokens = []
    for tok in text.split(" "):
        if tok.endswith(".") and not tok.endswith(".."):
            stem = tok[:-1]
            # Preserve abbreviations (ড., মো., Dr.) and single-char initials
            if stem in ABBREV_WORDS or len(stem) <= 1:
                out_tokens.append(tok)
                continue
            # Preserve decimal/version numbers like 3.5 or ৩.৫
            if re.search(r"[0-9০-৯]\.[0-9০-৯]", tok):
                out_tokens.append(tok)
                continue
            # If the word ends with a Bengali character (letter/matra/sign), map '.' -> '।'
            if stem and (BN_LO <= ord(stem[-1]) <= BN_HI):
                out_tokens.append(stem + "।")
                continue
        out_tokens.append(tok)
    return " ".join(out_tokens)


def normalize_bengali_punctuation(text: str) -> str:
    """Canonicalize Bengali punctuation to the clean Rich 9-mark inventory.

    Preserves ZWJ/ZWNJ, removes Wikipedia citations, normalizes quotes/dashes/repeated
    punctuation, standardizes spacing around marks, and maps stray sentence '.' -> '।'.
    """
    s = text.replace("\r\n", "\n").replace("\r", "\n")
    s = URL_RE.sub("", s)
    s = HTML_TAG_RE.sub("", s)
    s = JUNK_INVISIBLE_RE.sub("", s)
    s = unicodedata.normalize("NFC", s)
    s = WIKI_CITATION_RE.sub("", s)

    # Collapse newlines within a paragraph chunk into spaces
    s = re.sub(r"\s+", " ", s).strip()

    # Normalize curly/smart quotes and guillemets -> standard ASCII '"'
    s = s.translate(
        str.maketrans(
            {
                "“": '"',
                "”": '"',
                "„": '"',
                "«": '"',
                "»": '"',
                "‟": '"',
                "’": "'",
                "‘": "'",
                "॥": "।",  # Double danda -> single dari
                "৷": "।",  # Variant Bengali currency/dari lookalike often misused as dari
                "‚": ",",
                "؛": ";",
                "؟": "?",
                "！": "!",
                "，": ",",
                "：": ":",
                "；": ";",
                "？": "?",
            }
        )
    )

    # Normalize dashes:
    # - En-dash/em-dash/horizontal bar surrounded by spaces or standalone -> ' — '
    # - Double/triple hyphen '--' -> ' — '
    s = re.sub(r"\s*(?:—|–|―|-{2,})\s*", " — ", s)
    # Compound hyphen inside words (e.g., মা - বাবা -> মা-বাবা only when Bengali letters surround)
    # Keep spaced single hyphen ' - ' as clause dash ' — '
    s = re.sub(r"\s+-\s+", " — ", s)
    # Preserve tight hyphen between word chars (দিন-রাত, ১৯৪৭-১৯৫০), collapse repeated hyphens
    s = re.sub(r"-{2,}", "-", s)

    # Collapse repeated punctuation & ellipses
    s = re.sub(r"!{2,}", "!", s)
    s = re.sub(r"\?{2,}", "?", s)
    s = re.sub(r",{2,}", ",", s)
    s = re.sub(r":{2,}", ":", s)
    s = re.sub(r";{2,}", ";", s)
    s = ELLIPSIS_RE.sub("।", s)
    s = re.sub(r"\?!|!\?", "?", s)

    # Remove space BEFORE closing punctuation (। , ? ! : ;)
    s = re.sub(r"\s+([।,?!:;])", r"\1", s)
    # Ensure a space AFTER punctuation (। , ? ! : ;) if followed directly by a word or opening quote
    s = re.sub(r"([।,?!:;])([^\s\"'।,?!:;])", r"\1 \2", s)

    # Normalize spacing around quotes:
    # Pair quotes sequentially so opening '"' sticks to next word and closing '"' sticks to prev word
    s = _normalize_quote_spacing(s)

    # Convert stray Bengali sentence-ending '.' -> '।'
    s = _normalize_ascii_periods(s)

    s = MULTI_SPACE_RE.sub(" ", s).strip()
    return s


def _normalize_quote_spacing(text: str) -> str:
    """Attach opening '"' to the right word and closing '"' to the left word cleanly."""
    if '"' not in text:
        return text
    out: list[str] = []
    in_quote = False
    i = 0
    n = len(text)
    while i < n:
        ch = text[i]
        if ch == '"':
            if not in_quote:
                # Opening quote: ensure space before (if preceded by non-space), no space after
                if out and out[-1] not in (" ", "—"):
                    out.append(" ")
                out.append('"')
                while i + 1 < n and text[i + 1] == " ":
                    i += 1
                in_quote = True
            else:
                # Closing quote: strip space before, ensure space after if word follows
                while out and out[-1] == " ":
                    out.pop()
                out.append('"')
                if i + 1 < n and text[i + 1] not in (" ", "।", ",", "?", "!", ":", ";", "—"):
                    out.append(" ")
                in_quote = False
        else:
            out.append(ch)
        i += 1
    return "".join(out)


def has_balanced_quotes(text: str) -> bool:
    return (text.count('"') % 2) == 0


def strip_punctuation_for_asr(punctuated_text: str) -> str:
    """Strip all Rich-9 punctuation marks to create realistic raw ASR transcript text.

    Crucially:
      - Compound hyphens ('মা-বাবা', 'দিন-রাত') become spaces ('মা বাবা', 'দিন রাত'),
        matching real Whisper / IndicConformer output so the model learns to restore hyphens!
      - Real decimals ('৩.৫') and abbreviations ('ড.') stay intact.
    """
    slots = extract_word_slots(punctuated_text)
    return " ".join(slot.word for slot in slots if slot.word)


# ---------------------------------------------------------------------------
# Word-Slot Representation (Lossless Round-Trip + Alignment + Guard)
# ---------------------------------------------------------------------------
@dataclass
class WordSlot:
    word: str
    pre: str = ""   # Leading marks before word (e.g., '"')
    post: str = ""  # Trailing marks after word (e.g., ',', '।', '?"', '-', '—')


def extract_word_slots(text: str) -> list[WordSlot]:
    """Parse punctuated Bengali text into word-aligned (word, pre_marks, post_marks) slots.

    Example:
        'তিনি বললেন, "মা-বাবা আসবেন — তুমি কি প্রস্তুত?"'
    becomes:
        [('তিনি','',''), ('বললেন','',','), ('মা','"','-'), ('বাবা','',''),
         ('আসবেন','','—'), ('তুমি','',''), ('কি','',''), ('প্রস্তুত','','?"')]
    """
    s = normalize_bengali_punctuation(text)
    if not s:
        return []

    raw_tokens = s.split(" ")
    slots: list[WordSlot] = []
    pending_pre = ""

    for tok in raw_tokens:
        if not tok:
            continue

        # Standalone em-dash '—' attaches as post-mark of the previous word (or pre-mark if at start)
        if tok == "—":
            if slots:
                if "—" not in slots[-1].post:
                    slots[-1].post += "—"
            else:
                pending_pre += "—"
            continue

        # Standalone punctuation token (rare noise): attach to previous word if possible
        if all(c in ALL_MARKS_SET for c in tok):
            if slots:
                for c in tok:
                    if c not in slots[-1].post:
                        slots[-1].post += c
            continue

        # Peel leading punctuation marks (e.g., opening '"')
        pre = pending_pre
        pending_pre = ""
        idx = 0
        while idx < len(tok) and tok[idx] in LEADING_PUNCT:
            pre += tok[idx]
            idx += 1

        # Peel trailing punctuation marks (e.g., '?"', '।', ',')
        end = len(tok)
        post_chars: list[str] = []
        while end > idx and tok[end - 1] in TRAILING_PUNCT:
            post_chars.append(tok[end - 1])
            end -= 1
        post = "".join(reversed(post_chars))

        core = tok[idx:end]
        if not core:
            if slots and post:
                slots[-1].post += post
            continue

        # Split compound hyphenated words (e.g., 'মা-বাবা' -> ('মা', pre, '-'), ('বাবা', '', post))
        # Only split when hyphen sits cleanly between non-empty parts
        if "-" in core:
            parts = [p for p in core.split("-") if p]
            if len(parts) >= 2:
                for pi, part in enumerate(parts):
                    part_pre = pre if pi == 0 else ""
                    part_post = "-" if pi < len(parts) - 1 else post
                    slots.append(WordSlot(word=part, pre=part_pre, post=part_post))
                continue
            else:
                # Stray leading/trailing hyphen attached to a single word -> strip cleanly
                core = core.strip("-")
                if not core:
                    continue

        slots.append(WordSlot(word=core, pre=pre, post=post))

    return slots


def render_word_slots(slots: Iterable[WordSlot]) -> str:
    """Reassemble WordSlot sequence back into cleanly formatted Bengali text."""
    slot_list = list(slots)
    if not slot_list:
        return ""

    out_parts: list[str] = []
    i = 0
    n = len(slot_list)
    while i < n:
        sl = slot_list[i]
        # Handle compound hyphen chain: join without space!
        if "-" in sl.post and i + 1 < n:
            # Separate any non-hyphen post marks (unlikely on left side, but safe)
            other_post = sl.post.replace("-", "")
            out_parts.append(f"{sl.pre}{sl.word}{other_post}-")
            i += 1
            continue

        # Handle clause em-dash: emit ' — ' after any other trailing marks
        if "—" in sl.post:
            other_post = sl.post.replace("—", "")
            tok_str = f"{sl.pre}{sl.word}{other_post}"
            if out_parts and out_parts[-1].endswith("-"):
                out_parts[-1] += tok_str
            else:
                out_parts.append(tok_str)
            out_parts.append("—")
            i += 1
            continue

        tok_str = f"{sl.pre}{sl.word}{sl.post}"
        if out_parts and out_parts[-1].endswith("-"):
            out_parts[-1] += tok_str
        else:
            out_parts.append(tok_str)
        i += 1

    return " ".join(out_parts).strip()


# ---------------------------------------------------------------------------
# Alignment-Based Evaluation Metrics (Per-Mark P/R/F1 + WPR)
# ---------------------------------------------------------------------------
def _marks_on_slot(slot: WordSlot) -> list[tuple[str, str]]:
    """Return canonical list of (position, mark) events on a single word slot.

    Using ('pre', '"') vs ('post', '"') distinguishes opening vs closing quotes!
    """
    events: list[tuple[str, str]] = []
    for ch in slot.pre:
        if ch in ALL_MARKS_SET:
            events.append(("pre", ch))
    for ch in slot.post:
        if ch in ALL_MARKS_SET:
            events.append(("post", ch))
    return events


def accumulate_pair_stats(
    reference: str,
    prediction: str,
    counts: dict[str, dict[str, int]],
    wpr_stats: dict[str, int],
) -> None:
    """Update per-mark TP/FP/FN counts and Word Preservation Rate stats for one (ref, pred) pair."""
    ref_slots = extract_word_slots(reference)
    pred_slots = extract_word_slots(prediction)

    ref_words = [s.word for s in ref_slots]
    pred_words = [s.word for s in pred_slots]

    matcher = difflib.SequenceMatcher(None, ref_words, pred_words, autojunk=False)
    matched_words = 0

    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag == "equal":
            span = i2 - i1
            matched_words += span
            for offset in range(span):
                r_events = _marks_on_slot(ref_slots[i1 + offset])
                p_events = _marks_on_slot(pred_slots[j1 + offset])
                # Multiset match on (position, mark)
                p_pool = list(p_events)
                for ev in r_events:
                    mark = ev[1]
                    if ev in p_pool:
                        counts[mark]["tp"] += 1
                        p_pool.remove(ev)
                    else:
                        counts[mark]["fn"] += 1
                for ev in p_pool:
                    counts[ev[1]]["fp"] += 1
        elif tag == "delete":
            # Words in reference missed by prediction -> all their marks are FN
            for i in range(i1, i2):
                for _, mark in _marks_on_slot(ref_slots[i]):
                    counts[mark]["fn"] += 1
        elif tag == "insert":
            # Spurious words added by prediction -> all their marks are FP
            for j in range(j1, j2):
                for _, mark in _marks_on_slot(pred_slots[j]):
                    counts[mark]["fp"] += 1
        elif tag == "replace":
            # Substituted word span: compare marks when span lengths match 1-to-1, else FN/FP
            r_len = i2 - i1
            p_len = j2 - j1
            if r_len == p_len:
                for offset in range(r_len):
                    r_events = _marks_on_slot(ref_slots[i1 + offset])
                    p_events = _marks_on_slot(pred_slots[j1 + offset])
                    p_pool = list(p_events)
                    for ev in r_events:
                        mark = ev[1]
                        if ev in p_pool:
                            counts[mark]["tp"] += 1
                            p_pool.remove(ev)
                        else:
                            counts[mark]["fn"] += 1
                    for ev in p_pool:
                        counts[ev[1]]["fp"] += 1
            else:
                for i in range(i1, i2):
                    for _, mark in _marks_on_slot(ref_slots[i]):
                        counts[mark]["fn"] += 1
                for j in range(j1, j2):
                    for _, mark in _marks_on_slot(pred_slots[j]):
                        counts[mark]["fp"] += 1

    wpr_stats["matched_words"] += matched_words
    wpr_stats["ref_words"] += len(ref_words)
    wpr_stats["pred_words"] += len(pred_words)
    wpr_stats["total_examples"] += 1
    if ref_words == pred_words:
        wpr_stats["exact_word_match_examples"] += 1


def init_eval_accumulators() -> tuple[dict[str, dict[str, int]], dict[str, int]]:
    counts = {m: {"tp": 0, "fp": 0, "fn": 0} for m in ALL_MARKS}
    wpr_stats = {
        "matched_words": 0,
        "ref_words": 0,
        "pred_words": 0,
        "total_examples": 0,
        "exact_word_match_examples": 0,
    }
    return counts, wpr_stats


def summarize_eval_metrics(
    counts: dict[str, dict[str, int]],
    wpr_stats: dict[str, int],
) -> dict:
    """Compute per-mark P/R/F1, Core-4 Macro/Micro F1, Full-9 Macro/Micro F1, and WPR."""
    per_mark: dict[str, dict[str, float | int]] = {}
    for m in ALL_MARKS:
        tp = counts[m]["tp"]
        fp = counts[m]["fp"]
        fn = counts[m]["fn"]
        p = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        r = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2 * p * r / (p + r)) if (p + r) > 0 else 0.0
        per_mark[m] = {
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "support": tp + fn,
            "precision": round(p, 4),
            "recall": round(r, 4),
            "f1": round(f1, 4),
        }

    def _agg(marks: tuple[str, ...]) -> dict[str, float]:
        active = [m for m in marks if per_mark[m]["support"] > 0]
        macro_f1 = sum(per_mark[m]["f1"] for m in active) / max(len(active), 1)
        tot_tp = sum(counts[m]["tp"] for m in marks)
        tot_fp = sum(counts[m]["fp"] for m in marks)
        tot_fn = sum(counts[m]["fn"] for m in marks)
        micro_p = tot_tp / (tot_tp + tot_fp) if (tot_tp + tot_fp) > 0 else 0.0
        micro_r = tot_tp / (tot_tp + tot_fn) if (tot_tp + tot_fn) > 0 else 0.0
        micro_f1 = (2 * micro_p * micro_r / (micro_p + micro_r)) if (micro_p + micro_r) > 0 else 0.0
        return {
            "macro_f1": round(macro_f1, 4),
            "micro_precision": round(micro_p, 4),
            "micro_recall": round(micro_r, 4),
            "micro_f1": round(micro_f1, 4),
        }

    denom = wpr_stats["ref_words"] + wpr_stats["pred_words"]
    wpr = (2.0 * wpr_stats["matched_words"] / denom) if denom > 0 else 1.0
    exact_rate = (
        wpr_stats["exact_word_match_examples"] / wpr_stats["total_examples"]
        if wpr_stats["total_examples"] > 0
        else 1.0
    )

    return {
        "core4": _agg(CORE_MARKS),
        "full9": _agg(ALL_MARKS),
        "per_mark": per_mark,
        "wpr": round(wpr, 4),
        "exact_word_match_rate": round(exact_rate, 4),
        "total_examples": wpr_stats["total_examples"],
        "total_ref_words": wpr_stats["ref_words"],
    }


# ---------------------------------------------------------------------------
# Production Word-Preserving Guard (Guarantees 100.0% ASR Word Preservation!)
# ---------------------------------------------------------------------------
def apply_word_preserving_guard(raw_asr: str, model_prediction: str) -> str:
    """Project ONLY the punctuation marks predicted by the model onto the untouched ASR input words.

    Guarantees 100.0% Word Preservation Rate even if the generative model drops, repeats,
    or slightly alters a rare person/place name!
    """
    raw_slots = extract_word_slots(raw_asr)
    pred_slots = extract_word_slots(model_prediction)
    if not raw_slots:
        return ""
    if not pred_slots:
        return " ".join(s.word for s in raw_slots)

    raw_words = [s.word for s in raw_slots]
    pred_words = [s.word for s in pred_slots]

    matcher = difflib.SequenceMatcher(None, raw_words, pred_words, autojunk=False)
    guarded: list[WordSlot] = [WordSlot(word=w) for w in raw_words]

    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag == "equal":
            for offset in range(i2 - i1):
                guarded[i1 + offset].pre = pred_slots[j1 + offset].pre
                guarded[i1 + offset].post = pred_slots[j1 + offset].post
        elif tag == "replace" and (i2 - i1) == (j2 - j1):
            # Model tweaked spelling of a word (e.g., rare name) -> keep original ASR word,
            # still copy its predicted punctuation!
            for offset in range(i2 - i1):
                guarded[i1 + offset].pre = pred_slots[j1 + offset].pre
                guarded[i1 + offset].post = pred_slots[j1 + offset].post

    # Ensure balanced quotes after guarding (drop an orphan quote if any)
    quote_positions = []
    for idx, sl in enumerate(guarded):
        if '"' in sl.pre:
            quote_positions.append((idx, "pre"))
        if '"' in sl.post:
            quote_positions.append((idx, "post"))
    if len(quote_positions) % 2 == 1:
        last_idx, side = quote_positions[-1]
        if side == "pre":
            guarded[last_idx].pre = guarded[last_idx].pre.replace('"', "")
        else:
            guarded[last_idx].post = guarded[last_idx].post.replace('"', "")

    return render_word_slots(guarded)


# ---------------------------------------------------------------------------
# Built-in Unit Self-Test
# ---------------------------------------------------------------------------
def run_self_test() -> None:
    print("Running punct_utils.py self-tests...")

    # 1. ZWJ preservation & Assamese detection
    zwj = "র‍্যাব অভিযান চালিয়েছে।"
    assert "\u200d" in normalize_bengali_punctuation(zwj), "ZWJ must be preserved!"
    assert has_assamese("অসমীয়া ৰাজ্য") and not has_assamese("পশ্চিমবঙ্গ রাজ্য")

    # 2. Stray ASCII '.' -> '।' while keeping decimals & abbreviations
    s = "ড. সেন ৩.৫ কিমি হেঁটে বাড়ি ফিরলেন."
    norm = normalize_bengali_punctuation(s)
    assert norm == "ড. সেন ৩.৫ কিমি হেঁটে বাড়ি ফিরলেন।", f"Unexpected period norm: {norm!r}"

    # 3. Curly quotes, citations, repeated marks, compound hyphen, em-dash
    messy = 'তিনি বললেন[১], “আজ মা-বাবা আসবেন — তুমি কি প্রস্তুত?!”'
    clean = normalize_bengali_punctuation(messy)
    assert clean == 'তিনি বললেন, "আজ মা-বাবা আসবেন — তুমি কি প্রস্তুত?"', f"Got: {clean!r}"

    # 4. Lossless slot round-trip & ASR stripping
    slots = extract_word_slots(clean)
    assert render_word_slots(slots) == clean, f"Round-trip failed: {render_word_slots(slots)!r}"
    asr = strip_punctuation_for_asr(clean)
    assert asr == "তিনি বললেন আজ মা বাবা আসবেন তুমি কি প্রস্তুত", f"Bad ASR strip: {asr!r}"

    # 5. Perfect scoring check
    counts, wpr = init_eval_accumulators()
    accumulate_pair_stats(clean, clean, counts, wpr)
    summary = summarize_eval_metrics(counts, wpr)
    assert summary["core4"]["macro_f1"] == 1.0, summary
    assert summary["full9"]["macro_f1"] == 1.0, summary
    assert summary["wpr"] == 1.0, summary

    # 6. Word-Preserving Guard fixes a hallucinated/mutated word while keeping punctuation!
    hallucinated_pred = 'তিনি বললেন, "আজ মা-বাবা আসছেন — তুমি কি প্রস্তুত?"'  # 'আসবেন' -> 'আসছেন'
    guarded = apply_word_preserving_guard(asr, hallucinated_pred)
    assert guarded == clean, f"Guard failed: {guarded!r}"

    print("All 6 punct_utils.py self-tests PASSED!")


if __name__ == "__main__":
    run_self_test()
