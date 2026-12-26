"""Self-Supervised Bengali ASR Punctuation Dataset Builder (100% Free, Zero Manual Labeling!).

Streams clean Bengali prose from 3 complementary sources:
  1. Bengali Wikipedia (`wikimedia/wikipedia`, `20231101.bn`)       -> clean formal prose (।, ,)
  2. Bengali Wikisource (`wikimedia/wikisource`, `20231201.bn`)     -> stories & dialogues (?, !, —, ")
  3. FineWeb-2 Bengali (`HuggingFaceFW/fineweb-2`, `ben_Beng`)      -> modern news, blogs, Q&A

Pipeline safeguards:
  - Bengali-safe NFC (preserves ZWJ/ZWNJ like 'র‍্যাব') + explicit Assamese ('ৰ', 'ৱ') filter
  - Strips Wikipedia footers ('আরও দেখুন', 'তথ্যসূত্র') & citation brackets ('[১]')
  - Drops noisy chunks with parentheses/brackets/unbalanced quotes/tables
  - Splits long articles into realistic 1-6 sentence ASR-sized chunks (12-120 words)
  - Document-level hash split -> ZERO data leakage between train / val / test!
  - Stratifies train split so rare ASR marks ('?', '!', ':', ';', '—', '"', '-') get strong representation!

Outputs (JSONL in ChatML format ready for `train_punct.py` & `eval_punct.py`):
  - `data/punct_train.jsonl`
  - `data/punct_val.jsonl`
  - `data/punct_test.jsonl`
  - `data/dataset_stats.json`

Usage:
    python scripts/build_dataset.py --self-test
    python scripts/build_dataset.py --config configs/torsa_54m_punct.yaml --out-dir data
    python scripts/build_dataset.py --config configs/torsa_54m_punct.yaml --out-dir data --tiny
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import re
import sys
import time
from collections import Counter
from pathlib import Path

import yaml
from tqdm import tqdm

# Allow running directly as `python scripts/build_dataset.py`
SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from punct_utils import (
    ALL_MARKS,
    DEFAULT_INSTRUCTION,
    bengali_alpha_ratio,
    format_punct_messages,
    has_assamese,
    has_balanced_quotes,
    normalize_bengali_punctuation,
    strip_punctuation_for_asr,
    strip_wiki_footers,
)

# Drop chunks with noisy formatting symbols that never belong in clean spoken ASR output
FORBIDDEN_CHUNK_RE = re.compile(r"[\(\)\[\]\{\}<>\|\\/*_=#@^~`•●▪◦►]")
SENTENCE_END_RE = re.compile(r"(?<=[।?!])\s+")


def load_config(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def is_clean_chunk(
    chunk: str,
    min_words: int,
    max_words: int,
    min_chars: int,
    max_chars: int,
    max_non_bn_alpha_ratio: float,
) -> tuple[bool, str, str]:
    """Validate and normalize one candidate Bengali paragraph chunk.

    Returns `(is_valid, clean_punctuated, raw_asr)`.
    """
    if not chunk or has_assamese(chunk):
        return False, "", ""

    clean = normalize_bengali_punctuation(chunk)
    if len(clean) < min_chars or len(clean) > max_chars:
        return False, "", ""

    # Reject chunks with brackets, bullets, URLs residue, markdown/math symbols, or unbalanced quotes
    if FORBIDDEN_CHUNK_RE.search(clean):
        return False, "", ""
    if not has_balanced_quotes(clean):
        return False, "", ""

    # Reject digits-heavy tables/stats (>12% digits)
    digit_count = sum(1 for c in clean if c.isdigit())
    if digit_count / max(len(clean), 1) > 0.12:
        return False, "", ""

    bn_ratio, bn_alpha = bengali_alpha_ratio(clean)
    if bn_alpha < 30 or bn_ratio < (1.0 - max_non_bn_alpha_ratio):
        return False, "", ""

    # Must contain at least one real terminal or clause punctuation mark
    if not any(m in clean for m in ("।", "?", "!", ",")):
        return False, "", ""

    raw_asr = strip_punctuation_for_asr(clean)
    words = raw_asr.split()
    if len(words) < min_words or len(words) > max_words:
        return False, "", ""

    # Must actually change when punctuation is stripped (non-trivial pair)
    if raw_asr == clean:
        return False, "", ""

    # Catch repetitive spam (unique word ratio too low)
    if len(set(words)) / len(words) < 0.45:
        return False, "", ""

    return True, clean, raw_asr


def extract_chunks_from_document(
    doc_text: str,
    min_words: int,
    max_words: int,
    min_chars: int,
    max_chars: int,
    max_non_bn_alpha_ratio: float,
    rng: random.Random,
    max_chunks_per_doc: int = 4,
) -> list[tuple[str, str]]:
    """Slice a multi-paragraph Bengali document into realistic 1-6 sentence ASR-length chunks."""
    if not doc_text or has_assamese(doc_text):
        return []

    doc_text = strip_wiki_footers(doc_text)
    paragraphs = [p.strip() for p in re.split(r"\n{2,}|\n", doc_text) if p.strip()]
    candidates: list[tuple[str, str]] = []

    for para in paragraphs:
        # Skip short headings / list items
        if len(para) < min_chars:
            continue
        if len(para) <= max_chars:
            ok, clean, raw_asr = is_clean_chunk(
                para, min_words, max_words, min_chars, max_chars, max_non_bn_alpha_ratio
            )
            if ok:
                candidates.append((raw_asr, clean))
        else:
            # Pack sentences into realistic 2-5 sentence windows
            sents = [s.strip() for s in SENTENCE_END_RE.split(para) if s.strip()]
            buf: list[str] = []
            buf_len = 0
            target_len = rng.randint(max(min_chars + 80, 180), min(max_chars - 50, 520))
            for sent in sents:
                if buf and (buf_len + len(sent) + 1 > target_len):
                    joined = " ".join(buf)
                    ok, clean, raw_asr = is_clean_chunk(
                        joined, min_words, max_words, min_chars, max_chars, max_non_bn_alpha_ratio
                    )
                    if ok:
                        candidates.append((raw_asr, clean))
                    buf = [sent]
                    buf_len = len(sent)
                    target_len = rng.randint(max(min_chars + 80, 180), min(max_chars - 50, 520))
                else:
                    buf.append(sent)
                    buf_len += len(sent) + 1
            if buf:
                joined = " ".join(buf)
                ok, clean, raw_asr = is_clean_chunk(
                    joined, min_words, max_words, min_chars, max_chars, max_non_bn_alpha_ratio
                )
                if ok:
                    candidates.append((raw_asr, clean))

    if len(candidates) > max_chunks_per_doc:
        # Prefer keeping chunks with rare marks (?, !, :, ;, —, ") when capping per document
        rare = [c for c in candidates if any(m in c[1] for m in ("?", "!", ":", ";", "—", '"', "-"))]
        common = [c for c in candidates if c not in rare]
        rng.shuffle(rare)
        rng.shuffle(common)
        candidates = (rare + common)[:max_chunks_per_doc]

    return candidates


def doc_split_bucket(doc_key: str) -> str:
    """Deterministic document-level split (92% train / 4% val / 4% test) -> ZERO article leakage!"""
    h = int(hashlib.md5(doc_key.encode("utf-8")).hexdigest()[:8], 16) % 100
    if h < 4:
        return "val"
    if h < 8:
        return "test"
    return "train"


def stream_source_chunks(
    repo: str,
    config_name: str,
    source_name: str,
    max_docs: int,
    dcfg: dict,
    rng: random.Random,
    seen_hashes: set[str],
    buckets: dict[str, list[dict]],
    max_retries: int = 5,
) -> int:
    """Stream Bengali docs from HF and populate train/val/test candidate pools."""
    if max_docs <= 0:
        return 0

    from datasets import load_dataset

    docs_read = 0
    chunks_added = 0

    for attempt in range(1, max_retries + 1):
        try:
            print(f"[stream] {source_name}: {repo} ({config_name}) | target={max_docs:,} docs", flush=True)
            ds = load_dataset(repo, config_name, split="train", streaming=True)
            if docs_read > 0:
                ds = ds.skip(docs_read)

            with tqdm(ds, total=max_docs, initial=docs_read, desc=source_name) as pbar:
                for row in pbar:
                    if docs_read >= max_docs:
                        break
                    docs_read += 1
                    text = (row.get("text") or "").strip()
                    if not text:
                        continue

                    doc_key = f"{source_name}:{hashlib.md5(text[:400].encode('utf-8')).hexdigest()}"
                    split = doc_split_bucket(doc_key)

                    pairs = extract_chunks_from_document(
                        text,
                        min_words=int(dcfg["min_words"]),
                        max_words=int(dcfg["max_words"]),
                        min_chars=int(dcfg["min_chars"]),
                        max_chars=int(dcfg["max_chars"]),
                        max_non_bn_alpha_ratio=float(dcfg["max_non_bn_alpha_ratio"]),
                        rng=rng,
                    )
                    for raw_asr, clean in pairs:
                        asr_hash = hashlib.md5(raw_asr.encode("utf-8")).hexdigest()
                        if asr_hash in seen_hashes:
                            continue
                        seen_hashes.add(asr_hash)
                        buckets[split].append(
                            {
                                "raw_asr": raw_asr,
                                "punctuated": clean,
                                "source": source_name,
                            }
                        )
                        chunks_added += 1
            del ds
            break
        except Exception as exc:
            print(
                f"[warn] {source_name} interrupted at {docs_read:,} docs (attempt {attempt}/{max_retries}): "
                f"{type(exc).__name__}: {exc}",
                flush=True,
            )
            if attempt == max_retries:
                print(f"[warn] Giving up on remaining {source_name} docs; keeping {chunks_added:,} chunks collected so far.")
                break
            time.sleep(min(20, 3 * attempt))

    print(f"[done] {source_name}: read {docs_read:,} docs -> +{chunks_added:,} unique clean chunks", flush=True)
    return chunks_added


def stratify_pool(
    pool: list[dict],
    target_size: int,
    min_q_ratio: float,
    min_excl_ratio: float,
    min_rich_ratio: float,
    rng: random.Random,
) -> list[dict]:
    """Select `target_size` examples while guaranteeing strong coverage of ?, !, and rich formatting marks."""
    if len(pool) <= target_size:
        out = list(pool)
        rng.shuffle(out)
        return out

    q_items = [x for x in pool if "?" in x["punctuated"]]
    excl_items = [x for x in pool if "!" in x["punctuated"] and "?" not in x["punctuated"]]
    rich_items = [
        x
        for x in pool
        if ("?" not in x["punctuated"] and "!" not in x["punctuated"])
        and any(m in x["punctuated"] for m in (":", ";", "—", '"', "-"))
    ]
    plain_items = [
        x
        for x in pool
        if not any(m in x["punctuated"] for m in ("?", "!", ":", ";", "—", '"', "-"))
    ]

    for grp in (q_items, excl_items, rich_items, plain_items):
        rng.shuffle(grp)

    n_q = min(len(q_items), int(target_size * min_q_ratio))
    n_excl = min(len(excl_items), int(target_size * min_excl_ratio))
    n_rich = min(len(rich_items), int(target_size * min_rich_ratio))

    selected = q_items[:n_q] + excl_items[:n_excl] + rich_items[:n_rich]
    leftovers = q_items[n_q:] + excl_items[n_excl:] + rich_items[n_rich:] + plain_items
    rng.shuffle(leftovers)

    need = target_size - len(selected)
    if need > 0:
        selected.extend(leftovers[:need])

    rng.shuffle(selected)
    return selected[:target_size]


def write_chatml_split(items: list[dict], path: Path, instruction: str) -> dict:
    """Write ChatML JSONL and return mark/source coverage stats."""
    mark_counts: Counter = Counter()
    mark_doc_counts: Counter = Counter()
    source_counts: Counter = Counter()
    total_words = 0

    tmp = path.with_suffix(".jsonl.tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        for item in items:
            raw_asr = item["raw_asr"]
            punct = item["punctuated"]
            rec = {
                "messages": format_punct_messages(raw_asr, punct, instruction=instruction),
                "raw_asr": raw_asr,
                "punctuated": punct,
                "source": item["source"],
            }
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

            source_counts[item["source"]] += 1
            total_words += len(raw_asr.split())
            for m in ALL_MARKS:
                c = punct.count(m)
                if c > 0:
                    mark_counts[m] += c
                    mark_doc_counts[m] += 1

    os.replace(tmp, path)
    n = max(len(items), 1)
    return {
        "examples": len(items),
        "avg_words": round(total_words / n, 1),
        "sources": dict(source_counts),
        "mark_occurrences": {m: int(mark_counts[m]) for m in ALL_MARKS},
        "mark_chunk_pct": {m: round(100.0 * mark_doc_counts[m] / n, 2) for m in ALL_MARKS},
    }


def run_self_test() -> None:
    print("Running build_dataset.py self-tests...")
    rng = random.Random(42)

    sample_docs = [
        (
            "আজ সকালে কলকাতায় প্রবল বৃষ্টি হয়েছে, তবে বিকেলে রোদ উঠবে বলে আবহাওয়া দপ্তর জানিয়েছে। "
            "আপনি কি ছাতা নিয়ে বেরিয়েছেন? বাহ! কী দারুণ ঠান্ডা বাতাস বইছে!\n\n"
            "আরও দেখুন\nকলকাতার ইতিহাস"
        ),
        (
            'রবি ঠাকুরের গল্পে তিনি বললেন[২], "দিন-রাত পরিশ্রম করলে সাফল্য আসবেই — যেমন: ধৈর্য, নিষ্ঠা ও সততা।"'
            " তুমি কি এই কথাটি বিশ্বাস করো? সত্যিই অসাধারণ!"
        ),
        "অসমীয়া ভাষাত ৰ এবং ৱ থাকে, এই বাক্য বাদ দেওয়া উচিত।",
        "এখানে (১৮৬১-১৯৪১) বন্ধনী আছে তাই এটি বাদ পড়া উচিত, কারণ এএসআর-এ বন্ধনী থাকে না।",
    ]

    extracted = []
    for doc in sample_docs:
        pairs = extract_chunks_from_document(
            doc, min_words=8, max_words=120, min_chars=40, max_chars=700, max_non_bn_alpha_ratio=0.15, rng=rng
        )
        extracted.extend(pairs)

    assert len(extracted) == 2, f"Expected 2 clean chunks (Assamese + parens dropped), got {len(extracted)}: {extracted}"
    assert "আরও দেখুন" not in extracted[0][1], "Wikipedia footer was not stripped!"
    assert "[২]" not in extracted[1][1], "Wikipedia citation was not stripped!"
    assert "দিন রাত" in extracted[1][0] and "দিন-রাত" in extracted[1][1], "Compound hyphen pair failed!"

    # Test stratification keeps '?' and '!' proportions high
    fake_pool = (
        [{"raw_asr": f"q {i}", "punctuated": f"তুমি কি যাবে {i}?", "source": "bn_web"} for i in range(40)]
        + [{"raw_asr": f"e {i}", "punctuated": f"বাহ কী দারুণ {i}!", "source": "bn_wikisource"} for i in range(25)]
        + [{"raw_asr": f"r {i}", "punctuated": f"যেমন: মা-বাবা {i}।", "source": "bn_wiki"} for i in range(35)]
        + [{"raw_asr": f"p {i}", "punctuated": f"আজ রোদ উঠেছে {i}।", "source": "bn_wiki"} for i in range(200)]
    )
    strat = stratify_pool(fake_pool, target_size=100, min_q_ratio=0.25, min_excl_ratio=0.15, min_rich_ratio=0.20, rng=rng)
    assert len(strat) == 100
    assert sum(1 for x in strat if "?" in x["punctuated"]) >= 25
    assert sum(1 for x in strat if "!" in x["punctuated"]) >= 15

    # Test zero-leakage document split is deterministic
    assert doc_split_bucket("bn_wiki:abc123") == doc_split_bucket("bn_wiki:abc123")
    print("All build_dataset.py self-tests PASSED!")


def main() -> None:
    parser = argparse.ArgumentParser(description="Build self-supervised Bengali ASR punctuation dataset.")
    parser.add_argument("--config", default="configs/torsa_54m_punct.yaml")
    parser.add_argument("--out-dir", default="data")
    parser.add_argument("--tiny", action="store_true", help="Fast smoke-test run (~2,000 train examples, ~1 min).")
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()

    if args.self_test:
        run_self_test()
        return

    cfg = load_config(args.config)
    dcfg = dict(cfg["dataset"])
    instruction = cfg["project"].get("instruction", DEFAULT_INSTRUCTION)
    rng = random.Random(int(dcfg.get("seed", 42)))

    if args.tiny:
        dcfg["bn_wiki_docs"] = 800
        dcfg["bn_wikisource_docs"] = 800
        dcfg["bn_web_docs"] = 1500
        dcfg["train_size"] = 2000
        dcfg["val_size"] = 200
        dcfg["test_size"] = 200

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    seen_hashes: set[str] = set()
    buckets: dict[str, list[dict]] = {"train": [], "val": [], "test": []}

    print(f"=== Building Bengali ASR Punctuation Dataset (out={out_dir}, tiny={args.tiny}) ===", flush=True)
    stream_source_chunks(
        repo="wikimedia/wikipedia",
        config_name="20231101.bn",
        source_name="bn_wiki",
        max_docs=int(dcfg["bn_wiki_docs"]),
        dcfg=dcfg,
        rng=rng,
        seen_hashes=seen_hashes,
        buckets=buckets,
    )
    stream_source_chunks(
        repo="wikimedia/wikisource",
        config_name="20231201.bn",
        source_name="bn_wikisource",
        max_docs=int(dcfg["bn_wikisource_docs"]),
        dcfg=dcfg,
        rng=rng,
        seen_hashes=seen_hashes,
        buckets=buckets,
    )
    stream_source_chunks(
        repo="HuggingFaceFW/fineweb-2",
        config_name="ben_Beng",
        source_name="bn_web",
        max_docs=int(dcfg["bn_web_docs"]),
        dcfg=dcfg,
        rng=rng,
        seen_hashes=seen_hashes,
        buckets=buckets,
    )

    print(
        f"[pool] raw unique chunks -> train={len(buckets['train']):,}, "
        f"val={len(buckets['val']):,}, test={len(buckets['test']):,}",
        flush=True,
    )

    train_items = stratify_pool(
        buckets["train"],
        target_size=int(dcfg["train_size"]),
        min_q_ratio=float(dcfg["min_question_ratio"]),
        min_excl_ratio=float(dcfg["min_exclamation_ratio"]),
        min_rich_ratio=float(dcfg["min_rich_format_ratio"]),
        rng=rng,
    )
    val_items = stratify_pool(
        buckets["val"],
        target_size=int(dcfg["val_size"]),
        min_q_ratio=0.18,
        min_excl_ratio=0.10,
        min_rich_ratio=0.18,
        rng=rng,
    )
    test_items = stratify_pool(
        buckets["test"],
        target_size=int(dcfg["test_size"]),
        min_q_ratio=0.18,
        min_excl_ratio=0.10,
        min_rich_ratio=0.18,
        rng=rng,
    )

    stats = {
        "instruction": instruction,
        "marks": list(ALL_MARKS),
        "train": write_chatml_split(train_items, out_dir / "punct_train.jsonl", instruction),
        "val": write_chatml_split(val_items, out_dir / "punct_val.jsonl", instruction),
        "test": write_chatml_split(test_items, out_dir / "punct_test.jsonl", instruction),
    }

    with open(out_dir / "dataset_stats.json", "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2, ensure_ascii=False)

    print("\n=== Dataset Summary ===", flush=True)
    for split in ("train", "val", "test"):
        st = stats[split]
        q_pct = st["mark_chunk_pct"]['"']
        print(
            f"  {split:5s}: {st['examples']:,} examples | avg {st['avg_words']} words | "
            f"?={st['mark_chunk_pct']['?']}% !={st['mark_chunk_pct']['!']}% "
            f":={st['mark_chunk_pct'][':']}% -={st['mark_chunk_pct']['-']}% "
            f"—={st['mark_chunk_pct']['—']}% quote={q_pct}%",
            flush=True,
        )

    print(f"\nSaved to {out_dir}. Next step: python scripts/train_punct.py", flush=True)
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)


if __name__ == "__main__":
    main()
