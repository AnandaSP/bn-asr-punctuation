"""Stage-2 Rich-Punctuation Polish Dataset Builder (v2 Upgrade — Zero Regression!).

Why v2 Polish?
  In v1 (90k general dataset), '।', ',', '?', and ':' were strong (। F1=0.845, : F1=0.743),
  while rare marks ('"', '!', '—', ';') and true Bengali-to-Bengali compound hyphens
  ('মা-বাবা', 'দিন-রাত', 'ধীরে-ধীরে') had lower recall due to data sparsity and stray
  date/number/bullet hyphens in web prose.

What this script builds into `data_polish/` (WITHOUT touching your v1 `data/`!):
  1. ~15,000 high-density rich-punctuation chunks mined from FineWeb-2 (`ben_Beng`) &
     Bengali Wikipedia, explicitly selecting:
       - Paired direct-speech quotations (`"..."`)
       - True Bengali-to-Bengali compound hyphens (`[\u0980-\u09FF]{2,}-[\u0980-\u09FF]{2,}`)
       - Genuine exclamations (`!`), clause dashes (`—`), semicolons (`;`), colons (`:`)
       - Strips stray leading web bullets (`-এখন` -> `এখন`)!
  2. Curated spoken Bengali rich-punctuation seed pack (~60 distinct realistic examples,
     upsampled 6x -> 360 clean anchors, 100% disjoint from `prompts/asr_test_samples.json`!).
  3. ~15,000 general replay examples sampled from your existing `data/punct_train.jsonl`
     (preserves v1's strong `।`, `,`, `?`, `:` F1 and 99.2% Raw WPR!).
  4. Strict ZERO-LEAKAGE check: excludes every MD5 hash present in `data/punct_val.jsonl`,
     `data/punct_test.jsonl`, and `prompts/asr_test_samples.json`!
  5. Copies `data/punct_val.jsonl` and `data/punct_test.jsonl` unchanged into `data_polish/`
     so v1 vs. v2 metrics are 100% apples-to-apples!

Usage:
    python scripts/build_polish_dataset.py --self-test
    python scripts/build_polish_dataset.py --v1-data-dir data --out-dir data_polish
    python scripts/build_polish_dataset.py --v1-data-dir data --out-dir data_polish --tiny
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import re
import shutil
import sys
import time
from collections import Counter
from pathlib import Path

from tqdm import tqdm

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from build_dataset import extract_chunks_from_document
from punct_utils import (
    ALL_MARKS,
    DEFAULT_INSTRUCTION,
    format_punct_messages,
    has_balanced_quotes,
    normalize_bengali_punctuation,
    strip_punctuation_for_asr,
)

# True Bengali-to-Bengali compound hyphen (matches মা-বাবা, দিন-রাত, যাচাই-বাছাই;
# excludes Bengali digits ০-৯ [U+09E6-U+09EF] so 1971-1975 / ১৯৭১-১৯৭৫ / T-20 are ignored!)
BN_COMPOUND_HYPHEN_RE = re.compile(r"[\u0981-\u09E3]{2,}-[\u0981-\u09E3]{2,}")
STRAY_LEADING_BULLET_RE = re.compile(r"^(?:[-—–•]+\s*)+")

# ---------------------------------------------------------------------------
# Curated Spoken Bengali Rich-Punctuation Seeds (100% Disjoint from asr_test_samples.json!)
# Covers: paired direct quotes, Bengali compound hyphens, exclamations, dashes, colons, semicolons.
# ---------------------------------------------------------------------------
CURATED_RICH_SEEDS: list[str] = [
    # --- Paired direct-speech quotations ("...") ---
    'শিক্ষক শ্রেণিকক্ষে বললেন, "তোমরা সবাই প্রতিদিন অন্তত এক ঘণ্টা মনোযোগ দিয়ে পড়াশোনা করবে।"',
    'মা হেসে জিজ্ঞাসা করলেন, "তুমি কি আজ দুপুরে ভাত খাবে, নাকি রুটি বানাব?"',
    'পুলিশ আধিকারিক সাংবাদিকদের জানান, "ঘটনার তদন্ত শুরু হয়েছে এবং দোষীদের দ্রুত গ্রেপ্তার করা হবে।"',
    'দাদু গল্প শুরু করে বললেন, "অনেক বছর আগে এই গ্রামের পাশ দিয়ে এক বিশাল নদী বয়ে যেত।"',
    'বন্ধু ফোনে বলল, "আরে! তুমি এখনো বেরোওনি? ট্রেন তো আর দশ মিনিট পরেই ছেড়ে দেবে!"',
    'ডাক্তারবাবু রোগীকে পরামর্শ দিলেন, "নিয়মিত ওষুধ খাবেন, পর্যাপ্ত জল পান করবেন এবং রোজ সকালে হাঁটবেন।"',
    'প্রধান শিক্ষক ঘোষণা করলেন, "আগামী সোমবার বিদ্যালয়ে বার্ষিক সাংস্কৃতিক অনুষ্ঠান অনুষ্ঠিত হবে।"',
    'দোকানদার গ্রাহককে বললেন, "দাদা, এই আমগুলো একদম টাটকা — একবার খেয়ে দেখুন, দারুণ মিষ্টি!"',
    'কোচ ড্রেসিংরুমে খেলোয়াড়দের বললেন, "হার-জিত খেলার অংশ; কিন্তু শেষ মুহূর্ত পর্যন্ত লড়াই ছাড়া যাবে না!"',
    'বিজ্ঞানী সম্মেলনে বলেন, "কৃত্রিম বুদ্ধিমত্তা মানুষের বিকল্প নয় — এটি মানুষের কাজকে আরও সহজ করে তোলে।"',
    'প্রতিবেশী অবাক হয়ে জিজ্ঞাসা করলেন, "এত রাতে আপনি একা একা কোথায় যাচ্ছেন?"',
    'রবীন্দ্রনাথ লিখেছেন, "চিত্ত যেথা ভয়শূন্য, উচ্চ যেথা শির।" এই পঙ্‌ক্তি আজও আমাদের অনুপ্রেরণা জোগায়।',
    'যাত্রী কন্ডাক্টরকে বললেন, "দাদা, শিয়ালদহ স্টেশন এলে একটু ডেকে দেবেন তো?"',
    'মেয়েটি আনন্দিত হয়ে চিৎকার করে বলল, "বাহ! আমি পরীক্ষায় প্রথম হয়েছি!"',
    'ব্যবস্থাপক কর্মীদের জানালেন, "এই মাসের লক্ষ্যমাত্রা পূরণ হলে সবার জন্য বিশেষ বোনাস থাকবে।"',
    'ছোট্ট ছেলেটি মায়ের হাত ধরে বলল, "মা, আজ বিকেলে আমরা চিড়িয়াখানায় যাব?"',
    'বিচারক আদালতে বলেন, "উপযুক্ত প্রমাণ ছাড়া কাউকে দোষী সাব্যস্ত করা যাবে না।"',
    'সাক্ষাৎকারে অভিনেত্রী জানান, "আমার সাফল্যের পেছনে আমার মা-বাবার আশীর্বাদ সবচেয়ে বড় ভূমিকা রেখেছে।"',
    'টিকিট পরীক্ষক বললেন, "দয়া করে আপনার পরিচয়পত্র এবং টিকিটটি দেখান।"',
    'গ্রন্থাগারিক অনুরোধ করলেন, "দয়া করে এখানে নীরবতা বজায় রাখুন; অন্যদের পড়ায় অসুবিধা হচ্ছে।"',

    # --- True Bengali compound hyphens (দ্বন্দ্ব ও দ্বিরুক্ত শব্দ) ---
    "সকাল-সন্ধ্যা পরিশ্রম করেও কৃষকেরা হাসিমুখে ফসল ফলান। তাদের কষ্টের মূল্য কে দেবে?",
    "ছোট-বড় সবাই মিলে পাড়ার পূজামণ্ডপ সাজাচ্ছে। কী আনন্দময় পরিবেশ!",
    "জীবনে সুখ-দুঃখ, হাসি-কান্না এবং ভালো-মন্দ সবই পাশাপাশি চলে।",
    "আস্তে-আস্তে শীতের কুয়াশা কাটছে, আর পূর্ব আকাশে সূর্য উঠছে।",
    "ভাই-বোন দুজনে মিলে পুরোনো ছবিগুলো দেখছিল আর ছেলেবেলার কথা মনে করছিল।",
    "খাওয়া-দাওয়া সেরে আমরা বিকেলে গঙ্গার পাড়ে ঘুরতে বেরোলাম।",
    "অফিসের কাজকর্ম ও লেখা-পড়ার চাপে আজকাল বিশ্রাম নেওয়ার সময়ই পাওয়া যায় না।",
    "দেশের নানা প্রান্ত থেকে আসা-যাওয়া করা যাত্রীদের জন্য নতুন বাস পরিষেবা চালু হয়েছে।",
    "সব নথিপত্র ভালোভাবে যাচাই-বাছাই করার পরেই ঋণ মঞ্জুর করা হবে।",
    "কলকাতা-দিল্লি রাজধানী এক্সপ্রেস ঠিক সময়ে হাওড়া স্টেশন থেকে ছেড়ে গেল।",
    "ভারত-বাংলাদেশ মৈত্রী এক্সপ্রেস দুই বাংলার মানুষের মধ্যে সেতুবন্ধন তৈরি করেছে।",
    "হাট-বাজারে আজকাল সবজির দাম বেশ চড়া; সাধারণ মানুষের হিসাব-নিকাশ মেলাতে কষ্ট হচ্ছে।",
    "দেশ-বিদেশ থেকে বহু পর্যটক প্রতি বছর সুন্দরবনের প্রাকৃতিক সৌন্দর্য দেখতে আসেন।",
    "শহর-গ্রাম নির্বিশেষে এখন সবার হাতেই স্মার্টফোন ও ইন্টারনেট পৌঁছে গেছে।",
    "ঘর-বাড়ি পরিষ্কার করে আলপনা আঁকা হলো; আজ সন্ধ্যায় বাড়িতে অতিথি আসবেন।",
    "রাস্তাঘাটে চলা-ফেরা করার সময় ট্রাফিক নিয়ম মেনে চলা অত্যন্ত জরুরি।",
    "বন্ধুদের সঙ্গে দেখা-শোনা না হওয়ায় মনটা বেশ খারাপ লাগছিল, তাই আজ সবাই আড্ডা দিলাম।",
    "পাহাড়ি পথ দিয়ে ঝিরি-ঝিরি বৃষ্টির মধ্যে হাঁটার অভিজ্ঞতা সত্যিই অসাধারণ!",
    "রাত-দিন এক করে বিজ্ঞানীরা নতুন টিকা আবিষ্কারে সফল হয়েছেন। শাবাশ!",
    "কাজের ফাঁকে মাঝে-মাঝে একটু বিরতি নেওয়া দরকার, নইলে মনোযোগ কমে যায়।",

    # --- Natural spoken Bengali exclamations (!) ---
    "আরে! তুমি হঠাৎ এত বছর পর কলকাতায় এলে? আগে একটা ফোন তো করতে পারতে!",
    "শাবাশ! দারুণ খেলেছ তোমরা! শেষ ওভারে এমন জয় সত্যিই অবিশ্বাস্য!",
    "হায়! ঝড়-বৃষ্টিতে গ্রামের বহু কাঁচা বাড়ি ভেঙে পড়েছে।",
    "কী চমৎকার গান গাইলে তুমি! শুনে সবার মন ভরে গেল!",
    "থামো! ওদিকে যেও না, সামনে রাস্তার কাজ চলছে!",
    "ওহ! আমি তো চাবিটা ঘরের ভেতরেই ফেলে এসেছি! এখন কী হবে?",
    "কী অপূর্ব কারুকাজ! শত বছর পরেও মন্দিরের টেরাকোটা একদম অটুট রয়েছে!",
    "অভিনন্দন! আপনার নতুন উদ্যোগের জন্য অনেক অনেক শুভকামনা রইল!",
    "সত্যিই অসাধারণ! মাত্র এক মাসে তুমি এত ভালো বাংলা টাইপিং শিখে ফেলেছ!",
    "ছি! রাস্তায় এভাবে প্লাস্টিক ফেলা একদম উচিত নয়!",

    # --- Colons (:), Semicolons (;), and Clause Dashes (—) ---
    "বাংলার ঋতুচক্রে ছয়টি ঋতু রয়েছে: গ্রীষ্ম, বর্ষা, শরৎ, হেমন্ত, শীত এবং বসন্ত।",
    "নতুন ভাষা শেখার কয়েকটি কার্যকর উপায় হলো: প্রতিদিন শোনা, জোরে পড়া এবং নিয়মিত লেখা।",
    "একটি ভালো সফটওয়্যারের মূল গুণ তিনটি: দ্রুতগতি, নিরাপত্তা এবং সহজ ব্যবহারযোগ্যতা।",
    "বই শুধু বিনোদনের মাধ্যম নয় — এটি মানুষের চিন্তাশক্তি ও কল্পনাশক্তি বাড়িয়ে তোলে।",
    "সময় কারও জন্য অপেক্ষা করে না — তাই আজকের কাজ কালকের জন্য ফেলে রাখা বোকামি।",
    "মেঘ কেটে রোদ উঠল; পাখিরা আবার কিচিরমিচির শুরু করল; গ্রামটা যেন নতুন প্রাণ ফিরে পেল।",
    "প্রথম পরীক্ষায় সে সফল হয়নি; তবুও হাল ছাড়েনি, বরং দ্বিগুণ উৎসাহে প্রস্তুতি নিয়েছে।",
    "বাইরে প্রচণ্ড গরম ছিল; তাই আমরা ঘরের ভেতরে বসে দাবা খেলছিলাম।",
    "সফল উদ্যোক্তা হওয়ার দুটি শর্ত রয়েছে: ধৈর্য ধরে শেখা এবং ব্যর্থতা থেকে ঘুরে দাঁড়ানো।",
    "রবীন্দ্রসংগীত কেবল গান নয় — এটি বাঙালির আনন্দ, বেদনা ও প্রতিদিনের সঙ্গী।",
]


def clean_leading_bullet(text: str) -> str:
    """Remove stray scraped list bullets like '-এখন ...' while keeping clean quotes/prose."""
    s = STRAY_LEADING_BULLET_RE.sub("", text.strip())
    return normalize_bengali_punctuation(s)


def has_rich_polish_signal(punct: str) -> tuple[bool, list[str]]:
    """Return (is_rich, matched_tags) for genuine rich-punctuation targets."""
    tags: list[str] = []
    if '"' in punct and has_balanced_quotes(punct) and punct.count('"') >= 2:
        tags.append("quote")
    if "!" in punct:
        tags.append("excl")
    if BN_COMPOUND_HYPHEN_RE.search(punct):
        tags.append("bn_hyphen")
    if "—" in punct:
        tags.append("dash")
    if ";" in punct:
        tags.append("semi")
    if ":" in punct:
        tags.append("colon")
    return (len(tags) > 0), tags


def load_forbidden_hashes(v1_data_dir: Path, rubric_path: Path) -> set[str]:
    """Collect MD5 hashes of val/test/rubric raw_asr texts to guarantee ZERO leakage."""
    forbidden: set[str] = set()
    for fname in ("punct_val.jsonl", "punct_test.jsonl"):
        p = v1_data_dir / fname
        if p.exists():
            with open(p, "r", encoding="utf-8") as f:
                for line in f:
                    rec = json.loads(line)
                    forbidden.add(hashlib.md5(rec["raw_asr"].encode("utf-8")).hexdigest())
    if rubric_path.exists():
        for item in json.loads(rubric_path.read_text(encoding="utf-8")):
            forbidden.add(hashlib.md5(item["raw_asr"].encode("utf-8")).hexdigest())
    return forbidden


def mine_rich_chunks_from_hf(
    repo: str,
    config_name: str,
    source_name: str,
    max_docs: int,
    target_per_tag: dict[str, int],
    tag_buckets: dict[str, list[dict]],
    seen_hashes: set[str],
    rng: random.Random,
    skip_docs: int = 0,
    max_retries: int = 4,
) -> int:
    """Stream HF Bengali docs and keep ONLY chunks containing rich marks (", !, bn-hyphen, —, ;, :)."""
    if max_docs <= 0:
        return 0
    from datasets import load_dataset

    docs_read = 0
    added = 0

    def _all_full() -> bool:
        return all(len(tag_buckets[t]) >= cap for t, cap in target_per_tag.items())

    for attempt in range(1, max_retries + 1):
        try:
            print(f"[mine] {source_name}: {repo} ({config_name}) skip={skip_docs:,} max={max_docs:,}", flush=True)
            ds = load_dataset(repo, config_name, split="train", streaming=True)
            if skip_docs + docs_read > 0:
                ds = ds.skip(skip_docs + docs_read)

            with tqdm(ds, total=max_docs, initial=docs_read, desc=f"mine:{source_name}") as pbar:
                for row in pbar:
                    if docs_read >= max_docs or _all_full():
                        break
                    docs_read += 1
                    text = (row.get("text") or "").strip()
                    if not text:
                        continue
                    # Quick pre-filter before expensive chunking
                    if not any(ch in text for ch in ('"', "“", "!", "—", ";", ":", "-")):
                        continue

                    pairs = extract_chunks_from_document(
                        text,
                        min_words=12,
                        max_words=110,
                        min_chars=55,
                        max_chars=650,
                        max_non_bn_alpha_ratio=0.12,
                        rng=rng,
                        max_chunks_per_doc=3,
                    )
                    for _, raw_clean in pairs:
                        clean = clean_leading_bullet(raw_clean)
                        is_rich, tags = has_rich_polish_signal(clean)
                        if not is_rich:
                            continue
                        # Pick the most needed tag that is still under its cap
                        needed_tags = [t for t in tags if len(tag_buckets[t]) < target_per_tag[t]]
                        if not needed_tags:
                            continue
                        raw_asr = strip_punctuation_for_asr(clean)
                        if len(raw_asr.split()) < 10 or raw_asr == clean:
                            continue
                        h = hashlib.md5(raw_asr.encode("utf-8")).hexdigest()
                        if h in seen_hashes:
                            continue
                        seen_hashes.add(h)
                        # Assign to rarest still-needed tag
                        best_tag = min(needed_tags, key=lambda t: len(tag_buckets[t]) / max(1, target_per_tag[t]))
                        tag_buckets[best_tag].append(
                            {
                                "raw_asr": raw_asr,
                                "punctuated": clean,
                                "source": f"{source_name}_rich_{best_tag}",
                            }
                        )
                        added += 1
            del ds
            break
        except Exception as exc:
            print(f"[warn] {source_name} retry {attempt}/{max_retries}: {type(exc).__name__}: {exc}", flush=True)
            if attempt == max_retries:
                break
            time.sleep(min(15, 3 * attempt))

    print(
        f"[done] {source_name}: +{added:,} rich chunks | "
        + " ".join(f"{t}={len(tag_buckets[t])}/{target_per_tag[t]}" for t in target_per_tag),
        flush=True,
    )
    return added


def write_split(items: list[dict], path: Path, instruction: str) -> dict:
    mark_counts: Counter = Counter()
    mark_doc_counts: Counter = Counter()
    bn_hyphen_docs = 0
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
            total_words += len(raw_asr.split())
            if BN_COMPOUND_HYPHEN_RE.search(punct):
                bn_hyphen_docs += 1
            for m in ALL_MARKS:
                c = punct.count(m)
                if c > 0:
                    mark_counts[m] += c
                    mark_doc_counts[m] += 1

    os.replace(tmp, path)
    n = max(1, len(items))
    return {
        "examples": len(items),
        "avg_words": round(total_words / n, 1),
        "bn_compound_hyphen_pct": round(100.0 * bn_hyphen_docs / n, 2),
        "mark_occurrences": {m: int(mark_counts[m]) for m in ALL_MARKS},
        "mark_chunk_pct": {m: round(100.0 * mark_doc_counts[m] / n, 2) for m in ALL_MARKS},
    }


def run_self_test() -> None:
    print("Running build_polish_dataset.py self-tests...")

    # 1. Leading stray bullet stripped cleanly
    assert clean_leading_bullet("-এখন আপনার ফোন প্রস্তুত।") == "এখন আপনার ফোন প্রস্তুত।"

    # 2. Bengali compound hyphen regex distinguishes মা-বাবা from 1971-1975 & T-20
    assert BN_COMPOUND_HYPHEN_RE.search("মা-বাবা দিন-রাত পরিশ্রম করেন।")
    assert not BN_COMPOUND_HYPHEN_RE.search("১৯৭১-১৯৭৫ সালে এবং T-20 খেলায়।")

    # 3. Every curated seed normalizes cleanly, has balanced quotes, is rich, and is disjoint from asr_test_samples.json!
    rubric_path = SCRIPT_DIR.parent / "prompts" / "asr_test_samples.json"
    rubric_raws = {x["raw_asr"] for x in json.loads(rubric_path.read_text(encoding="utf-8"))}
    assert len(CURATED_RICH_SEEDS) >= 50
    for s in CURATED_RICH_SEEDS:
        clean = clean_leading_bullet(s)
        assert has_balanced_quotes(clean), f"Unbalanced quote in seed: {clean}"
        ok, tags = has_rich_polish_signal(clean)
        assert ok, f"Seed has no rich mark: {clean}"
        asr = strip_punctuation_for_asr(clean)
        assert asr not in rubric_raws, f"Seed leaked into rubric: {asr}"
        assert asr != clean

    print(f"All build_polish_dataset.py self-tests PASSED! ({len(CURATED_RICH_SEEDS)} curated seeds verified leak-free)")


def main() -> None:
    parser = argparse.ArgumentParser(description="Build Stage-2 Rich-Punctuation Polish dataset (zero regression).")
    parser.add_argument("--v1-data-dir", default="data", help="Existing v1 dataset directory (for 50% replay + val/test copy).")
    parser.add_argument("--out-dir", default="data_polish", help="Separate output directory for Stage-2 polish dataset.")
    parser.add_argument("--rich-target", type=int, default=15000, help="Number of mined rich-punctuation examples.")
    parser.add_argument("--replay-target", type=int, default=15000, help="Number of v1 general replay examples (prevents regression!).")
    parser.add_argument("--seed-upsample", type=int, default=6, help="Upsample factor for curated spoken Bengali seeds.")
    parser.add_argument("--tiny", action="store_true", help="Fast smoke-test build (~1,500 examples).")
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()

    if args.self_test:
        run_self_test()
        return

    rng = random.Random(args.seed)
    v1_dir = Path(args.v1_data_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rubric_path = SCRIPT_DIR.parent / "prompts" / "asr_test_samples.json"

    rich_total = 800 if args.tiny else args.rich_target
    replay_total = 700 if args.tiny else args.replay_target

    # Per-category mining quotas (heavy emphasis on quotes, Bengali compounds, and exclamations!)
    target_per_tag = {
        "quote": int(rich_total * 0.28),
        "bn_hyphen": int(rich_total * 0.26),
        "excl": int(rich_total * 0.22),
        "dash": int(rich_total * 0.10),
        "colon": int(rich_total * 0.08),
        "semi": int(rich_total * 0.06),
    }

    forbidden = load_forbidden_hashes(v1_dir, rubric_path)
    seen_hashes = set(forbidden)
    print(f"[leak-guard] Protected {len(forbidden):,} val/test/rubric hashes from training leakage.", flush=True)

    # 1. Mine fresh rich-punctuation chunks from FineWeb-2 (skipping first 60k docs already used in v1!) & bn_wiki
    tag_buckets: dict[str, list[dict]] = {t: [] for t in target_per_tag}
    web_docs = 3000 if args.tiny else 90000
    wiki_docs = 1500 if args.tiny else 45000

    mine_rich_chunks_from_hf(
        repo="HuggingFaceFW/fineweb-2",
        config_name="ben_Beng",
        source_name="bn_web",
        max_docs=web_docs,
        target_per_tag=target_per_tag,
        tag_buckets=tag_buckets,
        seen_hashes=seen_hashes,
        rng=rng,
        skip_docs=0 if args.tiny else 60000,
    )
    mine_rich_chunks_from_hf(
        repo="wikimedia/wikipedia",
        config_name="20231101.bn",
        source_name="bn_wiki",
        max_docs=wiki_docs,
        target_per_tag=target_per_tag,
        tag_buckets=tag_buckets,
        seen_hashes=seen_hashes,
        rng=rng,
        skip_docs=0 if args.tiny else 35000,
    )

    mined_items: list[dict] = []
    for t, items in tag_buckets.items():
        mined_items.extend(items)
    print(f"[mined] Collected {len(mined_items):,} fresh leak-free rich-punctuation chunks!", flush=True)

    # 2. Add curated spoken Bengali rich-punctuation anchors (upsampled)
    seed_items: list[dict] = []
    for s in CURATED_RICH_SEEDS:
        clean = clean_leading_bullet(s)
        raw_asr = strip_punctuation_for_asr(clean)
        for _ in range(args.seed_upsample):
            seed_items.append({"raw_asr": raw_asr, "punctuated": clean, "source": "curated_rich_seed"})
    print(f"[seeds] Added {len(seed_items):,} curated spoken Bengali anchors ({len(CURATED_RICH_SEEDS)} x {args.seed_upsample})", flush=True)

    # 3. Sample clean 50% replay from v1 `punct_train.jsonl` (cleaning any stray leading bullets!)
    replay_items: list[dict] = []
    v1_train = v1_dir / "punct_train.jsonl"
    if v1_train.exists():
        v1_all = []
        with open(v1_train, "r", encoding="utf-8") as f:
            for line in f:
                rec = json.loads(line)
                clean = clean_leading_bullet(rec["punctuated"])
                raw_asr = strip_punctuation_for_asr(clean)
                h = hashlib.md5(raw_asr.encode("utf-8")).hexdigest()
                if h in forbidden or raw_asr == clean:
                    continue
                v1_all.append({"raw_asr": raw_asr, "punctuated": clean, "source": f"replay_{rec.get('source', 'v1')}"})
        rng.shuffle(v1_all)
        replay_items = v1_all[:replay_total]
        print(f"[replay] Sampled {len(replay_items):,} clean v1 replay chunks from {v1_train}", flush=True)

    combined = mined_items + seed_items + replay_items
    rng.shuffle(combined)

    train_stats = write_split(combined, out_dir / "punct_train.jsonl", DEFAULT_INSTRUCTION)

    # Copy v1 val & test unchanged so v1 vs. v2 comparison is 100% apples-to-apples!
    for fname in ("punct_val.jsonl", "punct_test.jsonl"):
        src = v1_dir / fname
        if src.exists():
            shutil.copy2(src, out_dir / fname)

    stats = {
        "v1_data_dir": str(v1_dir),
        "mined_by_tag": {t: len(v) for t, v in tag_buckets.items()},
        "curated_seed_rows": len(seed_items),
        "replay_rows": len(replay_items),
        "train": train_stats,
    }
    (out_dir / "dataset_stats.json").write_text(json.dumps(stats, indent=2, ensure_ascii=False), encoding="utf-8")

    pct = train_stats["mark_chunk_pct"]
    q_pct = pct['"']
    print("\n=== Stage-2 Polish Dataset Summary ===")
    print(
        f"  train: {train_stats['examples']:,} examples | avg {train_stats['avg_words']} words | "
        f"quote={q_pct}% != {pct['!']}% bn_hyphen={train_stats['bn_compound_hyphen_pct']}% "
        f"—={pct['—']}% :={pct[':']}% ;={pct[';']}% ?={pct['?']}%",
        flush=True,
    )
    print(f"Saved Stage-2 polish dataset to {out_dir}/ (v1 {v1_dir}/ untouched!).")
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)


if __name__ == "__main__":
    main()
