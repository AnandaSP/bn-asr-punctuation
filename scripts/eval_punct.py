"""Comprehensive Evaluation Harness for Bengali ASR Punctuation Restoration.

Evaluates any checkpoint (Zero-Shot Base, Full SFT, LoRA adapter, or Merged LoRA) on:
  1. Held-out corpus test split (`data/punct_test.jsonl`)
  2. Handcrafted spoken Bengali ASR rubric (`prompts/asr_test_samples.json`)

Computes BOTH Raw model output AND Word-Preserving Guard output:
  - Per-mark Precision / Recall / F1 across all 9 marks (। , ? ! : ; - — ")
  - Core-4 Macro-F1 & Micro-F1 (। , ? !) — standard ASR benchmark
  - Full-9 Macro-F1 & Micro-F1 — rich formatting benchmark
  - Word Preservation Rate (WPR %) & Exact Word Match Rate (%)
  - Throughput (ms/example & words/sec)

Also supports side-by-side Markdown comparison across multiple runs:
    python scripts/eval_punct.py --compare eval_base/report.json eval_torsa_full/report.json eval_torsa_lora/report.json

Usage:
    python scripts/eval_punct.py --self-test
    python scripts/eval_punct.py --model ckpt_torsa_punct/best_hf --test-jsonl data/punct_test.jsonl --out-dir eval_torsa_full
    python scripts/eval_punct.py --model ASPal8/torsa-54m-base --adapter ckpt_torsa_lora/best_adapter --out-dir eval_torsa_lora
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch
from tqdm import tqdm

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from punct_utils import (
    ALL_MARKS,
    CORE_MARKS,
    DEFAULT_INSTRUCTION,
    accumulate_pair_stats,
    apply_word_preserving_guard,
    format_inference_prompt,
    init_eval_accumulators,
    resolve_spm_path,
    summarize_eval_metrics,
)


def load_model_and_sp(model_path: str, adapter_path: str | None, tokenizer_path: str | None, device: str):
    import sentencepiece as spm
    from transformers import AutoModelForCausalLM

    # Prefer tokenizer bundled inside adapter or fine-tuned checkpoint
    tok_source = tokenizer_path
    if tok_source is None:
        if adapter_path and (Path(adapter_path) / "spm.model").is_file():
            tok_source = str(Path(adapter_path) / "spm.model")
    spm_path = resolve_spm_path(model_path, tok_source)
    sp = spm.SentencePieceProcessor(model_file=str(spm_path))

    dtype = torch.bfloat16 if (device == "cuda" and torch.cuda.is_bf16_supported()) else (torch.float16 if device == "cuda" else torch.float32)
    model = AutoModelForCausalLM.from_pretrained(model_path, torch_dtype=dtype).to(device)

    if adapter_path:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, adapter_path)
        model = model.merge_and_unload()

    model.eval()
    model.config.use_cache = True
    params_m = round(sum(p.numel() for p in model.parameters()) / 1e6, 2)
    return model, sp, dtype, params_m


@torch.no_grad()
def predict_single(
    model,
    sp,
    raw_asr: str,
    instruction: str,
    im_end_id: int,
    dtype: torch.dtype,
    device: str,
    max_new_ratio: float = 1.30,
) -> str:
    prompt = format_inference_prompt(raw_asr, instruction=instruction)
    prompt_ids = sp.encode(prompt)
    raw_len = max(1, len(sp.encode(raw_asr)))
    max_new = min(512, max(24, int(raw_len * max_new_ratio) + 16))
    x = torch.tensor([prompt_ids], dtype=torch.long, device=device)

    with torch.autocast("cuda", dtype=dtype, enabled=(device == "cuda")):
        y = model.generate(
            x,
            max_new_tokens=max_new,
            do_sample=False,
            eos_token_id=[im_end_id, sp.eos_id()],
            pad_token_id=sp.pad_id(),
        )
    reply_ids = y[0, x.shape[1] :].tolist()
    for stop_id in (im_end_id, sp.eos_id()):
        if stop_id in reply_ids:
            reply_ids = reply_ids[: reply_ids.index(stop_id)]
    return sp.decode(reply_ids).strip()


def evaluate_examples(
    examples: list[dict],
    predict_fn,
    desc: str = "eval",
) -> tuple[dict, dict, list[dict], dict]:
    """Run prediction on a list of {'raw_asr', 'reference'} dicts and score both Raw & Guarded outputs."""
    raw_counts, raw_wpr = init_eval_accumulators()
    guard_counts, guard_wpr = init_eval_accumulators()
    detailed: list[dict] = []

    t0 = time.time()
    total_words = 0

    for item in tqdm(examples, desc=desc):
        raw_asr = item["raw_asr"]
        ref = item.get("reference") or item["punctuated"]
        total_words += len(raw_asr.split())

        t_item = time.time()
        pred_raw = predict_fn(raw_asr)
        ms = (time.time() - t_item) * 1000.0
        pred_guarded = apply_word_preserving_guard(raw_asr, pred_raw)

        accumulate_pair_stats(ref, pred_raw, raw_counts, raw_wpr)
        accumulate_pair_stats(ref, pred_guarded, guard_counts, guard_wpr)

        detailed.append(
            {
                "id": item.get("id", ""),
                "domain": item.get("domain", item.get("source", "")),
                "raw_asr": raw_asr,
                "reference": ref,
                "pred_raw": pred_raw,
                "pred_guarded": pred_guarded,
                "latency_ms": round(ms, 1),
            }
        )

    elapsed = max(1e-6, time.time() - t0)
    speed = {
        "total_sec": round(elapsed, 2),
        "ms_per_example": round(1000.0 * elapsed / max(1, len(examples)), 1),
        "words_per_sec": round(total_words / elapsed, 1),
    }
    return (
        summarize_eval_metrics(raw_counts, raw_wpr),
        summarize_eval_metrics(guard_counts, guard_wpr),
        detailed,
        speed,
    )


def format_markdown_report(report: dict) -> str:
    lines = [
        f"# Evaluation Report — `{report['label']}`",
        "",
        f"- **Model:** `{report['model']}`" + (f" + adapter `{report['adapter']}`" if report.get("adapter") else ""),
        f"- **Params:** `{report['params_m']}M` | **Device:** `{report['device']}`",
        "",
    ]
    for split_key, title in (("test_split", "Held-Out Test Split"), ("spoken_rubric", "Spoken Bengali ASR Rubric (20 Samples)")):
        block = report.get(split_key)
        if not block:
            continue
        raw_m = block["raw"]
        grd_m = block["guarded"]
        spd = block["speed"]
        lines += [
            f"## {title} (`n={raw_m['total_examples']}`)",
            "",
            f"- **Speed:** `{spd['ms_per_example']} ms/example` (`{spd['words_per_sec']} words/sec`)",
            "",
            "| Output Mode | Core-4 Macro-F1 (`।,? !`) | Core-4 Micro-F1 | Full-9 Macro-F1 | Full-9 Micro-F1 | WPR (%) | Exact Word Match (%) |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
            f"| **Raw Generation** | `{raw_m['core4']['macro_f1']:.4f}` | `{raw_m['core4']['micro_f1']:.4f}` | `{raw_m['full9']['macro_f1']:.4f}` | `{raw_m['full9']['micro_f1']:.4f}` | `{raw_m['wpr']*100:.2f}%` | `{raw_m['exact_word_match_rate']*100:.1f}%` |",
            f"| **+ Word-Preserving Guard** | **`{grd_m['core4']['macro_f1']:.4f}`** | **`{grd_m['core4']['micro_f1']:.4f}`** | **`{grd_m['full9']['macro_f1']:.4f}`** | **`{grd_m['full9']['micro_f1']:.4f}`** | **`{grd_m['wpr']*100:.2f}%`** | **`{grd_m['exact_word_match_rate']*100:.1f}%`** |",
            "",
            "### Per-Mark Breakdown (Guarded)",
            "",
            "| Mark | Tier | Support | Precision | Recall | F1 |",
            "| :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
        for m in ALL_MARKS:
            pm = grd_m["per_mark"][m]
            tier = "Core-4" if m in CORE_MARKS else "Rich-5"
            mark_disp = f"`{m}`" if m != '"' else '`"`'
            lines.append(
                f"| {mark_disp} | {tier} | {pm['support']} | `{pm['precision']:.4f}` | `{pm['recall']:.4f}` | **`{pm['f1']:.4f}`** |"
            )
        lines.append("")

    if report.get("spoken_rubric_samples"):
        lines += ["## Sample Spoken ASR Predictions (Guarded)", ""]
        for ex in report["spoken_rubric_samples"][:8]:
            lines += [
                f"### `{ex['id']}` ({ex['domain']})",
                f"- **Raw ASR:** {ex['raw_asr']}",
                f"- **Pred   :** {ex['pred_guarded']}",
                f"- **Ref    :** {ex['reference']}",
                "",
            ]

    return "\n".join(lines)


def compare_reports(paths: list[str]) -> str:
    """Print a clean side-by-side Markdown comparison table across multiple eval_report.json files."""
    rows = []
    for p in paths:
        rep = json.loads(Path(p).read_text(encoding="utf-8"))
        blk = rep.get("test_split") or rep.get("spoken_rubric")
        grd = blk["guarded"]
        raw = blk["raw"]
        pm = grd["per_mark"]
        rows.append(
            f"| `{rep['label']}` | `{rep['params_m']}M` | **`{grd['core4']['macro_f1']:.4f}`** | "
            f"**`{grd['full9']['macro_f1']:.4f}`** | `{pm['।']['f1']:.3f}` | `{pm[',']['f1']:.3f}` | "
            f"`{pm['?']['f1']:.3f}` | `{pm['!']['f1']:.3f}` | `{raw['wpr']*100:.2f}%` | `{blk['speed']['words_per_sec']}` |"
        )

    header = [
        "| Run | Params | Core-4 F1 | Full-9 F1 | `।` F1 | `,` F1 | `?` F1 | `!` F1 | Raw WPR | Words/s |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    return "\n".join(header + rows)


def run_self_test() -> None:
    print("Running eval_punct.py self-tests...")
    rubric_path = SCRIPT_DIR.parent / "prompts" / "asr_test_samples.json"
    samples = json.loads(rubric_path.read_text(encoding="utf-8"))
    assert len(samples) >= 20, f"Expected >=20 ASR samples, got {len(samples)}"

    # Mock predictor: returns exact reference on even rows, unpunctuated raw on odd rows
    ref_map = {s["raw_asr"]: s["reference"] for s in samples}
    toggle = {"i": 0}

    def mock_predict(raw_asr: str) -> str:
        idx = toggle["i"]
        toggle["i"] += 1
        return ref_map[raw_asr] if (idx % 2 == 0) else raw_asr

    raw_m, grd_m, detailed, spd = evaluate_examples(samples[:6], mock_predict, desc="self-test")
    assert raw_m["wpr"] == 1.0 and grd_m["wpr"] == 1.0
    assert 0.4 < grd_m["core4"]["macro_f1"] < 0.9, f"Unexpected mock F1: {grd_m['core4']}"
    assert len(detailed) == 6 and spd["words_per_sec"] > 0

    fake_rep = {
        "label": "mock-run",
        "model": "mock",
        "adapter": None,
        "params_m": 54.54,
        "device": "cpu",
        "test_split": {"raw": raw_m, "guarded": grd_m, "speed": spd},
        "spoken_rubric_samples": detailed,
    }
    md = format_markdown_report(fake_rep)
    assert "Core-4 Macro-F1" in md and "Word-Preserving Guard" in md
    print("All eval_punct.py self-tests PASSED!")


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate Bengali ASR Punctuation Restoration models.")
    parser.add_argument("--model", default=None, help="HF repo or local checkpoint folder.")
    parser.add_argument("--adapter", default=None, help="Optional LoRA adapter directory.")
    parser.add_argument("--tokenizer", default=None, help="Optional explicit spm.model path.")
    parser.add_argument("--label", default=None, help="Display name for this run in reports/tables.")
    parser.add_argument("--instruction", default=DEFAULT_INSTRUCTION)
    parser.add_argument("--test-jsonl", default=None, help="Held-out punct_test.jsonl path.")
    parser.add_argument("--max-test-samples", type=int, default=500, help="Cap test split samples for fast eval (0 = all).")
    parser.add_argument("--rubric-json", default="prompts/asr_test_samples.json", help="Spoken ASR qualitative rubric.")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--out-dir", default="eval_punct")
    parser.add_argument("--compare", nargs="+", default=None, help="Compare multiple eval_report.json files.")
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()

    if args.self_test:
        run_self_test()
        return

    if args.compare:
        print(compare_reports(args.compare))
        return

    if not args.model:
        raise SystemExit("Please pass --model (or --compare / --self-test).")

    model, sp, dtype, params_m = load_model_and_sp(args.model, args.adapter, args.tokenizer, args.device)
    im_end_id = sp.piece_to_id("<|im_end|>")
    label = args.label or (Path(args.adapter).parent.name if args.adapter else Path(args.model).name)

    def _pred(raw_asr: str) -> str:
        return predict_single(model, sp, raw_asr, args.instruction, im_end_id, dtype, args.device)

    report: dict = {
        "label": label,
        "model": args.model,
        "adapter": args.adapter,
        "params_m": params_m,
        "device": args.device,
    }

    if args.test_jsonl and Path(args.test_jsonl).exists():
        test_examples = []
        with open(args.test_jsonl, "r", encoding="utf-8") as f:
            for line in f:
                rec = json.loads(line)
                test_examples.append({"raw_asr": rec["raw_asr"], "reference": rec["punctuated"], "source": rec.get("source", "")})
        if args.max_test_samples > 0:
            test_examples = test_examples[: args.max_test_samples]
        raw_m, grd_m, _, spd = evaluate_examples(test_examples, _pred, desc="test_split")
        report["test_split"] = {"raw": raw_m, "guarded": grd_m, "speed": spd}

    rubric_path = Path(args.rubric_json)
    if rubric_path.exists():
        rubric_examples = json.loads(rubric_path.read_text(encoding="utf-8"))
        raw_m, grd_m, detailed, spd = evaluate_examples(rubric_examples, _pred, desc="spoken_rubric")
        report["spoken_rubric"] = {"raw": raw_m, "guarded": grd_m, "speed": spd}
        report["spoken_rubric_samples"] = detailed

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "eval_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    md = format_markdown_report(report)
    (out_dir / "eval_report.md").write_text(md, encoding="utf-8")

    print("\n" + md)
    print(f"\nSaved full evaluation report to {out_dir}/eval_report.json and {out_dir}/eval_report.md")


if __name__ == "__main__":
    main()
