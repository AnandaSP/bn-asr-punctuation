"""Export, Plot, Optionally Quantize to Q8 ONNX, and Publish to Hugging Face Hub.

Safety & Portfolio Best Practices:
  1. Exports clean `bf16` safetensors (~109 MB for Torsa-54M) or tiny LoRA adapter (~4 MB)
     — NEVER uploads `state.pt`!
  2. Bundles `spm.model` (+ generates HF `tokenizer.json` with `byte_fallback=True` when
     `--export-onnx` or `--export-fast-tokenizer` is enabled).
  3. Plots training loss + live Core-4 / Full-9 F1 curves (`assets/training_curves.png`).
  4. Generates a rich, portfolio-grade Hugging Face Model Card (`README.md`) with real
     eval tables, honest limitations, and copy-paste quickstart code.
  5. Uploads as PRIVATE by default (pass `--public` after verifying on Hub; `--dry-run` to preview!).

Usage:
    python scripts/export_and_publish.py --self-test
    python scripts/export_and_publish.py --repo ASPal8/torsa-54m-bn-punct --ckpt ckpt_torsa_punct/best_hf --eval-json eval_torsa_full/eval_report.json --train-log ckpt_torsa_punct/train_log.jsonl --dry-run
    python scripts/export_and_publish.py --repo ASPal8/torsa-54m-bn-punct --ckpt ckpt_torsa_punct/best_hf --eval-json eval_torsa_full/eval_report.json --export-onnx --public
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import tempfile
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from punct_utils import ALL_MARKS, CORE_MARKS, DEFAULT_INSTRUCTION


def plot_training_curves(train_log_path: Path, out_png: Path) -> bool:
    """Plot training loss and live validation Core-4 / Full-9 F1 from train_log.jsonl."""
    if not train_log_path.exists():
        return False
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    train_steps, train_losses = [], []
    eval_steps, core4_f1s, full9_f1s, wprs = [], [], [], []

    with open(train_log_path, "r", encoding="utf-8") as f:
        for line in f:
            rec = json.loads(line)
            if rec.get("type") == "train":
                train_steps.append(rec["step"])
                train_losses.append(rec["loss"])
            elif rec.get("type") == "eval":
                eval_steps.append(rec["step"])
                core4_f1s.append(rec["core4"]["macro_f1"])
                full9_f1s.append(rec["full9"]["macro_f1"])
                wprs.append(rec["wpr"] * 100.0)

    if not train_steps and not eval_steps:
        return False

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.2))
    if train_steps:
        ax1.plot(train_steps, train_losses, color="#2563eb", linewidth=1.6, label="Train Loss")
        ax1.set_title("Training Loss (Answer-Only -100 Masked)")
        ax1.set_xlabel("Optimizer Step")
        ax1.set_ylabel("Cross-Entropy Loss")
        ax1.grid(alpha=0.3)
        ax1.legend()

    if eval_steps:
        ax2.plot(eval_steps, core4_f1s, marker="o", color="#16a34a", linewidth=2.0, label="Core-4 Macro-F1 (Dari, Comma, ?, !)")
        ax2.plot(eval_steps, full9_f1s, marker="s", color="#9333ea", linewidth=1.8, label="Full-9 Macro-F1")
        ax2.set_title("Validation Punctuation Restoration F1")
        ax2.set_xlabel("Optimizer Step")
        ax2.set_ylabel("Macro-F1")
        ax2.set_ylim(0.0, 1.0)
        ax2.grid(alpha=0.3)
        ax2.legend()

    fig.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=150)
    plt.close(fig)
    return True


def build_model_card(
    repo_id: str,
    base_model: str,
    is_adapter: bool,
    eval_report: dict | None,
    has_plot: bool,
    has_onnx: bool,
) -> str:
    short_name = repo_id.split("/")[-1]
    params_m = eval_report.get("params_m", 54.54) if eval_report else 54.54
    tags = [
        "bengali",
        "bangla",
        "asr-post-processing",
        "punctuation-restoration",
        "qwen3",
        "nadi-series",
        "indic",
    ]
    if is_adapter:
        tags.append("lora")
        tags.append("peft")
    if has_onnx:
        tags.append("onnx")

    lines = [
        "---",
        "language:",
        "  - bn",
        "license: apache-2.0",
        "library_name: " + ("peft" if is_adapter else "transformers"),
        "pipeline_tag: text-generation",
        f"base_model: {base_model}",
        "tags:",
        *[f"  - {t}" for t in tags],
        "datasets:",
        "  - wikimedia/wikipedia",
        "  - wikimedia/wikisource",
        "  - HuggingFaceFW/fineweb-2",
        "---",
        "",
        f"# {short_name} — Bengali ASR Punctuation & Formatting Restorer",
        "",
        f"**{short_name}** restores rich Bengali punctuation and formatting (`।`, `,`, `?`, `!`, `:`, `;`, `-`, `—`, `\"`) "
        f"on raw unpunctuated Speech-to-Text (ASR) output from Whisper, IndicConformer, or Google STT.",
        "",
        f"Built by fine-tuning [`{base_model}`](https://huggingface.co/{base_model}) (`{params_m}M` from-scratch Bengali Qwen3, "
        f"Nadi Series) on ~90,000 self-supervised Bengali `(raw_asr, punctuated)` pairs with answer-only `-100` loss masking.",
        "",
        "## Example",
        "",
        "- **Raw ASR Input:** `আজ সকালে কলকাতায় প্রবল বৃষ্টি হয়েছে তবে বিকেলে রোদ উঠবে আপনি কি ছাতা নিয়ে বেরিয়েছেন`",
        "- **Restored Output:** `আজ সকালে কলকাতায় প্রবল বৃষ্টি হয়েছে, তবে বিকেলে রোদ উঠবে। আপনি কি ছাতা নিয়ে বেরিয়েছেন?`",
        "",
    ]

    if has_plot:
        lines += ["## Training Progress", "", "![Training Curves](assets/training_curves.png)", ""]

    if eval_report:
        blk = eval_report.get("test_split") or eval_report.get("spoken_rubric")
        if blk:
            grd = blk["guarded"]
            raw = blk["raw"]
            lines += [
                "## Evaluation Metrics",
                "",
                "| Mode | Core-4 Macro-F1 (`।,? !`) | Full-9 Macro-F1 | WPR (%) | Exact Word Match (%) | Speed |",
                "| :--- | :---: | :---: | :---: | :---: | :---: |",
                f"| Raw Generation | `{raw['core4']['macro_f1']:.4f}` | `{raw['full9']['macro_f1']:.4f}` | `{raw['wpr']*100:.2f}%` | `{raw['exact_word_match_rate']*100:.1f}%` | `{blk['speed']['words_per_sec']} words/s` |",
                f"| + Word-Preserving Guard | **`{grd['core4']['macro_f1']:.4f}`** | **`{grd['full9']['macro_f1']:.4f}`** | **`{grd['wpr']*100:.2f}%`** | **`{grd['exact_word_match_rate']*100:.1f}%`** | `{blk['speed']['words_per_sec']} words/s` |",
                "",
                "### Per-Mark F1 (Guarded)",
                "",
                "| Mark | Tier | Precision | Recall | F1 |",
                "| :---: | :---: | :---: | :---: | :---: |",
            ]
            for m in ALL_MARKS:
                pm = grd["per_mark"][m]
                tier = "Core-4" if m in CORE_MARKS else "Rich-5"
                md_m = f"`{m}`" if m != '"' else '`"`'
                lines.append(f"| {md_m} | {tier} | `{pm['precision']:.4f}` | `{pm['recall']:.4f}` | **`{pm['f1']:.4f}`** |")
            lines.append("")

    if has_onnx:
        lines += [
            "## Web / Edge ONNX Artifact",
            "",
            "This repo also includes a **dynamic QUInt8 ONNX** export (`onnx/model_quantized.onnx`) + `tokenizer.json` "
            "for fast CPU or in-browser `Transformers.js` deployment.",
            "",
        ]

    lines += [
        "## Quickstart (PyTorch + SentencePiece)",
        "",
        "```python",
        "import sentencepiece as spm, torch",
        "from huggingface_hub import hf_hub_download",
        "from transformers import AutoModelForCausalLM",
        "",
        f'repo = "{repo_id}"',
        'sp = spm.SentencePieceProcessor(model_file=hf_hub_download(repo, "spm.model"))',
        "model = AutoModelForCausalLM.from_pretrained(repo, torch_dtype=torch.bfloat16).eval()",
        "",
        'raw_asr = "আজ সকালে বৃষ্টি হয়েছে আপনি কি ছাতা নিয়েছেন"',
        f'prompt = f"<|im_start|>user\\n{DEFAULT_INSTRUCTION}\\n{{raw_asr}}<|im_end|>\\n<|im_start|>assistant\\n"',
        "x = torch.tensor([sp.encode(prompt)])",
        "y = model.generate(x, max_new_tokens=int(x.shape[1] * 1.3), do_sample=False, eos_token_id=sp.piece_to_id('<|im_end|>'))",
        "print(sp.decode(y[0, x.shape[1]:].tolist()).replace('<|im_end|>', '').strip())",
        "```",
        "",
        "## Limitations & Ethical Notes",
        "",
        "- Trained on self-supervised clean Bengali corpora (Wikipedia, Wikisource, FineWeb-2); heavy disfluencies (`উম`, `আহ`) or noisy code-mixed Banglish transcripts may need light cleaning first.",
        "- For long transcripts (>120 words), use the sliding-window chunker + Word-Preserving Guard in `scripts/infer_punct.py` to guarantee 100% verbatim ASR word preservation.",
        "",
    ]
    return "\n".join(lines)


def export_q8_onnx_into(model_dir: Path, stage_dir: Path) -> None:
    """Convert spm.model -> tokenizer.json + export dynamic QUInt8 ONNX into `stage_dir/onnx/`."""
    from onnxruntime.quantization import QuantType, quantize_dynamic
    from transformers import PreTrainedTokenizerFast
    from transformers.convert_slow_tokenizer import SpmConverter

    spm_path = model_dir / "spm.model"
    if spm_path.exists():
        class _Shim:
            vocab_file = str(spm_path)

        converted = SpmConverter(_Shim()).converted()
        fast_tok = PreTrainedTokenizerFast(
            tokenizer_object=converted,
            pad_token="<|pad|>",
            unk_token="<|unk|>",
            bos_token="<|bos|>",
            eos_token="<|eos|>",
            clean_up_tokenization_spaces=False,
        )
        fast_tok.save_pretrained(stage_dir)

        user_syms = {"<|im_start|>", "<|im_end|>", "<|bn|>", "<|en|>"}
        tj_path = stage_dir / "tokenizer.json"
        tj = json.loads(tj_path.read_text(encoding="utf-8"))
        if tj.get("model", {}).get("type") == "Unigram":
            tj["model"]["byte_fallback"] = True
        tj["added_tokens"] = [t for t in tj.get("added_tokens", []) if t.get("content") not in user_syms]
        tj["decoder"] = {
            "type": "Sequence",
            "decoders": [
                {"type": "Replace", "pattern": {"String": "▁"}, "content": " "},
                {"type": "ByteFallback"},
                {"type": "Fuse"},
                {"type": "Strip", "content": " ", "start": 1, "stop": 0},
            ],
        }
        tj_path.write_text(json.dumps(tj, indent=2, ensure_ascii=False), encoding="utf-8")

        tc_path = stage_dir / "tokenizer_config.json"
        if tc_path.exists():
            tc = json.loads(tc_path.read_text(encoding="utf-8"))
            if "added_tokens_decoder" in tc:
                tc["added_tokens_decoder"] = {
                    k: v for k, v in tc["added_tokens_decoder"].items() if v.get("content") not in user_syms
                }
            tc_path.write_text(json.dumps(tc, indent=2, ensure_ascii=False), encoding="utf-8")

    try:
        import optimum.utils.import_utils as _opt_import_utils

        _opt_import_utils._diffusers_available = False
    except Exception:
        pass
    from optimum.exporters.onnx import main_export

    raw_dir = stage_dir / "_raw_onnx"
    onnx_dir = stage_dir / "onnx"
    onnx_dir.mkdir(parents=True, exist_ok=True)
    main_export(model_name_or_path=str(model_dir), output=raw_dir, task="text-generation-with-past", device="cpu", dtype="fp32")
    quantize_dynamic(
        model_input=str(raw_dir / "model.onnx"),
        model_output=str(onnx_dir / "model_quantized.onnx"),
        weight_type=QuantType.QUInt8,
    )
    shutil.rmtree(raw_dir)
    q8_mb = (onnx_dir / "model_quantized.onnx").stat().st_size / 1e6
    print(f"[onnx] exported dynamic QUInt8 ONNX: {q8_mb:.1f} MB", flush=True)


def run_self_test() -> None:
    print("Running export_and_publish.py self-tests...")
    fake_eval = {
        "params_m": 54.54,
        "test_split": {
            "raw": {"core4": {"macro_f1": 0.84}, "full9": {"macro_f1": 0.72}, "wpr": 0.994, "exact_word_match_rate": 0.93},
            "guarded": {
                "core4": {"macro_f1": 0.85},
                "full9": {"macro_f1": 0.73},
                "wpr": 1.0,
                "exact_word_match_rate": 1.0,
                "per_mark": {m: {"precision": 0.85, "recall": 0.82, "f1": 0.835} for m in ALL_MARKS},
            },
            "speed": {"words_per_sec": 120.5},
        },
    }
    card = build_model_card(
        repo_id="ASPal8/torsa-54m-bn-punct",
        base_model="ASPal8/torsa-54m-base",
        is_adapter=False,
        eval_report=fake_eval,
        has_plot=True,
        has_onnx=True,
    )
    assert "ASPal8/torsa-54m-bn-punct" in card
    assert "Core-4 Macro-F1" in card
    assert "onnx/model_quantized.onnx" in card
    print("All export_and_publish.py self-tests PASSED!")


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage, plot, optionally ONNX-export, and publish Punctuation model to HF.")
    parser.add_argument("--repo", default=None, help="Target HF repo ID (e.g., ASPal8/torsa-54m-bn-punct).")
    parser.add_argument("--ckpt", default=None, help="Checkpoint dir (best_hf/, best_merged_hf/, or best_adapter/).")
    parser.add_argument("--base-model", default="ASPal8/torsa-54m-base")
    parser.add_argument("--eval-json", default=None)
    parser.add_argument("--train-log", default=None)
    parser.add_argument("--export-onnx", action="store_true", help="Also export dynamic Q8 ONNX (~55 MB) for web/edge.")
    parser.add_argument("--public", action="store_true", help="Create repo as public (default: private).")
    parser.add_argument("--dry-run", action="store_true", help="Stage files locally and print README without uploading.")
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()

    if args.self_test:
        run_self_test()
        return

    if not args.repo or not args.ckpt:
        raise SystemExit("Pass --repo and --ckpt (or --self-test).")

    ckpt_dir = Path(args.ckpt)
    is_adapter = (ckpt_dir / "adapter_config.json").exists()
    eval_report = json.loads(Path(args.eval_json).read_text(encoding="utf-8")) if args.eval_json else None

    with tempfile.TemporaryDirectory() as tmp:
        stage = Path(tmp) / "stage"
        stage.mkdir()

        if is_adapter:
            shutil.copytree(ckpt_dir, stage, dirs_exist_ok=True)
        else:
            import torch
            from transformers import AutoModelForCausalLM

            print(f"[stage] Exporting clean bf16 safetensors from {ckpt_dir}...", flush=True)
            model = AutoModelForCausalLM.from_pretrained(ckpt_dir, torch_dtype=torch.bfloat16)
            model.save_pretrained(stage, safe_serialization=True)
            for fname in ("spm.model", "spm.vocab", "meta.json", "punct_meta.json"):
                if (ckpt_dir / fname).exists():
                    shutil.copy2(ckpt_dir / fname, stage / fname)

        has_plot = False
        if args.train_log:
            has_plot = plot_training_curves(Path(args.train_log), stage / "assets" / "training_curves.png")

        has_onnx = False
        if args.export_onnx:
            if is_adapter:
                raise SystemExit("Cannot export ONNX directly from a LoRA adapter; pass --ckpt best_merged_hf instead!")
            export_q8_onnx_into(stage, stage)
            has_onnx = True

        card = build_model_card(args.repo, args.base_model, is_adapter, eval_report, has_plot, has_onnx)
        (stage / "README.md").write_text(card, encoding="utf-8")

        if args.dry_run:
            print("=== DRY RUN STAGED FILES ===")
            for p in sorted(stage.rglob("*")):
                if p.is_file():
                    print(f"  {p.relative_to(stage)} ({p.stat().st_size / 1e6:.2f} MB)")
            print("\n=== GENERATED README.md ===\n")
            print(card)
            return

        from huggingface_hub import HfApi

        api = HfApi()
        api.create_repo(repo_id=args.repo, exist_ok=True, private=not args.public)
        if args.public:
            api.update_repo_visibility(repo_id=args.repo, private=False)
        api.upload_folder(folder_path=str(stage), repo_id=args.repo, commit_message=f"Upload {args.repo}")
        print(f"Uploaded cleanly to https://huggingface.co/{args.repo} (private={not args.public})")


if __name__ == "__main__":
    main()
