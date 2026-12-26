"""Fine-tune Torsa-54M-Base or Ajoy-150M-Base for Bengali ASR Punctuation Restoration.

Supports BOTH training modes via `--mode`:
  - `--mode full` (default for Torsa-54M): Updates all 54.5M weights for maximum F1 & WPR.
  - `--mode lora` (ideal for Ajoy-150M / multi-adapter HF Space): Trains ~3.4% LoRA weights
    (~4 MB adapter) on all 7 linear projections, and can export a merged standalone model too.

Key features:
  1. Loads base model directly from Hugging Face Hub (`ASPal8/torsa-54m-base` /
     `ASPal8/ajoy-150m-base`) OR a local Drive checkpoint.
  2. Answer-only `-100` loss masking (prompt tokens ignored; only restored text + `<|im_end|>` graded).
  3. Length-bucketed batching to minimize padding waste.
  4. Live dual evaluation during training:
       - Held-out validation loss & perplexity (`val_loss`, `val_ppl`)
       - Real greedy generation Core-4 Macro-F1, Full-9 Macro-F1 & Word Preservation Rate (WPR)
  5. Saves best checkpoint by task F1 (`best_hf/` for Full SFT; `best_adapter/` for LoRA) +
     crash-proof Google Drive auto-sync & CPU-first auto-resume.

Usage:
    python scripts/train_punct.py --self-test
    python scripts/train_punct.py --config configs/torsa_54m_punct.yaml --data-dir data --out-dir ckpt_torsa_punct
    python scripts/train_punct.py --config configs/torsa_54m_punct.yaml --mode lora --data-dir data --out-dir ckpt_torsa_punct_lora
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import yaml

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from punct_utils import (
    DEFAULT_INSTRUCTION,
    accumulate_pair_stats,
    format_inference_prompt,
    init_eval_accumulators,
    resolve_spm_path,
    summarize_eval_metrics,
)


def load_config(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def encode_punct_example(
    messages: list[dict],
    sp,
    max_seq_len: int,
    im_end_id: int,
) -> tuple[list[int], list[int]] | None:
    """Encode a ChatML punctuation restoration pair with `-100` answer-only loss masking."""
    ids: list[int] = []
    labels: list[int] = []

    for msg in messages:
        role = msg["role"]
        content = msg["content"]
        if role in ("system", "user"):
            toks = sp.encode(f"<|im_start|>{role}\n{content}<|im_end|>\n")
            ids.extend(toks)
            labels.extend([-100] * len(toks))
        elif role == "assistant":
            prefix = sp.encode("<|im_start|>assistant\n")
            reply = sp.encode(content) + [im_end_id]
            ids.extend(prefix)
            labels.extend([-100] * len(prefix))
            ids.extend(reply)
            labels.extend(reply)

    # Drop examples that would truncate the target output (truncating punctuation targets creates noisy labels!)
    if len(ids) > max_seq_len:
        return None
    if not any(lbl != -100 for lbl in labels):
        return None
    return ids, labels


def load_jsonl_split(
    path: Path,
    sp,
    max_seq_len: int,
    im_end_id: int,
) -> tuple[list[tuple[list[int], list[int]]], list[dict]]:
    """Load tokenized `(ids, labels)` pairs plus raw metadata records (for greedy F1 eval)."""
    encoded_items: list[tuple[list[int], list[int]]] = []
    raw_records: list[dict] = []
    dropped = 0
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            rec = json.loads(line)
            enc = encode_punct_example(rec["messages"], sp, max_seq_len, im_end_id)
            if enc is None:
                dropped += 1
                continue
            encoded_items.append(enc)
            raw_records.append(rec)
    print(f"[data] {path.name}: {len(encoded_items):,} loaded ({dropped:,} dropped > {max_seq_len} tok)", flush=True)
    return encoded_items, raw_records


def collate_batch(items: list[tuple[list[int], list[int]]], pad_id: int, device: str):
    max_len = max(len(x) for x, _ in items)
    bs = len(items)
    ids = torch.full((bs, max_len), pad_id, dtype=torch.long)
    lab = torch.full((bs, max_len), -100, dtype=torch.long)
    for i, (x, y) in enumerate(items):
        ids[i, : len(x)] = torch.tensor(x, dtype=torch.long)
        lab[i, : len(y)] = torch.tensor(y, dtype=torch.long)
    att = (ids != pad_id).long()
    return ids.to(device, non_blocking=True), lab.to(device, non_blocking=True), att.to(device, non_blocking=True)


def make_batches(
    data: list[tuple[list[int], list[int]]],
    micro_bs: int,
    pad_id: int,
    device: str,
    shuffle: bool,
    rng: random.Random,
):
    """Yield length-bucketed micro-batches to minimize padding while staying randomized."""
    idx = list(range(len(data)))
    if shuffle:
        rng.shuffle(idx)
        pool = micro_bs * 50
        bucketed = []
        for k in range(0, len(idx), pool):
            chunk = idx[k : k + pool]
            chunk.sort(key=lambda i: len(data[i][0]))
            bucketed.extend(chunk)
        batches = [bucketed[k : k + micro_bs] for k in range(0, len(bucketed), micro_bs)]
        rng.shuffle(batches)
    else:
        batches = [idx[k : k + micro_bs] for k in range(0, len(idx), micro_bs)]

    for b in batches:
        yield collate_batch([data[i] for i in b], pad_id, device)


def cosine_lr(step: int, warmup_steps: int, max_steps: int, peak_lr: float, min_lr: float) -> float:
    if step < warmup_steps:
        return peak_lr * (step + 1) / max(1, warmup_steps)
    p = min(1.0, (step - warmup_steps) / max(1, max_steps - warmup_steps))
    return min_lr + 0.5 * (peak_lr - min_lr) * (1.0 + math.cos(math.pi * p))


@torch.no_grad()
def greedy_restore(
    model,
    sp,
    raw_asr: str,
    instruction: str,
    im_end_id: int,
    dtype: torch.dtype,
    device: str,
    max_new_tokens_ratio: float = 1.30,
) -> str:
    """Deterministic greedy restoration for a single ASR string."""
    prompt = format_inference_prompt(raw_asr, instruction=instruction)
    prompt_ids = sp.encode(prompt)
    raw_len = max(1, len(sp.encode(raw_asr)))
    max_new = min(512, max(24, int(raw_len * max_new_tokens_ratio) + 16))
    x = torch.tensor([prompt_ids], dtype=torch.long, device=device)

    with torch.autocast(device_type="cuda" if device == "cuda" else "cpu", dtype=dtype, enabled=(device == "cuda")):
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


@torch.no_grad()
def evaluate_validation(
    model,
    val_encoded: list[tuple[list[int], list[int]]],
    val_records: list[dict],
    sp,
    instruction: str,
    pad_id: int,
    im_end_id: int,
    eval_gen_samples: int,
    dtype: torch.dtype,
    device: str,
) -> dict:
    """Evaluate answer-only val loss/ppl AND live greedy Core-4 / Full-9 F1 + WPR."""
    model.eval()

    # 1. Answer-only val loss & perplexity
    tot_loss = 0.0
    n_batches = 0
    for ids, lab, att in make_batches(val_encoded, 16, pad_id, device, shuffle=False, rng=random.Random(0)):
        with torch.autocast("cuda", dtype=dtype, enabled=(device == "cuda")):
            tot_loss += model(input_ids=ids, attention_mask=att, labels=lab).loss.item()
            n_batches += 1
    val_loss = tot_loss / max(1, n_batches)
    val_ppl = math.exp(min(val_loss, 20.0))

    # 2. Deterministic subset greedy F1 + WPR (real end-to-end ASR restoration quality!)
    prev_cache = getattr(model.config, "use_cache", False)
    model.config.use_cache = True
    counts, wpr_stats = init_eval_accumulators()
    sample_subset = val_records[:eval_gen_samples]
    samples_preview = []
    for i, rec in enumerate(sample_subset):
        pred = greedy_restore(model, sp, rec["raw_asr"], instruction, im_end_id, dtype, device)
        accumulate_pair_stats(rec["punctuated"], pred, counts, wpr_stats)
        if i < 3:
            samples_preview.append({"raw": rec["raw_asr"], "ref": rec["punctuated"], "pred": pred})
    model.config.use_cache = prev_cache

    metrics = summarize_eval_metrics(counts, wpr_stats)
    metrics["val_loss"] = round(val_loss, 4)
    metrics["val_ppl"] = round(val_ppl, 3)
    metrics["score"] = round(0.7 * metrics["core4"]["macro_f1"] + 0.3 * metrics["full9"]["macro_f1"], 4)
    metrics["preview"] = samples_preview
    model.train()
    return metrics


def save_model_artifacts(model, mode: str, spm_path: Path, dst_dir: Path, meta: dict) -> None:
    """Save Full SFT HF folder or LoRA adapter folder + bundled spm.model."""
    if dst_dir.exists():
        shutil.rmtree(dst_dir)
    dst_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(dst_dir)
    for fname in ("spm.model", "spm.vocab", "meta.json"):
        src = spm_path.parent / fname
        if src.exists():
            shutil.copy2(src, dst_dir / fname)
    with open(dst_dir / "punct_meta.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)


def sync_to_drive(out_dir: Path, sync_dir: Path | None) -> None:
    if sync_dir is None:
        return
    sync_dir.mkdir(parents=True, exist_ok=True)
    for fname in ("state.pt", "train_log.jsonl"):
        src = out_dir / fname
        if src.exists():
            tmp = sync_dir / f"{fname}.tmp"
            shutil.copy2(src, tmp)
            os.replace(tmp, sync_dir / fname)
    for sub in ("best_hf", "best_adapter", "best_merged_hf"):
        src_sub = out_dir / sub
        if src_sub.exists():
            dst_sub = sync_dir / sub
            if dst_sub.exists():
                shutil.rmtree(dst_sub)
            shutil.copytree(src_sub, dst_sub)
    print(f"[drive] synced checkpoints & logs -> {sync_dir}", flush=True)


def build_punct_vocab_weights(sp, vocab_size: int, scale: float = 1.0) -> torch.Tensor:
    """Build per-token loss weights that focus extra gradient on rare punctuation marks.

    Default scale=1.0 weights:
      - Normal words / special tokens : 1.0
      - Common marks ('।', ',')       : 2.0
      - Medium marks ('?', ':', '-')  : 3.5
      - Rare rich marks ('!', '"', '—', ';') : 5.5
    """
    weights = torch.ones(vocab_size, dtype=torch.float32)
    rare_marks = ("!", '"', "—", ";")
    med_marks = ("?", ":", "-")
    common_marks = ("।", ",")

    n_pieces = min(vocab_size, sp.get_piece_size())
    for tid in range(8, n_pieces):  # Skip special tokens 0..7 (<|pad|> .. <|en|>)
        piece = sp.id_to_piece(tid)
        if piece.startswith("<0x") and piece.endswith(">"):
            # Handle UTF-8 byte fallback tokens for ASCII punctuation
            b = int(piece[3:5], 16)
            ch = chr(b) if b < 128 else ""
            piece_check = ch
        else:
            piece_check = piece

        if any(m in piece_check for m in rare_marks):
            weights[tid] = 1.0 + (4.5 * scale)
        elif any(m in piece_check for m in med_marks):
            weights[tid] = 1.0 + (2.5 * scale)
        elif any(m in piece_check for m in common_marks):
            weights[tid] = 1.0 + (1.0 * scale)
    return weights


def compute_weighted_causal_loss(logits: torch.Tensor, labels: torch.Tensor, vocab_weights: torch.Tensor) -> torch.Tensor:
    """Compute shifted causal LM cross-entropy weighted by per-target-token importance."""
    shift_logits = logits[:, :-1, :].contiguous()
    shift_labels = labels[:, 1:].contiguous()
    vocab_size = shift_logits.size(-1)
    tok_loss = F.cross_entropy(
        shift_logits.view(-1, vocab_size),
        shift_labels.view(-1),
        ignore_index=-100,
        reduction="none",
    )
    valid_mask = shift_labels != -100
    safe_labels = shift_labels.clamp(min=0)
    tok_w = vocab_weights[safe_labels].to(tok_loss.dtype) * valid_mask.to(tok_loss.dtype)
    return (tok_loss * tok_w.view(-1)).sum() / tok_w.sum().clamp(min=1.0)


def run_self_test() -> None:
    print("Running train_punct.py self-tests...")

    class MockSP:
        def encode(self, s: str) -> list[int]:
            return [10 + (ord(c) % 100) for c in s]

        def get_piece_size(self) -> int:
            return 16

        def id_to_piece(self, tid: int) -> str:
            table = {8: "▁আজ", 9: "।", 10: ",", 11: "?", 12: "-", 13: "!", 14: '"', 15: "—"}
            return table.get(tid, f"<tok{tid}>")

    sp = MockSP()
    im_end_id = 5
    msgs = [
        {"role": "user", "content": "বিরামচিহ্ন বসাও:\nআজ বৃষ্টি হচ্ছে"},
        {"role": "assistant", "content": "আজ বৃষ্টি হচ্ছে।"},
    ]
    ids, labels = encode_punct_example(msgs, sp, max_seq_len=512, im_end_id=im_end_id)
    assert len(ids) == len(labels)
    unmasked = [lbl for lbl in labels if lbl != -100]
    assert len(unmasked) == len("আজ বৃষ্টি হচ্ছে।") + 1
    assert unmasked[-1] == im_end_id

    # Truncation safety: drop over-long examples instead of slicing off the ending punctuation!
    assert encode_punct_example(msgs, sp, max_seq_len=20, im_end_id=im_end_id) is None

    # Collation + length bucketing test on CPU
    data = [(ids, labels), (ids[:30], labels[:30])]
    batches = list(make_batches(data, micro_bs=2, pad_id=0, device="cpu", shuffle=True, rng=random.Random(42)))
    assert len(batches) == 1
    b_ids, b_lab, b_att = batches[0]
    assert b_ids.shape == b_lab.shape == b_att.shape

    # Punctuation-weighted loss sanity check (must match standard CE when weights are all 1.0,
    # and emphasize rare punctuation tokens when enabled!)
    vw = build_punct_vocab_weights(sp, vocab_size=16, scale=1.0)
    assert float(vw[8]) == 1.0 and float(vw[9]) == 2.0 and float(vw[11]) == 3.5 and float(vw[14]) == 5.5
    fake_logits = torch.randn(2, 6, 16)
    fake_labels = torch.tensor([[-100, -100, 8, 9, 14, 5], [-100, 8, 12, 8, 13, 5]])
    ones_w = torch.ones(16)
    loss_unweighted = compute_weighted_causal_loss(fake_logits, fake_labels, ones_w)
    ref_ce = F.cross_entropy(fake_logits[:, :-1, :].reshape(-1, 16), fake_labels[:, 1:].reshape(-1), ignore_index=-100)
    assert abs(loss_unweighted.item() - ref_ce.item()) < 1e-5, f"Mismatch: {loss_unweighted.item()} vs {ref_ce.item()}"
    loss_weighted = compute_weighted_causal_loss(fake_logits, fake_labels, vw)
    assert torch.isfinite(loss_weighted) and loss_weighted.item() > 0

    # Cosine LR schedule sanity
    assert abs(cosine_lr(0, 10, 100, 1e-4, 1e-5) - 1e-5) < 1e-9
    assert abs(cosine_lr(9, 10, 100, 1e-4, 1e-5) - 1e-4) < 1e-9
    assert abs(cosine_lr(100, 10, 100, 1e-4, 1e-5) - 1e-5) < 1e-9
    print("All train_punct.py self-tests PASSED!")


def main() -> None:
    parser = argparse.ArgumentParser(description="Fine-tune Torsa-54M / Ajoy-150M for Bengali ASR Punctuation.")
    parser.add_argument("--config", default="configs/torsa_54m_punct.yaml")
    parser.add_argument("--base-model", default=None, help="Override HF repo or local checkpoint path.")
    parser.add_argument("--tokenizer", default=None, help="Optional explicit spm.model path.")
    parser.add_argument("--mode", choices=["full", "lora"], default=None, help="Override config training.mode.")
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--out-dir", default="ckpt_torsa_punct")
    parser.add_argument("--sync-dir", default=None, help="Optional Google Drive folder for crash-proof auto-sync.")
    parser.add_argument("--epochs", type=float, default=None)
    parser.add_argument("--micro-bs", type=int, default=None)
    parser.add_argument("--grad-acc", type=int, default=None)
    parser.add_argument("--peak-lr", type=float, default=None)
    parser.add_argument("--eval-every", type=int, default=None)
    parser.add_argument("--eval-gen-samples", type=int, default=None)
    parser.add_argument("--grad-ckpt", action="store_true", help="Force-enable gradient checkpointing (for 16 GB T4).")
    parser.add_argument("--no-grad-ckpt", action="store_true", help="Force-disable gradient checkpointing (faster on L4/A100).")
    parser.add_argument("--punct-loss-weight", action="store_true", help="Opt-in: weight rare punctuation tokens higher (2x-5.5x) for Stage-2 polish.")
    parser.add_argument("--punct-weight-scale", type=float, default=1.0, help="Multiplier for punctuation loss weights (default 1.0).")
    parser.add_argument("--save-merged-lora", action="store_true", help="Also export merged standalone HF model after LoRA.")
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()

    if args.self_test:
        run_self_test()
        return

    if not torch.cuda.is_available():
        raise SystemExit("CUDA GPU required! Switch Colab runtime to L4 (or T4) GPU.")

    import sentencepiece as spm
    from transformers import AutoModelForCausalLM

    cfg = load_config(args.config)
    pcfg = cfg["project"]
    tcfg = cfg["training"]
    lcfg = cfg["lora"]

    base_model = args.base_model or pcfg["base_model"]
    instruction = pcfg.get("instruction", DEFAULT_INSTRUCTION)
    mode = args.mode or tcfg.get("mode", "full")
    epochs = float(args.epochs if args.epochs is not None else tcfg["epochs"])
    micro_bs = int(args.micro_bs if args.micro_bs is not None else tcfg["micro_batch_size"])
    grad_acc = int(args.grad_acc if args.grad_acc is not None else tcfg["grad_accum_steps"])
    peak_lr = float(
        args.peak_lr
        if args.peak_lr is not None
        else (tcfg["peak_lr_lora"] if mode == "lora" else tcfg["peak_lr_full"])
    )
    min_lr = peak_lr * float(tcfg.get("min_lr_ratio", 0.08))
    max_seq_len = int(tcfg.get("max_seq_len", 768))
    eval_every = int(args.eval_every if args.eval_every is not None else tcfg["eval_every"])
    eval_gen_samples = int(args.eval_gen_samples if args.eval_gen_samples is not None else tcfg.get("eval_gen_samples", 80))
    log_every = int(tcfg.get("log_every", 25))
    seed = int(tcfg.get("seed", 42))

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.backends.cuda.matmul.allow_tf32 = True

    device = "cuda"
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16

    spm_path = resolve_spm_path(base_model, args.tokenizer)
    sp = spm.SentencePieceProcessor(model_file=str(spm_path))
    im_end_id = sp.piece_to_id("<|im_end|>")
    pad_id = sp.pad_id()

    print(
        f"=== Project 1 Punctuation Training | base={base_model} | mode={mode} | "
        f"gpu={torch.cuda.get_device_name(0)} ({dtype}) ===",
        flush=True,
    )

    model = AutoModelForCausalLM.from_pretrained(base_model, torch_dtype=torch.float32).to(device)
    model.config.use_cache = False

    use_grad_ckpt = False if args.no_grad_ckpt else (args.grad_ckpt or bool(tcfg.get("grad_checkpointing", False)))
    if use_grad_ckpt:
        model.gradient_checkpointing_enable()

    if mode == "lora":
        from peft import LoraConfig, get_peft_model

        lora_config = LoraConfig(
            r=int(lcfg["r"]),
            lora_alpha=int(lcfg["alpha"]),
            lora_dropout=float(lcfg["dropout"]),
            target_modules=list(lcfg["target_modules"]),
            bias="none",
            task_type="CAUSAL_LM",
        )
        model = get_peft_model(model, lora_config)

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(
        f"[model] trainable={trainable_params / 1e6:.2f}M / {total_params / 1e6:.2f}M "
        f"({100.0 * trainable_params / total_params:.2f}%) | ctx={model.config.max_position_embeddings}",
        flush=True,
    )

    data_dir = Path(args.data_dir)
    train_encoded, _ = load_jsonl_split(data_dir / "punct_train.jsonl", sp, min(max_seq_len, model.config.max_position_embeddings), im_end_id)
    val_encoded, val_records = load_jsonl_split(data_dir / "punct_val.jsonl", sp, min(max_seq_len, model.config.max_position_embeddings), im_end_id)

    steps_per_epoch = max(1, math.ceil(len(train_encoded) / (micro_bs * grad_acc)))
    max_steps = max(1, int(math.ceil(steps_per_epoch * epochs)))
    warmup_steps = max(10, int(max_steps * float(tcfg.get("warmup_ratio", 0.05))))

    print(
        f"[plan] epochs={epochs} | eff_bs={micro_bs}x{grad_acc}={micro_bs * grad_acc} | "
        f"max_steps={max_steps:,} | warmup={warmup_steps} | lr={peak_lr:.1e} -> {min_lr:.1e}",
        flush=True,
    )

    # AdamW with weight decay only on >=2D trainable weights
    decay_params = [p for p in model.parameters() if p.requires_grad and p.ndim >= 2]
    nodecay_params = [p for p in model.parameters() if p.requires_grad and p.ndim < 2]
    optimizer = torch.optim.AdamW(
        [
            {"params": decay_params, "weight_decay": float(tcfg.get("weight_decay", 0.01))},
            {"params": nodecay_params, "weight_decay": 0.0},
        ],
        lr=peak_lr,
        betas=(0.9, 0.95),
        fused=True,
    )
    scaler = torch.amp.GradScaler("cuda", enabled=(dtype == torch.float16))

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    sync_dir = Path(args.sync_dir) if args.sync_dir else None

    # Auto-restore from Drive if local state is missing (Colab disconnect resilience)
    state_path = out_dir / "state.pt"
    if not state_path.exists() and sync_dir and (sync_dir / "state.pt").exists():
        print(f"[resume] restoring state.pt from {sync_dir}...", flush=True)
        shutil.copy2(sync_dir / "state.pt", state_path)
        if (sync_dir / "train_log.jsonl").exists():
            shutil.copy2(sync_dir / "train_log.jsonl", out_dir / "train_log.jsonl")

    step = 0
    best_score = -1.0
    if state_path.exists():
        ckpt = torch.load(state_path, map_location="cpu", weights_only=False)
        model.load_state_dict(ckpt["model"], strict=(mode == "full"))
        optimizer.load_state_dict(ckpt["optimizer"])
        step = int(ckpt["step"])
        best_score = float(ckpt.get("best_score", -1.0))
        print(f"[resume] resumed from step={step:,} (best_score={best_score:.4f})", flush=True)

    vocab_weights = None
    if args.punct_loss_weight:
        vocab_weights = build_punct_vocab_weights(
            sp, vocab_size=int(model.config.vocab_size), scale=float(args.punct_weight_scale)
        ).to(device)
        n_boosted = int((vocab_weights > 1.0).sum().item())
        print(
            f"[loss] Punctuation-Weighted Loss ENABLED (scale={args.punct_weight_scale}, "
            f"boosted={n_boosted:,} punct pieces up to {vocab_weights.max().item():.1f}x)",
            flush=True,
        )

    meta_template = {
        "project": pcfg["name"],
        "base_model": base_model,
        "mode": mode,
        "instruction": instruction,
        "punct_loss_weight": bool(args.punct_loss_weight),
        "trainable_params_m": round(trainable_params / 1e6, 3),
        "total_params_m": round(total_params / 1e6, 3),
    }

    log_file = open(out_dir / "train_log.jsonl", "a", encoding="utf-8")
    rng = random.Random(seed + step)

    # Baseline eval at step 0 so you can see exact Before -> After progress!
    if step == 0:
        t_ev = time.time()
        ev = evaluate_validation(
            model, val_encoded, val_records, sp, instruction, pad_id, im_end_id, eval_gen_samples, dtype, device
        )
        print(
            f"[eval step=0 (baseline)] val_ppl={ev['val_ppl']:.2f} | "
            f"core4_F1={ev['core4']['macro_f1']:.4f} | full9_F1={ev['full9']['macro_f1']:.4f} | "
            f"WPR={ev['wpr']*100:.2f}% ({time.time() - t_ev:.1f}s)",
            flush=True,
        )
        log_file.write(json.dumps({"step": 0, "type": "eval", **ev}, ensure_ascii=False) + "\n")
        log_file.flush()

    model.train()
    optimizer.zero_grad(set_to_none=True)
    running_loss = 0.0
    micro_counter = 0
    t0 = time.time()
    epoch_idx = 0

    while step < max_steps:
        epoch_idx += 1
        for ids, lab, att in make_batches(train_encoded, micro_bs, pad_id, device, shuffle=True, rng=rng):
            with torch.autocast("cuda", dtype=dtype):
                if vocab_weights is not None:
                    out = model(input_ids=ids, attention_mask=att)
                    loss = compute_weighted_causal_loss(out.logits, lab, vocab_weights) / grad_acc
                else:
                    loss = model(input_ids=ids, attention_mask=att, labels=lab).loss / grad_acc
            scaler.scale(loss).backward()
            running_loss += loss.item()
            micro_counter += 1

            if micro_counter < grad_acc:
                continue

            lr = cosine_lr(step, warmup_steps, max_steps, peak_lr, min_lr)
            for pg in optimizer.param_groups:
                pg["lr"] = lr

            scaler.unscale_(optimizer)
            grad_norm = torch.nn.utils.clip_grad_norm_(
                [p for p in model.parameters() if p.requires_grad], float(tcfg.get("grad_clip", 1.0))
            ).item()
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)

            step += 1
            step_loss = running_loss
            running_loss = 0.0
            micro_counter = 0

            if step % log_every == 0 or step == 1:
                elapsed = time.time() - t0
                print(
                    f"[step {step:5d}/{max_steps}] ep={epoch_idx} | loss={step_loss:.4f} | "
                    f"lr={lr:.2e} | gnorm={grad_norm:.2f} | {elapsed:.0f}s",
                    flush=True,
                )
                log_file.write(
                    json.dumps(
                        {"step": step, "type": "train", "loss": round(step_loss, 4), "lr": lr, "gnorm": round(grad_norm, 3)},
                        ensure_ascii=False,
                    )
                    + "\n"
                )
                log_file.flush()

            if step % eval_every == 0 or step == max_steps:
                t_ev = time.time()
                ev = evaluate_validation(
                    model, val_encoded, val_records, sp, instruction, pad_id, im_end_id, eval_gen_samples, dtype, device
                )
                print(
                    f"\n[eval step={step}] val_ppl={ev['val_ppl']:.2f} | "
                    f"core4_F1={ev['core4']['macro_f1']:.4f} | full9_F1={ev['full9']['macro_f1']:.4f} | "
                    f"WPR={ev['wpr']*100:.2f}% | score={ev['score']:.4f} ({time.time() - t_ev:.1f}s)",
                    flush=True,
                )
                for p_idx, pv in enumerate(ev["preview"][:2], 1):
                    print(f"   sample {p_idx} PRED: {pv['pred'][:160]}", flush=True)
                    print(f"   sample {p_idx} REF : {pv['ref'][:160]}", flush=True)

                log_file.write(json.dumps({"step": step, "type": "eval", **ev}, ensure_ascii=False) + "\n")
                log_file.flush()

                # Save atomic resumable training state
                tmp_state = out_dir / "state.pt.tmp"
                torch.save(
                    {
                        "step": step,
                        "best_score": max(best_score, ev["score"]),
                        "model": {k: v.cpu() for k, v in model.state_dict().items() if (mode == "full" or "lora" in k)},
                        "optimizer": optimizer.state_dict(),
                    },
                    tmp_state,
                )
                os.replace(tmp_state, state_path)

                if ev["score"] > best_score:
                    best_score = ev["score"]
                    target_sub = "best_adapter" if mode == "lora" else "best_hf"
                    meta = {**meta_template, "best_step": step, "best_val_metrics": {k: v for k, v in ev.items() if k != "preview"}}
                    save_model_artifacts(model, mode, spm_path, out_dir / target_sub, meta)
                    print(f"   >>> NEW BEST ({target_sub}) saved! score={best_score:.4f}\n", flush=True)

                sync_to_drive(out_dir, sync_dir)

            if step >= max_steps:
                break

    log_file.close()

    # Optional: export merged standalone model when trained with LoRA (ready for ONNX / direct inference!)
    if mode == "lora" and args.save_merged_lora and (out_dir / "best_adapter").exists():
        print("[merge] Merging best LoRA adapter into standalone bf16 model...", flush=True)
        from peft import PeftModel

        base_fresh = AutoModelForCausalLM.from_pretrained(base_model, torch_dtype=torch.bfloat16)
        merged = PeftModel.from_pretrained(base_fresh, out_dir / "best_adapter").merge_and_unload()
        merged_meta = {**meta_template, "mode": "lora_merged", "best_score": best_score}
        save_model_artifacts(merged, "full", spm_path, out_dir / "best_merged_hf", merged_meta)
        sync_to_drive(out_dir, sync_dir)

    print(f"=== Training Complete! Best composite F1 score = {best_score:.4f} | out={out_dir} ===", flush=True)


if __name__ == "__main__":
    main()
