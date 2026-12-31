#!/usr/bin/env python3
"""Stage 1 Pretraining for Mei-Qwen3 (v2: doc-boundary mask + homophone loss + optional MTP).

Trains a pure single-char Chinese + English/code Qwen3ForCausalLM (default:
`Mei-Qwen3-10M`: 8L x 256D x 768 FF, GQA 4Q:2KV, hd=64, V=12288 -> 9.44M params,
~10.0 MB Q8_0 / ~5.6 MB Q4_K_M — 100% L3-cache resident on laptop CPUs).

Improvements over v1:
  - Strict 4D Document-Boundary Causal Mask + per-document reset RoPE `position_ids`
  - Masks EOS -> next-doc BOS transitions (`ignore_index=-100`)
  - Homophone-Focused auxiliary CE from `8105.dict.yaml` (`--homo-weight`)
  - Lightweight training-only `t+2` MTP auxiliary head (`--mtp-weight`, stripped at export)
  - Clean checkpoint resume (`--init-from`) & optional mirror dir (`--sync-dir`, e.g. Google Drive)
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
import time
from pathlib import Path

import numpy as np
import sentencepiece as spm
import torch
import torch.nn.functional as F
from transformers import Qwen3ForCausalLM

from mei_lm_common import (
    DEFAULT_DICT_8105,
    HomophoneLossHelper,
    MTPHead,
    build_doc_causal_mask_and_pos,
    build_qwen3_student,
    evaluate_val_loss,
    load_qwen3_clean,
    run_ime_probe,
    save_hf_checkpoint,
)

BASE_DIR = Path(__file__).resolve().parent


def sync_dir_copy(src: Path, dst: Path | None) -> None:
    if dst is None:
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        shutil.rmtree(dst)
    shutil.copytree(src, dst)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=Path, default=BASE_DIR / "data_v2")
    ap.add_argument("--tok-model", type=Path, default=BASE_DIR / "out" / "tokenizer_12k" / "tokenizer.model")
    ap.add_argument("--dict-8105", type=Path, default=DEFAULT_DICT_8105)
    ap.add_argument("--out-dir", type=Path, default=BASE_DIR / "out" / "mei-qwen3-10m-s1")
    ap.add_argument("--sync-dir", type=Path, default=None, help="Optional persistent mirror dir (e.g. Google Drive)")
    ap.add_argument("--init-from", type=Path, default=None, help="Optional HF checkpoint dir to initialize weights")

    # Default Mei-Qwen3-10M (9.44M params -> ~10.0 MB Q8_0 / ~5.6 MB Q4_K_M)
    ap.add_argument("--n-layers", type=int, default=8)
    ap.add_argument("--hidden-size", type=int, default=256)
    ap.add_argument("--intermediate-size", type=int, default=768)
    ap.add_argument("--num-heads", type=int, default=4)
    ap.add_argument("--num-kv-heads", type=int, default=2)
    ap.add_argument("--seq-len", type=int, default=256)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--grad-accum", type=int, default=2)
    ap.add_argument("--total-tokens", type=int, default=1_500_000_000)

    ap.add_argument("--max-lr", type=float, default=2.5e-3)
    ap.add_argument("--min-lr", type=float, default=2.0e-4)
    ap.add_argument("--warmup-ratio", type=float, default=0.03)
    ap.add_argument("--weight-decay", type=float, default=0.1)
    ap.add_argument("--homo-weight", type=float, default=0.15)
    ap.add_argument("--mtp-weight", type=float, default=0.10)
    ap.add_argument("--no-doc-mask", action="store_true", default=False)

    ap.add_argument("--eval-interval", type=int, default=500)
    ap.add_argument("--log-interval", type=int, default=50)
    ap.add_argument("--compile", action="store_true", default=False)
    ap.add_argument("--bench-steps", type=int, default=0)
    args = ap.parse_args()

    torch.manual_seed(42)
    np.random.seed(42)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.set_float32_matmul_precision("high")

    device = torch.device("cuda")
    sp = spm.SentencePieceProcessor(model_file=str(args.tok_model))
    vocab_size = sp.vocab_size()
    bos_id, eos_id = sp.bos_id(), sp.eos_id()

    train_arr = np.memmap(args.data_dir / "train.bin", dtype=np.uint16, mode="r")
    val_arr = np.memmap(args.data_dir / "val.bin", dtype=np.uint16, mode="r")

    tokens_per_step = args.batch_size * args.grad_accum * args.seq_len
    total_steps = args.bench_steps if args.bench_steps > 0 else max(1, args.total_tokens // tokens_per_step)
    warmup_steps = max(20, int(total_steps * args.warmup_ratio)) if total_steps > 40 else max(1, total_steps // 4)

    if args.init_from is not None:
        print(f"Initializing student from {args.init_from}", flush=True)
        model = load_qwen3_clean(
            Qwen3ForCausalLM, args.init_from, dtype=torch.float32, attn_implementation="sdpa"
        )
        model.config.use_cache = False
        model = model.to(device)
    else:
        model = build_qwen3_student(
            vocab_size=vocab_size,
            n_layers=args.n_layers,
            hidden_size=args.hidden_size,
            intermediate_size=args.intermediate_size,
            num_attention_heads=args.num_heads,
            num_key_value_heads=args.num_kv_heads,
        ).to(device)

    n_params = sum(p.numel() for p in model.parameters())
    n_non_embd = n_params - model.model.embed_tokens.weight.numel()

    homo_helper = (
        HomophoneLossHelper(sp, dict_8105=args.dict_8105, device=device)
        if args.homo_weight > 0.0
        else None
    )
    mtp_head = MTPHead(model.config.hidden_size).to(device) if args.mtp_weight > 0.0 else None

    print(
        f"Mei-Qwen3 Stage1: L={model.config.num_hidden_layers} D={model.config.hidden_size} "
        f"FF={model.config.intermediate_size} H={model.config.num_attention_heads}:{model.config.num_key_value_heads} "
        f"V={vocab_size} | params={n_params/1e6:.2f}M (non-embd={n_non_embd/1e6:.2f}M)",
        flush=True,
    )
    print(
        f"Data: train={len(train_arr)/1e6:.1f}M tok, val={len(val_arr)/1e6:.1f}M tok | "
        f"tok/step={tokens_per_step:,} | total_steps={total_steps:,} ({total_steps*tokens_per_step/1e6:.1f}M tok) | "
        f"doc_mask={not args.no_doc_mask} homo_w={args.homo_weight} mtp_w={args.mtp_weight}",
        flush=True,
    )
    if homo_helper is not None:
        print(f"HomophoneLossHelper active on {homo_helper.n_active} single-char Hanzi tokens", flush=True)

    all_params = list(model.named_parameters())
    if mtp_head is not None:
        all_params += [(f"mtp.{n}", p) for n, p in mtp_head.named_parameters()]
    decay_params = [p for _, p in all_params if p.requires_grad and p.ndim >= 2]
    nodecay_params = [p for _, p in all_params if p.requires_grad and p.ndim < 2]
    optimizer = torch.optim.AdamW(
        [
            {"params": decay_params, "weight_decay": args.weight_decay},
            {"params": nodecay_params, "weight_decay": 0.0},
        ],
        lr=args.max_lr,
        betas=(0.9, 0.95),
        eps=1e-8,
        fused=True,
    )

    if args.compile:
        print("Compiling student transformer backbone with torch.compile ...", flush=True)
        backbone = torch.compile(model.model)
    else:
        backbone = model.model

    args.out_dir.mkdir(parents=True, exist_ok=True)
    log_file = args.out_dir / "train_log.jsonl"

    def get_lr(step: int) -> float:
        if step < warmup_steps:
            return args.max_lr * (step + 1) / warmup_steps
        prog = min(1.0, (step - warmup_steps) / max(1, total_steps - warmup_steps))
        return args.min_lr + 0.5 * (args.max_lr - args.min_lr) * (1.0 + math.cos(math.pi * prog))

    n_train = len(train_arr)
    max_start = max(1, n_train - args.seq_len - 2)
    stream_stride = max(1, max_start // args.batch_size)
    stream_pos = (np.arange(args.batch_size, dtype=np.int64) * stream_stride) % max_start

    def next_microbatch() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        nonlocal stream_pos
        xs = np.empty((args.batch_size, args.seq_len), dtype=np.int64)
        ys = np.empty((args.batch_size, args.seq_len), dtype=np.int64)
        y2s = np.empty((args.batch_size, args.seq_len), dtype=np.int64)
        for b in range(args.batch_size):
            p = int(stream_pos[b])
            if p + args.seq_len + 2 >= n_train:
                p = 0
            chunk = train_arr[p : p + args.seq_len + 2].astype(np.int64)
            xs[b] = chunk[:-2]
            ys[b] = chunk[1:-1]
            y2s[b] = chunk[2:]
            stream_pos[b] = p + args.seq_len
        return (
            torch.from_numpy(xs).to(device, non_blocking=True),
            torch.from_numpy(ys).to(device, non_blocking=True),
            torch.from_numpy(y2s).to(device, non_blocking=True),
        )

    use_doc_mask = not args.no_doc_mask
    best_val_loss = float("inf")
    t_start = time.time()
    t_log = time.time()
    sum_tot = sum_ce = sum_homo = sum_mtp = 0.0
    log_steps = 0

    model.train()
    if mtp_head is not None:
        mtp_head.train()

    for step in range(1, total_steps + 1):
        lr = get_lr(step - 1)
        for pg in optimizer.param_groups:
            pg["lr"] = lr

        optimizer.zero_grad(set_to_none=True)
        step_tot = step_ce = step_homo = step_mtp = 0.0

        for _ in range(args.grad_accum):
            x, y, y2 = next_microbatch()
            y_masked = torch.where(x == eos_id, torch.full_like(y, -100), y)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                if use_doc_mask:
                    mask4d, pos_ids, _ = build_doc_causal_mask_and_pos(x, bos_id=bos_id, dtype=torch.bfloat16)
                    backbone_out = backbone(input_ids=x, attention_mask=mask4d, position_ids=pos_ids)
                else:
                    backbone_out = backbone(input_ids=x)

                h = backbone_out.last_hidden_state
                logits = model.lm_head(h)

                ce_loss = F.cross_entropy(logits.view(-1, vocab_size), y_masked.view(-1), ignore_index=-100)
                loss = ce_loss

                if homo_helper is not None:
                    h_loss = homo_helper.loss(logits.view(-1, vocab_size), y_masked.view(-1))
                    loss = loss + args.homo_weight * h_loss
                else:
                    h_loss = ce_loss.new_zeros(())

                if mtp_head is not None:
                    # Strictly inside same document: neither x[t] nor y[t] is EOS, and y2[t] is not BOS
                    mtp_valid = (x != eos_id) & (y != eos_id) & (y2 != bos_id)
                    m_loss = mtp_head.loss(h, model.lm_head.weight, y2, mtp_valid)
                    loss = loss + args.mtp_weight * m_loss
                else:
                    m_loss = ce_loss.new_zeros(())

                scaled = loss / args.grad_accum

            scaled.backward()
            step_tot += float(loss.item()) / args.grad_accum
            step_ce += float(ce_loss.item()) / args.grad_accum
            step_homo += float(h_loss.item()) / args.grad_accum
            step_mtp += float(m_loss.item()) / args.grad_accum

        grad_norm = float(
            torch.nn.utils.clip_grad_norm_(
                [p for _, p in all_params if p.requires_grad], 1.0
            ).item()
        )
        optimizer.step()

        sum_tot += step_tot
        sum_ce += step_ce
        sum_homo += step_homo
        sum_mtp += step_mtp
        log_steps += 1

        if args.bench_steps > 0 and step == total_steps:
            torch.cuda.synchronize()
            elapsed = time.time() - t_start
            tok_s = (total_steps * tokens_per_step) / elapsed
            vram_peak = torch.cuda.max_memory_allocated() / (1024 * 1024)
            print(
                f"BENCH_DONE steps={total_steps} elapsed={elapsed:.2f}s tok/s={tok_s:,.0f} "
                f"peak_vram={vram_peak:.0f}MB ce={step_ce:.4f} homo={step_homo:.4f} mtp={step_mtp:.4f}"
            )
            return

        if step == 1 or step % args.log_interval == 0 or step == total_steps:
            torch.cuda.synchronize()
            now = time.time()
            dt = max(1e-6, now - t_log)
            tok_s = (log_steps * tokens_per_step) / dt if step > 1 else tokens_per_step / max(1e-6, now - t_start)
            seen_m = (step * tokens_per_step) / 1e6
            eta_min = ((total_steps - step) * tokens_per_step / max(1.0, tok_s)) / 60.0
            print(
                f"step {step:5d}/{total_steps} | tok={seen_m:6.1f}M | ce={sum_ce/log_steps:.4f} "
                f"homo={sum_homo/log_steps:.4f} mtp={sum_mtp/log_steps:.4f} | "
                f"gnorm={grad_norm:.2f} | lr={lr:.2e} | {tok_s/1e3:6.1f}k tok/s | ETA {eta_min:5.1f}m",
                flush=True,
            )
            with open(log_file, "a", encoding="utf-8") as lf:
                lf.write(json.dumps({
                    "step": step,
                    "tokens": step * tokens_per_step,
                    "train_tot": round(sum_tot / log_steps, 5),
                    "train_ce": round(sum_ce / log_steps, 5),
                    "train_homo": round(sum_homo / log_steps, 5),
                    "train_mtp": round(sum_mtp / log_steps, 5),
                    "grad_norm": round(grad_norm, 4),
                    "lr": lr,
                    "tok_per_sec": round(tok_s, 1),
                    "elapsed_sec": round(now - t_start, 1),
                }) + "\n")
            sum_tot = sum_ce = sum_homo = sum_mtp = 0.0
            log_steps = 0
            t_log = now

        if args.bench_steps == 0 and (step % args.eval_interval == 0 or step == total_steps):
            val_loss = evaluate_val_loss(
                model, val_arr, args.seq_len, min(args.batch_size, 64), n_batches=100,
                device=device, bos_id=bos_id, eos_id=eos_id, use_doc_mask=use_doc_mask,
            )
            ppl = math.exp(min(20.0, val_loss))
            probe = run_ime_probe(model, sp, device)
            print(
                f"  [EVAL step={step}] val_loss={val_loss:.4f} (ppl={ppl:.2f}) | "
                f"IME probe: SC={probe['sc_ok']}/{probe['sc_tot']} "
                f"Homo={probe['homo_ok']}/{probe['homo_tot']} "
                f"Eval4={probe['eval4_ok']}/{probe['eval4_tot']} "
                f"Short={probe['short_ok']}/{probe['short_tot']}",
                flush=True,
            )
            with open(log_file, "a", encoding="utf-8") as lf:
                lf.write(json.dumps({
                    "eval_step": step,
                    "tokens": step * tokens_per_step,
                    "val_loss": round(val_loss, 5),
                    "val_ppl": round(ppl, 3),
                    "probe": probe,
                    "elapsed_sec": round(time.time() - t_start, 1),
                }) + "\n")
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                save_hf_checkpoint(model, args.out_dir / "best_hf", args.tok_model)
                if args.sync_dir is not None:
                    sync_dir_copy(args.out_dir / "best_hf", args.sync_dir / "best_hf")
                    shutil.copy(log_file, args.sync_dir / "train_log.jsonl")
            save_hf_checkpoint(model, args.out_dir / "latest_hf", args.tok_model)
            t_log = time.time()

    total_time = time.time() - t_start
    print(
        f"STAGE1 COMPLETE in {total_time/60:.1f} min | best_val_loss={best_val_loss:.4f} "
        f"(ppl={math.exp(best_val_loss):.2f})",
        flush=True,
    )


if __name__ == "__main__":
    main()
