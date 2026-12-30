#!/usr/bin/env python3
"""Pretrain Mei-Qwen3-38M (modern shrunk Qwen3 GQA Transformer) on RTX 4060 Ti 8GB.

Architecture (`Mei-Qwen3-38M`):
  - Qwen3ForCausalLM (RMSNorm, RoPE, SwiGLU, GQA 8Q:2KV, QK-Norm, Tied Embeddings)
  - 10 layers x 512 hidden x 1408 MLP, head_dim=64, max_position_embeddings=512
  - 16,000 char-level Chinese + English/code SentencePiece vocab
  - ~38.1M total parameters (~23 MB Q4_K_M / ~40 MB Q8_0)

Features:
  - BF16 autocast + PyTorch 2.8 FlashAttention SDPA + optional torch.compile
  - Fused AdamW with proper weight-decay partitioning (no decay on norms/1D params)
  - Linear warmup + cosine LR decay over exact target token budget
  - Periodic held-out validation perplexity + live PyTorch IME Top-1 accuracy probes
  - Saves HF checkpoint + tokenizer.model + structured train_log.jsonl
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
from transformers import Qwen3Config, Qwen3ForCausalLM

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
TOK_MODEL = BASE_DIR / "out" / "tokenizer" / "tokenizer.model"

# Quick in-loop IME probe (never trained on; tracks real IME semantics during training!)
SINGLE_CHAR_PROBES = [
    ("有办法改进", "吗", ["吗", "每", "没", "名", "买", "卖", "米", "美", "满", "某", "门", "面", "马", "明", "目"]),
    ("我经常打疑问句，最后输入一个字，有办法改进", "吗", ["吗", "每", "没", "名", "买", "卖", "米", "美", "满", "某", "门", "面", "马", "明", "目"]),
    ("今天会下雨", "吗", ["吗", "每", "没", "名", "买", "卖", "米", "美", "满", "某", "门", "面", "马", "明", "目"]),
    ("这个方案的延迟能压到一毫秒以内", "吗", ["吗", "每", "没", "名", "买", "卖", "米", "美", "满", "某", "门", "面", "马", "明", "目"]),
    ("这个模型在纯CPU上能跑起来", "吗", ["吗", "每", "没", "名", "买", "卖", "米", "美", "满", "某", "门", "面", "马", "明", "目"]),
    ("为什么我今天编译了这么久还没好", "呢", ["呢", "你", "能", "那", "年", "内", "难", "拿"]),
    ("这个功能我们先放到下个版本再做", "吧", ["吧", "不", "把", "被", "比", "别", "本", "白"]),
    ("我明天去超市", "买", ["吗", "每", "没", "名", "买", "卖", "米", "美", "满", "某", "门", "面", "马", "明", "目"]),
    ("请帮我把这扇", "门", ["吗", "每", "没", "名", "买", "卖", "米", "美", "满", "某", "门", "面", "马", "明", "目"]),
]

HOMOPHONE_PROBES = [
    ("遇到同音字导致短期内优先级反复", "翻转", ["犯罪", "繁殖", "反正", "反之", "反转", "烦躁", "翻转"]),
    ("这个悬疑剧的剧情最后来了个大", "反转", ["犯罪", "繁殖", "反正", "反之", "反转", "烦躁", "翻转"]),
    ("我用Rust开了一个新", "线程", ["现场", "县城", "线程", "显出", "现成", "献出"]),
    ("我已经完成了这个", "任务", ["人物", "任务", "认为", "人文", "人为"]),
    ("这个算法的数学", "公式", ["公司", "公式", "攻势", "共识"]),
    ("这种做法让人非常", "反感", ["方案", "反感"]),
]

EVAL4_PROBES = [
    ("我已经完成了这个任务", ["我已经完成了这个任务", "我已经完成了这个人物"]),
    ("苍茫的天涯是我的爱", ["苍茫的天涯是我的爱", "苍茫的填鸭式我的爱"]),
    ("祝你工作顺利身体健康", ["祝你工作顺利身体健康", "助你工作顺利身体健康"]),
    ("用rust写一个输入法", ["用rust写一个输入法", "用rust协议个输入法"]),
]


def build_model(vocab_size: int, n_layers: int, hidden_size: int, intermediate_size: int) -> Qwen3ForCausalLM:
    cfg = Qwen3Config(
        vocab_size=vocab_size,
        hidden_size=hidden_size,
        intermediate_size=intermediate_size,
        num_hidden_layers=n_layers,
        num_attention_heads=8,
        num_key_value_heads=2,
        head_dim=hidden_size // 8,
        max_position_embeddings=512,
        rope_theta=10000.0,
        rms_norm_eps=1e-6,
        tie_word_embeddings=True,
        bos_token_id=1,
        eos_token_id=2,
        pad_token_id=3,
        use_cache=False,
    )
    cfg._attn_implementation = "sdpa"
    model = Qwen3ForCausalLM(cfg)
    # Clean standard scaled init for residual projections
    std = 0.02
    res_std = std / math.sqrt(2.0 * n_layers)
    with torch.no_grad():
        for name, p in model.named_parameters():
            if name.endswith(("o_proj.weight", "down_proj.weight")):
                p.normal_(mean=0.0, std=res_std)
    return model


@torch.no_grad()
def evaluate_val_loss(model: torch.nn.Module, val_arr: np.memmap, seq_len: int, batch_size: int, n_batches: int, device: torch.device) -> float:
    model.eval()
    total_loss = 0.0
    stride = (len(val_arr) - seq_len - 1) // max(1, n_batches * batch_size)
    stride = max(1, min(stride, seq_len))
    pos = 0
    for _ in range(n_batches):
        xs = np.empty((batch_size, seq_len), dtype=np.int64)
        ys = np.empty((batch_size, seq_len), dtype=np.int64)
        for b in range(batch_size):
            if pos + seq_len + 1 >= len(val_arr):
                pos = 0
            chunk = val_arr[pos : pos + seq_len + 1].astype(np.int64)
            xs[b] = chunk[:-1]
            ys[b] = chunk[1:]
            pos += stride
        x_t = torch.from_numpy(xs).to(device, non_blocking=True)
        y_t = torch.from_numpy(ys).to(device, non_blocking=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            logits = model(input_ids=x_t).logits
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), y_t.view(-1))
        total_loss += float(loss.item())
    model.train()
    return total_loss / n_batches


@torch.no_grad()
def run_ime_probe(model: torch.nn.Module, sp: spm.SentencePieceProcessor, device: torch.device) -> dict[str, int]:
    raw = model._orig_mod if hasattr(model, "_orig_mod") else model
    raw.eval()
    bos = sp.bos_id()

    def seq_logp(prefix_ids: list[int], cand_ids: list[int]) -> float:
        full = prefix_ids + cand_ids
        x = torch.tensor([full[:-1]], dtype=torch.long, device=device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            logits = raw(input_ids=x).logits[0].float()
        lp = F.log_softmax(logits, dim=-1)
        start = len(prefix_ids) - 1
        return sum(float(lp[start + i, cand_ids[i]].item()) for i in range(len(cand_ids)))

    sc_ok = 0
    for ctx, exp, pool in SINGLE_CHAR_PROBES:
        pids = [bos] + sp.encode(ctx, out_type=int)
        x = torch.tensor([pids], dtype=torch.long, device=device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            lg = raw(input_ids=x).logits[0, -1].float()
        best = max(pool, key=lambda c: float(lg[sp.encode(c, out_type=int)[0]].item()))
        if best == exp:
            sc_ok += 1

    homo_ok = 0
    for ctx, exp, cands in HOMOPHONE_PROBES:
        pids = [bos] + sp.encode(ctx, out_type=int)
        best = max(cands, key=lambda c: seq_logp(pids, sp.encode(c, out_type=int)))
        if best == exp:
            homo_ok += 1

    eval4_ok = 0
    for exp, cands in EVAL4_PROBES:
        best = max(cands, key=lambda c: seq_logp([bos], sp.encode(c, out_type=int)))
        if best == exp:
            eval4_ok += 1

    raw.train()
    return {
        "sc_ok": sc_ok,
        "sc_tot": len(SINGLE_CHAR_PROBES),
        "homo_ok": homo_ok,
        "homo_tot": len(HOMOPHONE_PROBES),
        "eval4_ok": eval4_ok,
        "eval4_tot": len(EVAL4_PROBES),
    }


def save_hf_checkpoint(model: Qwen3ForCausalLM, out_dir: Path, tok_model: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    # Unwrap compiled model if needed
    raw = model._orig_mod if hasattr(model, "_orig_mod") else model
    raw.save_pretrained(out_dir, safe_serialization=True)
    shutil.copy(tok_model, out_dir / "tokenizer.model")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, default=BASE_DIR / "out" / "mei-qwen3-38m")
    ap.add_argument("--n-layers", type=int, default=10)
    ap.add_argument("--hidden-size", type=int, default=512)
    ap.add_argument("--intermediate-size", type=int, default=1408)
    ap.add_argument("--seq-len", type=int, default=256)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--total-tokens", type=int, default=760_000_000)
    ap.add_argument("--max-lr", type=float, default=1.5e-3)
    ap.add_argument("--min-lr", type=float, default=1.5e-4)
    ap.add_argument("--warmup-ratio", type=float, default=0.03)
    ap.add_argument("--weight-decay", type=float, default=0.1)
    ap.add_argument("--eval-interval", type=int, default=400)
    ap.add_argument("--log-interval", type=int, default=50)
    ap.add_argument("--compile", action="store_true", default=False)
    ap.add_argument("--bench-steps", type=int, default=0, help="If >0, run N steps to measure exact throughput and exit")
    args = ap.parse_args()

    torch.manual_seed(42)
    np.random.seed(42)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.set_float32_matmul_precision("high")

    device = torch.device("cuda")
    sp = spm.SentencePieceProcessor(model_file=str(TOK_MODEL))
    vocab_size = sp.vocab_size()

    train_arr = np.memmap(DATA_DIR / "train.bin", dtype=np.uint16, mode="r")
    val_arr = np.memmap(DATA_DIR / "val.bin", dtype=np.uint16, mode="r")

    tokens_per_step = args.batch_size * args.grad_accum * args.seq_len
    total_steps = args.bench_steps if args.bench_steps > 0 else max(1, args.total_tokens // tokens_per_step)
    warmup_steps = max(20, int(total_steps * args.warmup_ratio))

    model = build_model(vocab_size, args.n_layers, args.hidden_size, args.intermediate_size).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    n_non_embd = n_params - model.model.embed_tokens.weight.numel()

    print(
        f"Mei-Qwen3: L={args.n_layers} D={args.hidden_size} FF={args.intermediate_size} V={vocab_size} | "
        f"params={n_params/1e6:.2f}M (non-embd={n_non_embd/1e6:.2f}M)",
        flush=True,
    )
    print(
        f"Data: train={len(train_arr)/1e6:.1f}M tok, val={len(val_arr)/1e6:.1f}M tok | "
        f"tok/step={tokens_per_step:,} | total_steps={total_steps:,} ({total_steps*tokens_per_step/1e6:.1f}M tok)",
        flush=True,
    )

    # Proper AdamW weight decay grouping: decay 2D+ weights only, never norms or biases
    decay_params = [p for n, p in model.named_parameters() if p.requires_grad and p.ndim >= 2]
    nodecay_params = [p for n, p in model.named_parameters() if p.requires_grad and p.ndim < 2]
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
        print("Compiling model with torch.compile ...", flush=True)
        model = torch.compile(model)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    log_file = args.out_dir / "train_log.jsonl"

    def get_lr(step: int) -> float:
        if step < warmup_steps:
            return args.max_lr * (step + 1) / warmup_steps
        prog = min(1.0, (step - warmup_steps) / max(1, total_steps - warmup_steps))
        return args.min_lr + 0.5 * (args.max_lr - args.min_lr) * (1.0 + math.cos(math.pi * prog))

    # Sequential contiguous streaming over pre-shuffled documents (zero repeat within 1 epoch!)
    # Wrap cleanly if total_tokens > len(train_arr).
    n_train = len(train_arr)
    max_start = n_train - args.seq_len - 1
    # Divide train_arr into `batch_size` parallel streams so every batch reads contiguous slices
    stream_stride = max_start // args.batch_size
    stream_pos = np.arange(args.batch_size, dtype=np.int64) * stream_stride

    def next_microbatch() -> tuple[torch.Tensor, torch.Tensor]:
        nonlocal stream_pos
        xs = np.empty((args.batch_size, args.seq_len), dtype=np.int64)
        ys = np.empty((args.batch_size, args.seq_len), dtype=np.int64)
        for b in range(args.batch_size):
            p = int(stream_pos[b])
            if p + args.seq_len + 1 >= n_train:
                p = 0
            chunk = train_arr[p : p + args.seq_len + 1].astype(np.int64)
            xs[b] = chunk[:-1]
            ys[b] = chunk[1:]
            stream_pos[b] = p + args.seq_len
        return (
            torch.from_numpy(xs).to(device, non_blocking=True),
            torch.from_numpy(ys).to(device, non_blocking=True),
        )

    best_val_loss = float("inf")
    t_start = time.time()
    t_log = time.time()
    running_loss = 0.0
    log_steps = 0

    model.train()
    for step in range(1, total_steps + 1):
        lr = get_lr(step - 1)
        for pg in optimizer.param_groups:
            pg["lr"] = lr

        optimizer.zero_grad(set_to_none=True)
        step_loss = 0.0
        for _ in range(args.grad_accum):
            x, y = next_microbatch()
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                logits = model(input_ids=x).logits
                loss = F.cross_entropy(logits.view(-1, logits.size(-1)), y.view(-1)) / args.grad_accum
            loss.backward()
            step_loss += float(loss.item())

        grad_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0).item())
        optimizer.step()

        running_loss += step_loss
        log_steps += 1

        if args.bench_steps > 0 and step == total_steps:
            torch.cuda.synchronize()
            elapsed = time.time() - t_start
            # Exclude step 1 compile/warmup if >= 5 steps
            tok_s = (total_steps * tokens_per_step) / elapsed
            vram_peak = torch.cuda.max_memory_allocated() / (1024 * 1024)
            print(f"BENCH_DONE steps={total_steps} elapsed={elapsed:.2f}s tok/s={tok_s:,.0f} peak_vram={vram_peak:.0f}MB loss={step_loss:.4f}")
            return

        if step == 1 or step % args.log_interval == 0 or step == total_steps:
            torch.cuda.synchronize()
            now = time.time()
            dt = max(1e-6, now - t_log)
            tok_s = (log_steps * tokens_per_step) / dt if step > 1 else tokens_per_step / max(1e-6, now - t_start)
            avg_loss = running_loss / log_steps
            seen_m = (step * tokens_per_step) / 1e6
            eta_min = ((total_steps - step) * tokens_per_step / max(1.0, tok_s)) / 60.0
            print(
                f"step {step:5d}/{total_steps} | tok={seen_m:6.1f}M | loss={avg_loss:.4f} | "
                f"gnorm={grad_norm:.2f} | lr={lr:.2e} | {tok_s/1e3:5.1f}k tok/s | ETA {eta_min:5.1f}m",
                flush=True,
            )
            with open(log_file, "a", encoding="utf-8") as lf:
                lf.write(json.dumps({
                    "step": step,
                    "tokens": step * tokens_per_step,
                    "train_loss": round(avg_loss, 5),
                    "grad_norm": round(grad_norm, 4),
                    "lr": lr,
                    "tok_per_sec": round(tok_s, 1),
                    "elapsed_sec": round(now - t_start, 1),
                }) + "\n")
            running_loss = 0.0
            log_steps = 0
            t_log = now

        if args.bench_steps == 0 and (step % args.eval_interval == 0 or step == total_steps):
            val_loss = evaluate_val_loss(model, val_arr, args.seq_len, args.batch_size, n_batches=100, device=device)
            ppl = math.exp(min(20.0, val_loss))
            probe = run_ime_probe(model, sp, device)
            print(
                f"  [EVAL step={step}] val_loss={val_loss:.4f} (ppl={ppl:.2f}) | "
                f"IME probe: SC={probe['sc_ok']}/{probe['sc_tot']} "
                f"Homo={probe['homo_ok']}/{probe['homo_tot']} "
                f"Eval4={probe['eval4_ok']}/{probe['eval4_tot']}",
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
                save_hf_checkpoint(model, args.out_dir / "best_hf", TOK_MODEL)
            save_hf_checkpoint(model, args.out_dir / "latest_hf", TOK_MODEL)
            t_log = time.time()

    total_time = time.time() - t_start
    print(f"TRAINING COMPLETE in {total_time/60:.1f} min | best_val_loss={best_val_loss:.4f} (ppl={math.exp(best_val_loss):.2f})", flush=True)


if __name__ == "__main__":
    main()
