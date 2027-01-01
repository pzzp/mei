#!/usr/bin/env python3
"""Stage 1 Calibrated Pretraining for Mei-15M (`12L x 256D x 1024 FF`, GQA `4:2`, `V = 10,240`).

Implements Sections 3, 4.3, 5.1, and 6 of `docs/mei-lm-v3-training-spec.md`:
  - Reads `<BOS>`-anchored packed `train_blocks.bin` / `val_blocks.bin` (`uint16[N_blocks, 256]`)
    with shuffled full-epoch permutations (zero mid-document `<BOS>`-less slices!).
  - Online 4D block-diagonal causal mask + per-segment RoPE reset + strict `y` / `y2` masking.
  - Untruncated symmetric 391-syllable Proper Scoring Rule (`SyllableBucketLoss`) + `t+2` MTP.
  - `--self-test` verifies Section 6 Gates 1, 2, 3 (tokenizer invariants, `0.0` cross-doc leak,
    `m-2/m-1` `y2` masking, and FP64 Fisher stationary-point gradient `< 1e-12`).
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
    MTPHead,
    SyllableBucketLoss,
    build_qwen3_student,
    derive_block_mask_pos_targets,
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


def run_self_test(
    model: Qwen3ForCausalLM,
    syl_helper: SyllableBucketLoss,
    mtp_head: MTPHead | None,
    sp: spm.SentencePieceProcessor,
    seq_len: int,
    device: torch.device,
) -> None:
    print("=== RUNNING MEI-15M STAGE 1 VERIFICATION GATES (SECTION 6) ===", flush=True)
    v_size = sp.vocab_size()
    bos_id, eos_id, pad_id = sp.bos_id(), sp.eos_id(), sp.pad_id()

    # Gate 1: Tokenizer invariants
    n_char = n_byte = 0
    for tid in range(v_size):
        if sp.is_control(tid) or sp.is_unknown(tid):
            continue
        if sp.is_byte(tid):
            n_byte += 1
        else:
            p = " " if sp.id_to_piece(tid) == "\u2581" else sp.id_to_piece(tid)
            assert len(p) == 1 and ord(p) <= 0xFFFF, f"Invalid piece at {tid}: {p!r}"
            n_char += 1
    assert v_size == 10_240 and n_byte == 256 and n_char == 9_980
    print(f"  [Gate 1 OK] vocab={v_size}, bmp_single_chars={n_char}, byte_pieces={n_byte}, multi_char=0")

    # Gate 2: Block mask isolation + y/y2 boundary masking + PAD backward NaN immunity
    x_a = torch.full((2, seq_len), pad_id, dtype=torch.long, device=device)
    # Doc 1 occupies [0..79] (`m = 80`), Doc 2 occupies [80..199], PAD occupies [200..255]
    x_a[:, 0] = bos_id
    x_a[:, 1:79] = torch.randint(260, v_size, (2, 78), device=device)
    x_a[:, 79] = eos_id
    x_a[:, 80] = bos_id
    x_a[:, 81:199] = torch.randint(260, v_size, (2, 118), device=device)
    x_a[:, 199] = eos_id

    x_b = x_a.clone()
    x_b[:, 1:79] = torch.randint(260, v_size, (2, 78), device=device)

    m_a, p_a, d_a, y_a, y2_a = derive_block_mask_pos_targets(x_a, bos_id=bos_id, pad_id=pad_id, dtype=torch.float32)
    assert int(p_a[0, 0].item()) == 0 and int(p_a[0, 80].item()) == 0
    assert int(y_a[0, 79].item()) == -100 and int(y_a[0, 199].item()) == -100
    assert int(y2_a[0, 78].item()) == -100 and int(y2_a[0, 79].item()) == -100, "m-2/m-1 y2 mask failed!"
    assert int(y2_a[0, 198].item()) == -100 and int(y2_a[0, 199].item()) == -100
    assert bool((y_a[:, 200:] == -100).all()) and bool((y2_a[:, 200:] == -100).all())

    raw = model._orig_mod if hasattr(model, "_orig_mod") else model
    raw.eval()
    with torch.no_grad():
        lg_a = raw(input_ids=x_a, attention_mask=m_a, position_ids=p_a).logits
        lg_b = raw(input_ids=x_b, attention_mask=m_a, position_ids=p_a).logits
        leak_fp32 = (lg_a[:, 80:200] - lg_b[:, 80:200]).abs().max().item()
    assert leak_fp32 == 0.0, f"Cross-document attention leaked in FP32! diff={leak_fp32}"

    raw.train()
    raw.zero_grad(set_to_none=True)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        m_bf, p_bf, _, y_bf, y2_bf = derive_block_mask_pos_targets(x_a, bos_id=bos_id, pad_id=pad_id, dtype=torch.bfloat16)
        h = raw.model(input_ids=x_a, attention_mask=m_bf, position_ids=p_bf).last_hidden_state
        lg = raw.lm_head(h)
        loss = F.cross_entropy(lg.view(-1, v_size), y_bf.view(-1), ignore_index=-100)
        loss = loss + 0.2 * syl_helper.ce_loss(lg.view(-1, v_size), y_bf.view(-1))
        if mtp_head is not None:
            loss = loss + 0.1 * mtp_head.loss(h, raw.lm_head.weight, y2_bf)
    loss.backward()
    has_nan = any(p.grad is not None and torch.isnan(p.grad).any().item() for p in raw.parameters())
    raw.zero_grad(set_to_none=True)
    assert not has_nan, "NaN gradient detected on padded multi-doc block!"
    print(f"  [Gate 2 OK] cross_doc_leak={leak_fp32:.1e}, y2[m-2,m-1]==-100, pad_nan_grad=False")

    # Gate 3: Theorem 1 FP64 Fisher stationary-point verification across all 10,240 tokens!
    gen = torch.Generator(device=device).manual_seed(2027)
    z_star = torch.randn((v_size,), dtype=torch.float64, device=device, generator=gen)
    p_star = torch.softmax(z_star, dim=0)
    z_var = z_star.clone().detach().requires_grad_(True)

    # Exact expectation E_{W ~ P*}[ell_Syl(z, W)] over all V tokens
    all_targets = torch.arange(v_size, dtype=torch.long, device=device)
    b_mat = syl_helper.tok_buckets[all_targets]  # [V, K_max]
    w_idx, k_idx = torch.nonzero(b_mat >= 0, as_tuple=True)
    b_ids = b_mat[w_idx, k_idx]
    g_tids = syl_helper.bucket_tids[b_ids]
    g_mask = syl_helper.bucket_mask[b_ids]
    g_z = z_var[g_tids].masked_fill(~g_mask, float("-inf"))
    lse = torch.logsumexp(g_z, dim=-1)
    ell_per_pair = lse - z_var[w_idx]
    exp_loss = (p_star[w_idx] * ell_per_pair).sum()
    (grad_z,) = torch.autograd.grad(exp_loss, z_var)
    max_grad = float(grad_z.abs().max().item())
    assert max_grad < 1e-12, f"Theorem 1 stationary point violated! max_grad={max_grad}"
    print(
        f"  [Gate 3 OK] SyllableBucketLoss buckets={syl_helper.num_buckets}, "
        f"max_size={syl_helper.max_bucket_size}, FP64 stationary ||grad||_inf={max_grad:.3e}"
    )
    print("=== ALL STAGE 1 VERIFICATION GATES PASSED 100% ===", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=Path, default=BASE_DIR / "data_v3")
    ap.add_argument("--tok-model", type=Path, default=BASE_DIR / "out" / "tokenizer_10k_char" / "tokenizer.model")
    ap.add_argument("--dict-8105", type=Path, default=DEFAULT_DICT_8105)
    ap.add_argument("--out-dir", type=Path, default=BASE_DIR / "out" / "mei-15m-s1")
    ap.add_argument("--sync-dir", type=Path, default=None)
    ap.add_argument("--init-from", type=Path, default=None)

    # Mei-15M defaults (`12L x 256D x 1024 FF, GQA 4:2, V = 10,240 -> 14.43M params`)
    ap.add_argument("--n-layers", type=int, default=12)
    ap.add_argument("--hidden-size", type=int, default=256)
    ap.add_argument("--intermediate-size", type=int, default=1024)
    ap.add_argument("--num-heads", type=int, default=4)
    ap.add_argument("--num-kv-heads", type=int, default=2)
    ap.add_argument("--seq-len", type=int, default=256)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--total-tokens", type=int, default=1_350_000_000)

    ap.add_argument("--max-lr", type=float, default=1.8e-3)
    ap.add_argument("--min-lr", type=float, default=1.2e-4)
    ap.add_argument("--warmup-ratio", type=float, default=0.03)
    ap.add_argument("--weight-decay", type=float, default=0.1)
    ap.add_argument("--homo-weight", type=float, default=0.20)
    ap.add_argument("--mtp-weight", type=float, default=0.10)

    ap.add_argument("--eval-interval", type=int, default=500)
    ap.add_argument("--max-eval-blocks", type=int, default=0, help="0 = full val_blocks.bin coverage")
    ap.add_argument("--log-interval", type=int, default=50)
    ap.add_argument("--compile", action="store_true", default=False)
    ap.add_argument("--self-test", action="store_true", default=False)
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
    bos_id, pad_id = sp.bos_id(), sp.pad_id()

    if args.init_from is not None:
        print(f"Initializing student from {args.init_from}", flush=True)
        model = load_qwen3_clean(
            Qwen3ForCausalLM, args.init_from, dtype=torch.float32, attn_implementation="sdpa"
        ).to(device)
        model.config.use_cache = False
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

    syl_helper = SyllableBucketLoss(sp, dict_8105=args.dict_8105, device=device)
    mtp_head = MTPHead(model.config.hidden_size).to(device) if args.mtp_weight > 0.0 else None

    if args.self_test:
        run_self_test(model, syl_helper, mtp_head, sp, args.seq_len, device)
        if args.bench_steps == 0 and args.total_tokens == 0:
            return

    train_path = args.data_dir / "train_blocks.bin"
    val_path = args.data_dir / "val_blocks.bin"
    assert train_path.exists() and val_path.exists(), f"Missing packed blocks in {args.data_dir}"
    n_train_blocks = train_path.stat().st_size // (2 * args.seq_len)
    n_val_blocks = val_path.stat().st_size // (2 * args.seq_len)
    train_blocks = np.memmap(train_path, dtype=np.uint16, mode="r", shape=(n_train_blocks, args.seq_len))
    val_blocks = np.memmap(val_path, dtype=np.uint16, mode="r", shape=(n_val_blocks, args.seq_len))

    tokens_per_step = args.batch_size * args.grad_accum * args.seq_len
    total_steps = args.bench_steps if args.bench_steps > 0 else max(1, args.total_tokens // tokens_per_step)
    warmup_steps = max(20, int(total_steps * args.warmup_ratio)) if total_steps > 40 else max(1, total_steps // 4)

    print(
        f"Mei-15M Stage1: L={model.config.num_hidden_layers} D={model.config.hidden_size} "
        f"FF={model.config.intermediate_size} H={model.config.num_attention_heads}:{model.config.num_key_value_heads} "
        f"V={vocab_size} | params={n_params/1e6:.2f}M (body={n_non_embd/1e6:.2f}M, {100*n_non_embd/n_params:.1f}%)",
        flush=True,
    )
    print(
        f"Packed blocks: train={n_train_blocks:,} ({n_train_blocks*args.seq_len/1e6:.1f}M slots), "
        f"val={n_val_blocks:,} | tok/step={tokens_per_step:,} | steps={total_steps:,} "
        f"({total_steps*tokens_per_step/1e6:.1f}M tok) | syl_buckets={syl_helper.num_buckets} "
        f"syl_w={args.homo_weight} mtp_w={args.mtp_weight}",
        flush=True,
    )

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

    backbone = torch.compile(model.model) if args.compile else model.model
    args.out_dir.mkdir(parents=True, exist_ok=True)
    log_file = args.out_dir / "train_log.jsonl"

    def get_lr(step: int) -> float:
        if step < warmup_steps:
            return args.max_lr * (step + 1) / warmup_steps
        prog = min(1.0, (step - warmup_steps) / max(1, total_steps - warmup_steps))
        return args.min_lr + 0.5 * (args.max_lr - args.min_lr) * (1.0 + math.cos(math.pi * prog))

    epoch_rng = np.random.default_rng(42)
    perm = epoch_rng.permutation(n_train_blocks)
    cursor = 0

    def next_microbatch() -> torch.Tensor:
        nonlocal perm, cursor
        if cursor + args.batch_size > n_train_blocks:
            perm = epoch_rng.permutation(n_train_blocks)
            cursor = 0
        sel = perm[cursor : cursor + args.batch_size]
        cursor += args.batch_size
        x_np = np.asarray(train_blocks[sel], dtype=np.int64)
        return torch.from_numpy(x_np).to(device, non_blocking=True)

    best_val_loss = float("inf")
    t_start = time.time()
    t_log = time.time()
    sum_tot = sum_ce = sum_syl = sum_mtp = 0.0
    log_steps = 0

    model.train()
    if mtp_head is not None:
        mtp_head.train()

    for step in range(1, total_steps + 1):
        lr = get_lr(step - 1)
        for pg in optimizer.param_groups:
            pg["lr"] = lr

        optimizer.zero_grad(set_to_none=True)
        step_tot = step_ce = step_syl = step_mtp = 0.0

        for _ in range(args.grad_accum):
            x = next_microbatch()
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                mask4d, pos_ids, _, y, y2 = derive_block_mask_pos_targets(
                    x, bos_id=bos_id, pad_id=pad_id, dtype=torch.bfloat16
                )
                h = backbone(input_ids=x, attention_mask=mask4d, position_ids=pos_ids).last_hidden_state
                logits = model.lm_head(h)

                y_flat = y.view(-1)
                n_valid = (y_flat >= 0).sum()
                ce_loss = F.cross_entropy(logits.view(-1, vocab_size), y_flat, ignore_index=-100)
                loss = ce_loss

                if args.homo_weight > 0.0:
                    s_loss = syl_helper.ce_loss(logits.view(-1, vocab_size), y_flat, n_valid=n_valid)
                    loss = loss + args.homo_weight * s_loss
                else:
                    s_loss = ce_loss.new_zeros(())

                if mtp_head is not None:
                    m_loss = mtp_head.loss(h, model.lm_head.weight, y2)
                    loss = loss + args.mtp_weight * m_loss
                else:
                    m_loss = ce_loss.new_zeros(())

                scaled = loss / args.grad_accum

            scaled.backward()
            step_tot += float(loss.item()) / args.grad_accum
            step_ce += float(ce_loss.item()) / args.grad_accum
            step_syl += float(s_loss.item()) / args.grad_accum
            step_mtp += float(m_loss.item()) / args.grad_accum

        grad_norm = float(
            torch.nn.utils.clip_grad_norm_(
                [p for _, p in all_params if p.requires_grad], 1.0
            ).item()
        )
        optimizer.step()

        sum_tot += step_tot
        sum_ce += step_ce
        sum_syl += step_syl
        sum_mtp += step_mtp
        log_steps += 1

        if args.bench_steps > 0 and step == total_steps:
            torch.cuda.synchronize()
            elapsed = time.time() - t_start
            tok_s = (total_steps * tokens_per_step) / elapsed
            vram_peak = torch.cuda.max_memory_allocated() / (1024 * 1024)
            print(
                f"BENCH_DONE steps={total_steps} elapsed={elapsed:.2f}s tok/s={tok_s:,.0f} "
                f"peak_vram={vram_peak:.0f}MB ce={step_ce:.4f} syl={step_syl:.4f} mtp={step_mtp:.4f}"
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
                f"syl={sum_syl/log_steps:.4f} mtp={sum_mtp/log_steps:.4f} | "
                f"gnorm={grad_norm:.2f} | lr={lr:.2e} | {tok_s/1e3:6.1f}k tok/s | ETA {eta_min:5.1f}m",
                flush=True,
            )
            with open(log_file, "a", encoding="utf-8") as lf:
                lf.write(json.dumps({
                    "step": step,
                    "tokens": step * tokens_per_step,
                    "train_tot": round(sum_tot / log_steps, 5),
                    "train_ce": round(sum_ce / log_steps, 5),
                    "train_syl": round(sum_syl / log_steps, 5),
                    "train_mtp": round(sum_mtp / log_steps, 5),
                    "grad_norm": round(grad_norm, 4),
                    "lr": lr,
                    "tok_per_sec": round(tok_s, 1),
                    "elapsed_sec": round(now - t_start, 1),
                }) + "\n")
            sum_tot = sum_ce = sum_syl = sum_mtp = 0.0
            log_steps = 0
            t_log = now

        if args.bench_steps == 0 and (step % args.eval_interval == 0 or step == total_steps):
            val_loss = evaluate_val_loss(
                model,
                val_blocks,
                batch_size=64,
                max_eval_blocks=args.max_eval_blocks,
                device=device,
                bos_id=bos_id,
                pad_id=pad_id,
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
