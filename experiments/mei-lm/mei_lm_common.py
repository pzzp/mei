#!/usr/bin/env python3
"""Shared orthogonal primitives for Mei-15M pretraining & 4D tree-masked distillation.

Implements Sections 3, 4.3, 5.1, 5.2(4) of `docs/mei-lm-v3-training-spec.md`:
  1. `build_qwen3_student`: `Mei-15M` (`12L x 256D x 1024 FF`, GQA `4Q:2KV`, `hd=64`, `V=10,240`).
  2. `derive_block_mask_pos_targets`: Online derivation of `doc_id`, `pos_ids`, 4D block-diagonal
     causal mask, `y`, and `y2` (strictly masking `m-2` & `m-1`) from single `x: uint16[B, L]`.
  3. `SyllableBucketLoss`: Untruncated symmetric 391-syllable equivalence-bucket Proper Scoring Rule
     (`ce_loss` for Stage 1 and Rao-Blackwellized `soft_kl_loss` for Stage 2).
  4. `MTPHead`: Training-only `t+2` auxiliary head reusing tied `lm_head.weight`.
  5. `evaluate_val_loss` & `run_ime_probe`: Full-coverage block validation & held-out IME probes.
"""

from __future__ import annotations

import math
import shutil
from collections import defaultdict
from pathlib import Path

import numpy as np
import sentencepiece as spm
import torch
import torch.nn as nn
import torch.nn.functional as F
import transformers
from transformers import Qwen3Config, Qwen3ForCausalLM

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_DICT_8105 = BASE_DIR.parent.parent / "data" / "raw" / "rime-ice" / "cn_dicts" / "8105.dict.yaml"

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

SHORT_BOS_PROBES = [
    ("真的吗", ["真的吗", "真的没", "真的买"]),
    ("有办法改吗", ["有办法改吗", "有办法改名", "有办法改没"]),
    ("你明天去吗", ["你明天去吗", "你明天去买", "你明天去没"]),
    ("这是什么意思", ["这是什么意思", "这是什么意识", "这是什么遗失"]),
]


def build_qwen3_student(
    vocab_size: int = 10_240,
    n_layers: int = 12,
    hidden_size: int = 256,
    intermediate_size: int = 1024,
    num_attention_heads: int = 4,
    num_key_value_heads: int = 2,
    max_position_embeddings: int = 512,
) -> Qwen3ForCausalLM:
    assert hidden_size % num_attention_heads == 0
    assert num_attention_heads % num_key_value_heads == 0
    cfg = Qwen3Config(
        vocab_size=vocab_size,
        hidden_size=hidden_size,
        intermediate_size=intermediate_size,
        num_hidden_layers=n_layers,
        num_attention_heads=num_attention_heads,
        num_key_value_heads=num_key_value_heads,
        head_dim=hidden_size // num_attention_heads,
        max_position_embeddings=max_position_embeddings,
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
    std = 0.02
    res_std = std / math.sqrt(2.0 * n_layers)
    with torch.no_grad():
        for name, p in model.named_parameters():
            if name.endswith(("o_proj.weight", "down_proj.weight")):
                p.normal_(mean=0.0, std=res_std)
    return model


def load_qwen3_clean(model_cls, pretrained_path, **kwargs):
    major = int(transformers.__version__.split(".")[0])
    if major >= 5:
        kwargs.setdefault("use_kernels", False)
    elif "dtype" in kwargs:
        kwargs["torch_dtype"] = kwargs.pop("dtype")
    return model_cls.from_pretrained(pretrained_path, **kwargs)


def derive_block_mask_pos_targets(
    x: torch.Tensor,
    bos_id: int = 1,
    pad_id: int = 3,
    dtype: torch.dtype = torch.bfloat16,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Derive exact `(mask4d, pos_ids, doc_id, y, y2)` online from single block tensor `x [B, L]`.

    Enforces Section 4.3 invariants:
      - `doc_id > 0` on active segments, `doc_id == 0` on `PAD_ID`.
      - `pos_ids` resets strictly to `0` at every `BOS_ID`.
      - 4D block-diagonal causal mask prevents cross-segment & PAD leakage while keeping
        main diagonal allowed on PAD rows so softmax never encounters all-`-inf` NaN.
      - `y` masks segment-final step `m - 1`; `y2` masks BOTH `m - 2` and `m - 1`.
    """
    bsz, seq_len = x.shape
    device = x.device
    idx = torch.arange(seq_len, device=device)

    is_bos = x == bos_id
    valid = x != pad_id
    raw_doc = is_bos.cumsum(dim=1)
    doc_id = torch.where(valid, raw_doc, torch.zeros_like(raw_doc))

    starts = torch.where(is_bos, idx.unsqueeze(0), torch.zeros_like(x))
    doc_start = starts.cummax(dim=1).values
    pos_ids = torch.where(doc_id > 0, (idx.unsqueeze(0) - doc_start).clamp(min=0), torch.zeros_like(x))

    causal = idx.unsqueeze(0) <= idx.unsqueeze(1)
    same_doc = (doc_id.unsqueeze(2) == doc_id.unsqueeze(1)) & (doc_id.unsqueeze(2) > 0)
    eye = torch.eye(seq_len, dtype=torch.bool, device=device).unsqueeze(0)
    allow = (same_doc & causal.unsqueeze(0)) | eye
    mask4d = torch.where(allow.unsqueeze(1), 0.0, torch.finfo(dtype).min).to(dtype)

    y = torch.full_like(x, -100)
    same_next1 = (doc_id[:, :-1] > 0) & (doc_id[:, :-1] == doc_id[:, 1:])
    y[:, :-1] = torch.where(same_next1, x[:, 1:], y[:, :-1])

    y2 = torch.full_like(x, -100)
    same_next2 = (doc_id[:, :-2] > 0) & (doc_id[:, :-2] == doc_id[:, 2:])
    y2[:, :-2] = torch.where(same_next2, x[:, 2:], y2[:, :-2])

    return mask4d, pos_ids, doc_id, y, y2


def build_tree_mask_from_ancestors(
    allow_3d: torch.Tensor,
    dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    """Convert `[B, L, L]` boolean tree-ancestor mask (with diagonal `True`) into 4D SDPA mask."""
    return torch.where(allow_3d.unsqueeze(1), 0.0, torch.finfo(dtype).min).to(dtype)


class SyllableBucketLoss:
    """Untruncated symmetric syllable-equivalence-bucket Proper Scoring Rule (`Theorem 1`).

    Builds fixed non-trivial syllable buckets `G_pi` (`|G_pi| >= 2`, `Pi = 391`, max `|G_pi| = 130`)
    over all BMP characters in `8105.dict.yaml` (`ord(ch) <= 0xFFFF`).
    """

    def __init__(
        self,
        sp: spm.SentencePieceProcessor,
        dict_8105: Path = DEFAULT_DICT_8105,
        device: torch.device = torch.device("cuda"),
    ) -> None:
        vocab_size = sp.vocab_size()
        char_to_tid: dict[str, int] = {}
        for tid in range(vocab_size):
            if sp.is_control(tid) or sp.is_unknown(tid) or sp.is_byte(tid):
                continue
            p = sp.id_to_piece(tid)
            ch = " " if p == "\u2581" else p
            if len(ch) == 1 and ord(ch) <= 0xFFFF:
                char_to_tid[ch] = tid

        char_readings: dict[str, dict[str, int]] = defaultdict(dict)
        in_body = False
        with open(dict_8105, "r", encoding="utf-8") as f:
            for line in f:
                s = line.strip()
                if s == "...":
                    in_body = True
                    continue
                if not in_body or not s or s.startswith("#"):
                    continue
                parts = s.split("\t")
                if len(parts) < 2:
                    continue
                ch, py = parts[0], parts[1].strip()
                if len(ch) == 1 and ord(ch) <= 0xFFFF and ch in char_to_tid:
                    w = int(parts[2]) if len(parts) >= 3 and parts[2].isdigit() else 1
                    char_readings[ch][py] = max(char_readings[ch].get(py, 0), w)

        py_to_tids: dict[str, list[int]] = defaultdict(list)
        for ch, rd in char_readings.items():
            max_w = max(rd.values())
            tid = char_to_tid[ch]
            for py, w in rd.items():
                if w >= max_w * 0.05 or w == max_w:
                    py_to_tids[py].append(tid)

        buckets = sorted(
            [(py, sorted(set(tids))) for py, tids in py_to_tids.items() if len(set(tids)) >= 2],
            key=lambda kv: kv[0],
        )
        self.num_buckets = len(buckets)
        self.max_bucket_size = max(len(tids) for _, tids in buckets)

        bucket_tids = np.zeros((self.num_buckets, self.max_bucket_size), dtype=np.int64)
        bucket_mask = np.zeros((self.num_buckets, self.max_bucket_size), dtype=np.bool_)
        tok_to_b: list[list[int]] = [[] for _ in range(vocab_size)]

        for b_idx, (_, tids) in enumerate(buckets):
            bucket_tids[b_idx, : len(tids)] = tids
            bucket_mask[b_idx, : len(tids)] = True
            for tid in tids:
                tok_to_b[tid].append(b_idx)

        self.max_k = max(len(bs) for bs in tok_to_b)
        tok_buckets = np.full((vocab_size, self.max_k), -1, dtype=np.int64)
        for tid, bs in enumerate(tok_to_b):
            if bs:
                tok_buckets[tid, : len(bs)] = bs

        self.n_active_chars = sum(1 for bs in tok_to_b if bs)
        self.bucket_tids = torch.from_numpy(bucket_tids).to(device)      # [Pi, G_max]
        self.bucket_mask = torch.from_numpy(bucket_mask).to(device)      # [Pi, G_max]
        self.tok_buckets = torch.from_numpy(tok_buckets).to(device)      # [V, K_max]

    def ce_loss(
        self,
        logits_flat: torch.Tensor,
        targets_flat: torch.Tensor,
        n_valid: torch.Tensor | int | None = None,
    ) -> torch.Tensor:
        """Exact symmetric syllable-bucket CE divided by deterministic `N_valid` (`Section 5.1`)."""
        valid_pos = targets_flat >= 0
        if not valid_pos.any():
            return logits_flat.new_zeros(())

        if n_valid is None:
            denom = valid_pos.sum().clamp(min=1).to(torch.float32)
        elif isinstance(n_valid, torch.Tensor):
            denom = n_valid.clamp(min=1).to(torch.float32)
        else:
            denom = float(max(1, n_valid))

        pos_idx = torch.nonzero(valid_pos, as_tuple=False).squeeze(-1)
        t_valid = targets_flat[pos_idx]                                  # [N_val]
        b_mat = self.tok_buckets[t_valid]                                # [N_val, K_max]
        pair_pos_local, pair_k = torch.nonzero(b_mat >= 0, as_tuple=True)
        if pair_pos_local.numel() == 0:
            return logits_flat.new_zeros(())

        orig_pos = pos_idx[pair_pos_local]                               # [M_pairs]
        b_ids = b_mat[pair_pos_local, pair_k]                            # [M_pairs]
        tgt_ids = t_valid[pair_pos_local]                                # [M_pairs]

        g_tids = self.bucket_tids[b_ids]                                 # [M_pairs, G_max]
        g_mask = self.bucket_mask[b_ids]                                 # [M_pairs, G_max]

        g_logits = logits_flat[orig_pos.unsqueeze(1), g_tids].float()
        g_logits = g_logits.masked_fill(~g_mask, float("-inf"))
        lse = torch.logsumexp(g_logits, dim=-1)
        z_tgt = logits_flat[orig_pos, tgt_ids].float()
        return (lse - z_tgt).sum() / denom

    def soft_kl_loss(
        self,
        logits_flat: torch.Tensor,
        target_probs_flat: torch.Tensor,
    ) -> torch.Tensor:
        """Exact Rao-Blackwellized syllable Soft-KL (`Section 5.2(4)`):
        `mean_i sum_{pi : P_T(G_pi|h_i) > 1e-12} P_T(G_pi|h_i) * KL(P_T(.|h_i,G_pi) || P_S(.|h_i,G_pi))`.
        """
        if logits_flat.numel() == 0:
            return logits_flat.new_zeros(())

        # Gather `[M, Pi, G_max]` in chunks to keep extra VRAM < 64 MB
        n_rows = logits_flat.size(0)
        total = logits_flat.new_zeros((), dtype=torch.float32)
        b_tids_flat = self.bucket_tids.view(-1)                          # [Pi * G_max]
        mask_b = self.bucket_mask.unsqueeze(0)                           # [1, Pi, G_max]
        pi, gmax = self.num_buckets, self.max_bucket_size

        for start in range(0, n_rows, 256):
            end = min(n_rows, start + 256)
            m = end - start
            z_sub = logits_flat[start:end, b_tids_flat].float().view(m, pi, gmax)
            z_sub = z_sub.masked_fill(~mask_b, float("-inf"))
            log_p_s_cond = z_sub - torch.logsumexp(z_sub, dim=-1, keepdim=True)

            with torch.no_grad():
                p_sub = target_probs_flat[start:end, b_tids_flat].float().view(m, pi, gmax)
                p_sub = torch.where(mask_b, p_sub, torch.zeros_like(p_sub))
                p_g = p_sub.sum(dim=-1, keepdim=True)                    # [m, pi, 1]
                active_g = p_g > 1e-12
                p_cond = torch.where(active_g, p_sub / p_g.clamp(min=1e-12), torch.zeros_like(p_sub))
                p_log_p = torch.where(p_cond > 1e-12, p_cond * p_cond.clamp(min=1e-12).log(), torch.zeros_like(p_cond)).sum(dim=-1)

            ce = -(p_cond * torch.where(mask_b, log_p_s_cond, torch.zeros_like(log_p_s_cond))).sum(dim=-1)
            kl = (p_log_p + ce).clamp(min=0.0)                           # [m, pi]
            weighted = torch.where(active_g.squeeze(-1), p_g.squeeze(-1) * kl, torch.zeros_like(kl))
            total = total + weighted.sum()

        return total / float(n_rows)


class MTPHead(nn.Module):
    """Training-only `t+2` auxiliary head reusing tied `lm_head` weight."""

    def __init__(self, hidden_size: int) -> None:
        super().__init__()
        self.norm = nn.RMSNorm(hidden_size, eps=1e-6)
        self.proj = nn.Linear(hidden_size, hidden_size, bias=False)
        nn.init.normal_(self.proj.weight, mean=0.0, std=0.02)

    def loss(
        self,
        hidden_states: torch.Tensor,
        lm_head_weight: torch.Tensor,
        y2: torch.Tensor,
    ) -> torch.Tensor:
        valid = y2 >= 0
        if not valid.any():
            return hidden_states.new_zeros(())
        h_sel = self.proj(self.norm(hidden_states[valid]))
        logits_t2 = F.linear(h_sel, lm_head_weight)
        return F.cross_entropy(logits_t2.float(), y2[valid])


@torch.no_grad()
def evaluate_val_loss(
    model: nn.Module,
    val_blocks: np.ndarray,
    batch_size: int = 64,
    max_eval_blocks: int = 0,
    device: torch.device = torch.device("cuda"),
    bos_id: int = 1,
    pad_id: int = 3,
) -> float:
    """Evaluate exact token-weighted validation cross-entropy across `val_blocks [N_val, L]`.

    Uses a batch-size-independent block count (`max_eval_blocks <= 0` evaluates 100% of `val_blocks`)
    so Stage 1 and Stage 2 evaluate on the exact same validation set regardless of training microbatch.
    """
    raw = model._orig_mod if hasattr(model, "_orig_mod") else model
    was_training = model.training
    raw.eval()

    n_blocks = val_blocks.shape[0]
    n_eval_blocks = min(n_blocks, max_eval_blocks) if max_eval_blocks > 0 else n_blocks
    indices = (
        np.linspace(0, n_blocks - 1, num=n_eval_blocks, dtype=np.int64)
        if n_eval_blocks < n_blocks
        else np.arange(n_blocks, dtype=np.int64)
    )

    total_nll = 0.0
    total_toks = 0
    for start in range(0, n_eval_blocks, batch_size):
        sel = indices[start : start + batch_size]
        x_np = np.asarray(val_blocks[sel], dtype=np.int64)
        x_t = torch.from_numpy(x_np).to(device, non_blocking=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            mask4d, pos_ids, _, y_t, _ = derive_block_mask_pos_targets(
                x_t, bos_id=bos_id, pad_id=pad_id, dtype=torch.bfloat16
            )
            logits = raw(input_ids=x_t, attention_mask=mask4d, position_ids=pos_ids).logits
            n_val = int((y_t >= 0).sum().item())
            if n_val > 0:
                nll = F.cross_entropy(
                    logits.view(-1, logits.size(-1)).float(),
                    y_t.view(-1),
                    ignore_index=-100,
                    reduction="sum",
                )
                total_nll += float(nll.item())
                total_toks += n_val

    if was_training:
        model.train()
    return total_nll / max(1, total_toks)


@torch.no_grad()
def run_ime_probe(
    model: nn.Module,
    sp: spm.SentencePieceProcessor,
    device: torch.device,
) -> dict[str, int]:
    raw = model._orig_mod if hasattr(model, "_orig_mod") else model
    was_training = model.training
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

    short_ok = 0
    for exp, cands in SHORT_BOS_PROBES:
        best = max(cands, key=lambda c: seq_logp([bos], sp.encode(c, out_type=int)))
        if best == exp:
            short_ok += 1

    if was_training:
        raw.train()
    return {
        "sc_ok": sc_ok,
        "sc_tot": len(SINGLE_CHAR_PROBES),
        "homo_ok": homo_ok,
        "homo_tot": len(HOMOPHONE_PROBES),
        "eval4_ok": eval4_ok,
        "eval4_tot": len(EVAL4_PROBES),
        "short_ok": short_ok,
        "short_tot": len(SHORT_BOS_PROBES),
    }


def save_hf_checkpoint(model: Qwen3ForCausalLM, out_dir: Path, tok_model: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    raw = model._orig_mod if hasattr(model, "_orig_mod") else model
    raw.save_pretrained(out_dir, safe_serialization=True)
    shutil.copy(tok_model, out_dir / "tokenizer.model")
