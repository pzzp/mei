#!/usr/bin/env python3
"""Shared orthogonal primitives for Mei-LM v2 pretraining & cross-tokenizer distillation.

Contains:
  1. `build_qwen3_student`: Standard Qwen3ForCausalLM (100% GGUF / llama.cpp compatible).
  2. `build_doc_causal_mask_and_pos`: Exact block-diagonal document-boundary attention mask
     + per-document reset RoPE `position_ids` (verified zero cross-doc leakage).
  3. `HomophoneLossHelper`: Exact pinyin-group homophone CE from `8105.dict.yaml`.
  4. `MTPHead`: Lightweight training-only `t+2` auxiliary prediction head (stripped at export).
  5. `run_ime_probe`: Held-out live IME accuracy probe (never trained on).
  6. `save_hf_checkpoint`: Clean pure-Qwen3 HF + SentencePiece export.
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

# Strictly held-out live IME probes (tracking real semantics during training)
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
    vocab_size: int,
    n_layers: int = 8,
    hidden_size: int = 256,
    intermediate_size: int = 768,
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
    """Load HF causal LM without hub-kernel network side-effects across transformers 4.x & 5.x."""
    major = int(transformers.__version__.split(".")[0])
    if major >= 5:
        kwargs.setdefault("use_kernels", False)
    else:
        if "dtype" in kwargs:
            kwargs["torch_dtype"] = kwargs.pop("dtype")
    return model_cls.from_pretrained(pretrained_path, **kwargs)


def build_mask_and_pos_from_doc_id(
    doc_id: torch.Tensor,
    dtype: torch.dtype = torch.bfloat16,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute exact per-document RoPE `position_ids` and 4D block-diagonal causal mask
    from explicit integer `doc_id` (`1, 2, ...` for real documents, `0` for padding).

    Works identically even when a tokenizer aliases `bos_token_id == eos_token_id == pad_token_id`
    (as in Qwen3 where all three are `<|endoftext|>` = 151643).
    """
    bsz, seq_len = doc_id.shape
    device = doc_id.device
    idx = torch.arange(seq_len, device=device)

    # Document starts at position 0 or wherever doc_id changes
    prev = torch.cat([torch.zeros((bsz, 1), dtype=doc_id.dtype, device=device), doc_id[:, :-1]], dim=1)
    is_start = (doc_id != prev) & (doc_id > 0)
    starts = torch.where(is_start, idx.unsqueeze(0), torch.zeros_like(doc_id))
    doc_start = starts.cummax(dim=1).values
    pos_ids = torch.where(doc_id > 0, (idx.unsqueeze(0) - doc_start).clamp(min=0), torch.zeros_like(doc_id))

    causal = idx.unsqueeze(0) <= idx.unsqueeze(1)  # [L, L]: allow k <= q
    same_doc = (doc_id.unsqueeze(2) == doc_id.unsqueeze(1)) & (doc_id.unsqueeze(2) > 0)
    eye = torch.eye(seq_len, dtype=torch.bool, device=device).unsqueeze(0)
    allow = (same_doc & causal.unsqueeze(0)) | eye

    neg_val = torch.finfo(dtype).min
    mask4d = torch.where(allow.unsqueeze(1), 0.0, neg_val).to(dtype)
    return mask4d, pos_ids


def build_doc_causal_mask_and_pos(
    input_ids: torch.Tensor,
    bos_id: int,
    dtype: torch.dtype = torch.bfloat16,
    pad_id: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute exact per-document RoPE `position_ids`, `doc_id`, and 4D causal mask.

    Every occurrence of `bos_id` starts a fresh document with `position_id = 0` and
    strictly blocks attention to tokens from earlier documents.
    """
    bsz, seq_len = input_ids.shape
    device = input_ids.device
    idx = torch.arange(seq_len, device=device)

    is_bos = input_ids == bos_id
    doc_id = is_bos.cumsum(dim=1)  # [B, L]
    starts = torch.where(is_bos, idx.unsqueeze(0), torch.zeros_like(input_ids))
    doc_start = starts.cummax(dim=1).values
    pos_ids = (idx.unsqueeze(0) - doc_start).clamp(min=0)

    causal = idx.unsqueeze(0) <= idx.unsqueeze(1)  # [L, L]: allow k <= q
    same_doc = doc_id.unsqueeze(2) == doc_id.unsqueeze(1)  # [B, L, L]
    allow = same_doc & causal.unsqueeze(0)
    if pad_id is not None:
        valid_k = (input_ids != pad_id).unsqueeze(1)  # [B, 1, L]
        # Keep diagonal allowed on padded query rows to avoid all-(-inf) softmax NaN
        eye = torch.eye(seq_len, dtype=torch.bool, device=device).unsqueeze(0)
        allow = (allow & valid_k) | eye

    neg_val = torch.finfo(dtype).min
    mask4d = torch.where(allow.unsqueeze(1), 0.0, neg_val).to(dtype)
    return mask4d, pos_ids, doc_id


class HomophoneLossHelper:
    """Exact pinyin homophone-group cross-entropy built from `8105.dict.yaml`.

    For each single-char Hanzi token `v` in the student vocabulary, maps `v` to
    the top-`max_group` single-char Hanzi tokens sharing any frequent reading
    (`weight >= 0.05 * max_reading_weight`, matching rime-ice's polyphone rule).
    """

    def __init__(
        self,
        sp: spm.SentencePieceProcessor,
        dict_8105: Path = DEFAULT_DICT_8105,
        max_group: int = 64,
        device: torch.device = torch.device("cuda"),
    ) -> None:
        vocab_size = sp.vocab_size()
        char_to_tid: dict[str, int] = {}
        for tid in range(vocab_size):
            p = sp.id_to_piece(tid)
            if len(p) == 1 and ("\u4e00" <= p <= "\u9fff"):
                char_to_tid[p] = tid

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
                if ch in char_to_tid:
                    w = int(parts[2]) if len(parts) >= 3 and parts[2].isdigit() else 1
                    char_readings[ch][py] = max(char_readings[ch].get(py, 0), w)

        py_to_tids: dict[str, list[tuple[int, int]]] = defaultdict(list)
        kept_readings: dict[str, list[str]] = {}
        for ch, rd in char_readings.items():
            max_w = max(rd.values())
            kept = [py for py, w in rd.items() if w >= max_w * 0.05 or w == max_w]
            kept_readings[ch] = kept
            tid = char_to_tid[ch]
            for py in kept:
                py_to_tids[py].append((rd[py], tid))

        group_ids = np.zeros((vocab_size, max_group), dtype=np.int64)
        group_mask = np.zeros((vocab_size, max_group), dtype=np.bool_)
        has_group = np.zeros(vocab_size, dtype=np.bool_)
        n_active = 0

        for ch, kept in kept_readings.items():
            tid = char_to_tid[ch]
            # Merge all homophones across frequent readings, deduped by max weight
            cand_w: dict[int, int] = {}
            for py in kept:
                for w, ctid in py_to_tids[py]:
                    if ctid != tid:
                        cand_w[ctid] = max(cand_w.get(ctid, 0), w)
            if not cand_w:
                continue
            others = [ctid for ctid, _ in sorted(cand_w.items(), key=lambda kv: (-kv[1], kv[0]))]
            members = [tid] + others[: max_group - 1]
            # Slot 0 is ALWAYS the target token itself -> target index in CE is 0!
            group_ids[tid, : len(members)] = members
            group_mask[tid, : len(members)] = True
            has_group[tid] = True
            n_active += 1

        self.group_ids = torch.from_numpy(group_ids).to(device)
        self.group_mask = torch.from_numpy(group_mask).to(device)
        self.has_group = torch.from_numpy(has_group).to(device)
        self.n_active = n_active

    def loss(self, logits_flat: torch.Tensor, targets_flat: torch.Tensor) -> torch.Tensor:
        """Compute mean homophone-group cross-entropy over Hanzi target positions.

        Args:
            logits_flat: [N, V] student logits
            targets_flat: [N] target token IDs (negative / ignore_index cleanly excluded)
        """
        valid_id = targets_flat >= 0
        safe_targets = targets_flat.clamp(min=0)
        active = valid_id & self.has_group[safe_targets]
        if not active.any():
            return logits_flat.new_zeros(())

        t_act = safe_targets[active]  # [M]
        l_act = logits_flat[active]  # [M, V]
        g_ids = self.group_ids[t_act]  # [M, G]
        g_mask = self.group_mask[t_act]  # [M, G]

        g_logits = l_act.gather(dim=-1, index=g_ids).float()
        g_logits = g_logits.masked_fill(~g_mask, -1e9)
        # Slot 0 is guaranteed to be `t_act` itself
        zero_targets = torch.zeros(g_logits.size(0), dtype=torch.long, device=g_logits.device)
        return F.cross_entropy(g_logits, zero_targets)


class MTPHead(nn.Module):
    """Training-only Multi-Token Prediction (t+2) auxiliary head.

    Uses the student's tied `lm_head` weight without mutating `Qwen3ForCausalLM`,
    so saved HF / GGUF checkpoints remain 100% pure Qwen3 with zero extra tensors.
    """

    def __init__(self, hidden_size: int) -> None:
        super().__init__()
        self.norm = nn.RMSNorm(hidden_size, eps=1e-6)
        self.proj = nn.Linear(hidden_size, hidden_size, bias=False)
        nn.init.normal_(self.proj.weight, mean=0.0, std=0.02)

    def loss(
        self,
        hidden_states: torch.Tensor,
        lm_head_weight: torch.Tensor,
        targets_t2: torch.Tensor,
        valid_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Predict token at t+2 from hidden state at t where `valid_mask` holds."""
        if not valid_mask.any():
            return hidden_states.new_zeros(())
        h_sel = self.proj(self.norm(hidden_states[valid_mask]))
        logits_t2 = F.linear(h_sel, lm_head_weight)
        return F.cross_entropy(logits_t2.float(), targets_t2[valid_mask])


@torch.no_grad()
def evaluate_val_loss(
    model: torch.nn.Module,
    val_arr: np.memmap,
    seq_len: int,
    batch_size: int,
    n_batches: int,
    device: torch.device,
    bos_id: int = 1,
    eos_id: int = 2,
    use_doc_mask: bool = True,
) -> float:
    raw = model._orig_mod if hasattr(model, "_orig_mod") else model
    raw.eval()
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
        # Do not predict next doc's BOS from previous doc's EOS
        y_masked = torch.where(x_t == eos_id, torch.full_like(y_t, -100), y_t)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            if use_doc_mask:
                mask4d, pos_ids, _ = build_doc_causal_mask_and_pos(x_t, bos_id=bos_id, dtype=torch.bfloat16)
                logits = raw(input_ids=x_t, attention_mask=mask4d, position_ids=pos_ids).logits
            else:
                logits = raw(input_ids=x_t).logits
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), y_masked.view(-1), ignore_index=-100)
        total_loss += float(loss.item())
    model.train()
    return total_loss / n_batches


@torch.no_grad()
def run_ime_probe(
    model: torch.nn.Module,
    sp: spm.SentencePieceProcessor,
    device: torch.device,
) -> dict[str, int]:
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

    short_ok = 0
    for exp, cands in SHORT_BOS_PROBES:
        best = max(cands, key=lambda c: seq_logp([bos], sp.encode(c, out_type=int)))
        if best == exp:
            short_ok += 1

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
