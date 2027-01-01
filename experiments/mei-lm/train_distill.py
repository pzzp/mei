#!/usr/bin/env python3
"""Stage 2 4D Tree-Masked Single-Pass Exact Crossing-Cover Knowledge Distillation for Mei-15M.

Implements Section 5.2 of `docs/mei-lm-v3-training-spec.md` (100% Fisher-consistent, T=1.0):
  1. Unifies all boundary & intra-BPE positions under the exact Crossing-Cover decomposition
     over a per-document Teacher Prefix Trie `T` evaluated in ONE teacher forward pass via a
     4D tree-ancestor attention mask (`allow[q, k] = k is ancestor of q`) and tree-depth RoPE.
  2. Masks all 292 non-EOS zero-byte teacher slots (`151644..151935`) to `-inf` prior to softmax.
  3. Uses full log-evidence `tilde_ell_i(n) = ell(n) + logsumexp_{u in E(r_n)} log P_T(u | n)`
     and `alpha_i = softmax(tilde_ell_i)` convex mixtures (zero FP32 subnormal loss or `0/0` NaN).
  4. Uses the static Laplace-smoothed byte-overhang projection kernel `Pi_psi(v | eta)` so
     incomplete UTF-8 teacher shards (e.g. `'〇'`, `'ǖ'`) project causally onto unmerged student
     BMP tokens without leaking mass into unreachable `<0xC2..0xEF>` byte tokens.
  5. Optimizes `KL(P_T->S || P_theta) + 0.20 * Rao-Blackwellized Syllable Soft-KL + 0.05 * CE` at `T = 1.0`.
"""

from __future__ import annotations

import argparse
import bisect
import json
import math
import os
import random
import shutil
import time
from collections import defaultdict
from pathlib import Path
from typing import Iterator

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import numpy as np
import sentencepiece as spm
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, IterableDataset
from transformers import AutoModelForCausalLM, AutoTokenizer, Qwen3ForCausalLM

from mei_lm_common import (
    DEFAULT_DICT_8105,
    SyllableBucketLoss,
    build_qwen3_student,
    build_tree_mask_from_ancestors,
    derive_block_mask_pos_targets,
    evaluate_val_loss,
    load_qwen3_clean,
    run_ime_probe,
    save_hf_checkpoint,
)
from tokenize_corpus import split_text_clauses

BASE_DIR = Path(__file__).resolve().parent
RS = "\x1e"
US = "\x1f"


def gpt2_unicode_to_bytes() -> dict[str, int]:
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {chr(c): b for b, c in zip(bs, cs)}


def utf8_lead_len(b0: int) -> int:
    if b0 < 0x80:
        return 1
    if 0xC2 <= b0 <= 0xDF:
        return 2
    if 0xE0 <= b0 <= 0xEF:
        return 3
    if 0xF0 <= b0 <= 0xF4:
        return 4
    return 0


class TreeCrossingAligner:
    """Exact Section 5.2 4D Tree-Masked Crossing-Cover aligner & static projection tables."""

    def __init__(
        self,
        teacher_tok,
        sp: spm.SentencePieceProcessor,
        teacher_vocab_size: int,
        corpus_char_counts: dict[str, int] | None = None,
    ) -> None:
        self.teacher_tok = teacher_tok
        self.sp = sp
        self.teacher_vocab_size = teacher_vocab_size
        self.student_vocab_size = sp.vocab_size()
        self.s_bos = sp.bos_id()
        self.s_eos = sp.eos_id()
        self.s_pad = sp.pad_id()

        self.t_bos = teacher_tok.eos_token_id
        self.t_eos = teacher_tok.eos_token_id
        self.t_pad = teacher_tok.pad_token_id if teacher_tok.pad_token_id is not None else self.t_eos
        assert self.t_bos is not None

        u2b = gpt2_unicode_to_bytes()
        raw_vocab = teacher_tok.get_vocab()
        added_ids = set(getattr(teacher_tok, "added_tokens_decoder", {}).keys())
        excluded_ids = (set(teacher_tok.all_special_ids) | added_ids) - {self.t_eos}

        # Optional stage-0 Isolated Split pre-tokenizer for exact O(L) chunk-anchored prefix BPE
        self.split_pre_tokenizer = None
        if hasattr(teacher_tok, "_tokenizer"):
            try:
                from tokenizers import Tokenizer

                tok_cfg = json.loads(teacher_tok._tokenizer.to_str())
                pt_cfg = tok_cfg.get("pre_tokenizer") or {}
                if pt_cfg.get("type") == "Sequence" and pt_cfg.get("pretokenizers"):
                    first_pt = pt_cfg["pretokenizers"][0]
                    if first_pt.get("type") == "Split" and first_pt.get("behavior") == "Isolated":
                        sub_cfg = dict(tok_cfg)
                        sub_cfg["pre_tokenizer"] = first_pt
                        self.split_pre_tokenizer = Tokenizer.from_str(json.dumps(sub_cfg)).pre_tokenizer
            except Exception:
                self.split_pre_tokenizer = None

        # 1. Exact raw UTF-8 byte sequence per teacher token & invalid empty-byte/control slot mask
        # Excludes all special & control AddedTokens (including Qwen3's 12 special=False AddedTokens
        # 151657..151668) except t_eos (151643), preserving prefix-free cylinder mutual exclusivity.
        self.teacher_bytes: list[bytes] = [b""] * teacher_vocab_size
        for piece, tid in raw_vocab.items():
            if tid >= teacher_vocab_size or tid in excluded_ids or tid == self.t_eos:
                continue
            try:
                self.teacher_bytes[tid] = bytes(u2b[ch] for ch in piece)
            except KeyError:
                self.teacher_bytes[tid] = piece.encode("utf-8")

        self.valid_teacher_np = np.zeros(teacher_vocab_size, dtype=np.bool_)
        for tid in range(teacher_vocab_size):
            if tid == self.t_eos or len(self.teacher_bytes[tid]) > 0:
                self.valid_teacher_np[tid] = True
        if teacher_vocab_size == 151936:
            assert int(self.valid_teacher_np.sum()) == 151644, (
                f"Section 5.2(1) contract violated: expected 151,644 valid teacher tokens, "
                f"got {int(self.valid_teacher_np.sum())}"
            )
        teacher_byte_set = {b for b in self.teacher_bytes if b}

        # 2. Student single-char & byte tables
        self.student_bytes: list[bytes] = [b""] * self.student_vocab_size
        self.char_to_sid: dict[str, int] = {}
        self.byte_to_sid = np.zeros(256, dtype=np.int64)
        char_sids: list[int] = []

        for sid in range(self.student_vocab_size):
            if sp.is_control(sid) or sp.is_unknown(sid):
                continue
            if sp.is_byte(sid):
                bval = int(sp.id_to_piece(sid)[3:5], 16)
                self.student_bytes[sid] = bytes([bval])
                self.byte_to_sid[bval] = sid
            else:
                p = sp.id_to_piece(sid)
                ch = " " if p == "\u2581" else p
                b = ch.encode("utf-8")
                self.student_bytes[sid] = b
                self.char_to_sid[ch] = sid
                char_sids.append(sid)

        counts = corpus_char_counts or {}
        sid_laplace_w: dict[int, float] = {}
        for sid in char_sids:
            ch = self.student_bytes[sid].decode("utf-8")
            sid_laplace_w[sid] = float(max(0, int(counts.get(ch, 0))) + 1)

        # Pre-index all in-vocab BMP characters by 1-byte and 2-byte UTF-8 prefixes
        all_by_pref: dict[bytes, list[int]] = defaultdict(list)
        for sid in char_sids:
            sb = self.student_bytes[sid]
            if len(sb) >= 2:
                for k in range(1, len(sb)):
                    all_by_pref[sb[:k]].append(sid)

        proj_cache: dict[tuple[bytes, bytes], list[tuple[int, float]]] = {}

        def project_eta(eta: bytes, pref: bytes = b"") -> list[tuple[int, float]]:
            b0 = eta[0]
            clen = utf8_lead_len(b0)
            if clen > 0 and len(eta) >= clen:
                try:
                    ch = eta[:clen].decode("utf-8")
                    if ch in self.char_to_sid:
                        return [(self.char_to_sid[ch], 1.0)]
                    return [(int(self.byte_to_sid[b0]), 1.0)]
                except UnicodeDecodeError:
                    pass
            if b0 >= 0xF0 or clen == 0:
                return [(int(self.byte_to_sid[b0]), 1.0)]
            key = eta[: min(len(eta), clen - 1)]
            ck = (pref, key)
            cached = proj_cache.get(ck)
            if cached is not None:
                return cached
            sids = [
                s for s in all_by_pref.get(key, ())
                if (pref + self.student_bytes[s]) not in teacher_byte_set
            ]
            if sids:
                tot_w = sum(sid_laplace_w[s] for s in sids)
                res = [(s, sid_laplace_w[s] / tot_w) for s in sids]
            else:
                res = [(int(self.byte_to_sid[b0]), 1.0)]
            proj_cache[ck] = res
            return res

        # 3. Full-step projection kernel `Pi_psi(v | u')` for exact-landing nodes `n_i^*`
        direct_sid = np.zeros(teacher_vocab_size, dtype=np.int64)
        is_direct = np.zeros(teacher_vocab_size, dtype=np.bool_)
        sp_u: list[int] = []
        sp_v: list[int] = []
        sp_w: list[float] = []

        for tid in range(teacher_vocab_size):
            if not self.valid_teacher_np[tid]:
                continue
            if tid == self.t_eos:
                direct_sid[tid] = self.s_eos
                is_direct[tid] = True
                continue
            dist = project_eta(self.teacher_bytes[tid])
            if len(dist) == 1 and dist[0][1] == 1.0:
                direct_sid[tid] = dist[0][0]
                is_direct[tid] = True
            else:
                for v, w in dist:
                    sp_u.append(tid)
                    sp_v.append(v)
                    sp_w.append(w)

        self.direct_sid_np = direct_sid
        self.is_direct_np = is_direct
        self.sp_u_np = np.array(sp_u, dtype=np.int64)
        self.sp_v_np = np.array(sp_v, dtype=np.int64)
        self.sp_w_np = np.array(sp_w, dtype=np.float32)

        # 4. Overshooting extension groups `E(r)` for all valid-UTF-8 proper prefixes `r` of teacher tokens
        prefix_u_list: dict[bytes, list[int]] = defaultdict(list)
        for tid in range(teacher_vocab_size):
            if not self.valid_teacher_np[tid] or tid == self.t_eos:
                continue
            b = self.teacher_bytes[tid]
            if len(b) < 2:
                continue
            # Enumerate proper byte cuts `k` where `b[:k]` is a valid complete UTF-8 string
            k = 0
            n_b = len(b)
            while k < n_b:
                clen = utf8_lead_len(b[k])
                if clen <= 0 or k + clen > n_b:
                    break
                try:
                    b[k : k + clen].decode("utf-8")
                except UnicodeDecodeError:
                    break
                k += clen
                if 0 < k < n_b:
                    prefix_u_list[b[:k]].append(tid)

        self.prefix_to_gid: dict[bytes, int] = {}
        # Group CSR over unique `u in E(r)` + CSR projection edges `(local_u_idx -> v, weight)`
        g_u_offsets = [0]
        g_u_tids: list[int] = []
        g_p_offsets = [0]
        g_p_ulocal: list[int] = []
        g_p_v: list[int] = []
        g_p_w: list[float] = []

        gid = 1
        for pref, tids in prefix_u_list.items():
            self.prefix_to_gid[pref] = gid
            gid += 1
            plen = len(pref)
            for u_local, tid in enumerate(tids):
                g_u_tids.append(tid)
                eta = self.teacher_bytes[tid][plen:]
                for v, w in project_eta(eta, pref=pref):
                    g_p_ulocal.append(u_local)
                    g_p_v.append(v)
                    g_p_w.append(w)
            g_u_offsets.append(len(g_u_tids))
            g_p_offsets.append(len(g_p_v))

        self.num_ext_groups = gid - 1
        self.g_u_offsets_np = np.array([0] + g_u_offsets, dtype=np.int64)
        self.g_u_tids_np = np.array(g_u_tids, dtype=np.int64)
        self.g_p_offsets_np = np.array([0] + g_p_offsets, dtype=np.int64)
        self.g_p_ulocal_np = np.array(g_p_ulocal, dtype=np.int64)
        self.g_p_v_np = np.array(g_p_v, dtype=np.int64)
        self.g_p_w_np = np.array(g_p_w, dtype=np.float32)

    def to_device(self, device: torch.device) -> dict[str, torch.Tensor]:
        return {
            "valid_teacher": torch.from_numpy(self.valid_teacher_np).to(device),
            "direct_sid": torch.from_numpy(self.direct_sid_np).to(device),
            "is_direct": torch.from_numpy(self.is_direct_np).to(device),
            "sp_u": torch.from_numpy(self.sp_u_np).to(device),
            "sp_v": torch.from_numpy(self.sp_v_np).to(device),
            "sp_w": torch.from_numpy(self.sp_w_np).to(device),
            "g_u_offsets": torch.from_numpy(self.g_u_offsets_np).to(device),
            "g_u_tids": torch.from_numpy(self.g_u_tids_np).to(device),
            "g_p_offsets": torch.from_numpy(self.g_p_offsets_np).to(device),
            "g_p_ulocal": torch.from_numpy(self.g_p_ulocal_np).to(device),
            "g_p_v": torch.from_numpy(self.g_p_v_np).to(device),
            "g_p_w": torch.from_numpy(self.g_p_w_np).to(device),
        }

    def align_tree_segment(
        self,
        text: str,
        has_eos: bool,
        max_student_len: int = 256,
        max_tree_nodes: int = 384,
    ) -> dict | None:
        """Build exact student tokens + Teacher Prefix Trie `T` + Crossing-Cover links for one segment."""
        if not text:
            return None
        raw = text.encode("utf-8")
        n_bytes = len(raw)

        # Valid UTF-8 character boundary byte offsets `B_utf8(x)`
        utf8_bounds: list[int] = [0]
        b_acc = 0
        for ch in text:
            b_acc += len(ch.encode("utf-8"))
            utf8_bounds.append(b_acc)
        utf8_set = set(utf8_bounds)

        s_body = self.sp.encode(text, out_type=int)
        if not s_body:
            return None
        s_full = [self.s_bos, *s_body, *([self.s_eos] if has_eos else [])]
        if len(s_full) > max_student_len + 1:
            return None
        s_in = s_full[:-1] if has_eos else s_full
        s_tgt = (s_full[1:]) if has_eos else ([*s_full[1:], -100])
        if len(s_in) > max_student_len or len(s_in) < 2:
            return None

        # Student byte offset `a_i` before predicting `s_tgt[i]`
        a_offsets: list[int] = []
        s_cur = 0
        for idx, tgt in enumerate(s_tgt):
            if tgt < 0:
                a_offsets.append(-1)
                continue
            a_offsets.append(s_cur)
            if idx < len(s_body):
                s_cur += len(self.student_bytes[s_body[idx]])
        if s_cur != n_bytes:
            return None

        # Teacher canonical spine `tau_T(x)` with exact byte-content verification (`beta_T == raw`)
        t_spine = self.teacher_tok.encode(text, add_special_tokens=False)
        if not t_spine:
            return None
        cover_start = np.zeros(n_bytes, dtype=np.int32)
        byte_to_t: dict[int, int] = {0: 0}
        spine_bytes: list[bytes] = []
        t_cur = 0
        for t_idx, tid in enumerate(t_spine):
            if tid >= self.teacher_vocab_size or not self.valid_teacher_np[tid] or tid == self.t_eos:
                return None
            tb = self.teacher_bytes[tid]
            blen = len(tb)
            if t_cur + blen > n_bytes:
                return None
            cover_start[t_cur : t_cur + blen] = t_cur
            t_cur += blen
            byte_to_t[t_cur] = t_idx + 1
            spine_bytes.append(tb)
        if t_cur != n_bytes or b"".join(spine_bytes) != raw:
            return None

        # Collect all needed UTF-8 prefix offsets `b` across `N_i` (with non-empty `E`) and `n_i^*`
        needed_b: set[int] = {0, n_bytes}
        step_backoffs: list[list[tuple[int, int]]] = [[] for _ in range(len(s_in))]
        for i, a_i in enumerate(a_offsets):
            if a_i < 0 or a_i not in utf8_set:
                continue
            needed_b.add(a_i)
            if a_i > 0:
                b_min = min(max(0, a_i - 12), int(cover_start[a_i - 1]))
                # Enumerate `b in B_utf8(x)` in `[b_min, a_i)` with `E(x[b:a_i]) != empty`
                lo_idx = np.searchsorted(utf8_bounds, b_min, side="left")
                hi_idx = np.searchsorted(utf8_bounds, a_i, side="left")
                for bi in range(int(lo_idx), int(hi_idx)):
                    b = utf8_bounds[bi]
                    gid = self.prefix_to_gid.get(raw[b:a_i], 0)
                    if gid > 0:
                        needed_b.add(b)
                        step_backoffs[i].append((b, gid))

        sorted_b = sorted(needed_b)
        b_to_tau: dict[int, list[int]] = {0: [], n_bytes: t_spine}
        mid_b = [b for b in sorted_b if 0 < b < n_bytes]
        if mid_b:
            # O(L) chunk-anchored prefix BPE using stage-0 Isolated Split pre-tokenizer boundaries
            chunk_starts = [0]
            if self.split_pre_tokenizer is not None:
                chunks = self.split_pre_tokenizer.pre_tokenize_str(text)
                n_chars = len(text)
                for c_str, (c0, c1) in chunks:
                    if 0 < c0 < c1 <= n_chars and text[c0:c1] == c_str:
                        b0 = utf8_bounds[c0]
                        if b0 in byte_to_t:
                            chunk_starts.append(b0)

            anc_list: list[int] = []
            tail_strs: list[str] = []
            for b in mid_b:
                ci = bisect.bisect_right(chunk_starts, b - 1) - 1
                anc = chunk_starts[max(0, ci - 1)]
                anc_list.append(anc)
                tail_strs.append(raw[anc:b].decode("utf-8"))

            enc_tails = [
                e.ids if hasattr(e, "ids") else e
                for e in (
                    self.teacher_tok._tokenizer.encode_batch(tail_strs, add_special_tokens=False)
                    if hasattr(self.teacher_tok, "_tokenizer")
                    else [self.teacher_tok.encode(s, add_special_tokens=False) for s in tail_strs]
                )
            ]
            for b, anc, tail_ids in zip(mid_b, anc_list, enc_tails):
                toks = t_spine[: byte_to_t[anc]] + tail_ids
                if any(
                    u >= self.teacher_vocab_size or not self.valid_teacher_np[u] or u == self.t_eos
                    for u in tail_ids
                ):
                    return None
                if b"".join(self.teacher_bytes[u] for u in toks) != raw[:b]:
                    return None
                b_to_tau[b] = toks

        # Build Teacher Prefix Trie `T` rooted at node 0 (`t_bos`)
        tree_toks: list[int] = [self.t_bos]
        tree_parents: list[int] = [-1]
        tree_depths: list[int] = [0]
        children: list[dict[int, int]] = [{}]
        b_to_node: dict[int, int] = {}

        for b in sorted_b:
            cur = 0
            for u in b_to_tau[b]:
                nxt = children[cur].get(u)
                if nxt is None:
                    nxt = len(tree_toks)
                    if nxt >= max_tree_nodes:
                        return None
                    tree_toks.append(u)
                    tree_parents.append(cur)
                    tree_depths.append(tree_depths[cur] + 1)
                    children.append({})
                    children[cur][u] = nxt
                cur = nxt
            b_to_node[b] = cur

        # Per-student-step exact-landing node `n_i^*` and deduplicated `(tree_node, gid)` overshoots
        exact_node = [-1] * len(s_in)
        over_nodes: list[list[tuple[int, int]]] = [[] for _ in range(len(s_in))]
        for i, a_i in enumerate(a_offsets):
            if a_i < 0 or a_i not in utf8_set:
                continue
            exact_node[i] = b_to_node[a_i]
            seen_n: set[int] = set()
            for b, gid in step_backoffs[i]:
                nd = b_to_node[b]
                if nd not in seen_n:
                    seen_n.add(nd)
                    over_nodes[i].append((nd, gid))

        return {
            "s_in": s_in,
            "s_tgt": s_tgt,
            "tree_toks": tree_toks,
            "tree_parents": tree_parents,
            "tree_depths": tree_depths,
            "exact_node": exact_node,
            "over_nodes": over_nodes,
        }


def compute_tree_crossing_target_probs(
    teacher_hidden: torch.Tensor,
    teacher_lm_head: torch.nn.Module,
    tree_toks: torch.Tensor,
    tree_parents: torch.Tensor,
    anc_allow: torch.Tensor,
    exact_flat_nodes: torch.Tensor,
    over_step_idx: torch.Tensor,
    over_flat_nodes: torch.Tensor,
    over_gids: torch.Tensor,
    tables: dict[str, torch.Tensor],
    v_s: int,
    node_chunk: int = 512,
) -> torch.Tensor:
    """Compute exact Section 5.2(2)-(3) `[M_active_steps, V_S]` target distributions `P_T->S(. | h_i)`."""
    device = teacher_hidden.device
    bsz, l_t, d_t = teacher_hidden.shape
    th_flat = teacher_hidden.reshape(bsz * l_t, d_t)
    toks_flat = tree_toks.reshape(-1)

    batch_off = (torch.arange(bsz, device=device) * l_t).unsqueeze(1)
    parents_global = torch.where(tree_parents >= 0, tree_parents + batch_off, torch.full_like(tree_parents, -1)).reshape(-1)

    # Identify all active tree nodes (roots, ancestors of active nodes, exact nodes, overshoot nodes)
    valid_node_mask = anc_allow.diagonal(dim1=1, dim2=2) & (tree_toks >= 0)  # [B, L_T]
    # Note: padded slots have `tree_parents == -2` (`tree_toks` padded, excluded via `tree_parents >= -1`)
    real_node_mask = (tree_parents >= -1).reshape(-1)
    active_nodes = torch.nonzero(real_node_mask, as_tuple=False).squeeze(-1)
    n_act_nodes = int(active_nodes.numel())

    valid_t = tables["valid_teacher"]
    direct_sid = tables["direct_sid"]
    is_direct = tables["is_direct"]
    sp_u, sp_v, sp_w = tables["sp_u"], tables["sp_v"], tables["sp_w"]

    # Step 1: Compute step edge log-probs `step_lp` for all non-root tree nodes, and projected
    # exact-landing distributions `q_exact[m, :]` + overshoot `lse_ext` & `q_over` in node chunks!
    global_to_act = torch.full((bsz * l_t,), -1, dtype=torch.long, device=device)
    global_to_act[active_nodes] = torch.arange(n_act_nodes, device=device)

    nonroot_mask = (tree_parents >= 0).reshape(-1)
    nr_nodes = torch.nonzero(nonroot_mask, as_tuple=False).squeeze(-1)
    nr_parents = parents_global[nr_nodes]
    nr_toks = toks_flat[nr_nodes]

    step_lp_all = torch.zeros((bsz * l_t,), dtype=torch.float32, device=device)
    m_steps = int(exact_flat_nodes.numel())
    q_land = torch.zeros((m_steps, v_s), dtype=torch.float32, device=device)

    n_over = int(over_flat_nodes.numel())
    over_lse = torch.zeros((n_over,), dtype=torch.float32, device=device)
    q_over = torch.zeros((n_over, v_s), dtype=torch.float32, device=device)

    g_u_off = tables["g_u_offsets"]
    g_u_tids = tables["g_u_tids"]
    g_p_off = tables["g_p_offsets"]
    g_p_uloc = tables["g_p_ulocal"]
    g_p_v = tables["g_p_v"]
    g_p_w = tables["g_p_w"]

    for start in range(0, n_act_nodes, node_chunk):
        end = min(n_act_nodes, start + node_chunk)
        c_nodes = active_nodes[start:end]
        c_len = end - start

        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            z_raw = teacher_lm_head(th_flat[c_nodes])
        z = z_raw.float().masked_fill(~valid_t.unsqueeze(0), float("-inf"))
        del z_raw
        log_p = F.log_softmax(z, dim=-1)

        # a) Fill `step_lp` for non-root nodes whose parent is in `[start, end)`
        p_act = global_to_act[nr_parents]
        in_p = (p_act >= start) & (p_act < end)
        if in_p.any():
            sel_nr = nr_nodes[in_p]
            loc_p = p_act[in_p] - start
            step_lp_all[sel_nr] = log_p[loc_p, nr_toks[in_p]]

        # b) Exact-landing distributions `sum_{u'} Pi_psi(v | u') P_T(u' | n_i^*)`
        e_act = global_to_act[exact_flat_nodes]
        in_e = (e_act >= start) & (e_act < end)
        if in_e.any():
            e_m_idx = torch.nonzero(in_e, as_tuple=False).squeeze(-1)
            loc_e = e_act[e_m_idx] - start
            p_e = log_p[loc_e].exp()
            p_dir = torch.where(is_direct.unsqueeze(0), p_e, torch.zeros_like(p_e))
            proj = torch.zeros((int(e_m_idx.numel()), v_s), dtype=torch.float32, device=device)
            proj.scatter_add_(1, direct_sid.unsqueeze(0).expand(proj.size(0), -1), p_dir)
            if sp_u.numel() > 0:
                sp_mass = p_e[:, sp_u] * sp_w.unsqueeze(0)
                proj.scatter_add_(1, sp_v.unsqueeze(0).expand(proj.size(0), -1), sp_mass)
            q_land[e_m_idx] = proj

        # c) Overshooting extensions `E(r_n)` (`logsumexp` + conditional `softmax` projection)
        if n_over > 0:
            o_act = global_to_act[over_flat_nodes]
            in_o = (o_act >= start) & (o_act < end)
            if in_o.any():
                o_idx = torch.nonzero(in_o, as_tuple=False).squeeze(-1)
                loc_o = o_act[o_idx] - start
                gids = over_gids[o_idx]
                k_o = int(o_idx.numel())

                u_st = g_u_off[gids]
                u_ln = g_u_off[gids + 1] - u_st
                o_ids = torch.arange(k_o, device=device)
                o_of_u = torch.repeat_interleave(o_ids, u_ln)
                u_base = u_ln.cumsum(0) - u_ln
                u_pos = u_st[o_of_u] + (torch.arange(int(u_ln.sum().item()), device=device) - u_base[o_of_u])
                tids_u = g_u_tids[u_pos]

                lp_u = log_p[loc_o[o_of_u], tids_u]
                seg_max = torch.full((k_o,), float("-inf"), dtype=torch.float32, device=device)
                seg_max.scatter_reduce_(0, o_of_u, lp_u, reduce="amax", include_self=True)
                shifted = (lp_u - seg_max[o_of_u]).exp()
                seg_sum = torch.zeros((k_o,), dtype=torch.float32, device=device)
                seg_sum.index_add_(0, o_of_u, shifted)
                over_lse[o_idx] = seg_max + seg_sum.clamp(min=1e-30).log()
                p_u_cond = shifted / seg_sum[o_of_u].clamp(min=1e-30)

                # Project `p_u_cond` via `g_p_*` onto `V_S`
                p_st = g_p_off[gids]
                p_ln = g_p_off[gids + 1] - p_st
                o_of_p = torch.repeat_interleave(o_ids, p_ln)
                p_base = p_ln.cumsum(0) - p_ln
                p_pos = p_st[o_of_p] + (torch.arange(int(p_ln.sum().item()), device=device) - p_base[o_of_p])
                u_global_in_batch = u_base[o_of_p] + g_p_uloc[p_pos]
                mass_p = p_u_cond[u_global_in_batch] * g_p_w[p_pos]
                v_p = g_p_v[p_pos]

                flat_slot = o_of_p * v_s + v_p
                proj_o = torch.zeros((k_o * v_s,), dtype=torch.float32, device=device)
                proj_o.index_add_(0, flat_slot, mass_p)
                q_over[o_idx] = proj_o.view(k_o, v_s)

        del z, log_p

    # Step 2: Vectorized root-to-node cumulative log-likelihood `ell(n)` via `[B, L_T, L_T] @ [B, L_T, 1]`
    step_lp_b = step_lp_all.view(bsz, l_t)
    nonroot_b = (tree_parents >= 0).unsqueeze(1)  # [B, 1, L_T]
    anc_nonroot = (anc_allow & nonroot_b).float()
    ell_flat = torch.bmm(anc_nonroot, step_lp_b.unsqueeze(-1)).squeeze(-1).reshape(-1)

    # Step 3: Full log-evidence convex combination `alpha_i = softmax(tilde_ell_i)` (`Section 5.2(2)`)
    ell_land = ell_flat[exact_flat_nodes]  # [M_steps]
    if n_over == 0:
        return q_land

    tilde_over = ell_flat[over_flat_nodes] + over_lse  # [N_over]
    max_ev = ell_land.clone()
    max_ev.scatter_reduce_(0, over_step_idx, tilde_over, reduce="amax", include_self=True)

    w_land = (ell_land - max_ev).exp()
    w_over = (tilde_over - max_ev[over_step_idx]).exp()
    den = w_land.clone()
    den.index_add_(0, over_step_idx, w_over)

    alpha_land = (w_land / den).unsqueeze(-1)
    alpha_over = (w_over / den[over_step_idx]).unsqueeze(-1)

    p_target = alpha_land * q_land
    p_target.index_add_(0, over_step_idx, alpha_over * q_over)
    return p_target


def collate_tree_batch(items: list[dict[str, np.ndarray]]) -> dict[str, torch.Tensor]:
    """Collate fixed-shape packed arrays and ragged `over_pairs [N_ov_i, 3]` without truncation."""
    fixed_keys = ("s_x", "s_y", "t_toks", "t_parents", "t_depths", "t_anc", "exact_n")
    out = {k: torch.from_numpy(np.stack([it[k] for it in items], axis=0)) for k in fixed_keys}
    ov_chunks: list[np.ndarray] = []
    for b_idx, it in enumerate(items):
        ov = it["over_pairs"]
        if ov.shape[0] > 0:
            b_col = np.full((ov.shape[0], 1), b_idx, dtype=np.int64)
            ov_chunks.append(np.concatenate([b_col, ov], axis=1))
    if ov_chunks:
        out["over_quads"] = torch.from_numpy(np.concatenate(ov_chunks, axis=0))
    else:
        out["over_quads"] = torch.empty((0, 4), dtype=torch.long)
    return out


def emit_tree_pack(
    segs: list[dict],
    *,
    s_pad: int,
    t_pad: int,
    l_s: int,
    l_t: int,
) -> dict[str, np.ndarray]:
    """Pack a list of tree-aligned segments into one fixed-shape `[l_s]` / `[l_t]` block."""
    s_x = np.full(l_s, s_pad, dtype=np.int64)
    s_y = np.full(l_s, -100, dtype=np.int64)
    t_toks = np.full(l_t, t_pad, dtype=np.int64)
    t_parents = np.full(l_t, -2, dtype=np.int64)  # -2 = PAD, -1 = Tree Root!
    t_depths = np.zeros(l_t, dtype=np.int64)
    t_anc = np.eye(l_t, dtype=np.bool_)
    exact_n = np.full(l_s, -1, dtype=np.int64)
    over_pairs: list[tuple[int, int, int]] = []  # (s_pos, t_pos, gid)

    s_off = t_off = 0
    for seg in segs:
        ns = len(seg["s_in"])
        nt = len(seg["tree_toks"])
        s_x[s_off : s_off + ns] = seg["s_in"]
        s_y[s_off : s_off + ns] = seg["s_tgt"]

        t_toks[t_off : t_off + nt] = seg["tree_toks"]
        t_depths[t_off : t_off + nt] = seg["tree_depths"]
        for k_loc, p_loc in enumerate(seg["tree_parents"]):
            q = t_off + k_loc
            if p_loc < 0:
                t_parents[q] = -1
            else:
                pg = t_off + p_loc
                t_parents[q] = pg
                t_anc[q, t_off : q] = t_anc[pg, t_off : q]
            t_anc[q, q] = True

        for i_loc, en in enumerate(seg["exact_node"]):
            if en >= 0:
                s_pos = s_off + i_loc
                exact_n[s_pos] = t_off + en
                for on_loc, gid in seg["over_nodes"][i_loc]:
                    over_pairs.append((s_pos, t_off + on_loc, gid))

        s_off += ns
        t_off += nt

    assert s_off <= l_s and t_off <= l_t
    if over_pairs:
        over_arr = np.asarray(over_pairs, dtype=np.int64)
    else:
        over_arr = np.empty((0, 3), dtype=np.int64)

    return {
        "s_x": s_x,
        "s_y": s_y,
        "t_toks": t_toks,
        "t_parents": t_parents,
        "t_depths": t_depths,
        "t_anc": t_anc,
        "exact_n": exact_n,
        "over_pairs": over_arr,
    }


def parse_rs_clauses(path: Path, max_chars: int) -> list[tuple[str, bool]]:
    """Expand an `RS`/`US`-delimited corpus file into `(clause_text, has_eos)` pairs."""
    clauses: list[tuple[str, bool]] = []
    with open(path, "r", encoding="utf-8") as f:
        recs = [r for r in f.read().split(RS) if r]
    for rec in recs:
        if US in rec:
            fl, txt = rec.split(US, 1)
            has_eos = fl == "1"
        else:
            txt, has_eos = rec, True
        clauses.extend(split_text_clauses(txt, has_eos, max_chars=max_chars))
    return clauses


def build_val_s2_batches(
    val_docs_path: Path,
    aligner: TreeCrossingAligner,
    *,
    max_clauses: int,
    seq_len: int,
    tree_len: int,
    batch_size: int,
) -> tuple[list[dict[str, torch.Tensor]], int, int]:
    """Deterministically sample `val_docs.txt` clauses at uniform stride and pack in one finite pass."""
    all_clauses = parse_rs_clauses(val_docs_path, max_chars=seq_len - 24)
    assert all_clauses, f"No validation clauses found in {val_docs_path}"
    n_sel = min(len(all_clauses), max_clauses) if max_clauses > 0 else len(all_clauses)
    sel_idx = (
        np.linspace(0, len(all_clauses) - 1, num=n_sel, dtype=np.int64)
        if n_sel < len(all_clauses)
        else np.arange(len(all_clauses), dtype=np.int64)
    )

    packed_blocks: list[dict[str, np.ndarray]] = []
    open_bins: list[list] = []
    aligned_clauses = 0

    for idx in sel_idx:
        c_txt, c_eos = all_clauses[int(idx)]
        al = aligner.align_tree_segment(c_txt, c_eos, max_student_len=seq_len, max_tree_nodes=tree_len)
        if al is None:
            continue
        aligned_clauses += 1
        ns, nt = len(al["s_in"]), len(al["tree_toks"])

        best_idx = -1
        best_rem_s = seq_len + 1
        for b_idx, (us, ut, _) in enumerate(open_bins):
            if us + ns <= seq_len and ut + nt <= tree_len:
                rem_s = seq_len - (us + ns)
                if rem_s < best_rem_s:
                    best_rem_s = rem_s
                    best_idx = b_idx

        if best_idx >= 0:
            b_entry = open_bins[best_idx]
            b_entry[0] += ns
            b_entry[1] += nt
            b_entry[2].append(al)
            if (seq_len - b_entry[0] < 6) or (tree_len - b_entry[1] < 10):
                open_bins.pop(best_idx)
                packed_blocks.append(
                    emit_tree_pack(b_entry[2], s_pad=aligner.s_pad, t_pad=aligner.t_pad, l_s=seq_len, l_t=tree_len)
                )
        else:
            open_bins.append([ns, nt, [al]])

    for _, _, segs in open_bins:
        packed_blocks.append(
            emit_tree_pack(segs, s_pad=aligner.s_pad, t_pad=aligner.t_pad, l_s=seq_len, l_t=tree_len)
        )

    assert packed_blocks, f"No valid tree-aligned validation blocks built from {val_docs_path}"
    val_bs = max(1, min(batch_size, 16))
    batches = [
        collate_tree_batch(packed_blocks[start : start + val_bs])
        for start in range(0, len(packed_blocks), val_bs)
    ]
    return batches, aligned_clauses, len(packed_blocks)


class TreeAlignedPackedDataset(IterableDataset):
    """Streams corpus documents, aligns per-segment Teacher Prefix Tries, and Best-Fit packs `[L_S]` / `[L_T]`."""

    def __init__(
        self,
        bucket_paths: list[Path],
        teacher_name: str,
        tok_model_path: Path,
        teacher_vocab_size: int,
        corpus_char_counts: dict[str, int],
        seq_len: int = 256,
        tree_len: int = 384,
        max_open_bins: int = 32,
        seed: int = 1337,
    ) -> None:
        super().__init__()
        self.bucket_paths = list(bucket_paths)
        self.teacher_name = teacher_name
        self.tok_model_path = str(tok_model_path)
        self.teacher_vocab_size = teacher_vocab_size
        self.corpus_char_counts = corpus_char_counts
        self.seq_len = seq_len
        self.tree_len = tree_len
        self.max_open_bins = max_open_bins
        self.seed = seed

    def __iter__(self) -> Iterator[dict[str, np.ndarray]]:
        wi = torch.utils.data.get_worker_info()
        wid = wi.id if wi is not None else 0
        nw = wi.num_workers if wi is not None else 1

        sp = spm.SentencePieceProcessor(model_file=self.tok_model_path)
        try:
            teacher_tok = AutoTokenizer.from_pretrained(self.teacher_name, use_fast=True, local_files_only=True)
        except OSError:
            teacher_tok = AutoTokenizer.from_pretrained(self.teacher_name, use_fast=True)
        aligner = TreeCrossingAligner(
            teacher_tok, sp, self.teacher_vocab_size, corpus_char_counts=self.corpus_char_counts
        )

        rng = random.Random(self.seed + wid * 7919)
        my_buckets = self.bucket_paths[wid::nw] or self.bucket_paths
        L_S, L_T = self.seq_len, self.tree_len

        # Open bins `[used_s, used_t, seg_list]` for Best-Fit multi-bin packing (>95% token utilization)
        open_bins: list[list] = []

        while True:
            order = list(my_buckets)
            rng.shuffle(order)
            for bp in order:
                with open(bp, "r", encoding="utf-8") as f:
                    recs = [r for r in f.read().split(RS) if r]
                rng.shuffle(recs)
                for rec in recs:
                    if US in rec:
                        fl, txt = rec.split(US, 1)
                        has_eos = fl == "1"
                    else:
                        txt, has_eos = rec, True
                    for c_txt, c_eos in split_text_clauses(txt, has_eos, max_chars=L_S - 24):
                        al = aligner.align_tree_segment(
                            c_txt, c_eos, max_student_len=L_S, max_tree_nodes=L_T
                        )
                        if al is None:
                            continue
                        ns, nt = len(al["s_in"]), len(al["tree_toks"])

                        best_idx = -1
                        best_rem_s = L_S + 1
                        for b_idx, (us, ut, _) in enumerate(open_bins):
                            if us + ns <= L_S and ut + nt <= L_T:
                                rem_s = L_S - (us + ns)
                                if rem_s < best_rem_s:
                                    best_rem_s = rem_s
                                    best_idx = b_idx

                        if best_idx >= 0:
                            b_entry = open_bins[best_idx]
                            b_entry[0] += ns
                            b_entry[1] += nt
                            b_entry[2].append(al)
                            if (L_S - b_entry[0] < 6) or (L_T - b_entry[1] < 10):
                                open_bins.pop(best_idx)
                                yield emit_tree_pack(
                                    b_entry[2], s_pad=aligner.s_pad, t_pad=aligner.t_pad, l_s=L_S, l_t=L_T
                                )
                        else:
                            if len(open_bins) >= self.max_open_bins:
                                fullest_idx = max(
                                    range(len(open_bins)),
                                    key=lambda idx: (open_bins[idx][0] / L_S, open_bins[idx][1] / L_T),
                                )
                                full_bin = open_bins.pop(fullest_idx)
                                yield emit_tree_pack(
                                    full_bin[2], s_pad=aligner.s_pad, t_pad=aligner.t_pad, l_s=L_S, l_t=L_T
                                )
                            open_bins.append([ns, nt, [al]])


@torch.no_grad()
def run_self_test(
    aligner: TreeCrossingAligner,
    teacher: torch.nn.Module,
    tables: dict[str, torch.Tensor],
    sp: spm.SentencePieceProcessor,
    device: torch.device,
) -> None:
    print("=== RUNNING STAGE 2 4D TREE-MASKED CROSSING-COVER SELF-TEST ===", flush=True)
    v_s = aligner.student_vocab_size

    def eval_segment(text: str, has_eos: bool = True) -> tuple[dict, torch.Tensor]:
        seg = aligner.align_tree_segment(text, has_eos=has_eos, max_student_len=256, max_tree_nodes=512)
        assert seg is not None, f"Failed to align segment: {text!r}"
        nt = len(seg["tree_toks"])
        t_toks = torch.tensor([seg["tree_toks"]], dtype=torch.long, device=device)
        t_par = torch.tensor([seg["tree_parents"]], dtype=torch.long, device=device)
        t_dep = torch.tensor([seg["tree_depths"]], dtype=torch.long, device=device)
        anc = np.eye(nt, dtype=np.bool_)
        for q, p in enumerate(seg["tree_parents"]):
            if p >= 0:
                anc[q, :q] = anc[p, :q]
            anc[q, q] = True
        anc_t = torch.from_numpy(anc).unsqueeze(0).to(device)
        mask4d = build_tree_mask_from_ancestors(anc_t, dtype=torch.bfloat16)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            th = teacher.model(input_ids=t_toks, attention_mask=mask4d, position_ids=t_dep).last_hidden_state

        act_steps = [i for i, en in enumerate(seg["exact_node"]) if en >= 0]
        ex_nodes = torch.tensor([seg["exact_node"][i] for i in act_steps], dtype=torch.long, device=device)
        ov_s, ov_n, ov_g = [], [], []
        for m_idx, i in enumerate(act_steps):
            for on, gid in seg["over_nodes"][i]:
                ov_s.append(m_idx)
                ov_n.append(on)
                ov_g.append(gid)
        p_tgt = compute_tree_crossing_target_probs(
            teacher_hidden=th,
            teacher_lm_head=teacher.lm_head,
            tree_toks=t_toks,
            tree_parents=t_par,
            anc_allow=anc_t,
            exact_flat_nodes=ex_nodes,
            over_step_idx=torch.tensor(ov_s, dtype=torch.long, device=device),
            over_flat_nodes=torch.tensor(ov_n, dtype=torch.long, device=device),
            over_gids=torch.tensor(ov_g, dtype=torch.long, device=device),
            tables=tables,
            v_s=v_s,
        )
        assert not torch.isnan(p_tgt).any().item(), f"NaN in P_T->S on {text!r}"
        err = (p_tgt.sum(dim=-1) - 1.0).abs().max().item()
        assert err < 2e-4, f"Probability conservation violated on {text!r}: err={err}"
        return seg, p_tgt

    # 1. Verify BPE-collapse recovery on `[我们] -> 的` and 2-step `[打电] -> 话`
    _, p_wm = eval_segment("在日常工作中，我们是同事")
    sid_de = sp.encode("的", out_type=int)[0]
    # Prefix "在日常工作中，我们" is step index 9 (`<bos>` + 9 chars)
    p_de = float(p_wm[9, sid_de].item())
    assert p_de > 0.02, f"Expected healed P('的'|'...我们') > 0.02, got {p_de}"

    _, p_dd = eval_segment("他正在房间里打电扇")
    sid_hua = sp.encode("话", out_type=int)[0]
    p_hua = float(p_dd[8, sid_hua].item())
    assert p_hua > 0.70, f"Expected 2-step healed P('话'|'...打电') > 0.70, got {p_hua}"

    # 2. Verify partial-UTF-8 `'〇'` recovery on `"公元二〇二五年"` (no leak into `<0xE3>`)
    _, p_ling = eval_segment("公元二〇二五年")
    sid_ling = sp.encode("〇", out_type=int)[0]
    val_ling = float(p_ling[3, sid_ling].item())
    assert val_ling > 1e-4, f"Expected non-zero healed P('〇'|'公元二') > 1e-4, got {val_ling}"

    # 3. Verify AddedToken exclusion (`151657..151668` never pollute `<th` overshoots),
    #    NFC byte-mismatch guard (`"豈有此理"` U+F900 rejected), and adversarial code/Emoji safety
    if aligner.teacher_vocab_size == 151936:
        assert int(aligner.valid_teacher_np.sum()) == 151644
        assert int(aligner.g_u_tids_np.max()) < 151643, "AddedToken leaked into overshoot extension table!"
    assert aligner.align_tree_segment("\uf900有此理", has_eos=True) is None, (
        "Expected un-normalized NFC byte-swapping CJK compat char U+F900 to be rejected by byte check!"
    )
    for adv in [
        "<table><tr><th>标题</th></tr></table>",
        "组织峰会”)，则被赋予了重要意义",
        "def fib(n):\n    if n <= 1:\n        returnq~W`e!R@t#Y$",
        "InvalidOperationException multiprocessing implementation 🚀😂",
    ]:
        seg, p_adv = eval_segment(adv)
        print(f"  [OK] {adv[:36]!r}... | tree_nodes={len(seg['tree_toks'])}, sum_err={(p_adv.sum(-1)-1).abs().max().item():.2e}")

    print(
        f"  [Healed Checks OK] P('的'|'...我们')={p_de:.4f}, "
        f"P('话'|'...打电')={p_hua:.4f}, P('〇'|'公元二')={val_ling:.5f}"
    )
    print("=== STAGE 2 SELF-TEST PASSED 100% ===", flush=True)


def sync_dir_copy(src: Path, dst: Path | None) -> None:
    if dst is None:
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        shutil.rmtree(dst)
    shutil.copytree(src, dst)


def forward_s2_batch(
    batch: dict[str, torch.Tensor],
    *,
    teacher: torch.nn.Module,
    student: torch.nn.Module,
    tables: dict[str, torch.Tensor],
    syl_helper: SyllableBucketLoss,
    vocab_size: int,
    bos_id: int,
    pad_id: int,
    teacher_chunk_size: int,
    kd_weight: float,
    syl_kl_weight: float,
    ce_weight: float,
    device: torch.device,
) -> tuple[torch.Tensor, float, float, float, int, int]:
    """Single orthogonal Stage-2 batch forward shared by training and held-out validation."""
    s_x = batch["s_x"].to(device, non_blocking=True)
    s_y = batch["s_y"].to(device, non_blocking=True)
    t_toks = batch["t_toks"].to(device, non_blocking=True)
    t_par = batch["t_parents"].to(device, non_blocking=True)
    t_dep = batch["t_depths"].to(device, non_blocking=True)
    t_anc = batch["t_anc"].to(device, non_blocking=True)
    exact_n = batch["exact_n"].to(device, non_blocking=True)
    over_quads = batch["over_quads"].to(device, non_blocking=True)

    bsz, l_s = s_x.shape
    l_t = t_toks.size(1)

    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        t_mask4d = build_tree_mask_from_ancestors(t_anc, dtype=torch.bfloat16)
        t_hidden = teacher.model(
            input_ids=t_toks, attention_mask=t_mask4d, position_ids=t_dep
        ).last_hidden_state

    # Flatten active KD positions & build compact step indices (zero silent truncation)
    t_off = (torch.arange(bsz, device=device) * l_t).unsqueeze(1)
    ex_global = torch.where(exact_n >= 0, exact_n + t_off, torch.full_like(exact_n, -1)).reshape(-1)
    kd_mask = ex_global >= 0
    kd_s_pos = torch.nonzero(kd_mask, as_tuple=False).squeeze(-1)
    n_kd = int(kd_s_pos.numel())
    assert n_kd > 0, "Expected at least one active UTF-8 boundary KD step per packed batch!"
    s_to_m = torch.full((bsz * l_s,), -1, dtype=torch.long, device=device)
    s_to_m[kd_s_pos] = torch.arange(n_kd, device=device)

    if over_quads.size(0) > 0:
        b_idx_ov = over_quads[:, 0]
        ov_s_global = over_quads[:, 1] + b_idx_ov * l_s
        ov_m = s_to_m[ov_s_global]
        assert bool((ov_m >= 0).all().item()), "Overshoot edge points to inactive student step!"
        ov_t_global = over_quads[:, 2] + b_idx_ov * l_t
        ov_gid = over_quads[:, 3]
    else:
        ov_m = kd_s_pos.new_empty((0,))
        ov_t_global = kd_s_pos.new_empty((0,))
        ov_gid = kd_s_pos.new_empty((0,))

    with torch.no_grad():
        p_target = compute_tree_crossing_target_probs(
            teacher_hidden=t_hidden,
            teacher_lm_head=teacher.lm_head,
            tree_toks=t_toks,
            tree_parents=t_par,
            anc_allow=t_anc,
            exact_flat_nodes=ex_global[kd_s_pos],
            over_step_idx=ov_m,
            over_flat_nodes=ov_t_global,
            over_gids=ov_gid,
            tables=tables,
            v_s=vocab_size,
            node_chunk=teacher_chunk_size,
        )
        p_log_p = torch.where(
            p_target > 1e-12, p_target * p_target.clamp(min=1e-12).log(), torch.zeros_like(p_target)
        ).sum(dim=-1)

    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        s_mask4d, s_pos, _, _, _ = derive_block_mask_pos_targets(
            s_x, bos_id=bos_id, pad_id=pad_id, dtype=torch.bfloat16
        )
        s_hidden = student.model(
            input_ids=s_x, attention_mask=s_mask4d, position_ids=s_pos
        ).last_hidden_state
        s_logits = student.lm_head(s_hidden)
        s_flat = s_logits.view(-1, vocab_size)

        y_flat = s_y.view(-1)
        n_ce = int((y_flat != -100).sum().item())
        assert n_ce > 0, "Expected at least one valid CE target token per packed batch!"
        ce_loss = F.cross_entropy(s_flat.float(), y_flat, ignore_index=-100)
        s_kd_logits = s_flat[kd_s_pos]
        log_p_s = F.log_softmax(s_kd_logits.float(), dim=-1)
        kd_loss = (p_log_p - (p_target * log_p_s).sum(dim=-1)).clamp(min=0.0).mean()

        if syl_kl_weight > 0.0:
            syl_loss = syl_helper.soft_kl_loss(s_kd_logits, p_target)
        else:
            syl_loss = kd_loss.new_zeros(())

        loss = kd_weight * kd_loss + syl_kl_weight * syl_loss + ce_weight * ce_loss

    return loss, float(kd_loss.item()), float(syl_loss.item()), float(ce_loss.item()), n_kd, n_ce


@torch.no_grad()
def evaluate_val_s2_loss(
    val_batches: list[dict[str, torch.Tensor]],
    *,
    teacher: torch.nn.Module,
    student: torch.nn.Module,
    tables: dict[str, torch.Tensor],
    syl_helper: SyllableBucketLoss,
    vocab_size: int,
    bos_id: int,
    pad_id: int,
    teacher_chunk_size: int,
    kd_weight: float,
    syl_kl_weight: float,
    ce_weight: float,
    device: torch.device,
) -> dict[str, float]:
    """Evaluate exact token-weighted Stage-2 objective `L_S2` on held-out validation blocks."""
    raw = student._orig_mod if hasattr(student, "_orig_mod") else student
    was_training = student.training
    raw.eval()

    tot_kd = 0.0
    tot_syl = 0.0
    tot_ce = 0.0
    tot_n_kd = 0
    tot_n_ce = 0

    for batch in val_batches:
        _, kd_v, syl_v, ce_v, n_kd, n_ce = forward_s2_batch(
            batch,
            teacher=teacher,
            student=raw,
            tables=tables,
            syl_helper=syl_helper,
            vocab_size=vocab_size,
            bos_id=bos_id,
            pad_id=pad_id,
            teacher_chunk_size=teacher_chunk_size,
            kd_weight=kd_weight,
            syl_kl_weight=syl_kl_weight,
            ce_weight=ce_weight,
            device=device,
        )
        tot_kd += kd_v * n_kd
        tot_syl += syl_v * n_kd
        tot_ce += ce_v * n_ce
        tot_n_kd += n_kd
        tot_n_ce += n_ce

    if was_training:
        student.train()

    mean_kd = tot_kd / max(1, tot_n_kd)
    mean_syl = tot_syl / max(1, tot_n_kd)
    mean_ce = tot_ce / max(1, tot_n_ce)
    mean_s2 = kd_weight * mean_kd + syl_kl_weight * mean_syl + ce_weight * mean_ce
    return {
        "s2": mean_s2,
        "kd": mean_kd,
        "syl_kl": mean_syl,
        "ce": mean_ce,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--teacher", type=str, default="Qwen/Qwen3-8B-Base")
    ap.add_argument("--data-dir", type=Path, default=BASE_DIR / "data_v3")
    ap.add_argument("--tok-model", type=Path, default=BASE_DIR / "out" / "tokenizer_10k_char" / "tokenizer.model")
    ap.add_argument("--dict-8105", type=Path, default=DEFAULT_DICT_8105)
    ap.add_argument("--init-from", type=Path, default=None)
    ap.add_argument("--out-dir", type=Path, default=BASE_DIR / "out" / "mei-15m-kd")
    ap.add_argument("--sync-dir", type=Path, default=None)

    ap.add_argument("--n-layers", type=int, default=12)
    ap.add_argument("--hidden-size", type=int, default=256)
    ap.add_argument("--intermediate-size", type=int, default=1024)
    ap.add_argument("--num-heads", type=int, default=4)
    ap.add_argument("--num-kv-heads", type=int, default=2)

    ap.add_argument("--seq-len", type=int, default=256)
    ap.add_argument("--tree-len", type=int, default=384)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--total-tokens", type=int, default=160_000_000)
    ap.add_argument("--teacher-chunk-size", type=int, default=512)
    ap.add_argument("--num-workers", type=int, default=4)

    ap.add_argument("--max-lr", type=float, default=3.0e-4)
    ap.add_argument("--min-lr", type=float, default=2.0e-5)
    ap.add_argument("--warmup-ratio", type=float, default=0.04)
    ap.add_argument("--weight-decay", type=float, default=0.05)

    ap.add_argument("--kd-weight", type=float, default=1.0)
    ap.add_argument("--syl-kl-weight", type=float, default=0.20)
    ap.add_argument("--ce-weight", type=float, default=0.05)

    ap.add_argument("--eval-interval", type=int, default=250)
    ap.add_argument("--max-eval-blocks", type=int, default=0, help="0 = full val_blocks.bin coverage")
    ap.add_argument(
        "--val-kd-clauses",
        type=int,
        default=512,
        help="Uniform-stride held-out val_docs.txt clauses packed for exact L_S2 validation",
    )
    ap.add_argument("--log-interval", type=int, default=25)
    ap.add_argument("--self-test", action="store_true", default=False)
    ap.add_argument("--bench-steps", type=int, default=0)
    args = ap.parse_args()

    torch.manual_seed(1337)
    np.random.seed(1337)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.set_float32_matmul_precision("high")

    device = torch.device("cuda")
    sp = spm.SentencePieceProcessor(model_file=str(args.tok_model))
    vocab_size = sp.vocab_size()
    bos_id, pad_id = sp.bos_id(), sp.pad_id()

    counts_path = args.data_dir / "char_counts.json"
    char_counts: dict[str, int] = (
        json.loads(counts_path.read_text(encoding="utf-8")) if counts_path.exists() else {}
    )

    print(f"Loading teacher: {args.teacher} (BF16) ...", flush=True)
    teacher_tok = AutoTokenizer.from_pretrained(args.teacher, use_fast=True)
    teacher = load_qwen3_clean(
        AutoModelForCausalLM, args.teacher, dtype=torch.bfloat16, attn_implementation="sdpa"
    ).to(device)
    teacher.eval()
    teacher.config.use_cache = False
    for p in teacher.parameters():
        p.requires_grad_(False)
    teacher_vocab_size = int(teacher.lm_head.weight.shape[0])

    aligner = TreeCrossingAligner(teacher_tok, sp, teacher_vocab_size, corpus_char_counts=char_counts)
    tables = aligner.to_device(device)
    print(
        f"TreeCrossingAligner ready | V_T={teacher_vocab_size} (valid={int(aligner.valid_teacher_np.sum())}), "
        f"V_S={vocab_size}, ext_groups={aligner.num_ext_groups:,}",
        flush=True,
    )

    if args.self_test:
        run_self_test(aligner, teacher, tables, sp, device)
        if args.bench_steps == 0 and args.total_tokens == 0:
            return

    if args.init_from is not None:
        student = load_qwen3_clean(
            Qwen3ForCausalLM, args.init_from, dtype=torch.float32, attn_implementation="sdpa"
        ).to(device)
        student.config.use_cache = False
    else:
        student = build_qwen3_student(
            vocab_size=vocab_size,
            n_layers=args.n_layers,
            hidden_size=args.hidden_size,
            intermediate_size=args.intermediate_size,
            num_attention_heads=args.num_heads,
            num_key_value_heads=args.num_kv_heads,
        ).to(device)

    syl_helper = SyllableBucketLoss(sp, dict_8105=args.dict_8105, device=device)
    val_path = args.data_dir / "val_blocks.bin"
    n_val_blocks = val_path.stat().st_size // (2 * args.seq_len)
    val_blocks = np.memmap(val_path, dtype=np.uint16, mode="r", shape=(n_val_blocks, args.seq_len))

    buckets = sorted((args.data_dir / "train_buckets").glob("bucket_*.txt"))
    assert buckets, f"No train_buckets in {args.data_dir}"

    tokens_per_step = args.batch_size * args.grad_accum * args.seq_len
    total_steps = args.bench_steps if args.bench_steps > 0 else max(1, args.total_tokens // tokens_per_step)
    warmup_steps = max(20, int(total_steps * args.warmup_ratio)) if total_steps > 40 else max(1, total_steps // 4)

    decay_params = [p for p in student.parameters() if p.requires_grad and p.ndim >= 2]
    nodecay_params = [p for p in student.parameters() if p.requires_grad and p.ndim < 2]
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

    ds = TreeAlignedPackedDataset(
        bucket_paths=buckets,
        teacher_name=args.teacher,
        tok_model_path=args.tok_model,
        teacher_vocab_size=teacher_vocab_size,
        corpus_char_counts=char_counts,
        seq_len=args.seq_len,
        tree_len=args.tree_len,
        seed=1337,
    )
    loader = DataLoader(
        ds,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        collate_fn=collate_tree_batch,
        pin_memory=True,
        prefetch_factor=4 if args.num_workers > 0 else None,
        multiprocessing_context="spawn" if args.num_workers > 0 else None,
    )
    data_iter = iter(loader)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    if args.sync_dir is not None:
        args.sync_dir.mkdir(parents=True, exist_ok=True)
    log_file = args.out_dir / "train_log.jsonl"

    val_s2_batches: list[dict[str, torch.Tensor]] = []
    val_docs_path = args.data_dir / "val_docs.txt"
    if args.bench_steps == 0:
        assert args.val_kd_clauses > 0, "--val-kd-clauses must be > 0"
        assert val_docs_path.is_file(), f"Missing required validation corpus: {val_docs_path}"
        val_s2_batches, n_val_clauses, n_val_kd_blocks = build_val_s2_batches(
            val_docs_path,
            aligner,
            max_clauses=args.val_kd_clauses,
            seq_len=args.seq_len,
            tree_len=args.tree_len,
            batch_size=args.batch_size,
        )
        print(
            f"Prepared {n_val_clauses} uniform-stride validation clauses -> "
            f"{n_val_kd_blocks} blocks ({len(val_s2_batches)} batches) from {val_docs_path.name}",
            flush=True,
        )

    def get_lr(step: int) -> float:
        if step < warmup_steps:
            return args.max_lr * (step + 1) / warmup_steps
        prog = min(1.0, (step - warmup_steps) / max(1, total_steps - warmup_steps))
        return args.min_lr + 0.5 * (args.max_lr - args.min_lr) * (1.0 + math.cos(math.pi * prog))

    # Select `best_hf` strictly among distilled checkpoints (`step >= 1`) using held-out `L_S2`.
    best_val_s2 = float("inf")
    if args.bench_steps == 0:
        val0 = evaluate_val_loss(
            student,
            val_blocks,
            batch_size=64,
            max_eval_blocks=args.max_eval_blocks,
            device=device,
            bos_id=bos_id,
            pad_id=pad_id,
        )
        s2_0 = evaluate_val_s2_loss(
            val_s2_batches,
            teacher=teacher,
            student=student,
            tables=tables,
            syl_helper=syl_helper,
            vocab_size=vocab_size,
            bos_id=bos_id,
            pad_id=pad_id,
            teacher_chunk_size=args.teacher_chunk_size,
            kd_weight=args.kd_weight,
            syl_kl_weight=args.syl_kl_weight,
            ce_weight=args.ce_weight,
            device=device,
        )
        p0 = run_ime_probe(student, sp, device)
        print(
            f"  [EVAL step=0 (init)] val_s2={s2_0['s2']:.4f} (kd={s2_0['kd']:.4f} syl={s2_0['syl_kl']:.4f}) | "
            f"val_ce={val0:.4f} (ppl={math.exp(min(20.0,val0)):.2f}) | "
            f"IME: SC={p0['sc_ok']}/{p0['sc_tot']} Homo={p0['homo_ok']}/{p0['homo_tot']} "
            f"Eval4={p0['eval4_ok']}/{p0['eval4_tot']} Short={p0['short_ok']}/{p0['short_tot']}",
            flush=True,
        )
        with open(log_file, "a", encoding="utf-8") as lf:
            lf.write(
                json.dumps({
                    "eval_step": 0,
                    "tokens": 0,
                    "val_s2": round(s2_0["s2"], 5),
                    "val_kd": round(s2_0["kd"], 5),
                    "val_syl_kl": round(s2_0["syl_kl"], 5),
                    "val_loss": round(val0, 5),
                    "val_ppl": round(math.exp(min(20.0, val0)), 3),
                    "probe": p0,
                    "elapsed_sec": 0.0,
                })
                + "\n"
            )

    t_start = time.time()
    t_log = time.time()
    acc = {"kd": 0.0, "syl": 0.0, "ce": 0.0}
    log_steps = 0
    student.train()

    for step in range(1, total_steps + 1):
        lr = get_lr(step - 1)
        for pg in optimizer.param_groups:
            pg["lr"] = lr

        optimizer.zero_grad(set_to_none=True)
        st = {"kd": 0.0, "syl": 0.0, "ce": 0.0}

        for _ in range(args.grad_accum):
            batch = next(data_iter)
            loss, kd_v, syl_v, ce_v, _, _ = forward_s2_batch(
                batch,
                teacher=teacher,
                student=student,
                tables=tables,
                syl_helper=syl_helper,
                vocab_size=vocab_size,
                bos_id=bos_id,
                pad_id=pad_id,
                teacher_chunk_size=args.teacher_chunk_size,
                kd_weight=args.kd_weight,
                syl_kl_weight=args.syl_kl_weight,
                ce_weight=args.ce_weight,
                device=device,
            )
            scaled = loss / args.grad_accum
            scaled.backward()
            st["kd"] += kd_v / args.grad_accum
            st["syl"] += syl_v / args.grad_accum
            st["ce"] += ce_v / args.grad_accum

        grad_norm = float(torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0).item())
        optimizer.step()

        for k in acc:
            acc[k] += st[k]
        log_steps += 1

        if args.bench_steps > 0 and step == total_steps:
            torch.cuda.synchronize()
            elapsed = time.time() - t_start
            tok_s = (total_steps * tokens_per_step) / elapsed
            vram_peak = torch.cuda.max_memory_allocated() / (1024 * 1024)
            print(
                f"KD_BENCH_DONE steps={total_steps} elapsed={elapsed:.2f}s tok/s={tok_s:,.0f} "
                f"peak_vram={vram_peak:.0f}MB kd={st['kd']:.4f} syl={st['syl']:.4f} ce={st['ce']:.4f}"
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
                f"step {step:5d}/{total_steps} | tok={seen_m:5.1f}M | kd={acc['kd']/log_steps:.4f} "
                f"syl={acc['syl']/log_steps:.4f} ce={acc['ce']/log_steps:.4f} | "
                f"gnorm={grad_norm:.2f} | lr={lr:.2e} | {tok_s/1e3:5.1f}k tok/s | ETA {eta_min:5.1f}m",
                flush=True,
            )
            with open(log_file, "a", encoding="utf-8") as lf:
                lf.write(json.dumps({
                    "step": step,
                    "tokens": step * tokens_per_step,
                    "kd": round(acc["kd"] / log_steps, 5),
                    "syl_kl": round(acc["syl"] / log_steps, 5),
                    "ce": round(acc["ce"] / log_steps, 5),
                    "grad_norm": round(grad_norm, 4),
                    "lr": lr,
                    "tok_per_sec": round(tok_s, 1),
                    "elapsed_sec": round(now - t_start, 1),
                }) + "\n")
            for k in acc:
                acc[k] = 0.0
            log_steps = 0
            t_log = now

        if args.bench_steps == 0 and (step % args.eval_interval == 0 or step == total_steps):
            val_loss = evaluate_val_loss(
                student,
                val_blocks,
                batch_size=64,
                max_eval_blocks=args.max_eval_blocks,
                device=device,
                bos_id=bos_id,
                pad_id=pad_id,
            )
            s2_ev = evaluate_val_s2_loss(
                val_s2_batches,
                teacher=teacher,
                student=student,
                tables=tables,
                syl_helper=syl_helper,
                vocab_size=vocab_size,
                bos_id=bos_id,
                pad_id=pad_id,
                teacher_chunk_size=args.teacher_chunk_size,
                kd_weight=args.kd_weight,
                syl_kl_weight=args.syl_kl_weight,
                ce_weight=args.ce_weight,
                device=device,
            )
            ppl = math.exp(min(20.0, val_loss))
            probe = run_ime_probe(student, sp, device)
            print(
                f"  [EVAL step={step}] val_s2={s2_ev['s2']:.4f} (kd={s2_ev['kd']:.4f} syl={s2_ev['syl_kl']:.4f}) | "
                f"val_ce={val_loss:.4f} (ppl={ppl:.2f}) | "
                f"IME: SC={probe['sc_ok']}/{probe['sc_tot']} Homo={probe['homo_ok']}/{probe['homo_tot']} "
                f"Eval4={probe['eval4_ok']}/{probe['eval4_tot']} Short={probe['short_ok']}/{probe['short_tot']}",
                flush=True,
            )
            with open(log_file, "a", encoding="utf-8") as lf:
                lf.write(
                    json.dumps({
                        "eval_step": step,
                        "tokens": step * tokens_per_step,
                        "val_s2": round(s2_ev["s2"], 5),
                        "val_kd": round(s2_ev["kd"], 5),
                        "val_syl_kl": round(s2_ev["syl_kl"], 5),
                        "val_loss": round(val_loss, 5),
                        "val_ppl": round(ppl, 3),
                        "probe": probe,
                        "elapsed_sec": round(time.time() - t_start, 1),
                    })
                    + "\n"
                )

            if s2_ev["s2"] < best_val_s2:
                best_val_s2 = s2_ev["s2"]
                save_hf_checkpoint(student, args.out_dir / "best_hf", args.tok_model)
                if args.sync_dir is not None:
                    sync_dir_copy(args.out_dir / "best_hf", args.sync_dir / "best_hf")
            save_hf_checkpoint(student, args.out_dir / "latest_hf", args.tok_model)
            if args.sync_dir is not None:
                sync_dir_copy(args.out_dir / "latest_hf", args.sync_dir / "latest_hf")
                shutil.copy(log_file, args.sync_dir / "train_log.jsonl")
            t_log = time.time()

    print(
        f"STAGE2 KD COMPLETE in {(time.time()-t_start)/60:.1f} min | best_val_s2={best_val_s2:.4f}",
        flush=True,
    )


if __name__ == "__main__":
    main()
