#!/usr/bin/env python3
"""Stage 2 Exact Cross-Tokenizer Frontier Knowledge Distillation for Mei-Qwen3.

Distills any ByteLevel-BPE frontier teacher (e.g., `Qwen/Qwen3-8B-Base`, `Qwen3-4B-Base`,
or `Qwen3-0.6B-Base` for local smoke testing) into our pure single-char Chinese +
English/code `Mei-Qwen3-10M` student with ZERO BPE boundary collapse:

  1. Case A — Exact Prefix-Marginalized Full-Vocab KD (boundary-aligned positions, ~65–70%):
     - Computes exact T=1 teacher probabilities over all 151,936 teacher tokens in chunks
       (peak extra VRAM < 500 MB) and exact-marginalizes via `scatter_add_` into all
       V_S student tokens:
           P_T^first(v | H) = sum_{u : first_student(u) == v} P_T(u | H)
     - Applies temperature T strictly AFTER marginalization (zero BPE fan-out distortion),
       keeping zero-mass tokens strictly at 0.
  2. Case B — Exact Bayesian Intra-Token Conditional KD (inside multi-char BPE tokens, ~30–35%):
     - When teacher merges "任务" into one token and student is at "任" predicting "务",
       gathers ALL teacher tokens strictly extending "任" ("任务", "人物", "任何", "任意", ...)
       from the SAME teacher forward pass, collapses them by next student token, and computes
       exact conditional KL strictly over those competing continuations (zero suppression of
       non-BPE continuations, 100% vectorized ragged GPU ops).
  3. Global Hard CE + Homophone-Focused CE (`8105.dict.yaml`) + optional training-only `t+2` MTP.
  4. Strict 4D Document-Boundary Causal Mask + per-doc RoPE `position_ids` on BOTH teacher & student.

Run `--self-test` first to verify probability conservation, byte-alignment parity,
and concrete Chinese homophone Case A / Case B teacher distributions!
"""

from __future__ import annotations

import argparse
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
    HomophoneLossHelper,
    MTPHead,
    build_mask_and_pos_from_doc_id,
    build_qwen3_student,
    evaluate_val_loss,
    load_qwen3_clean,
    run_ime_probe,
    save_hf_checkpoint,
)

BASE_DIR = Path(__file__).resolve().parent
RS = "\x1e"


def gpt2_unicode_to_bytes() -> dict[str, int]:
    """Exact inverse of GPT-2 / Qwen2 / Qwen3 ByteLevel BPE byte-to-unicode table."""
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


def longest_valid_utf8_prefix(data: bytes) -> str:
    """Decode the longest valid UTF-8 prefix of `data` (empty string if byte 0 is incomplete)."""
    for cut in range(len(data), 0, -1):
        try:
            return data[:cut].decode("utf-8")
        except UnicodeDecodeError:
            if len(data) - cut >= 4:
                break
    return ""


class CrossTokenizerAligner:
    """Static cross-tokenizer mapping between ByteLevel-BPE teacher and char-level SPM student."""

    def __init__(
        self,
        teacher_tok,
        sp: spm.SentencePieceProcessor,
        teacher_vocab_size: int,
    ) -> None:
        self.teacher_tok = teacher_tok
        self.sp = sp
        self.teacher_vocab_size = teacher_vocab_size
        self.student_vocab_size = sp.vocab_size()
        self.s_bos = sp.bos_id()
        self.s_eos = sp.eos_id()
        self.s_pad = sp.pad_id()

        # Qwen3 base models use <|endoftext|> (151643) as document boundary
        self.t_bos = teacher_tok.eos_token_id
        self.t_eos = teacher_tok.eos_token_id
        self.t_pad = teacher_tok.pad_token_id if teacher_tok.pad_token_id is not None else self.t_eos
        assert self.t_bos is not None, "Teacher tokenizer must define eos_token_id"

        u2b = gpt2_unicode_to_bytes()
        raw_vocab = teacher_tok.get_vocab()
        special_ids = set(teacher_tok.all_special_ids)

        # 1. Exact raw UTF-8 byte sequence for every teacher token ID
        self.teacher_bytes: list[bytes] = [b""] * teacher_vocab_size
        for piece, tid in raw_vocab.items():
            if tid >= teacher_vocab_size or tid in special_ids:
                continue
            try:
                self.teacher_bytes[tid] = bytes(u2b[ch] for ch in piece)
            except KeyError:
                self.teacher_bytes[tid] = piece.encode("utf-8")

        # 1b. Exact raw UTF-8 byte sequence for every student token ID (version-independent, zero proto overhead)
        self.student_bytes: list[bytes] = [b""] * self.student_vocab_size
        for sid in range(self.student_vocab_size):
            if sp.is_control(sid) or sp.is_unknown(sid):
                self.student_bytes[sid] = b""
            elif sp.is_byte(sid):
                p = sp.id_to_piece(sid)
                self.student_bytes[sid] = bytes([int(p[3:5], 16)])
            else:
                self.student_bytes[sid] = sp.id_to_piece(sid).replace("▁", " ").encode("utf-8")

        # 2. Exact Case A table: first_student_id[u] in [0, V_S)
        first_sid = np.full(teacher_vocab_size, self.s_eos, dtype=np.int64)
        for tid in range(teacher_vocab_size):
            if tid in special_ids:
                first_sid[tid] = self.s_eos
                continue
            b = self.teacher_bytes[tid]
            if not b:
                first_sid[tid] = self.s_eos
                continue
            txt = longest_valid_utf8_prefix(b)
            if txt:
                ids = sp.encode(txt, out_type=int)
                if ids:
                    first_sid[tid] = ids[0]
                    continue
            # Fallback to raw byte piece <0xXX>
            bp_id = sp.piece_to_id(f"<0x{b[0]:02X}>")
            first_sid[tid] = bp_id if bp_id >= 0 else 0

        assert int(first_sid.min()) >= 0 and int(first_sid.max()) < self.student_vocab_size
        self.first_student_id_np = first_sid

        # 3. Exact Case B table: intra-token proper prefix bytes -> competing (teacher_id, next_student_id)
        prefix_pairs: dict[bytes, list[tuple[int, int]]] = defaultdict(list)
        for tid in range(teacher_vocab_size):
            b = self.teacher_bytes[tid]
            if len(b) < 2:
                continue
            try:
                txt = b.decode("utf-8")
            except UnicodeDecodeError:
                continue
            s_toks = sp.encode(txt, out_type=int)
            if len(s_toks) < 2:
                continue
            byte_off = 0
            for k in range(len(s_toks) - 1):
                byte_off += len(self.student_bytes[s_toks[k]])
                if 0 < byte_off < len(b):
                    pref = b[:byte_off]
                    prefix_pairs[pref].append((tid, s_toks[k + 1]))

        # Keep only prefixes with >= 2 distinct next student tokens (non-trivial conditional distribution)
        self.prefix_to_gid: dict[bytes, int] = {}
        grp_offsets = [0]
        grp_tids: list[int] = []
        grp_local_idx: list[int] = []
        grp_u_offsets = [0]
        grp_u_sids: list[int] = []

        gid = 1  # 0 means no Case B group
        for pref, pairs in prefix_pairs.items():
            uniq_sids = sorted({sid for _, sid in pairs})
            if len(uniq_sids) < 2:
                continue
            self.prefix_to_gid[pref] = gid
            gid += 1
            sid_to_local = {sid: idx for idx, sid in enumerate(uniq_sids)}
            for tid, sid in pairs:
                grp_tids.append(tid)
                grp_local_idx.append(sid_to_local[sid])
            grp_offsets.append(len(grp_tids))
            grp_u_sids.extend(uniq_sids)
            grp_u_offsets.append(len(grp_u_sids))

        self.num_case_b_groups = gid - 1
        # Prepend dummy group 0 so `gid` indexes directly into arrays
        self.grp_offsets_np = np.array([0] + grp_offsets, dtype=np.int64)
        self.grp_tids_np = np.array(grp_tids, dtype=np.int64)
        self.grp_local_idx_np = np.array(grp_local_idx, dtype=np.int64)
        self.grp_u_offsets_np = np.array([0] + grp_u_offsets, dtype=np.int64)
        self.grp_u_sids_np = np.array(grp_u_sids, dtype=np.int64)

    def to_device(self, device: torch.device) -> dict[str, torch.Tensor]:
        return {
            "first_student_id": torch.from_numpy(self.first_student_id_np).to(device),
            "grp_offsets": torch.from_numpy(self.grp_offsets_np).to(device),
            "grp_tids": torch.from_numpy(self.grp_tids_np).to(device),
            "grp_local_idx": torch.from_numpy(self.grp_local_idx_np).to(device),
            "grp_u_offsets": torch.from_numpy(self.grp_u_offsets_np).to(device),
            "grp_u_sids": torch.from_numpy(self.grp_u_sids_np).to(device),
        }

    def align_document(
        self, text: str
    ) -> tuple[list[int], list[int], list[int], list[int], list[int]] | None:
        """Encode `text` with both tokenizers and return exact per-step alignment.

        Returns `(s_ids, t_ids, case_a_t_pos, case_b_t_pos, case_b_gid)` where:
          - `s_ids` has length Ns (including leading BOS and trailing EOS)
          - `t_ids` has length Nt (including leading T_BOS and trailing T_EOS)
          - For each student prediction index `p in 0..Ns-2` (predicting `s_ids[p+1]`):
            * `case_a_t_pos[p] >= 0`: teacher prediction index `q` (predicting `t_ids[q+1]`)
              at the exact same byte prefix (Case A full-vocab marginalization).
            * `case_b_t_pos[p] >= 0` & `case_b_gid[p] > 0`: teacher prediction index `q`
              whose token `t_ids[q+1]` starts with prefix `gid` before `s_ids[p+1]` (Case B).
        """
        raw_bytes = text.encode("utf-8")
        if not raw_bytes:
            return None

        # Student encoding with exact UTF-8 byte spans verified bit-for-bit
        s_body = self.sp.encode(text, out_type=int)
        if not s_body:
            return None
        s_starts: list[int] = []
        s_cur = 0
        for sid in s_body:
            s_starts.append(s_cur)
            s_cur += len(self.student_bytes[sid])
        if s_cur != len(raw_bytes):
            return None

        # Teacher encoding with exact UTF-8 byte spans verified bit-for-bit
        t_body = self.teacher_tok.encode(text, add_special_tokens=False)
        if not t_body:
            return None

        t_starts: list[int] = []
        t_ends: list[int] = []
        cur = 0
        for tid in t_body:
            if tid >= self.teacher_vocab_size:
                return None
            blen = len(self.teacher_bytes[tid])
            t_starts.append(cur)
            cur += blen
            t_ends.append(cur)
        if cur != len(raw_bytes):
            # Rare special-token-in-raw-text mismatch; skip cleanly
            return None

        s_ids = [self.s_bos] + s_body + [self.s_eos]
        t_ids = [self.t_bos] + t_body + [self.t_eos]

        ns_pred = len(s_ids) - 1  # predictions at indices 0..len(s_ids)-2
        case_a_t = [-1] * ns_pred
        case_b_t = [-1] * ns_pred
        case_b_g = [0] * ns_pred

        j = 0  # index into t_body (corresponds to teacher prediction position j for t_ids[j+1])
        n_t = len(t_body)
        n_s = len(s_body)
        for i, pos in enumerate(s_starts):
            while j < n_t and t_ends[j] <= pos:
                j += 1
            if j >= n_t:
                break
            if pos == t_starts[j]:
                # Exact boundary alignment! Student pos `i` (predicting s_ids[i+1]) <-> teacher pos `j` (predicting t_ids[j+1])
                case_a_t[i] = j
            elif t_starts[j] < pos < t_ends[j]:
                pref = raw_bytes[t_starts[j] : pos]
                gid = self.prefix_to_gid.get(pref, 0)
                if gid > 0:
                    case_b_t[i] = j
                    case_b_g[i] = gid

        # Final EOS prediction: student index `n_s` (predicting s_eos) <-> teacher index `n_t` (predicting t_eos)
        case_a_t[n_s] = n_t
        return s_ids, t_ids, case_a_t, case_b_t, case_b_g


class AlignedPackedDataset(IterableDataset):
    """Streams shuffled documents from `train_buckets/*.txt`, aligns student & teacher
    tokenizers on CPU workers, and packs into fixed `[seq_len]` blocks with exact doc boundaries."""

    def __init__(
        self,
        bucket_paths: list[Path],
        teacher_name: str,
        tok_model_path: Path,
        teacher_vocab_size: int,
        teacher_bytes: list[bytes],
        student_bytes: list[bytes],
        prefix_to_gid: dict[bytes, int],
        seq_len: int = 256,
        seed: int = 42,
    ) -> None:
        super().__init__()
        self.bucket_paths = list(bucket_paths)
        self.teacher_name = teacher_name
        self.tok_model_path = str(tok_model_path)
        self.teacher_vocab_size = teacher_vocab_size
        self.teacher_bytes = teacher_bytes
        self.student_bytes = student_bytes
        self.prefix_to_gid = prefix_to_gid
        self.seq_len = seq_len
        self.seed = seed

    def _align_local(
        self,
        text: str,
        sp: spm.SentencePieceProcessor,
        teacher_tok,
        s_bos: int,
        s_eos: int,
        t_bos: int,
        t_eos: int,
    ) -> tuple[list[int], list[int], list[int], list[int], list[int]] | None:
        raw_bytes = text.encode("utf-8")
        if not raw_bytes:
            return None
        s_body = sp.encode(text, out_type=int)
        if not s_body:
            return None
        s_starts: list[int] = []
        s_cur = 0
        for sid in s_body:
            s_starts.append(s_cur)
            s_cur += len(self.student_bytes[sid])
        if s_cur != len(raw_bytes):
            return None

        t_body = teacher_tok.encode(text, add_special_tokens=False)
        if not t_body:
            return None
        t_starts: list[int] = []
        t_ends: list[int] = []
        cur = 0
        for tid in t_body:
            if tid >= self.teacher_vocab_size:
                return None
            t_starts.append(cur)
            cur += len(self.teacher_bytes[tid])
            t_ends.append(cur)
        if cur != len(raw_bytes):
            return None

        s_ids = [s_bos] + s_body + [s_eos]
        t_ids = [t_bos] + t_body + [t_eos]
        ns_pred = len(s_ids) - 1
        case_a_t = [-1] * ns_pred
        case_b_t = [-1] * ns_pred
        case_b_g = [0] * ns_pred

        j = 0
        n_t = len(t_body)
        n_s = len(s_body)
        for i, pos in enumerate(s_starts):
            while j < n_t and t_ends[j] <= pos:
                j += 1
            if j >= n_t:
                break
            if pos == t_starts[j]:
                case_a_t[i] = j
            elif t_starts[j] < pos < t_ends[j]:
                gid = self.prefix_to_gid.get(raw_bytes[t_starts[j] : pos], 0)
                if gid > 0:
                    case_b_t[i] = j
                    case_b_g[i] = gid
        case_a_t[n_s] = n_t
        return s_ids, t_ids, case_a_t, case_b_t, case_b_g

    def _split_long_doc(self, text: str, max_chars: int = 240) -> list[str]:
        if len(text) <= max_chars:
            return [text]
        chunks: list[str] = []
        start = 0
        n = len(text)
        while start < n:
            end = min(n, start + max_chars)
            if end < n:
                best = -1
                for sep in ("\n", "。", "？", "！", "?", "!", "，", ","):
                    idx = text.rfind(sep, start + max_chars // 2, end)
                    if idx > best:
                        best = idx + 1
                if best > start:
                    end = best
            seg = text[start:end].strip()
            if len(seg) >= 4:
                chunks.append(seg)
            start = end
        return chunks

    def __iter__(self) -> Iterator[dict[str, np.ndarray]]:
        worker_info = torch.utils.data.get_worker_info()
        wid = worker_info.id if worker_info is not None else 0
        n_workers = worker_info.num_workers if worker_info is not None else 1

        # Fresh local tokenizer handles per worker (immune to Rust tokenizers fork deadlock)
        sp = spm.SentencePieceProcessor(model_file=self.tok_model_path)
        teacher_tok = AutoTokenizer.from_pretrained(self.teacher_name, use_fast=True, local_files_only=True)
        s_bos, s_eos, s_pad = sp.bos_id(), sp.eos_id(), sp.pad_id()
        t_bos = t_eos = teacher_tok.eos_token_id
        t_pad = teacher_tok.pad_token_id if teacher_tok.pad_token_id is not None else t_eos

        rng = random.Random(self.seed + wid * 9973)
        my_buckets = self.bucket_paths[wid::n_workers]
        if not my_buckets:
            my_buckets = self.bucket_paths

        L = self.seq_len

        s_in_buf: list[int] = []
        s_tgt_buf: list[int] = []
        s_tgt2_buf: list[int] = []
        s_doc_buf: list[int] = []
        t_in_buf: list[int] = []
        t_doc_buf: list[int] = []
        ca_buf: list[int] = []
        cb_t_buf: list[int] = []
        cb_g_buf: list[int] = []
        doc_counter = 0

        def emit_pack() -> dict[str, np.ndarray]:
            nonlocal s_in_buf, s_tgt_buf, s_tgt2_buf, s_doc_buf, t_in_buf, t_doc_buf, ca_buf, cb_t_buf, cb_g_buf, doc_counter
            s_in = np.full(L, s_pad, dtype=np.int64)
            s_tgt = np.full(L, -100, dtype=np.int64)
            s_tgt2 = np.full(L, -100, dtype=np.int64)
            s_doc = np.zeros(L, dtype=np.int64)
            t_in = np.full(L, t_pad, dtype=np.int64)
            t_doc = np.zeros(L, dtype=np.int64)
            ca = np.full(L, -1, dtype=np.int64)
            cb_t = np.full(L, -1, dtype=np.int64)
            cb_g = np.zeros(L, dtype=np.int64)

            ns = len(s_in_buf)
            nt = len(t_in_buf)
            s_in[:ns] = s_in_buf
            s_tgt[:ns] = s_tgt_buf
            s_tgt2[:ns] = s_tgt2_buf
            s_doc[:ns] = s_doc_buf
            t_in[:nt] = t_in_buf
            t_doc[:nt] = t_doc_buf
            ca[:ns] = ca_buf
            cb_t[:ns] = cb_t_buf
            cb_g[:ns] = cb_g_buf

            s_in_buf, s_tgt_buf, s_tgt2_buf, s_doc_buf = [], [], [], []
            t_in_buf, t_doc_buf, ca_buf, cb_t_buf, cb_g_buf = [], [], [], [], []
            doc_counter = 0
            return {
                "s_in": s_in,
                "s_tgt": s_tgt,
                "s_tgt2": s_tgt2,
                "s_doc": s_doc,
                "t_in": t_in,
                "t_doc": t_doc,
                "case_a_t": ca,
                "case_b_t": cb_t,
                "case_b_g": cb_g,
            }

        while True:
            order = list(my_buckets)
            rng.shuffle(order)
            for bp in order:
                with open(bp, "r", encoding="utf-8") as f:
                    docs = [d for d in f.read().split(RS) if d]
                rng.shuffle(docs)
                for doc in docs:
                    for seg in self._split_long_doc(doc, max_chars=L - 16):
                        aligned = self._align_local(seg, sp, teacher_tok, s_bos, s_eos, t_bos, t_eos)
                        if aligned is None:
                            continue
                        s_ids, t_ids, ca_local, cb_t_local, cb_g_local = aligned
                        ns_pred = len(s_ids) - 1
                        nt_pred = len(t_ids) - 1
                        if ns_pred > L or nt_pred > L or ns_pred < 2:
                            continue

                        if len(s_in_buf) + ns_pred > L or len(t_in_buf) + nt_pred > L:
                            if len(s_in_buf) > 0:
                                yield emit_pack()

                        doc_counter += 1
                        t_offset = len(t_in_buf)
                        s_in_buf.extend(s_ids[:-1])
                        s_tgt_buf.extend(s_ids[1:])
                        s_tgt2_buf.extend(s_ids[2:] + [-100])
                        s_doc_buf.extend([doc_counter] * ns_pred)
                        t_in_buf.extend(t_ids[:-1])
                        t_doc_buf.extend([doc_counter] * nt_pred)
                        ca_buf.extend([q + t_offset if q >= 0 else -1 for q in ca_local])
                        cb_t_buf.extend([q + t_offset if q >= 0 else -1 for q in cb_t_local])
                        cb_g_buf.extend(cb_g_local)


def segmented_log_softmax(vals: torch.Tensor, seg_ids: torch.Tensor, num_segs: int) -> torch.Tensor:
    """Exact numerically stable ragged log_softmax over variable-length segments `0..num_segs-1`."""
    seg_max = torch.full((num_segs,), -1e9, dtype=vals.dtype, device=vals.device)
    seg_max.scatter_reduce_(0, seg_ids, vals, reduce="amax", include_self=True)
    shifted = vals - seg_max[seg_ids]
    seg_sum = torch.zeros((num_segs,), dtype=vals.dtype, device=vals.device)
    seg_sum.index_add_(0, seg_ids, shifted.exp())
    return shifted - seg_sum[seg_ids].clamp(min=1e-12).log()


def compute_exact_kd_losses(
    teacher_hidden: torch.Tensor,
    teacher_lm_head: torch.nn.Module,
    student_logits: torch.Tensor,
    case_a_t: torch.Tensor,
    case_b_t: torch.Tensor,
    case_b_g: torch.Tensor,
    tables: dict[str, torch.Tensor],
    kd_temp: float,
    chunk_size: int = 512,
) -> tuple[torch.Tensor, torch.Tensor, int, int]:
    """Compute exact Case A (full-vocab prefix marginalization) & Case B (intra-token conditional) KD.

    Processes teacher `lm_head` + FP32 softmax in sequence chunks so peak extra VRAM stays < 500 MB
    even for 151,936-vocab `Qwen3-8B-Base` / `14B-Base`.
    """
    device = student_logits.device
    bsz, l_s, v_s = student_logits.shape
    _, l_t, d_t = teacher_hidden.shape

    s_flat = student_logits.reshape(bsz * l_s, v_s)
    th_flat = teacher_hidden.reshape(bsz * l_t, d_t)

    # Convert per-sample teacher positions to flat [B * L_T] indices
    batch_t_offsets = (torch.arange(bsz, device=device) * l_t).unsqueeze(1)  # [B, 1]
    ca_flat = torch.where(case_a_t >= 0, case_a_t + batch_t_offsets, torch.full_like(case_a_t, -1)).reshape(-1)
    cb_flat = torch.where(case_b_t >= 0, case_b_t + batch_t_offsets, torch.full_like(case_b_t, -1)).reshape(-1)
    cbg_flat = case_b_g.reshape(-1)

    first_sid = tables["first_student_id"]  # [V_T]
    grp_offsets = tables["grp_offsets"]
    grp_tids = tables["grp_tids"]
    grp_local_idx = tables["grp_local_idx"]
    grp_u_offsets = tables["grp_u_offsets"]
    grp_u_sids = tables["grp_u_sids"]

    # Find ONLY teacher flat positions actually referenced by Case A or Case B (skips padded teacher slots!)
    ref_a = ca_flat[ca_flat >= 0]
    ref_b = cb_flat[(cb_flat >= 0) & (cbg_flat > 0)]
    if ref_a.numel() == 0 and ref_b.numel() == 0:
        z = student_logits.new_zeros(())
        return z, z, 0, 0

    all_refs = torch.unique(torch.cat([ref_a, ref_b]))  # sorted unique active teacher flat indices [N_active]
    n_active_t = int(all_refs.numel())

    # Map original teacher flat index -> compact index in [0, n_active_t)
    t_to_compact = torch.full((bsz * l_t,), -1, dtype=torch.long, device=device)
    t_to_compact[all_refs] = torch.arange(n_active_t, device=device)

    ca_mask_all = ca_flat >= 0
    ca_s_idx_all = torch.nonzero(ca_mask_all, as_tuple=False).squeeze(-1)
    ca_t_comp_all = t_to_compact[ca_flat[ca_s_idx_all]]

    cb_mask_all = (cb_flat >= 0) & (cbg_flat > 0)
    cb_s_idx_all = torch.nonzero(cb_mask_all, as_tuple=False).squeeze(-1)
    cb_t_comp_all = t_to_compact[cb_flat[cb_s_idx_all]]
    cb_gid_all = cbg_flat[cb_s_idx_all]

    total_kl_a = student_logits.new_zeros((), dtype=torch.float32)
    count_a = 0
    total_kl_b = student_logits.new_zeros((), dtype=torch.float32)
    count_b = 0
    temp_sq = kd_temp * kd_temp

    for start in range(0, n_active_t, chunk_size):
        end = min(n_active_t, start + chunk_size)
        c_len = end - start
        t_sel = all_refs[start:end]

        with torch.no_grad():
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                z_t = teacher_lm_head(th_flat[t_sel])  # [c_len, V_T]
            # Exact T=1 probabilities FIRST (zero BPE fan-out distortion!)
            p_t = F.softmax(z_t.float(), dim=-1)
            del z_t

        # --- Case A: Exact full-vocab prefix marginalization ---
        in_a = (ca_t_comp_all >= start) & (ca_t_comp_all < end)
        if in_a.any():
            a_s_idx = ca_s_idx_all[in_a]
            a_local_t = ca_t_comp_all[in_a] - start
            with torch.no_grad():
                p_first = torch.zeros((c_len, v_s), dtype=torch.float32, device=device)
                p_first.scatter_add_(1, first_sid.unsqueeze(0).expand(c_len, -1), p_t)
                p_target_a = p_first[a_local_t]  # [Ma, V_S], exact sum == 1.0
                if kd_temp != 1.0:
                    pos_m = p_target_a > 1e-12
                    log_q = torch.where(pos_m, p_target_a.clamp(min=1e-12).log() / kd_temp, torch.full_like(p_target_a, -1e9))
                    q_a = F.softmax(log_q, dim=-1)
                else:
                    q_a = p_target_a
                q_log_q = torch.where(q_a > 1e-12, q_a * q_a.clamp(min=1e-12).log(), torch.zeros_like(q_a)).sum(dim=-1)

            log_p_s = F.log_softmax(s_flat[a_s_idx].float() / kd_temp, dim=-1)
            kl_a = (q_log_q - (q_a * log_p_s).sum(dim=-1)).clamp(min=0.0)
            total_kl_a = total_kl_a + kl_a.sum() * temp_sq
            count_a += int(a_s_idx.numel())

        # --- Case B: Exact Bayesian intra-token conditional KD over C(pref) ---
        in_b = (cb_t_comp_all >= start) & (cb_t_comp_all < end)
        if in_b.any():
            b_s_idx = cb_s_idx_all[in_b]
            b_local_t = cb_t_comp_all[in_b] - start
            b_gid = cb_gid_all[in_b]
            m_b = int(b_s_idx.numel())

            with torch.no_grad():
                e_starts = grp_offsets[b_gid]
                e_lens = grp_offsets[b_gid + 1] - e_starts
                u_starts = grp_u_offsets[b_gid]
                u_lens = grp_u_offsets[b_gid + 1] - u_starts
                tot_e = int(e_lens.sum().item())
                tot_u = int(u_lens.sum().item())

                m_ids = torch.arange(m_b, device=device)
                m_of_e = torch.repeat_interleave(m_ids, e_lens)
                e_base = e_lens.cumsum(0) - e_lens
                e_in_m = torch.arange(tot_e, device=device) - e_base[m_of_e]
                edge_id = e_starts[m_of_e] + e_in_m

                p_edge = p_t[b_local_t[m_of_e], grp_tids[edge_id]]

                u_base = u_lens.cumsum(0) - u_lens
                slot_of_e = u_base[m_of_e] + grp_local_idx[edge_id]
                q_raw = torch.zeros(tot_u, dtype=torch.float32, device=device)
                q_raw.index_add_(0, slot_of_e, p_edge)

                m_of_u = torch.repeat_interleave(m_ids, u_lens)
                mass_ext = torch.zeros(m_b, dtype=torch.float32, device=device)
                mass_ext.index_add_(0, m_of_u, q_raw)

                valid_m = mass_ext >= 1e-3
                q_exact = q_raw / mass_ext[m_of_u].clamp(min=1e-12)
                if kd_temp != 1.0:
                    pos_m = q_exact > 1e-12
                    log_qb = torch.where(pos_m, q_exact.clamp(min=1e-12).log() / kd_temp, torch.full_like(q_exact, -1e9))
                    q_b = segmented_log_softmax(log_qb, m_of_u, m_b).exp()
                else:
                    q_b = q_exact
                qb_log_qb_elem = torch.where(q_b > 1e-12, q_b * q_b.clamp(min=1e-12).log(), torch.zeros_like(q_b))
                qb_log_qb = torch.zeros(m_b, dtype=torch.float32, device=device)
                qb_log_qb.index_add_(0, m_of_u, qb_log_qb_elem)

                u_in_m = torch.arange(tot_u, device=device) - u_base[m_of_u]
                s_tok = grp_u_sids[u_starts[m_of_u] + u_in_m]

            if valid_m.any():
                z_s_b = s_flat[b_s_idx[m_of_u], s_tok].float() / kd_temp
                log_p_s_b = segmented_log_softmax(z_s_b, m_of_u, m_b)
                ce_b = torch.zeros(m_b, dtype=torch.float32, device=device)
                ce_b.index_add_(0, m_of_u, -(q_b * log_p_s_b))
                kl_b = (qb_log_qb + ce_b).clamp(min=0.0)
                total_kl_b = total_kl_b + kl_b[valid_m].sum() * temp_sq
                count_b += int(valid_m.sum().item())

        del p_t

    loss_a = total_kl_a / max(1, count_a) if count_a > 0 else student_logits.new_zeros(())
    loss_b = total_kl_b / max(1, count_b) if count_b > 0 else student_logits.new_zeros(())
    return loss_a, loss_b, count_a, count_b


@torch.no_grad()
def run_self_test(
    aligner: CrossTokenizerAligner,
    teacher: torch.nn.Module,
    tables: dict[str, torch.Tensor],
    sp: spm.SentencePieceProcessor,
    device: torch.device,
) -> None:
    """Mathematically verify cross-tokenizer alignment, probability conservation, and Case A/B semantics."""
    print("=== RUNNING CROSS-TOKENIZER KD SELF-TEST ===", flush=True)
    print(f"Teacher vocab={aligner.teacher_vocab_size}, Student vocab={aligner.student_vocab_size}, Case-B groups={aligner.num_case_b_groups}")

    probes = [
        "我已经完成了这个任务",
        "遇到同音字导致短期内优先级反复翻转",
        "我用Rust开了一个新线程，这个bug怎么解决？",
        "这个方案让人非常反感，有办法改进吗",
    ]
    first_sid = tables["first_student_id"]
    for text in probes:
        aligned = aligner.align_document(text)
        assert aligned is not None, f"Failed to align: {text}"
        s_ids, t_ids, ca, cb_t, cb_g = aligned
        n_a = sum(1 for x in ca if x >= 0)
        n_b = sum(1 for x in cb_g if x > 0)
        # Verify Case A target consistency on pure Chinese/body tokens
        t_x = torch.tensor([t_ids[:-1]], dtype=torch.long, device=device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            h_t = teacher.model(input_ids=t_x).last_hidden_state
            z_t = teacher.lm_head(h_t)[0]
        p_t = F.softmax(z_t.float(), dim=-1)
        p_first = torch.zeros((p_t.size(0), aligner.student_vocab_size), dtype=torch.float32, device=device)
        p_first.scatter_add_(1, first_sid.unsqueeze(0).expand(p_t.size(0), -1), p_t)
        sums = p_first.sum(dim=-1)
        max_sum_err = (sums - 1.0).abs().max().item()
        assert max_sum_err < 1e-4, f"Probability conservation violated! err={max_sum_err}"
        print(f"  [OK] {text!r}: s_len={len(s_ids)-1}, t_len={len(t_ids)-1}, CaseA={n_a}, CaseB={n_b}, sum_err={max_sum_err:.2e}")

    # Verify concrete Case A + Case B disambiguation on "我已经完成了这个任务"
    text = "我已经完成了这个任务"
    s_ids, t_ids, ca, cb_t, cb_g = aligner.align_document(text)
    t_x = torch.tensor([t_ids[:-1]], dtype=torch.long, device=device)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        z_t = teacher.lm_head(teacher.model(input_ids=t_x).last_hidden_state)[0]
    p_t = F.softmax(z_t.float(), dim=-1)
    p_first = torch.zeros((p_t.size(0), aligner.student_vocab_size), dtype=torch.float32, device=device)
    p_first.scatter_add_(1, first_sid.unsqueeze(0).expand(p_t.size(0), -1), p_t)

    # Check the last 2 chars ("任" and "务")
    id_ren = sp.encode("任", out_type=int)[0]
    id_wu = sp.encode("务", out_type=int)[0]
    id_wu2 = sp.encode("物", out_type=int)[0]
    # Position predicting "任" is index -3 in s_ids[:-1] (s_ids = [BOS, 我, 已, 经, 完, 成, 了, 这, 个, 任, 务, EOS])
    pos_ren = len(s_ids) - 4  # predicts "任"
    pos_wu = len(s_ids) - 3   # predicts "务"
    assert s_ids[pos_ren + 1] == id_ren and s_ids[pos_wu + 1] == id_wu
    if ca[pos_ren] >= 0:
        p_ren = float(p_first[ca[pos_ren], id_ren].item())
        print(f"  [Case A check] After '我已经完成了这个', exact marginalized P('任') = {p_ren:.4f}")
    if cb_g[pos_wu] > 0:
        gid = cb_g[pos_wu]
        q_pos = cb_t[pos_wu]
        e0, e1 = int(aligner.grp_offsets_np[gid]), int(aligner.grp_offsets_np[gid + 1])
        u0, u1 = int(aligner.grp_u_offsets_np[gid]), int(aligner.grp_u_offsets_np[gid + 1])
        uniq_s = aligner.grp_u_sids_np[u0:u1]
        probs_b = np.zeros(len(uniq_s), dtype=np.float64)
        for e in range(e0, e1):
            tid = int(aligner.grp_tids_np[e])
            lidx = int(aligner.grp_local_idx_np[e])
            probs_b[lidx] += float(p_t[q_pos, tid].item())
        mass = probs_b.sum()
        cond = probs_b / max(1e-12, mass)
        p_wu = cond[list(uniq_s).index(id_wu)] if id_wu in uniq_s else 0.0
        p_wu2 = cond[list(uniq_s).index(id_wu2)] if id_wu2 in uniq_s else 0.0
        print(
            f"  [Case B check] Inside BPE '任务' after '任' (mass={mass:.4f}, |C|={len(uniq_s)}): "
            f"P('务'|'任')={p_wu:.4f} vs P('物'|'任')={p_wu2:.4f}"
        )
        assert p_wu > p_wu2, f"Expected P('务'|'任') > P('物'|'任'), got {p_wu} vs {p_wu2}"

    # Verify packed teacher doc-boundary isolation when t_bos == t_pad (as in Qwen3!)
    _, t1a, _, _, _ = aligner.align_document("今天天气真不错")
    _, t1b, _, _, _ = aligner.align_document("绝对完全彻底不同的随机测试文本")
    t1b_trim = t1b[: len(t1a) - 1]
    _, t2, _, _, _ = aligner.align_document("我已经完成了这个任务")
    doc_ids = [1] * (len(t1a) - 1) + [2] * (len(t2) - 1) + [0, 0]
    tx_pa = torch.tensor([t1a[:-1] + t2[:-1] + [aligner.t_pad, aligner.t_pad]], dtype=torch.long, device=device)
    tx_pb = torch.tensor([t1b_trim + t2[:-1] + [aligner.t_pad, aligner.t_pad]], dtype=torch.long, device=device)
    td_pack = torch.tensor([doc_ids], dtype=torch.long, device=device)
    tx_alone = torch.tensor([t2[:-1]], dtype=torch.long, device=device)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        tm, tp = build_mask_and_pos_from_doc_id(td_pack, dtype=torch.bfloat16)
        off = len(t1a) - 1
        ha = teacher.model(input_ids=tx_pa, attention_mask=tm, position_ids=tp).last_hidden_state[0, off : off + len(t2) - 1]
        hb = teacher.model(input_ids=tx_pb, attention_mask=tm, position_ids=tp).last_hidden_state[0, off : off + len(t2) - 1]
        hal = teacher.model(input_ids=tx_alone).last_hidden_state[0]
        leak_diff = (ha - hb).abs().max().item()
        cos_sim = F.cosine_similarity(teacher.lm_head(ha).float(), teacher.lm_head(hal).float(), dim=-1).min().item()
    print(f"  [Packed Teacher Doc-Boundary check] cross_doc_leak={leak_diff:.2e} (must be 0), logits_cos_vs_alone={cos_sim:.6f}")
    assert leak_diff == 0.0, f"Cross-doc attention leaked! diff={leak_diff}"
    assert cos_sim > 0.999, f"Packed teacher diverged from standalone! cos={cos_sim}"
    print("=== SELF-TEST PASSED 100% ===", flush=True)


def sync_dir_copy(src: Path, dst: Path | None) -> None:
    if dst is None:
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        shutil.rmtree(dst)
    shutil.copytree(src, dst)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--teacher", type=str, default="Qwen/Qwen3-8B-Base")
    ap.add_argument("--data-dir", type=Path, default=BASE_DIR / "data_v2")
    ap.add_argument("--tok-model", type=Path, default=BASE_DIR / "out" / "tokenizer_12k" / "tokenizer.model")
    ap.add_argument("--dict-8105", type=Path, default=DEFAULT_DICT_8105)
    ap.add_argument("--init-from", type=Path, default=None, help="Stage 1 pretrained HF checkpoint (recommended)")
    ap.add_argument("--out-dir", type=Path, default=BASE_DIR / "out" / "mei-qwen3-10m-kd")
    ap.add_argument("--sync-dir", type=Path, default=None, help="Optional persistent mirror dir (e.g. Google Drive)")

    # Student architecture (only used when --init-from is omitted)
    ap.add_argument("--n-layers", type=int, default=8)
    ap.add_argument("--hidden-size", type=int, default=256)
    ap.add_argument("--intermediate-size", type=int, default=768)
    ap.add_argument("--num-heads", type=int, default=4)
    ap.add_argument("--num-kv-heads", type=int, default=2)

    ap.add_argument("--seq-len", type=int, default=256)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--total-tokens", type=int, default=400_000_000)
    ap.add_argument("--teacher-chunk-size", type=int, default=512)
    ap.add_argument("--num-workers", type=int, default=4)

    ap.add_argument("--max-lr", type=float, default=6.0e-4)
    ap.add_argument("--min-lr", type=float, default=5.0e-5)
    ap.add_argument("--warmup-ratio", type=float, default=0.04)
    ap.add_argument("--weight-decay", type=float, default=0.05)

    # Loss weights
    ap.add_argument("--ce-weight", type=float, default=0.25)
    ap.add_argument("--kd-a-weight", type=float, default=0.75)
    ap.add_argument("--kd-b-weight", type=float, default=0.25)
    ap.add_argument("--homo-weight", type=float, default=0.20)
    ap.add_argument("--mtp-weight", type=float, default=0.10)
    ap.add_argument("--kd-temp", type=float, default=1.0)

    ap.add_argument("--eval-interval", type=int, default=250)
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
    bos_id, eos_id, pad_id = sp.bos_id(), sp.eos_id(), sp.pad_id()

    print(f"Loading teacher tokenizer & model: {args.teacher} (BF16) ...", flush=True)
    t_load = time.time()
    teacher_tok = AutoTokenizer.from_pretrained(args.teacher, use_fast=True)
    teacher = load_qwen3_clean(
        AutoModelForCausalLM,
        args.teacher,
        dtype=torch.bfloat16,
        attn_implementation="sdpa",
    ).to(device)
    teacher.eval()
    teacher.config.use_cache = False
    for p in teacher.parameters():
        p.requires_grad_(False)
    teacher_vocab_size = int(teacher.lm_head.weight.shape[0])
    print(f"Teacher loaded in {time.time()-t_load:.1f}s | vocab={teacher_vocab_size}", flush=True)

    t_align = time.time()
    aligner = CrossTokenizerAligner(teacher_tok, sp, teacher_vocab_size=teacher_vocab_size)
    tables = aligner.to_device(device)
    print(
        f"CrossTokenizerAligner built in {time.time()-t_align:.1f}s | "
        f"Case-B groups={aligner.num_case_b_groups:,} (edges={len(aligner.grp_tids_np):,})",
        flush=True,
    )

    if args.self_test:
        run_self_test(aligner, teacher, tables, sp, device)
        if args.bench_steps == 0 and args.total_tokens == 0:
            return

    if args.init_from is not None:
        print(f"Initializing student from Stage 1 checkpoint: {args.init_from}", flush=True)
        student = load_qwen3_clean(
            Qwen3ForCausalLM, args.init_from, dtype=torch.float32, attn_implementation="sdpa"
        )
        student.config.use_cache = False
        student = student.to(device)
    else:
        student = build_qwen3_student(
            vocab_size=vocab_size,
            n_layers=args.n_layers,
            hidden_size=args.hidden_size,
            intermediate_size=args.intermediate_size,
            num_attention_heads=args.num_heads,
            num_key_value_heads=args.num_kv_heads,
        ).to(device)

    n_params = sum(p.numel() for p in student.parameters())
    homo_helper = HomophoneLossHelper(sp, dict_8105=args.dict_8105, device=device) if args.homo_weight > 0.0 else None
    mtp_head = MTPHead(student.config.hidden_size).to(device) if args.mtp_weight > 0.0 else None

    val_arr = np.memmap(args.data_dir / "val.bin", dtype=np.uint16, mode="r")
    buckets = sorted((args.data_dir / "train_buckets").glob("bucket_*.txt"))
    assert buckets, f"No train_buckets found in {args.data_dir}"

    tokens_per_step = args.batch_size * args.grad_accum * args.seq_len
    total_steps = args.bench_steps if args.bench_steps > 0 else max(1, args.total_tokens // tokens_per_step)
    warmup_steps = max(20, int(total_steps * args.warmup_ratio)) if total_steps > 40 else max(1, total_steps // 4)

    print(
        f"Stage 2 KD: student={n_params/1e6:.2f}M | tok/step={tokens_per_step:,} | "
        f"steps={total_steps:,} ({total_steps*tokens_per_step/1e6:.1f}M tok) | "
        f"weights=(ce={args.ce_weight}, kd_a={args.kd_a_weight}, kd_b={args.kd_b_weight}, "
        f"homo={args.homo_weight}, mtp={args.mtp_weight}, T={args.kd_temp})",
        flush=True,
    )

    all_params = list(student.named_parameters())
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

    ds = AlignedPackedDataset(
        bucket_paths=buckets,
        teacher_name=args.teacher,
        tok_model_path=args.tok_model,
        teacher_vocab_size=aligner.teacher_vocab_size,
        teacher_bytes=aligner.teacher_bytes,
        student_bytes=aligner.student_bytes,
        prefix_to_gid=aligner.prefix_to_gid,
        seq_len=args.seq_len,
        seed=1337,
    )
    loader = DataLoader(
        ds,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        pin_memory=True,
        prefetch_factor=4 if args.num_workers > 0 else None,
        multiprocessing_context="spawn" if args.num_workers > 0 else None,
    )
    data_iter = iter(loader)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    log_file = args.out_dir / "train_log.jsonl"

    def get_lr(step: int) -> float:
        if step < warmup_steps:
            return args.max_lr * (step + 1) / warmup_steps
        prog = min(1.0, (step - warmup_steps) / max(1, total_steps - warmup_steps))
        return args.min_lr + 0.5 * (args.max_lr - args.min_lr) * (1.0 + math.cos(math.pi * prog))

    # Baseline eval before step 1 so we see exact delta from Stage 1!
    if args.bench_steps == 0:
        val0 = evaluate_val_loss(student, val_arr, args.seq_len, 64, 100, device, bos_id=bos_id, eos_id=eos_id)
        p0 = run_ime_probe(student, sp, device)
        print(
            f"  [EVAL step=0 (init)] val_loss={val0:.4f} (ppl={math.exp(min(20.0,val0)):.2f}) | "
            f"IME: SC={p0['sc_ok']}/{p0['sc_tot']} Homo={p0['homo_ok']}/{p0['homo_tot']} "
            f"Eval4={p0['eval4_ok']}/{p0['eval4_tot']} Short={p0['short_ok']}/{p0['short_tot']}",
            flush=True,
        )
    best_val_loss = float("inf")

    t_start = time.time()
    t_log = time.time()
    acc = {"tot": 0.0, "ce": 0.0, "kda": 0.0, "kdb": 0.0, "homo": 0.0, "mtp": 0.0}
    log_steps = 0
    tot_ca = tot_cb = 0

    student.train()
    if mtp_head is not None:
        mtp_head.train()

    for step in range(1, total_steps + 1):
        lr = get_lr(step - 1)
        for pg in optimizer.param_groups:
            pg["lr"] = lr

        optimizer.zero_grad(set_to_none=True)
        st = {"tot": 0.0, "ce": 0.0, "kda": 0.0, "kdb": 0.0, "homo": 0.0, "mtp": 0.0}

        for _ in range(args.grad_accum):
            batch = next(data_iter)
            s_in = batch["s_in"].to(device, non_blocking=True)
            s_tgt = batch["s_tgt"].to(device, non_blocking=True)
            s_tgt2 = batch["s_tgt2"].to(device, non_blocking=True)
            s_doc = batch["s_doc"].to(device, non_blocking=True)
            t_in = batch["t_in"].to(device, non_blocking=True)
            t_doc = batch["t_doc"].to(device, non_blocking=True)
            ca_t = batch["case_a_t"].to(device, non_blocking=True)
            cb_t = batch["case_b_t"].to(device, non_blocking=True)
            cb_g = batch["case_b_g"].to(device, non_blocking=True)

            # 1. Frozen frontier teacher forward (exact explicit doc-boundary causal mask)
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                t_mask, t_pos = build_mask_and_pos_from_doc_id(t_doc, dtype=torch.bfloat16)
                t_hidden = teacher.model(input_ids=t_in, attention_mask=t_mask, position_ids=t_pos).last_hidden_state

            # 2. Student forward (exact explicit doc-boundary causal mask)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                s_mask, s_pos = build_mask_and_pos_from_doc_id(s_doc, dtype=torch.bfloat16)
                s_hidden = student.model(input_ids=s_in, attention_mask=s_mask, position_ids=s_pos).last_hidden_state
                s_logits = student.lm_head(s_hidden)

                ce_loss = F.cross_entropy(s_logits.view(-1, vocab_size), s_tgt.view(-1), ignore_index=-100)
                kda_loss, kdb_loss, na, nb = compute_exact_kd_losses(
                    teacher_hidden=t_hidden,
                    teacher_lm_head=teacher.lm_head,
                    student_logits=s_logits,
                    case_a_t=ca_t,
                    case_b_t=cb_t,
                    case_b_g=cb_g,
                    tables=tables,
                    kd_temp=args.kd_temp,
                    chunk_size=args.teacher_chunk_size,
                )
                tot_ca += na
                tot_cb += nb

                loss = args.ce_weight * ce_loss + args.kd_a_weight * kda_loss + args.kd_b_weight * kdb_loss

                if homo_helper is not None:
                    h_loss = homo_helper.loss(s_logits.view(-1, vocab_size), s_tgt.view(-1))
                    loss = loss + args.homo_weight * h_loss
                else:
                    h_loss = ce_loss.new_zeros(())

                if mtp_head is not None:
                    mtp_valid = s_tgt2 >= 0
                    m_loss = mtp_head.loss(s_hidden, student.lm_head.weight, s_tgt2.clamp(min=0), mtp_valid)
                    loss = loss + args.mtp_weight * m_loss
                else:
                    m_loss = ce_loss.new_zeros(())

                scaled = loss / args.grad_accum

            scaled.backward()
            st["tot"] += float(loss.item()) / args.grad_accum
            st["ce"] += float(ce_loss.item()) / args.grad_accum
            st["kda"] += float(kda_loss.item()) / args.grad_accum
            st["kdb"] += float(kdb_loss.item()) / args.grad_accum
            st["homo"] += float(h_loss.item()) / args.grad_accum
            st["mtp"] += float(m_loss.item()) / args.grad_accum

        grad_norm = float(
            torch.nn.utils.clip_grad_norm_(
                [p for _, p in all_params if p.requires_grad], 1.0
            ).item()
        )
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
                f"peak_vram={vram_peak:.0f}MB ce={st['ce']:.4f} kdA={st['kda']:.4f} "
                f"kdB={st['kdb']:.4f} homo={st['homo']:.4f} ca={tot_ca} cb={tot_cb}"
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
                f"step {step:5d}/{total_steps} | tok={seen_m:5.1f}M | ce={acc['ce']/log_steps:.4f} "
                f"kdA={acc['kda']/log_steps:.4f} kdB={acc['kdb']/log_steps:.4f} "
                f"homo={acc['homo']/log_steps:.4f} | gnorm={grad_norm:.2f} | "
                f"lr={lr:.2e} | {tok_s/1e3:5.1f}k tok/s | ETA {eta_min:5.1f}m",
                flush=True,
            )
            with open(log_file, "a", encoding="utf-8") as lf:
                lf.write(json.dumps({
                    "step": step,
                    "tokens": step * tokens_per_step,
                    "ce": round(acc["ce"] / log_steps, 5),
                    "kd_a": round(acc["kda"] / log_steps, 5),
                    "kd_b": round(acc["kdb"] / log_steps, 5),
                    "homo": round(acc["homo"] / log_steps, 5),
                    "mtp": round(acc["mtp"] / log_steps, 5),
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
                student, val_arr, args.seq_len, 64, 100, device, bos_id=bos_id, eos_id=eos_id
            )
            ppl = math.exp(min(20.0, val_loss))
            probe = run_ime_probe(student, sp, device)
            print(
                f"  [EVAL step={step}] val_loss={val_loss:.4f} (ppl={ppl:.2f}) | "
                f"IME: SC={probe['sc_ok']}/{probe['sc_tot']} "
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
                save_hf_checkpoint(student, args.out_dir / "best_hf", args.tok_model)
                if args.sync_dir is not None:
                    sync_dir_copy(args.out_dir / "best_hf", args.sync_dir / "best_hf")
                    shutil.copy(log_file, args.sync_dir / "train_log.jsonl")
            save_hf_checkpoint(student, args.out_dir / "latest_hf", args.tok_model)
            t_log = time.time()

    total_time = time.time() - t_start
    print(
        f"STAGE2 KD COMPLETE in {total_time/60:.1f} min | best_val_loss={best_val_loss:.4f} "
        f"(ppl={math.exp(best_val_loss):.2f}) | CaseA_updates={tot_ca:,} CaseB_updates={tot_cb:,}",
        flush=True,
    )


if __name__ == "__main__":
    main()
