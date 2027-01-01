#!/usr/bin/env python3
"""Character-level clause splitter & single-array `uint16[N_blocks, 256]` `<BOS>` block packer.

Implements Section 4.2-4.3 of `docs/mei-lm-v3-training-spec.md`:
  1. Splits long documents at Unicode character boundaries BEFORE tokenization (`。？！?!\\n，；,; `),
     stripping leading `\\n` on continuations, rebalancing short (<32 char) trailing remainders,
     and NEVER appending fake `<EOS>` to non-final chunks or trailing-punct-stripped utterances.
  2. Never cuts inside multi-byte `<0xF0..>` Emoji byte-fallback sequences.
  3. Greedy Best-Fit packs `<BOS>`-prefixed segments into fixed `L = 256` blocks (`PAD_ID = 3` at tail),
     saving ONLY a single `uint16[N_blocks, 256]` array (`train_blocks.bin`, `val_blocks.bin`).
"""

from __future__ import annotations

import argparse
import json
import os
import random
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import sentencepiece as spm

BASE_DIR = Path(__file__).resolve().parent

RS = "\x1e"
US = "\x1f"
UNK_ID = 0
BOS_ID = 1
EOS_ID = 2
PAD_ID = 3
SEPS = ("。", "？", "！", "?", "!", "\n", "，", "；", ",", ";", " ")

_SP: spm.SentencePieceProcessor | None = None
_SEQ_LEN: int = 256


def _init_worker(model_path: str, seq_len: int) -> None:
    global _SP, _SEQ_LEN
    _SP = spm.SentencePieceProcessor(model_file=model_path)
    _SEQ_LEN = seq_len


def split_text_clauses(text: str, doc_has_eos: bool, max_chars: int = 236) -> list[tuple[str, bool]]:
    n = len(text)
    if n == 0:
        return []
    if n <= max_chars:
        return [(text, doc_has_eos)]

    out: list[tuple[str, bool]] = []
    start = 0
    while start < n:
        rem = n - start
        if rem <= max_chars:
            tail = text[start:]
            if tail:
                out.append((tail, doc_has_eos))
            break

        # Rebalance when remainder would leave a tiny <32-char stub
        if rem < max_chars + 32:
            lo = start + max(32, rem // 2 - 48)
            hi = start + min(max_chars, rem - 32)
        else:
            lo = start + 120
            hi = start + max_chars

        best = -1
        for sep in SEPS:
            idx = text.rfind(sep, lo, hi)
            if idx > best:
                best = idx + 1
        cut = best if best > start else hi

        seg = text[start:cut]
        start = cut
        while start < n and text[start] == "\n":
            start += 1

        if start >= n:
            if seg:
                out.append((seg, doc_has_eos))
            break
        if len(seg) >= 2:
            out.append((seg, False))
    return out


def encode_char_safe_segments(text: str, seg_has_eos: bool, sp: spm.SentencePieceProcessor, seq_len: int) -> list[list[int]]:
    text = text.lstrip("\n")
    if not text:
        return []
    max_body = seq_len - 1 - (1 if seg_has_eos else 0)
    ids = sp.encode(text, out_type=int)
    if not ids:
        return []
    if len(ids) <= max_body:
        return [[BOS_ID, *ids, *([EOS_ID] if seg_has_eos else [])]]

    # Rare multi-byte fallback overflow: split cleanly at exact Unicode character midpoint
    mid = max(1, len(text) // 2)
    right_txt = text[mid:].lstrip("\n")
    if not right_txt:
        return encode_char_safe_segments(text[:mid], seg_has_eos, sp, seq_len)
    left = encode_char_safe_segments(text[:mid], False, sp, seq_len)
    right = encode_char_safe_segments(right_txt, seg_has_eos, sp, seq_len)
    return left + right


def _encode_records_batch(records: list[str]) -> list[list[int]]:
    assert _SP is not None
    L = _SEQ_LEN
    max_chars = max(64, L - 20)
    segs: list[list[int]] = []
    for rec in records:
        if US in rec:
            flag, txt = rec.split(US, 1)
            has_eos = flag == "1"
        else:
            txt = rec
            has_eos = True
        if not txt:
            continue
        for c_txt, c_eos in split_text_clauses(txt, has_eos, max_chars=max_chars):
            for s_ids in encode_char_safe_segments(c_txt, c_eos, _SP, L):
                if 2 <= len(s_ids) <= L:
                    segs.append(s_ids)
    return segs


def pack_segments_best_fit(segments: list[list[int]], seq_len: int, rng: random.Random | None) -> tuple[np.ndarray, int]:
    """O(N) exact Best-Fit bin-packing of variable-length `<BOS>` segments into `[N_blocks, seq_len]`."""
    if rng is not None:
        rng.shuffle(segments)

    # `bins_by_rem[r]` holds indices of open bins with exact remaining capacity `r`
    bins_by_rem: list[list[int]] = [[] for _ in range(seq_len + 1)]
    bins: list[list[int]] = []
    valid_tokens = 0

    for seg in segments:
        slen = len(seg)
        valid_tokens += slen
        placed = False
        for r in range(slen, seq_len + 1):
            if bins_by_rem[r]:
                b_idx = bins_by_rem[r].pop()
                bins[b_idx].extend(seg)
                new_r = r - slen
                if new_r >= 2:
                    bins_by_rem[new_r].append(b_idx)
                placed = True
                break
        if not placed:
            b_idx = len(bins)
            bins.append(list(seg))
            new_r = seq_len - slen
            if new_r >= 2:
                bins_by_rem[new_r].append(b_idx)

    if rng is not None:
        rng.shuffle(bins)

    n_blocks = len(bins)
    arr = np.full((n_blocks, seq_len), PAD_ID, dtype=np.uint16)
    for idx, b in enumerate(bins):
        arr[idx, : len(b)] = b

    # Verify strict block invariants
    if n_blocks > 0:
        assert bool((arr[:, 0] == BOS_ID).all()), "Block invariant violated: x[:, 0] != BOS_ID"
        assert not bool((arr == UNK_ID).any()), "Unexpected UNK_ID (0) in packed blocks!"
    return arr, valid_tokens


def process_files_to_blocks(
    src_paths: list[Path],
    dst_path: Path,
    tok_model: Path,
    seq_len: int,
    shuffle: bool,
    workers: int,
) -> dict[str, int | float]:
    t0 = time.time()
    rng = random.Random(1337) if shuffle else None
    total_blocks = 0
    total_valid_tokens = 0
    total_eos = 0
    total_segments = 0

    with (
        ProcessPoolExecutor(max_workers=workers, initializer=_init_worker, initargs=(str(tok_model), seq_len)) as ex,
        open(dst_path, "wb", buffering=16 * 1024 * 1024) as out_f,
    ):
        # Process 2 buckets at a time for high packing density + global cross-doc mixing
        step = 2 if shuffle else 1
        for i in range(0, len(src_paths), step):
            group = src_paths[i : i + step]
            records: list[str] = []
            for p in group:
                with open(p, "r", encoding="utf-8") as f:
                    records.extend(r for r in f.read().split(RS) if r)
            if rng is not None:
                rng.shuffle(records)

            chunk_sz = 2048
            batches = [records[k : k + chunk_sz] for k in range(0, len(records), chunk_sz)]
            del records

            all_segs: list[list[int]] = []
            for seg_list in ex.map(_encode_records_batch, batches):
                all_segs.extend(seg_list)

            total_segments += len(all_segs)
            arr, v_toks = pack_segments_best_fit(all_segs, seq_len=seq_len, rng=rng)
            del all_segs

            total_blocks += int(arr.shape[0])
            total_valid_tokens += v_toks
            total_eos += int((arr == EOS_ID).sum())
            out_f.write(arr.tobytes())
            del arr

            print(
                f"  [{min(i + step, len(src_paths)):2d}/{len(src_paths)}] "
                f"blocks={total_blocks:,} valid_tok={total_valid_tokens / 1e6:.2f}M ({time.time() - t0:.1f}s)",
                flush=True,
            )

    # Shuffle all packed blocks globally in RAM (2.7 GB) and write sequentially once
    # (avoids >100x SSD write amplification from in-place Fisher-Yates on disk-backed np.memmap!)
    if shuffle and total_blocks > 1:
        full_arr = np.fromfile(dst_path, dtype=np.uint16).reshape(total_blocks, seq_len)
        perm_rng = np.random.default_rng(42)
        perm_rng.shuffle(full_arr, axis=0)
        tmp_path = dst_path.with_suffix(dst_path.suffix + ".tmp")
        full_arr.tofile(tmp_path)
        del full_arr
        tmp_path.replace(dst_path)

    cap = max(1, total_blocks * seq_len)
    eff = total_valid_tokens / cap
    print(
        f"Wrote {dst_path}: {total_blocks:,} blocks x {seq_len} ({dst_path.stat().st_size / 1e6:.1f} MB) | "
        f"valid={total_valid_tokens / 1e6:.2f}M tok (pack_eff={100 * eff:.2f}%, eos={total_eos:,})",
        flush=True,
    )
    return {
        "blocks": total_blocks,
        "seq_len": seq_len,
        "valid_tokens": total_valid_tokens,
        "packing_efficiency": round(eff, 5),
        "segments": total_segments,
        "eos_tokens": total_eos,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=Path, default=BASE_DIR / "data_v3")
    ap.add_argument("--tok-model", type=Path, default=BASE_DIR / "out" / "tokenizer_10k_char" / "tokenizer.model")
    ap.add_argument("--seq-len", type=int, default=256)
    ap.add_argument("--workers", type=int, default=min(12, os.cpu_count() or 4))
    args = ap.parse_args()

    val_stats = process_files_to_blocks(
        [args.data_dir / "val_docs.txt"],
        args.data_dir / "val_blocks.bin",
        args.tok_model,
        seq_len=args.seq_len,
        shuffle=False,
        workers=max(1, min(8, args.workers)),
    )
    buckets = sorted((args.data_dir / "train_buckets").glob("bucket_*.txt"))
    assert buckets, f"No train_buckets/bucket_*.txt in {args.data_dir}; run prepare_data.py first"
    train_stats = process_files_to_blocks(
        buckets,
        args.data_dir / "train_blocks.bin",
        args.tok_model,
        seq_len=args.seq_len,
        shuffle=True,
        workers=max(1, args.workers),
    )

    stats = {
        "tok_model": str(args.tok_model),
        "seq_len": args.seq_len,
        "train": train_stats,
        "val": val_stats,
    }
    with open(args.data_dir / "token_stats.json", "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2)


if __name__ == "__main__":
    main()
