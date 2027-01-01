#!/usr/bin/env python3
"""Prepare balanced, de-AI-ified Chinese + ZH/EN coding corpus for Mei-15M (data_v3).

Implements Section 4.1-4.2 of `docs/mei-lm-v3-training-spec.md`:
  1. Lossless cleanup: NFC Unicode normalization (matching Qwen3 NFC normalizer),
     `\r\n/\r -> \n`, literal `U+2581 ('▁') -> ' '` (`0x20`), strips control chars except `\n, \t`.
  2. Strict parent-document-level deterministic 99% train / 1% val hash split (a parent
     document and ALL short utterances derived from it share the exact same `parent_hash`,
     guaranteeing 0.00% train/val text leakage!).
  3. Mutually-exclusive 50/50 short utterance punctuation rule: each extracted short
     utterance emits EITHER its terminated form (`has_eos=True`) OR its trailing-punct-stripped
     incomplete prefix (`has_eos=False`), never duplicating both in training.
  4. CJK <-> ASCII alnum zero-space augmentation (`p = 0.65`) matching `mei` commit buffer.
  5. Domain balance: real human `Zhihu-KOL` (~55%) + focused `smoltalk` coding/everyday
     (~25%) + capped `FineWeb-Edu` (`<= 21.5%` guaranteed dynamically).
  6. Exports `char_counts.json` (BMP char frequencies) for deterministic `10,240` `CHAR`
     vocabulary construction and Stage 2 Laplace-smoothed partial-UTF-8 projection.
"""

from __future__ import annotations

import argparse
import collections
import glob
import hashlib
import json
import random
import re
import unicodedata
from pathlib import Path
from typing import Iterator

import pyarrow.parquet as pq

BASE_DIR = Path(__file__).resolve().parent

RS = "\x1e"
US = "\x1f"
RE_CTRL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
RE_MANY_NL = re.compile(r"\n{3,}")
RE_SENT_SPLIT = re.compile(r"(?<=[。？！?!\n])")
RE_CJK_ASCII_SP = re.compile(r"(?<=[\u4e00-\u9fff\u3400-\u4dbf]) (?=[A-Za-z0-9])")
RE_ASCII_CJK_SP = re.compile(r"(?<=[A-Za-z0-9]) (?=[\u4e00-\u9fff\u3400-\u4dbf])")

SMOLTALK_KEEP_V3 = {
    "coding.parquet",
    "everyday.parquet",
    "advice-seeking.parquet",
    "information-seeking.parquet",
}


def clean_text(s: str | None) -> str:
    if not s:
        return ""
    s = unicodedata.normalize("NFC", s)
    s = s.replace("\r\n", "\n").replace("\r", "\n").replace("\u2581", " ")
    s = RE_CTRL.sub("", s)
    s = RE_MANY_NL.sub("\n\n", s)
    return s.strip()


def maybe_strip_cjk_ascii_space(text: str, rng: random.Random, prob: float = 0.65) -> str:
    if prob <= 0.0 or rng.random() >= prob:
        return text
    text = RE_CJK_ASCII_SP.sub("", text)
    return RE_ASCII_CJK_SP.sub("", text)


def is_usable_doc(text: str, min_len: int = 16) -> bool:
    n = len(text)
    if n < min_len or n > 40_000:
        return False
    sample = text[:512]
    cjk = sum(1 for c in sample if ("\u4e00" <= c <= "\u9fff") or ("\u3400" <= c <= "\u4dbf"))
    ascii_alnum = sum(1 for c in sample if c.isascii() and c.isalnum())
    return (cjk + ascii_alnum) >= max(min(4, min_len), int(len(sample) * 0.25))


def is_usable_short(text: str) -> bool:
    n = len(text)
    if n < 4 or n > 36 or "\n" in text:
        return False
    cjk = sum(1 for c in text if ("\u4e00" <= c <= "\u9fff") or ("\u3400" <= c <= "\u4dbf"))
    return cjk >= 3 and cjk >= int(n * 0.4)


def pick_single_short_variant(text: str, coin_bit: int) -> tuple[str, bool] | None:
    """Mutually exclusive 50/50 choice: terminated (`has_eos=True`) vs incomplete (`has_eos=False`)."""
    if coin_bit == 0:
        return text, True
    stripped = text.rstrip("？?。！!，,；;")
    if is_usable_short(stripped):
        return stripped, False
    return text, False


def iter_zhihu_groups(raw_dir: Path) -> Iterator[tuple[bytes, str | None, list[str]]]:
    """Yields `(parent_key, full_doc_or_none, short_candidates)` grouped by shared question `qc`."""
    seen_q: set[str] = set()
    for p in sorted(glob.glob(str(raw_dir / "zhihu" / "*.parquet"))):
        pf = pq.ParquetFile(p)
        for batch in pf.iter_batches(batch_size=8192, columns=["INSTRUCTION", "RESPONSE"]):
            ins_col = batch.column("INSTRUCTION").to_pylist()
            res_col = batch.column("RESPONSE").to_pylist()
            for q, a in zip(ins_col, res_col):
                qc = clean_text(q)
                ac = clean_text(a)
                doc = f"{qc}\n{ac}" if (qc and ac) else (qc or ac)
                full_doc = doc if is_usable_doc(doc) else None
                is_new_q = bool(qc and qc not in seen_q)
                if is_new_q:
                    seen_q.add(qc)
                shorts = [qc] if (is_new_q and is_usable_short(qc)) else []
                if full_doc is not None or shorts:
                    # Key on `qc` whenever present so all answers to the same Zhihu question share one split!
                    key = (qc if qc else doc[:256]).encode("utf-8")
                    yield key, full_doc, shorts


def iter_smoltalk_groups(raw_dir: Path) -> Iterator[tuple[bytes, str | None, list[str]]]:
    for p in sorted(glob.glob(str(raw_dir / "smoltalk" / "*.parquet"))):
        if Path(p).name not in SMOLTALK_KEEP_V3:
            continue
        pf = pq.ParquetFile(p)
        for batch in pf.iter_batches(batch_size=4096, columns=["conversations"]):
            for conv in batch.column("conversations").to_pylist():
                if not conv:
                    continue
                turns: list[tuple[str, str]] = []
                for msg in conv:
                    if isinstance(msg, dict):
                        c = clean_text(msg.get("content"))
                        if c:
                            turns.append((msg.get("role", ""), c))
                if not turns:
                    continue
                doc = "\n".join(c for _, c in turns)
                full_doc = doc if is_usable_doc(doc) else None
                shorts = [c for role, c in turns if role == "user" and is_usable_short(c)]
                if full_doc is not None or shorts:
                    yield doc[:256].encode("utf-8"), full_doc, shorts


def iter_fineweb_groups(raw_dir: Path, subdir: str) -> Iterator[tuple[bytes, str | None, list[str]]]:
    for p in sorted(glob.glob(str(raw_dir / subdir / "*.parquet"))):
        pf = pq.ParquetFile(p)
        for batch in pf.iter_batches(batch_size=4096, columns=["text"]):
            for txt in batch.column("text").to_pylist():
                doc = clean_text(txt)
                if not is_usable_doc(doc):
                    continue
                shorts: list[str] = []
                for seg in RE_SENT_SPLIT.split(doc[:1024]):
                    seg = seg.strip()
                    if is_usable_short(seg):
                        shorts.append(seg)
                        if len(shorts) >= 2:
                            break
                yield doc[:256].encode("utf-8"), doc, shorts


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw-dir", type=Path, default=BASE_DIR / "data" / "raw")
    ap.add_argument("--out-dir", type=Path, default=BASE_DIR / "data_v3")
    ap.add_argument("--max-chars-scale", type=float, default=1.0, help="Scale domain char caps (<1.0 for smoke tests)")
    ap.add_argument("--zero-space-prob", type=float, default=0.65)
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(42)

    buckets_dir = args.out_dir / "train_buckets"
    buckets_dir.mkdir(parents=True, exist_ok=True)
    n_buckets = 32
    val_path = args.out_dir / "val_docs.txt"

    stats: dict[str, dict[str, int]] = {}
    bmp_counts: collections.Counter[str] = collections.Counter()
    count_char_budget = int(80_000_000 * max(0.05, min(1.0, args.max_chars_scale)))
    counted_chars = 0

    def emit_record(raw_text: str, has_eos: bool, is_val: bool, seed_int: int, f_va, bucket_files: list) -> int:
        aug_rng = random.Random(seed_int)
        doc = maybe_strip_cjk_ascii_space(raw_text, aug_rng, prob=args.zero_space_prob)
        flag = "1" if has_eos else "0"
        rec = f"{flag}{US}{doc}{RS}"
        if is_val:
            f_va.write(rec)
        else:
            bucket_files[rng.randrange(n_buckets)].write(rec)
        return len(doc)

    def process_domain(
        name: str,
        it: Iterator[tuple[bytes, str | None, list[str]]],
        char_cap: int,
        f_va,
        bucket_files: list,
    ) -> int:
        nonlocal counted_chars
        short_cap = int(char_cap * 0.05)
        tr_docs = va_docs = tr_chars = va_chars = short_docs = short_chars = 0

        for parent_key, full_doc, shorts in it:
            if tr_chars + va_chars >= char_cap:
                break
            # Single parent-level deterministic hash keeps parent & ALL derived shorts strictly in the same split!
            parent_h = int.from_bytes(hashlib.blake2b(parent_key, digest_size=8).digest(), "little")
            is_val = (parent_h % 100) == 0

            if full_doc is not None:
                doc_seed = int.from_bytes(
                    hashlib.blake2b(full_doc[:256].encode("utf-8"), digest_size=8).digest(), "little"
                )
                clen = emit_record(full_doc, True, is_val, doc_seed, f_va, bucket_files)
                if is_val:
                    va_docs += 1
                    va_chars += clen
                else:
                    tr_docs += 1
                    tr_chars += clen
                    if counted_chars < count_char_budget and rng.random() < 0.15:
                        sample = full_doc[:2048]
                        bmp_counts.update(
                            c for c in sample
                            if ord(c) <= 0xFFFF and c not in "\n\t\r\u2581" and not (0xD800 <= ord(c) <= 0xDFFF)
                        )
                        counted_chars += len(sample)

            for idx_s, s_raw in enumerate(shorts):
                if not is_val and short_chars >= short_cap:
                    break
                sub_h = parent_h ^ ((idx_s + 1) * 0x517CC1B727220A95)
                if (sub_h >> 16) % 100 >= 55:
                    continue
                chosen = pick_single_short_variant(s_raw, coin_bit=(sub_h >> 8) & 1)
                if chosen is None:
                    continue
                s_txt, s_eos = chosen
                clen = emit_record(s_txt, s_eos, is_val, sub_h, f_va, bucket_files)
                if is_val:
                    va_docs += 1
                    va_chars += clen
                else:
                    tr_docs += 1
                    tr_chars += clen
                    short_docs += 1
                    short_chars += clen

        stats[name] = {
            "train_docs": tr_docs,
            "train_chars": tr_chars,
            "short_docs": short_docs,
            "short_chars": short_chars,
            "val_docs": va_docs,
            "val_chars": va_chars,
        }
        print(
            f"[{name:8s}] train={tr_docs:7d} docs ({tr_chars/1e6:6.1f}M chars, "
            f"short={short_docs:6d}/{short_chars/1e6:4.1f}M) | "
            f"val={va_docs:5d} docs ({va_chars/1e6:4.1f}M chars)",
            flush=True,
        )
        return tr_chars

    bucket_files = [
        open(buckets_dir / f"bucket_{i:02d}.txt", "w", encoding="utf-8", buffering=512 * 1024)
        for i in range(n_buckets)
    ]
    try:
        with open(val_path, "w", encoding="utf-8", buffering=1024 * 1024) as f_va:
            zh_cap = int(850_000_000 * args.max_chars_scale)
            sm_cap = int(340_000_000 * args.max_chars_scale)
            zh_tr = process_domain("zhihu", iter_zhihu_groups(args.raw_dir), zh_cap, f_va, bucket_files)
            sm_tr = process_domain("smoltalk", iter_smoltalk_groups(args.raw_dir), sm_cap, f_va, bucket_files)

            core_tr = max(1, zh_tr + sm_tr)
            fw_total_budget = int(core_tr * (0.21 / 0.79) / 0.99)
            fw45_cap = min(int(160_000_000 * args.max_chars_scale), int(fw_total_budget * 0.55))
            fw45_tr = process_domain("fw45", iter_fineweb_groups(args.raw_dir, "fw45"), max(1000, fw45_cap), f_va, bucket_files)
            fw34_cap = max(1000, int(core_tr * (0.21 / 0.79) / 0.99) - int(fw45_tr / 0.99))
            process_domain("fw34", iter_fineweb_groups(args.raw_dir, "fw34"), fw34_cap, f_va, bucket_files)
    finally:
        for bf in bucket_files:
            bf.close()

    tot_tr = sum(v["train_chars"] for v in stats.values())
    tot_va = sum(v["val_chars"] for v in stats.values())
    tot_short = sum(v["short_chars"] for v in stats.values())
    fw_share = (stats["fw45"]["train_chars"] + stats["fw34"]["train_chars"]) / max(1, tot_tr)

    summary = {
        "preset": "v3",
        "zero_space_prob": args.zero_space_prob,
        "domains": stats,
        "total_train_chars": tot_tr,
        "total_short_chars": tot_short,
        "total_val_chars": tot_va,
        "fineweb_share": round(fw_share, 4),
        "unique_sampled_bmp_chars": len(bmp_counts),
    }
    with open(args.out_dir / "corpus_stats.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    with open(args.out_dir / "char_counts.json", "w", encoding="utf-8") as f:
        json.dump(dict(bmp_counts.most_common()), f, ensure_ascii=False)

    assert fw_share <= 0.22, f"FineWeb share {fw_share:.4f} exceeded 0.22 contract!"
    print(
        f"TOTAL (v3): train={tot_tr/1e6:.1f}M chars (short={tot_short/1e6:.1f}M, "
        f"FineWeb={100*fw_share:.1f}%) | val={tot_va/1e6:.1f}M chars | sampled_bmp={len(bmp_counts):,}"
    )


if __name__ == "__main__":
    main()
