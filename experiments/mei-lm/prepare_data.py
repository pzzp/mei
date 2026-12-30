#!/usr/bin/env python3
"""Prepare balanced, cleaned Chinese + conversational + ZH/EN code pretraining corpus.

Reads curated parquet shards under `data/raw/{zhihu,smoltalk,fw45,fw34}`, applies
lossless whitespace/control cleanup (preserving punctuation and ASCII case),
deterministically splits 99% train / 1% validation per domain, and writes:
  - data/train_docs.txt (RS-delimited documents)
  - data/val_docs.txt   (RS-delimited held-out documents)
  - data/spm_train.txt  (balanced sample with CJK chars isolated for char-level SPM)
  - data/corpus_stats.json
"""

from __future__ import annotations

import glob
import hashlib
import json
import os
import random
import re
from pathlib import Path
from typing import Iterator

import pyarrow.parquet as pq

BASE_DIR = Path(__file__).resolve().parent
RAW_DIR = BASE_DIR / "data" / "raw"
OUT_DIR = BASE_DIR / "data"

RS = "\x1e"  # ASCII Record Separator (never appears in cleaned text)
RE_CTRL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
RE_MANY_NL = re.compile(r"\n{3,}")


def clean_text(s: str | None) -> str:
    if not s:
        return ""
    s = s.replace("\r\n", "\n").replace("\r", "\n")
    s = RE_CTRL.sub("", s)
    s = RE_MANY_NL.sub("\n\n", s)
    return s.strip()


def is_usable_doc(text: str) -> bool:
    n = len(text)
    if n < 16 or n > 40_000:
        return False
    # Require meaningful Chinese or ASCII letter content (filters pure symbol/table junk)
    cjk = sum(1 for c in text[:512] if "\u4e00" <= c <= "\u9fff")
    ascii_alnum = sum(1 for c in text[:512] if c.isascii() and c.isalnum())
    sample_len = min(n, 512)
    return (cjk + ascii_alnum) >= max(8, int(sample_len * 0.25))


def split_cjk_for_spm(text: str) -> str:
    """Isolates every CJK Unified Ideograph with spaces so SentencePiece never
    merges two Hanzi into a multi-char token, while keeping English/code intact."""
    out: list[str] = []
    for ch in text:
        if "\u4e00" <= ch <= "\u9fff" or "\u3400" <= ch <= "\u4dbf":
            out.append(" ")
            out.append(ch)
            out.append(" ")
        else:
            out.append(ch)
    return "".join(out)


def iter_zhihu() -> Iterator[str]:
    for p in sorted(glob.glob(str(RAW_DIR / "zhihu" / "*.parquet"))):
        pf = pq.ParquetFile(p)
        for batch in pf.iter_batches(batch_size=8192, columns=["INSTRUCTION", "RESPONSE"]):
            ins_col = batch.column("INSTRUCTION").to_pylist()
            res_col = batch.column("RESPONSE").to_pylist()
            for q, a in zip(ins_col, res_col):
                qc = clean_text(q)
                ac = clean_text(a)
                if qc and ac:
                    doc = f"{qc}\n{ac}"
                else:
                    doc = qc or ac
                if is_usable_doc(doc):
                    yield doc


def iter_smoltalk() -> Iterator[str]:
    for p in sorted(glob.glob(str(RAW_DIR / "smoltalk" / "*.parquet"))):
        pf = pq.ParquetFile(p)
        for batch in pf.iter_batches(batch_size=4096, columns=["conversations"]):
            for conv in batch.column("conversations").to_pylist():
                if not conv:
                    continue
                turns = []
                for msg in conv:
                    if isinstance(msg, dict):
                        c = clean_text(msg.get("content"))
                        if c:
                            turns.append(c)
                if turns:
                    doc = "\n".join(turns)
                    if is_usable_doc(doc):
                        yield doc


def iter_fineweb(subdir: str) -> Iterator[str]:
    for p in sorted(glob.glob(str(RAW_DIR / subdir / "*.parquet"))):
        pf = pq.ParquetFile(p)
        for batch in pf.iter_batches(batch_size=4096, columns=["text"]):
            for txt in batch.column("text").to_pylist():
                doc = clean_text(txt)
                if is_usable_doc(doc):
                    yield doc


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rng = random.Random(42)

    # Cap per-domain character budgets so final mix is balanced for IME:
    # ~35% Zhihu Q&A (colloquial + questions), ~25% Smoltalk (dialogue + coding),
    # ~15% FineWeb-Edu 4_5 (ultra-clean), ~25% FineWeb-Edu 3_4 (broad general Chinese).
    domains = [
        ("zhihu", iter_zhihu, 700_000_000, 0.015),
        ("smoltalk", iter_smoltalk, 500_000_000, 0.030),
        ("fw45", lambda: iter_fineweb("fw45"), 320_000_000, 0.025),
        ("fw34", lambda: iter_fineweb("fw34"), 500_000_000, 0.015),
    ]

    buckets_dir = OUT_DIR / "train_buckets"
    buckets_dir.mkdir(parents=True, exist_ok=True)
    n_buckets = 32
    val_path = OUT_DIR / "val_docs.txt"
    spm_path = OUT_DIR / "spm_train.txt"

    stats: dict[str, dict[str, int]] = {}
    spm_chars = 0
    spm_char_budget = 45_000_000  # ~45M chars (~90MB UTF-8) is plenty for fast SPM training

    bucket_files = [
        open(buckets_dir / f"bucket_{i:02d}.txt", "w", encoding="utf-8", buffering=512 * 1024)
        for i in range(n_buckets)
    ]
    try:
        with (
            open(val_path, "w", encoding="utf-8", buffering=1024 * 1024) as f_va,
            open(spm_path, "w", encoding="utf-8", buffering=1024 * 1024) as f_spm,
        ):
            for name, it_fn, char_cap, spm_prob in domains:
                tr_docs = va_docs = tr_chars = va_chars = 0
                for doc in it_fn():
                    if tr_chars + va_chars >= char_cap:
                        break
                    # Deterministic 1% held-out validation split per document
                    h = hashlib.blake2b(doc[:256].encode("utf-8"), digest_size=4).digest()
                    is_val = (int.from_bytes(h, "little") % 100) == 0
                    if is_val:
                        f_va.write(doc)
                        f_va.write(RS)
                        va_docs += 1
                        va_chars += len(doc)
                    else:
                        bf = bucket_files[rng.randrange(n_buckets)]
                        bf.write(doc)
                        bf.write(RS)
                        tr_docs += 1
                        tr_chars += len(doc)
                        if spm_chars < spm_char_budget and rng.random() < spm_prob:
                            for line in doc.split("\n"):
                                line = line.strip()
                                if len(line) >= 8:
                                    f_spm.write(split_cjk_for_spm(line[:1500]) + "\n")
                                    spm_chars += len(line[:1500])
                stats[name] = {
                    "train_docs": tr_docs,
                    "train_chars": tr_chars,
                    "val_docs": va_docs,
                    "val_chars": va_chars,
                }
                print(
                    f"[{name:8s}] train={tr_docs:7d} docs ({tr_chars/1e6:6.1f}M chars) | "
                    f"val={va_docs:5d} docs ({va_chars/1e6:4.1f}M chars)",
                    flush=True,
                )
    finally:
        for bf in bucket_files:
            bf.close()

    tot_tr = sum(v["train_chars"] for v in stats.values())
    tot_va = sum(v["val_chars"] for v in stats.values())
    summary = {
        "domains": stats,
        "total_train_chars": tot_tr,
        "total_val_chars": tot_va,
        "spm_sample_chars": spm_chars,
    }
    with open(OUT_DIR / "corpus_stats.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print(f"TOTAL: train={tot_tr/1e6:.1f}M chars | val={tot_va/1e6:.1f}M chars | spm={spm_chars/1e6:.1f}M chars")


if __name__ == "__main__":
    main()
