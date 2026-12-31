#!/usr/bin/env python3
"""Prepare balanced, de-AI-ified Chinese + ZH/EN coding corpus with <BOS> short utterances.

Reads curated parquet shards under `--raw-dir/{zhihu,smoltalk,fw45,fw34}`, applies
lossless whitespace/control cleanup (preserving punctuation and ASCII case),
deterministically splits 99% train / 1% validation per domain, and writes:
  - <out_dir>/train_buckets/bucket_00..31.txt (RS-delimited documents)
  - <out_dir>/val_docs.txt                    (RS-delimited held-out documents)
  - <out_dir>/spm_train.txt                   (CJK-isolated sample for char-level SPM)
  - <out_dir>/corpus_stats.json

In `v2` preset:
  - Downweights synthetic AI-assistant prose (`creative-writing`/`editing` excluded)
    while keeping `coding` + `everyday` + real human `Zhihu-KOL` + `Fineweb-Edu`.
  - Extracts natural standalone short sentences/questions (4..36 chars) as separate
    `<BOS>...<EOS>` documents so zero-context short IME inputs match training distribution.
"""

from __future__ import annotations

import argparse
import glob
import hashlib
import json
import random
import re
from pathlib import Path
from typing import Iterator

import pyarrow.parquet as pq

BASE_DIR = Path(__file__).resolve().parent

RS = "\x1e"  # ASCII Record Separator (never appears in cleaned text)
RE_CTRL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
RE_MANY_NL = re.compile(r"\n{3,}")
RE_SENT_SPLIT = re.compile(r"(?<=[。？！?!\n])")

SMOLTALK_EXCLUDE_V2 = {"creative-writing.parquet", "editing.parquet"}


def clean_text(s: str | None) -> str:
    if not s:
        return ""
    s = s.replace("\r\n", "\n").replace("\r", "\n")
    s = RE_CTRL.sub("", s)
    s = RE_MANY_NL.sub("\n\n", s)
    return s.strip()


def is_usable_doc(text: str, min_len: int = 16) -> bool:
    n = len(text)
    if n < min_len or n > 40_000:
        return False
    cjk = sum(1 for c in text[:512] if "\u4e00" <= c <= "\u9fff")
    ascii_alnum = sum(1 for c in text[:512] if c.isascii() and c.isalnum())
    sample_len = min(n, 512)
    return (cjk + ascii_alnum) >= max(min(4, min_len), int(sample_len * 0.25))


def is_usable_short(text: str) -> bool:
    n = len(text)
    if n < 4 or n > 36 or "\n" in text:
        return False
    cjk = sum(1 for c in text if "\u4e00" <= c <= "\u9fff")
    return cjk >= 3 and cjk >= int(n * 0.4)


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


def iter_zhihu(raw_dir: Path, emit_short: bool) -> Iterator[tuple[str, bool]]:
    """Yields (text, is_short_standalone)."""
    for p in sorted(glob.glob(str(raw_dir / "zhihu" / "*.parquet"))):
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
                    yield doc, False
                if emit_short and qc:
                    # Natural human question/title as standalone <BOS> short utterance
                    q_short = qc.strip()
                    if is_usable_short(q_short):
                        yield q_short, True
                        # Also yield stripped trailing punctuation half the time (users type without '?'!)
                        q_nopunct = q_short.rstrip("？?。！!")
                        if q_nopunct != q_short and is_usable_short(q_nopunct):
                            yield q_nopunct, True


def iter_smoltalk(raw_dir: Path, preset: str, emit_short: bool) -> Iterator[tuple[str, bool]]:
    for p in sorted(glob.glob(str(raw_dir / "smoltalk" / "*.parquet"))):
        if preset == "v2" and Path(p).name in SMOLTALK_EXCLUDE_V2:
            continue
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
                            turns.append((msg.get("role", ""), c))
                if turns:
                    doc = "\n".join(c for _, c in turns)
                    if is_usable_doc(doc):
                        yield doc, False
                    if emit_short:
                        for role, c in turns:
                            if role == "user":
                                s = c.strip()
                                if is_usable_short(s):
                                    yield s, True
                                    s_np = s.rstrip("？?。！!")
                                    if s_np != s and is_usable_short(s_np):
                                        yield s_np, True


def iter_fineweb(raw_dir: Path, subdir: str, emit_short: bool) -> Iterator[tuple[str, bool]]:
    for p in sorted(glob.glob(str(raw_dir / subdir / "*.parquet"))):
        pf = pq.ParquetFile(p)
        for batch in pf.iter_batches(batch_size=4096, columns=["text"]):
            for txt in batch.column("text").to_pylist():
                doc = clean_text(txt)
                if is_usable_doc(doc):
                    yield doc, False
                    if emit_short:
                        # Extract up to 2 short natural sentences from the document
                        extracted = 0
                        for seg in RE_SENT_SPLIT.split(doc[:1024]):
                            seg = seg.strip()
                            if is_usable_short(seg):
                                yield seg, True
                                extracted += 1
                                if extracted >= 2:
                                    break


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw-dir", type=Path, default=BASE_DIR / "data" / "raw")
    ap.add_argument("--out-dir", type=Path, default=BASE_DIR / "data_v2")
    ap.add_argument("--preset", choices=["v1", "v2"], default="v2")
    ap.add_argument("--max-chars-scale", type=float, default=1.0, help="Scale domain char caps (<1.0 for smoke tests)")
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(42)

    if args.preset == "v1":
        emit_short = False
        domains = [
            ("zhihu", lambda: iter_zhihu(args.raw_dir, False), 700_000_000, 0.015),
            ("smoltalk", lambda: iter_smoltalk(args.raw_dir, "v1", False), 500_000_000, 0.030),
            ("fw45", lambda: iter_fineweb(args.raw_dir, "fw45", False), 320_000_000, 0.025),
            ("fw34", lambda: iter_fineweb(args.raw_dir, "fw34", False), 500_000_000, 0.015),
        ]
    else:
        # v2: ~40% real human Zhihu Q&A, ~43% clean FineWeb-Edu, ~17% focused coding/everyday smoltalk
        # Target ~2.1B chars (~1.9B student tokens) when full v2 shards are present
        emit_short = True
        domains = [
            ("zhihu", lambda: iter_zhihu(args.raw_dir, True), 900_000_000, 0.012),
            ("smoltalk", lambda: iter_smoltalk(args.raw_dir, "v2", True), 380_000_000, 0.035),
            ("fw45", lambda: iter_fineweb(args.raw_dir, "fw45", True), 350_000_000, 0.025),
            ("fw34", lambda: iter_fineweb(args.raw_dir, "fw34", True), 650_000_000, 0.012),
        ]

    buckets_dir = args.out_dir / "train_buckets"
    buckets_dir.mkdir(parents=True, exist_ok=True)
    n_buckets = 32
    val_path = args.out_dir / "val_docs.txt"
    spm_path = args.out_dir / "spm_train.txt"

    stats: dict[str, dict[str, int]] = {}
    spm_chars = 0
    spm_char_budget = int(45_000_000 * max(0.3, min(1.0, args.max_chars_scale)))

    bucket_files = [
        open(buckets_dir / f"bucket_{i:02d}.txt", "w", encoding="utf-8", buffering=512 * 1024)
        for i in range(n_buckets)
    ]
    try:
        with (
            open(val_path, "w", encoding="utf-8", buffering=1024 * 1024) as f_va,
            open(spm_path, "w", encoding="utf-8", buffering=1024 * 1024) as f_spm,
        ):
            for name, it_fn, base_cap, spm_prob in domains:
                char_cap = int(base_cap * args.max_chars_scale)
                eff_spm_prob = min(1.0, spm_prob / max(0.01, args.max_chars_scale))
                # ~4% of total chars == ~25-30% of <BOS> document starts as natural short utterances
                short_cap = int(char_cap * 0.04) if emit_short else 0
                tr_docs = va_docs = tr_chars = va_chars = short_docs = short_chars = 0
                for doc, is_short in it_fn():
                    if tr_chars + va_chars >= char_cap:
                        break
                    if is_short:
                        if short_chars >= short_cap or rng.random() > 0.35:
                            continue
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
                        if is_short:
                            short_docs += 1
                            short_chars += len(doc)
                        elif spm_chars < spm_char_budget and rng.random() < eff_spm_prob:
                            for line in doc.split("\n"):
                                line = line.strip()
                                if len(line) >= 8:
                                    f_spm.write(split_cjk_for_spm(line[:1500]) + "\n")
                                    spm_chars += len(line[:1500])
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
    finally:
        for bf in bucket_files:
            bf.close()

    tot_tr = sum(v["train_chars"] for v in stats.values())
    tot_va = sum(v["val_chars"] for v in stats.values())
    tot_short = sum(v["short_chars"] for v in stats.values())
    summary = {
        "preset": args.preset,
        "domains": stats,
        "total_train_chars": tot_tr,
        "total_short_chars": tot_short,
        "total_val_chars": tot_va,
        "spm_sample_chars": spm_chars,
    }
    with open(args.out_dir / "corpus_stats.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print(
        f"TOTAL ({args.preset}): train={tot_tr/1e6:.1f}M chars (short={tot_short/1e6:.1f}M, "
        f"{100.0*tot_short/max(1,tot_tr):.1f}%) | val={tot_va/1e6:.1f}M chars | spm={spm_chars/1e6:.1f}M chars"
    )


if __name__ == "__main__":
    main()
