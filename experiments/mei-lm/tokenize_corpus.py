#!/usr/bin/env python3
"""Parallel document-shuffled tokenization of train_buckets / val_docs.txt into uint16 .bin shards."""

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
BOS_ID = 1
EOS_ID = 2

_SP: spm.SentencePieceProcessor | None = None


def _init_worker(model_path: str) -> None:
    global _SP
    _SP = spm.SentencePieceProcessor(model_file=model_path)


def _encode_chunk(docs: list[str]) -> bytes:
    assert _SP is not None
    ids_list = _SP.encode(docs, out_type=int)
    total = sum(len(x) + 2 for x in ids_list)
    arr = np.empty(total, dtype=np.uint16)
    pos = 0
    for ids in ids_list:
        arr[pos] = BOS_ID
        n = len(ids)
        arr[pos + 1 : pos + 1 + n] = ids
        arr[pos + 1 + n] = EOS_ID
        pos += n + 2
    return arr.tobytes()


def tokenize_buckets(
    src_paths: list[Path],
    dst_path: Path,
    tok_model: Path,
    shuffle_docs: bool,
    workers: int = 8,
) -> int:
    t0 = time.time()
    rng = random.Random(42)
    total_tokens = 0
    total_docs = 0

    with (
        ProcessPoolExecutor(max_workers=workers, initializer=_init_worker, initargs=(str(tok_model),)) as ex,
        open(dst_path, "wb", buffering=8 * 1024 * 1024) as out_f,
    ):
        for bi, src_path in enumerate(src_paths):
            with open(src_path, "r", encoding="utf-8") as f:
                raw = f.read()
            docs = [d for d in raw.split(RS) if d]
            del raw
            if shuffle_docs:
                rng.shuffle(docs)
            total_docs += len(docs)
            chunk_size = 2048
            chunks = [docs[i : i + chunk_size] for i in range(0, len(docs), chunk_size)]
            del docs
            for buf in ex.map(_encode_chunk, chunks):
                out_f.write(buf)
                total_tokens += len(buf) // 2
            if (bi + 1) % 4 == 0 or (bi + 1) == len(src_paths):
                print(
                    f"  [{bi + 1:2d}/{len(src_paths)}] docs={total_docs:,} tokens={total_tokens / 1e6:.2f}M ({time.time() - t0:.1f}s)",
                    flush=True,
                )
    print(f"Wrote {dst_path}: {total_tokens:,} uint16 tokens ({dst_path.stat().st_size / 1e6:.1f} MB)", flush=True)
    return total_tokens


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=Path, default=BASE_DIR / "data_v2")
    ap.add_argument("--tok-model", type=Path, default=BASE_DIR / "out" / "tokenizer_12k" / "tokenizer.model")
    ap.add_argument("--workers", type=int, default=min(10, os.cpu_count() or 4))
    args = ap.parse_args()

    n_val = tokenize_buckets(
        [args.data_dir / "val_docs.txt"],
        args.data_dir / "val.bin",
        args.tok_model,
        shuffle_docs=False,
        workers=max(1, min(8, args.workers)),
    )
    buckets = sorted((args.data_dir / "train_buckets").glob("bucket_*.txt"))
    assert buckets, f"No train_buckets/bucket_*.txt found in {args.data_dir}; run prepare_data.py first"
    n_train = tokenize_buckets(
        buckets,
        args.data_dir / "train.bin",
        args.tok_model,
        shuffle_docs=True,
        workers=max(1, args.workers),
    )
    with open(args.data_dir / "token_stats.json", "w", encoding="utf-8") as f:
        json.dump({"train_tokens": n_train, "val_tokens": n_val, "tok_model": str(args.tok_model)}, f, indent=2)


if __name__ == "__main__":
    main()
