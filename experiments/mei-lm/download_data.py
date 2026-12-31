#!/usr/bin/env python3
"""Download open Chinese + ZH/EN coding parquet shards for Mei-LM v2 training.

Supports both direct huggingface.co (fast on Google Colab US/global VMs) and
mirror endpoints via `--base-url https://hf-mirror.com`. Resumes/skips files
that already exist locally with non-zero size.
"""

from __future__ import annotations

import argparse
import os
import subprocess
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

ZHIHU_SHARDS = [
    ("00000.parquet", "datasets/wangrui6/Zhihu-KOL/resolve/main/data/train-00000-of-00005-a1278ede4e8c5cdb.parquet"),
    ("00001.parquet", "datasets/wangrui6/Zhihu-KOL/resolve/main/data/train-00001-of-00005-1fc2da944397e9c2.parquet"),
    ("00002.parquet", "datasets/wangrui6/Zhihu-KOL/resolve/main/data/train-00002-of-00005-68ced004a1458143.parquet"),
    ("00003.parquet", "datasets/wangrui6/Zhihu-KOL/resolve/main/data/train-00003-of-00005-1dae36b67c12169f.parquet"),
    ("00004.parquet", "datasets/wangrui6/Zhihu-KOL/resolve/main/data/train-00004-of-00005-c374cc9fbda9fda7.parquet"),
]

# Focused on ZH/EN coding + everyday concise Q&A (deliberately omitting verbose AI prose)
SMOLTALK_V2_FILES = [
    "coding.parquet",
    "everyday.parquet",
    "advice-seeking.parquet",
    "information-seeking.parquet",
    "data-analysis.parquet",
    "document-qa.parquet",
]


def build_manifest(preset: str, base_url: str, raw_dir: Path) -> list[tuple[str, Path]]:
    base = base_url.rstrip("/")
    tasks: list[tuple[str, Path]] = []

    if preset == "smoke":
        n_zhihu, smol_files, n_fw45, n_fw34 = 1, ["coding.parquet", "everyday.parquet"], 4, 1
    elif preset == "v1":
        n_zhihu = 3
        smol_files = [
            "advice-seeking.parquet",
            "brainstorming.parquet",
            "coding.parquet",
            "creative-writing.parquet",
            "editing.parquet",
            "everyday.parquet",
        ]
        n_fw45, n_fw34 = 20, 4
    elif preset == "v2":
        n_zhihu, smol_files, n_fw45, n_fw34 = 5, SMOLTALK_V2_FILES, 30, 10
    else:
        raise ValueError(f"Unknown preset: {preset}")

    for local_name, rel in ZHIHU_SHARDS[:n_zhihu]:
        tasks.append((f"{base}/{rel}", raw_dir / "zhihu" / local_name))

    for fname in smol_files:
        tasks.append((
            f"{base}/datasets/opencsg/smoltalk-chinese/resolve/main/{fname}",
            raw_dir / "smoltalk" / fname,
        ))

    for i in range(n_fw45):
        tasks.append((
            f"{base}/datasets/opencsg/Fineweb-Edu-Chinese-V2.1/resolve/main/4_5/{i:06d}.parquet",
            raw_dir / "fw45" / f"{i:06d}.parquet",
        ))

    for i in range(n_fw34):
        tasks.append((
            f"{base}/datasets/opencsg/Fineweb-Edu-Chinese-V2.1/resolve/main/3_4/{i:06d}.parquet",
            raw_dir / "fw34" / f"{i:06d}.parquet",
        ))

    return tasks


def download_one(url: str, dst: Path) -> tuple[Path, str]:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() and dst.stat().st_size > 100_000:
        return dst, f"skip ({dst.stat().st_size / 1e6:.1f} MB)"

    tmp = dst.with_suffix(".parquet.part")
    cmd = [
        "curl",
        "-fSL",
        "--retry",
        "5",
        "--retry-delay",
        "3",
        "--connect-timeout",
        "30",
        "-o",
        str(tmp),
        url,
    ]
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    os.replace(tmp, dst)
    return dst, f"ok ({dst.stat().st_size / 1e6:.1f} MB)"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--preset", choices=["smoke", "v1", "v2"], default="v2")
    ap.add_argument("--base-url", type=str, default="https://huggingface.co")
    ap.add_argument("--raw-dir", type=Path, default=BASE_DIR / "data" / "raw")
    ap.add_argument("--dict-8105", type=Path, default=BASE_DIR.parent.parent / "data" / "raw" / "rime-ice" / "cn_dicts" / "8105.dict.yaml")
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()

    if not args.dict_8105.exists() or args.dict_8105.stat().st_size < 50_000:
        args.dict_8105.parent.mkdir(parents=True, exist_ok=True)
        print(f"Downloading 8105.dict.yaml -> {args.dict_8105}", flush=True)
        subprocess.run(
            [
                "curl", "-fSL", "--retry", "5", "-o", str(args.dict_8105),
                "https://raw.githubusercontent.com/iDvel/rime-ice/main/cn_dicts/8105.dict.yaml",
            ],
            check=True,
        )

    tasks = build_manifest(args.preset, args.base_url, args.raw_dir)
    print(f"Downloading {len(tasks)} parquet shards (preset={args.preset}, base={args.base_url}) -> {args.raw_dir}")

    done = 0
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(download_one, url, dst): (url, dst) for url, dst in tasks}
        for fut in as_completed(futs):
            dst, status = fut.result()
            done += 1
            if done % 5 == 0 or done == len(tasks) or status.startswith("ok"):
                print(f"  [{done:2d}/{len(tasks)}] {dst.parent.name}/{dst.name}: {status}", flush=True)

    total_bytes = sum(dst.stat().st_size for _, dst in tasks if dst.exists())
    print(f"All {len(tasks)} shards ready ({total_bytes / 1e9:.2f} GB).")


if __name__ == "__main__":
    main()
