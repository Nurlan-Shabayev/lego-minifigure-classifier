"""Get the metadata and images, pick the top categories and split the data.

python -m minifig.data --images-zip path/to/images.zip
python -m minifig.data --download-images
"""

from __future__ import annotations

import argparse
import json
import re
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import requests
from sklearn.model_selection import StratifiedGroupKFold, train_test_split

from minifig import config

BASE_NUMBER = re.compile(r"^([a-z]+\d+)")


def download_metadata(url: str | None = None, dest: Path | None = None) -> Path:
    url = url or config.METADATA_URL
    dest = dest or config.METADATA_FILE
    if dest.exists():
        print(f"metadata: using {dest}")
        return dest
    if not url:
        raise SystemExit(f"no metadata: put minifigs.json in {dest.parent} or pass --metadata-url")
    print(f"metadata: downloading {url}")
    response = requests.get(url, timeout=60)
    response.raise_for_status()
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(response.text, encoding="utf-8")
    return dest


def load_metadata(path: Path | None = None) -> pd.DataFrame:
    path = path or config.METADATA_FILE
    return pd.DataFrame(json.loads(path.read_text(encoding="utf-8")))


def extract_images(zip_path: Path, dest: Path | None = None) -> None:
    """The zip holds an images/ folder, so it is extracted next to minifigs.json."""
    dest = dest or config.RAW_DIR
    print(f"images: extracting {zip_path}")
    with zipfile.ZipFile(zip_path) as zf:
        zf.extractall(dest)


def _fetch_one(url: str, dest: Path, retries: int = 3) -> bool:
    if dest.exists():
        return True
    for attempt in range(retries):
        try:
            r = requests.get(url, timeout=30)
            if r.status_code == 200 and r.content:
                dest.write_bytes(r.content)
                return True
        except requests.RequestException:
            pass
        time.sleep(1 + attempt)
    return False


def download_images(meta: pd.DataFrame, dest: Path | None = None, workers: int = 8) -> int:
    """Fetch every image from img_url. Files that already exist are skipped."""
    dest = dest or config.RAW_DIR
    rows = meta.dropna(subset=["img_url", "img_local_path"])
    jobs = [(u, dest / p) for u, p in zip(rows["img_url"], rows["img_local_path"])]
    for _, path in jobs:
        path.parent.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(workers) as pool:
        ok = sum(pool.map(lambda job: _fetch_one(*job), jobs))
    print(f"images: {ok}/{len(jobs)} available")
    return ok


def base_number(minifig_number: str | float, fallback: str) -> str:
    """OLD009 and OLD009A are variants of one figure, so they share a group."""
    if not isinstance(minifig_number, str):
        return fallback
    m = BASE_NUMBER.match(minifig_number.strip().lower())
    return m.group(1) if m else minifig_number.strip().lower()


OTHER = "Other theme"


def build_table(
    meta: pd.DataFrame,
    top_k: int = config.TOP_K,
    raw_dir: Path | None = None,
    other: bool = False,
    holdout: list[str] | None = None,
    holdout_count: int = 8,
    other_max: int = 3000,
    seed: int = config.RANDOM_STATE,
) -> pd.DataFrame:
    """Keep the top_k themes. With other=True the rest becomes one more class.

    Some themes are held out completely: they are in no class and in no split
    used for training or model choice, so they test how the model handles a
    theme it has never seen. Lord of the Rings is always among them if present.
    """
    raw_dir = raw_dir or config.RAW_DIR
    df = meta.dropna(subset=["img_local_path", "category"]).copy()
    df["image"] = df["img_local_path"].astype(str).str.replace("\\", "/", regex=False)
    exists = df["image"].map(lambda p: (raw_dir / p).exists())
    if (~exists).any():
        print(f"table: dropping {int((~exists).sum())} rows without an image file")
    df = df[exists]
    df["theme"] = df["category"]
    df["group"] = [base_number(n, f"id{i}") for n, i in zip(df["minifig_number"], df["id"])]

    counts = df["category"].value_counts()
    top = list(counts.head(top_k).index)
    rest = [c for c in counts.index if c not in top]
    if not other:
        df = df[df["category"].isin(top)].copy()
        labels = sorted(top)
        df["label"] = df["category"].map({c: i for i, c in enumerate(labels)})
        return df[COLUMNS].reset_index(drop=True)

    held = pick_holdout(rest, counts, holdout, holdout_count, seed)
    labels = sorted(top) + [OTHER]
    known = df[df["category"].isin(top)].copy()
    others = df[df["category"].isin(rest) & ~df["category"].isin(held)].copy()
    if len(others) > other_max:
        others = others.sample(other_max, random_state=seed)
    others["category"] = OTHER
    unknown = df[df["category"].isin(held)].copy()
    out = pd.concat([known, others, unknown])
    out["label"] = out["category"].map({c: i for i, c in enumerate(labels)}).fillna(-1).astype(int)
    print(f"table: {len(known)} known, {len(others)} other, {len(unknown)} held out from {len(held)} themes")
    return out[COLUMNS].reset_index(drop=True)


COLUMNS = ["id", "minifig_number", "name", "theme", "category", "label", "group", "image"]


def pick_holdout(rest, counts, holdout, count, seed) -> list[str]:
    """Explicit themes, any Lord of the Rings theme, then random ones with at least 15 photos."""
    lower = {c.lower(): c for c in rest}
    held = [lower[h.lower()] for h in (holdout or []) if h.lower() in lower]
    held += [c for c in rest if "lord of the rings" in c.lower() and c not in held]
    pool = [c for c in rest if c not in held and counts[c] >= 15]
    rng = np.random.default_rng(seed)
    extra = max(0, count - len(held))
    held += list(rng.choice(pool, size=min(extra, len(pool)), replace=False)) if pool and extra else []
    return sorted(held)


def split_table(
    df: pd.DataFrame,
    how: str = "group",
    valid_share: float = config.VALID_SHARE,
    test_share: float = config.TEST_SHARE,
    seed: int = config.RANDOM_STATE,
) -> pd.DataFrame:
    """Add a split column. 'group' keeps all variants of a figure in one split.

    Rows with label -1 are held-out themes: their split is 'unknown'.
    """
    out = df.copy()
    out["split"] = "unknown"
    df = out[out["label"] >= 0].copy()
    df["split"] = "train"
    if how == "random":
        rest, test = train_test_split(df.index, test_size=test_share, stratify=df["label"], random_state=seed)
        share = valid_share / (1 - test_share)
        _, valid = train_test_split(rest, test_size=share, stratify=df.loc[rest, "label"], random_state=seed)
    elif how == "group":
        test = _one_group_fold(df, test_share, seed)
        rest = df.index.difference(test)
        valid = _one_group_fold(df.loc[rest], valid_share / (1 - test_share), seed)
    else:
        raise ValueError(f"unknown split: {how}")
    df.loc[test, "split"] = "test"
    df.loc[valid, "split"] = "valid"
    out.loc[df.index, "split"] = df["split"]
    return out


def _one_group_fold(df: pd.DataFrame, share: float, seed: int) -> pd.Index:
    n_splits = max(2, int(round(1 / share)))
    folds = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    _, idx = next(folds.split(df, df["label"], groups=df["group"]))
    return df.index[idx]


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metadata-url", help="where to download minifigs.json from")
    parser.add_argument("--images-zip", type=Path, help="zip with an images/ folder")
    parser.add_argument("--download-images", action="store_true", help="fetch images from img_url")
    parser.add_argument("--top-k", type=int, default=config.TOP_K)
    parser.add_argument("--split", choices=["group", "random"], default="group")
    parser.add_argument("--other-class", action="store_true", help="add an 'Other theme' class from the rest")
    parser.add_argument("--holdout", action="append", help="theme to hold out completely, can be repeated")
    parser.add_argument("--holdout-count", type=int, default=8, help="how many themes to hold out")
    parser.add_argument("--other-max", type=int, default=3000, help="most photos in the Other class")
    args = parser.parse_args(argv)

    config.ensure_dirs()
    meta = load_metadata(download_metadata(args.metadata_url))
    print(f"metadata: {len(meta)} figures, {meta['category'].nunique()} categories")
    if args.images_zip:
        extract_images(args.images_zip)
    if args.download_images:
        download_images(meta)

    table = build_table(
        meta,
        args.top_k,
        other=args.other_class,
        holdout=args.holdout,
        holdout_count=args.holdout_count,
        other_max=args.other_max,
    )
    table = split_table(table, how=args.split)
    table.to_csv(config.SPLITS_FILE, index=False)

    counts = table.pivot_table(index="category", columns="split", values="id", aggfunc="count")
    order = [c for c in ["train", "valid", "test", "unknown"] if c in counts.columns]
    print(counts[order].fillna(0).astype(int).to_string())
    print(f"groups: {table['group'].nunique()} for {len(table)} images")
    _check_no_leak(table)
    print(f"saved {config.SPLITS_FILE}")


def _check_no_leak(table: pd.DataFrame) -> None:
    per_group = table.groupby("group")["split"].nunique()
    shared = int((per_group > 1).sum())
    print(f"groups found in more than one split: {shared}")


if __name__ == "__main__":
    main()
