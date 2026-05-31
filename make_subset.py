"""Build the ONE shared image subset + train/val/test split for every model.

The professor's consistency requirement (#4) means every model must train and be
evaluated on the *same* images. This script samples a fixed subset from the full
Places365-standard small set and writes three manifests:

    subset/train.txt   (default 80%)
    subset/val.txt     (default 10%)   - monitoring during training
    subset/test.txt    (default 10%)   - held-out, the common eval set for ALL
                                          models (incl. the no-train SD img2img
                                          baseline). PSNR/SSIM are reported here.

Each manifest line is an image path relative to --data-root, e.g.
    data_256_standard/a/airfield/00000123.jpg

Design notes:
  * Stdlib only (no torch/cv2/skimage) so it runs in any environment.
  * Deterministic given --seed: sampling AND split are reproducible.
  * Stratified across categories by default so the subset stays diverse.
  * --force-include lets you pin specific images (e.g. the "zebra" progression
    image) into a chosen split so it appears in every model's outputs.

Usage:
    python make_subset.py --subset-size 8000
    python make_subset.py --subset-size 8000 \\
        --force-include data_256_standard/s/savanna/00001234.jpg
"""

from __future__ import annotations

import argparse
import json
import os
import random
from typing import Dict, List

IMAGE_EXTS = (".jpg", ".jpeg", ".png")


def find_images(images_root: str, data_root: str) -> Dict[str, List[str]]:
    """Walk the dataset and group image paths (relative to data_root) by category.

    Category key is the immediate parent directory name (the Places365 class),
    which keeps stratification meaningful.
    """
    by_category: Dict[str, List[str]] = {}
    for dirpath, _dirnames, filenames in os.walk(images_root):
        imgs = [f for f in filenames if f.lower().endswith(IMAGE_EXTS)]
        if not imgs:
            continue
        category = os.path.basename(dirpath.rstrip("/"))
        rel_dir = os.path.relpath(dirpath, data_root)
        for f in sorted(imgs):
            by_category.setdefault(category, []).append(os.path.join(rel_dir, f))
    return by_category


def stratified_sample(
    by_category: Dict[str, List[str]],
    n: int,
    rng: random.Random,
    pinned: List[str],
) -> List[str]:
    """Round-robin across categories for a diverse, deterministic subset.

    Pinned paths are guaranteed to be included and counted toward n.
    """
    pinned_set = set(pinned)
    pools: Dict[str, List[str]] = {}
    for cat, paths in by_category.items():
        shuffled = [p for p in paths if p not in pinned_set]
        rng.shuffle(shuffled)
        pools[cat] = shuffled

    chosen: List[str] = list(dict.fromkeys(pinned))  # de-dupe, preserve order
    categories = sorted(pools.keys())
    rng.shuffle(categories)

    target = min(n, sum(len(p) for p in pools.values()) + len(chosen))
    while len(chosen) < target:
        progressed = False
        for cat in categories:
            if len(chosen) >= target:
                break
            if pools[cat]:
                chosen.append(pools[cat].pop())
                progressed = True
        if not progressed:
            break
    return chosen[:n] if len(chosen) >= n else chosen


def split_train_val_test(
    items: List[str],
    val_frac: float,
    test_frac: float,
    rng: random.Random,
    pinned: List[str],
    pinned_split: str,
) -> Dict[str, List[str]]:
    """Shuffle then split. Pinned items are forced into ``pinned_split``."""
    pinned_set = set(pinned)
    pool = [x for x in items if x not in pinned_set]
    rng.shuffle(pool)

    n = len(items)
    n_val = int(round(n * val_frac))
    n_test = int(round(n * test_frac))

    splits: Dict[str, List[str]] = {"train": [], "val": [], "test": []}
    # Reserve room in the pinned split for forced items.
    forced = [x for x in items if x in pinned_set]
    splits[pinned_split].extend(forced)

    quotas = {"val": n_val, "test": n_test}
    quotas["train"] = n - n_val - n_test
    # Forced items already consume part of their split's quota.
    quotas[pinned_split] = max(0, quotas[pinned_split] - len(forced))

    cursor = 0
    for name in ("test", "val", "train"):
        take = quotas[name]
        splits[name].extend(pool[cursor:cursor + take])
        cursor += take
    # Any rounding remainder goes to train.
    if cursor < len(pool):
        splits["train"].extend(pool[cursor:])
    return splits


def write_manifest(path: str, header: str, paths: List[str]) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w") as f:
        f.write(f"# {header}\n")
        for p in paths:
            f.write(p + "\n")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Build the shared colorization subset + split.")
    p.add_argument("--data-root", type=str, default="./data")
    p.add_argument(
        "--images-subdir", type=str, default="data_256_standard",
        help="Subdirectory under --data-root holding the class folders.",
    )
    p.add_argument("--out-dir", type=str, default="./subset")
    p.add_argument("--subset-size", type=int, default=8000)
    p.add_argument("--val-frac", type=float, default=0.10)
    p.add_argument("--test-frac", type=float, default=0.10)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument(
        "--no-stratify", action="store_true",
        help="Plain random sampling instead of round-robin across categories.",
    )
    p.add_argument(
        "--force-include", type=str, nargs="*", default=[],
        help="Image paths (relative to --data-root) to pin into the subset.",
    )
    p.add_argument(
        "--pinned-split", type=str, default="test", choices=["train", "val", "test"],
        help="Which split forced-include images land in (default: test).",
    )
    return p.parse_args()


def main() -> None:
    args = parse_args()
    rng = random.Random(args.seed)
    images_root = os.path.join(args.data_root, args.images_subdir)
    if not os.path.isdir(images_root):
        raise FileNotFoundError(f"Image root not found: {images_root}")

    print(f"Scanning {images_root} ...")
    by_category = find_images(images_root, args.data_root)
    total = sum(len(v) for v in by_category.values())
    print(f"Found {total} images across {len(by_category)} categories.")

    # Validate forced-include paths exist.
    for rel in args.force_include:
        if not os.path.isfile(os.path.join(args.data_root, rel)):
            raise FileNotFoundError(f"--force-include path not found: {rel}")

    if args.no_stratify:
        flat = [p for paths in by_category.values() for p in paths]
        pinned_set = set(args.force_include)
        rng.shuffle(flat)
        chosen = list(dict.fromkeys(args.force_include))
        chosen += [p for p in flat if p not in pinned_set][: max(0, args.subset_size - len(chosen))]
    else:
        chosen = stratified_sample(by_category, args.subset_size, rng, args.force_include)

    if len(chosen) < args.subset_size:
        print(f"WARNING: only {len(chosen)} images available (< {args.subset_size}).")

    splits = split_train_val_test(
        chosen, args.val_frac, args.test_frac, rng, args.force_include, args.pinned_split
    )

    hdr = f"seed={args.seed} subset_size={len(chosen)} stratified={not args.no_stratify}"
    write_manifest(os.path.join(args.out_dir, "train.txt"), f"train | {hdr}", splits["train"])
    write_manifest(os.path.join(args.out_dir, "val.txt"), f"val | {hdr}", splits["val"])
    write_manifest(os.path.join(args.out_dir, "test.txt"), f"test | {hdr}", splits["test"])

    meta = {
        "seed": args.seed,
        "data_root": args.data_root,
        "images_subdir": args.images_subdir,
        "subset_size_requested": args.subset_size,
        "subset_size_actual": len(chosen),
        "val_frac": args.val_frac,
        "test_frac": args.test_frac,
        "stratified": not args.no_stratify,
        "force_include": args.force_include,
        "pinned_split": args.pinned_split,
        "counts": {k: len(v) for k, v in splits.items()},
        "num_categories": len(by_category),
    }
    with open(os.path.join(args.out_dir, "meta.json"), "w") as f:
        json.dump(meta, f, indent=2, sort_keys=True)

    print(
        f"Wrote split to {args.out_dir}/  "
        f"train={len(splits['train'])} val={len(splits['val'])} test={len(splits['test'])}"
    )
    print(f"Metadata: {os.path.join(args.out_dir, 'meta.json')}")


if __name__ == "__main__":
    main()
