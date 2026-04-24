"""
CNN-Powered GPU-Enabled Image Deduplicator
==========================================
Uses a pretrained ResNet50 to extract image embeddings, then clusters
near-duplicates via cosine similarity. Runs on CUDA if available.

Dependencies:
    pip install torch torchvision Pillow numpy scikit-learn tqdm

Usage:
    python image_deduper.py --dir ./images
    python image_deduper.py --dir ./images --threshold 0.97 --action move --out ./duplicates
    python image_deduper.py --dir ./images --threshold 0.95 --action delete --dry-run
"""

import os
import sys
import shutil
import argparse
import hashlib
from pathlib import Path
from collections import defaultdict

import numpy as np
from PIL import Image
from tqdm import tqdm

import torch
import torch.nn as nn
import torchvision.models as models
import torchvision.transforms as transforms
from sklearn.metrics.pairwise import cosine_similarity


# ── Constants ────────────────────────────────────────────────────────────────

SUPPORTED_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tiff", ".tif"}

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD  = [0.229, 0.224, 0.225]


# ── Model ────────────────────────────────────────────────────────────────────

class EmbeddingExtractor(nn.Module):
    """ResNet50 with the classification head removed — outputs 2048-d embeddings."""

    def __init__(self):
        super().__init__()
        backbone = models.resnet50(weights=models.ResNet50_Weights.DEFAULT)
        # Drop the final FC layer; keep up to the global average pool
        self.features = nn.Sequential(*list(backbone.children())[:-1])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            feats = self.features(x)          # (B, 2048, 1, 1)
            feats = feats.flatten(1)           # (B, 2048)
            feats = nn.functional.normalize(feats, dim=1)  # L2-normalise
        return feats


# ── Helpers ───────────────────────────────────────────────────────────────────

def get_device() -> torch.device:
    if torch.cuda.is_available():
        dev = torch.device("cuda")
        name = torch.cuda.get_device_name(0)
        print(f"[device] GPU detected: {name}")
    else:
        dev = torch.device("cpu")
        print("[device] No GPU found — running on CPU (will be slower)")
    return dev


def collect_images(directory: Path) -> list[Path]:
    paths = [
        p for p in directory.rglob("*")
        if p.suffix.lower() in SUPPORTED_EXTS and p.is_file()
    ]
    return sorted(paths)


def fast_md5_duplicates(paths: list[Path]) -> tuple[list[Path], dict[str, list[Path]]]:
    """
    First pass: cheap exact-duplicate detection via MD5.
    Returns (unique_paths_for_cnn, exact_duplicate_groups).
    """
    seen: dict[str, Path] = {}
    exact_groups: dict[str, list[Path]] = defaultdict(list)

    unique: list[Path] = []
    for p in tqdm(paths, desc="MD5 exact-dup scan", unit="img"):
        digest = hashlib.md5(p.read_bytes()).hexdigest()
        if digest in seen:
            exact_groups[digest].append(p)
        else:
            seen[digest] = p
            exact_groups[digest].append(p)
            unique.append(p)

    # Only return groups that are actually duplicated
    dups = {k: v for k, v in exact_groups.items() if len(v) > 1}
    return unique, dups


def build_transform() -> transforms.Compose:
    return transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])


def extract_embeddings(
    paths: list[Path],
    model: EmbeddingExtractor,
    device: torch.device,
    batch_size: int = 32,
) -> np.ndarray:
    """Return (N, 2048) float32 array of L2-normalised embeddings."""
    transform = build_transform()
    model.eval()
    model.to(device)

    all_embeddings: list[np.ndarray] = []

    for i in tqdm(range(0, len(paths), batch_size), desc="CNN embeddings", unit="batch"):
        batch_paths = paths[i : i + batch_size]
        tensors = []

        for p in batch_paths:
            try:
                img = Image.open(p).convert("RGB")
                tensors.append(transform(img))
            except Exception as e:
                print(f"\n[warn] Could not load {p.name}: {e} — skipping")
                tensors.append(torch.zeros(3, 224, 224))  # placeholder

        batch = torch.stack(tensors).to(device)
        embs = model(batch).cpu().numpy()
        all_embeddings.append(embs)

    return np.vstack(all_embeddings)


def find_near_duplicate_groups(
    paths: list[Path],
    embeddings: np.ndarray,
    threshold: float,
) -> list[list[Path]]:
    """
    Union-Find approach: connect images whose cosine similarity >= threshold.
    Returns a list of groups (each group >= 2 images).
    """
    n = len(paths)

    # Union-Find
    parent = list(range(n))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(x, y):
        parent[find(x)] = find(y)

    # Compute pairwise cosine similarity in blocks to avoid OOM on large sets
    block = 512
    for i in tqdm(range(0, n, block), desc="Similarity scan", unit="block"):
        i_end = min(i + block, n)
        sims = cosine_similarity(embeddings[i:i_end], embeddings)  # (block, n)
        for local_idx, row in enumerate(sims):
            global_i = i + local_idx
            matches = np.where(row >= threshold)[0]
            for j in matches:
                if j != global_i:
                    union(global_i, j)

    # Collect groups
    groups: dict[int, list[int]] = defaultdict(list)
    for idx in range(n):
        groups[find(idx)].append(idx)

    return [
        [paths[idx] for idx in members]
        for members in groups.values()
        if len(members) >= 2
    ]


def pick_keeper(group: list[Path]) -> Path:
    """Keep the largest file (best quality heuristic)."""
    return max(group, key=lambda p: p.stat().st_size)


def apply_action(
    groups: list[list[Path]],
    action: str,
    out_dir: Path | None,
    dry_run: bool,
) -> None:
    removed = 0
    for group in groups:
        keeper = pick_keeper(group)
        dupes  = [p for p in group if p != keeper]

        print(f"\n  ✔ keep  → {keeper.name}  ({keeper.stat().st_size // 1024} KB)")
        for d in dupes:
            print(f"  ✗ {action:<5} → {d.name}  ({d.stat().st_size // 1024} KB)")

        if dry_run:
            continue

        for d in dupes:
            if action == "delete":
                d.unlink()
            elif action == "move" and out_dir:
                out_dir.mkdir(parents=True, exist_ok=True)
                shutil.move(str(d), out_dir / d.name)
            removed += 1

    if not dry_run:
        verb = "deleted" if action == "delete" else "moved"
        print(f"\n[done] {removed} duplicate(s) {verb}.")


# ── CLI ───────────────────────────────────────────────────────────────────────

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="CNN-powered near-duplicate image detector (GPU-accelerated)"
    )
    p.add_argument("--dir",       type=Path, required=True,  help="Directory to scan")
    p.add_argument("--threshold", type=float, default=0.97,
                   help="Cosine similarity threshold (0–1). Default: 0.97")
    p.add_argument("--batch",     type=int,  default=8,      help="CNN batch size")
    p.add_argument("--action",    choices=["report", "move", "delete"], default="report",
                   help="What to do with duplicates (default: report)")
    p.add_argument("--out",       type=Path, default=None,
                   help="Destination directory when --action=move")
    p.add_argument("--dry-run",   action="store_true",
                   help="Preview actions without making any changes")
    p.add_argument("--skip-exact", action="store_true",
                   help="Skip the fast MD5 exact-duplicate pass")
    return p.parse_args()


def main() -> None:
    args = parse_args()

    if not args.dir.is_dir():
        sys.exit(f"[error] Not a directory: {args.dir}")
    if args.action == "move" and args.out is None:
        sys.exit("[error] --action=move requires --out <directory>")

    print(f"\n{'='*56}")
    print(f"  Image Deduplicator  |  threshold={args.threshold}")
    print(f"{'='*56}\n")

    # 1. Collect images
    all_paths = collect_images(args.dir)
    if not all_paths:
        sys.exit("[info] No supported images found.")
    print(f"[scan] Found {len(all_paths)} image(s) in {args.dir}\n")

    # 2. Exact duplicates (cheap MD5 pass)
    exact_groups: dict[str, list[Path]] = {}
    cnn_paths = all_paths

    if not args.skip_exact:
        cnn_paths, exact_groups = fast_md5_duplicates(all_paths)
        if exact_groups:
            print(f"\n[exact] {sum(len(v)-1 for v in exact_groups.values())} "
                  f"exact duplicate(s) found across {len(exact_groups)} group(s)")

    # 3. CNN near-duplicate pass
    device = get_device()
    model  = EmbeddingExtractor()

    print(f"\n[model] Loading ResNet50 weights …")
    embeddings = extract_embeddings(cnn_paths, model, device, batch_size=args.batch)

    # 4. Find near-duplicate groups
    near_groups = find_near_duplicate_groups(cnn_paths, embeddings, args.threshold)

    # 5. Merge exact + near groups for reporting
    all_groups = list(exact_groups.values()) + near_groups

    total_dupes = sum(len(g) - 1 for g in all_groups)
    print(f"\n[result] {len(all_groups)} duplicate group(s) | "
          f"{total_dupes} redundant file(s) | "
          f"{'DRY RUN — no changes made' if args.dry_run else f'action={args.action}'}\n")

    if not all_groups:
        print("  No duplicates found. Your image set is clean!")
        return

    if args.action == "report":
        for i, group in enumerate(all_groups, 1):
            keeper = pick_keeper(group)
            print(f"  Group {i:03d}:")
            for p in group:
                tag = "KEEP" if p == keeper else "DUP "
                print(f"    [{tag}] {p}")
    else:
        apply_action(all_groups, args.action, args.out, args.dry_run)


if __name__ == "__main__":
    main()