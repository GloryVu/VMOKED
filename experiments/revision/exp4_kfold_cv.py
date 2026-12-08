#!/usr/bin/env python
"""Experiment 4: K-Fold Cross-Validation with Confidence Intervals (R3.2)
Implements 5-fold video-level cross-validation for VMOKED.

Key design: splits are at VIDEO level (not frame level) to prevent data leakage.

Usage:
    python revision_experiments/exp4_kfold_cv.py \
        --data-dir /path/to/WSDataset \
        --yolo-weights /path/to/yolonas_pretrained.pth \
        --sgs-weights /path/to/sgs_best.pth \
        --output revision_experiments/results/exp4_kfold.json \
        --n-folds 5
"""

import argparse
import json
import os
import sys
import glob
import random
import numpy as np
from collections import defaultdict

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", required=True, help="Root of WSDataset (contains smoke/ and nonsmoke/ video dirs)")
    p.add_argument("--yolo-pretrained", required=True, help="COCO pretrained YOLO-NAS weights for fine-tuning")
    p.add_argument("--sgs-weights", required=True, help="SGS model weights")
    p.add_argument("--output", default="revision_experiments/results/exp4_kfold.json")
    p.add_argument("--n-folds", type=int, default=5)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--yolo-epochs", type=int, default=30)
    p.add_argument("--motion-threshold", type=float, default=0.003)
    p.add_argument("--window-size", type=int, default=7)
    p.add_argument("--step", type=int, default=2)
    return p.parse_args()


def get_video_list(data_dir):
    """Get list of (video_path, label) tuples."""
    videos = []
    smoke_dir = os.path.join(data_dir, "smoke")
    nonsmoke_dir = os.path.join(data_dir, "nonsmoke")

    if os.path.isdir(smoke_dir):
        for vid in sorted(os.listdir(smoke_dir)):
            vid_path = os.path.join(smoke_dir, vid)
            if os.path.isdir(vid_path):
                videos.append((vid_path, "smoke", vid))
    if os.path.isdir(nonsmoke_dir):
        for vid in sorted(os.listdir(nonsmoke_dir)):
            vid_path = os.path.join(nonsmoke_dir, vid)
            if os.path.isdir(vid_path):
                videos.append((vid_path, "nonsmoke", vid))
    return videos


def create_folds(videos, n_folds, seed):
    """Split videos into n_folds at the video level, stratified by class."""
    random.seed(seed)
    smoke_vids = [v for v in videos if v[1] == "smoke"]
    nonsmoke_vids = [v for v in videos if v[1] == "nonsmoke"]
    random.shuffle(smoke_vids)
    random.shuffle(nonsmoke_vids)

    folds = [[] for _ in range(n_folds)]
    for i, v in enumerate(smoke_vids):
        folds[i % n_folds].append(v)
    for i, v in enumerate(nonsmoke_vids):
        folds[i % n_folds].append(v)
    return folds


def train_and_evaluate_fold(fold_idx, train_videos, test_videos, args):
    """Train YOLO-NAS on train split, evaluate VMOKED on test split.

    Returns: dict with P, R, F1, Accuracy for this fold.

    NOTE: This function is a TEMPLATE. You need to implement:
    1. Create YOLO-format dataset from train_videos and test_videos
    2. Fine-tune YOLO-NAS L on train split
    3. Run full VMOKED pipeline on test split
    4. Compute metrics
    """
    print(f"\n{'='*50}")
    print(f"  FOLD {fold_idx + 1}")
    print(f"  Train: {len(train_videos)} videos")
    print(f"  Test:  {len(test_videos)} videos")
    print(f"{'='*50}")

    # ── STEP 1: Prepare YOLO-format dataset for this fold ──
    # Create temporary train/test directories with symlinks or copies
    fold_dir = f"revision_experiments/kfold_data/fold_{fold_idx}"
    os.makedirs(os.path.join(fold_dir, "train", "images"), exist_ok=True)
    os.makedirs(os.path.join(fold_dir, "train", "labels"), exist_ok=True)
    os.makedirs(os.path.join(fold_dir, "test", "images"), exist_ok=True)
    os.makedirs(os.path.join(fold_dir, "test", "labels"), exist_ok=True)

    print(f"  [TODO] Prepare YOLO-format data in {fold_dir}")
    print(f"  [TODO] Train YOLO-NAS L for {args.yolo_epochs} epochs")
    print(f"  [TODO] Run VMOKED pipeline on test split")

    # ── STEP 2: Train YOLO-NAS ──
    # from super_gradients.training import Trainer, models
    # trainer = Trainer(experiment_name=f"fold_{fold_idx}", ckpt_root_dir=fold_dir)
    # model = models.get("yolo_nas_l", num_classes=1, pretrained_weights=args.yolo_pretrained)
    # ... (same training config as in training_smoke.ipynb)

    # ── STEP 3: Run full VMOKED evaluation ──
    # ... (use evaluate_variant from exp1 with all components enabled)

    # ── PLACEHOLDER RETURN ──
    # Replace with actual metrics from your evaluation
    return {
        "fold": fold_idx,
        "n_train_videos": len(train_videos),
        "n_test_videos": len(test_videos),
        "precision": 0.0,
        "recall": 0.0,
        "f1": 0.0,
        "accuracy": 0.0,
    }


def main():
    args = parse_args()
    os.makedirs(os.path.dirname(args.output), exist_ok=True)

    # ── Get video list and create folds ──
    videos = get_video_list(args.data_dir)
    print(f"Found {len(videos)} videos total")
    print(f"  Smoke: {sum(1 for v in videos if v[1] == 'smoke')}")
    print(f"  Non-smoke: {sum(1 for v in videos if v[1] == 'nonsmoke')}")

    folds = create_folds(videos, args.n_folds, args.seed)
    print(f"\nCreated {args.n_folds} folds:")
    for i, fold in enumerate(folds):
        n_smoke = sum(1 for v in fold if v[1] == "smoke")
        n_nonsmoke = sum(1 for v in fold if v[1] == "nonsmoke")
        print(f"  Fold {i}: {len(fold)} videos ({n_smoke} smoke, {n_nonsmoke} nonsmoke)")

    # ── Run K-fold ──
    fold_results = []
    for fold_idx in range(args.n_folds):
        test_videos = folds[fold_idx]
        train_videos = [v for i, fold in enumerate(folds) if i != fold_idx for v in fold]
        result = train_and_evaluate_fold(fold_idx, train_videos, test_videos, args)
        fold_results.append(result)

    # ── Compute statistics ──
    metrics_names = ["precision", "recall", "f1", "accuracy"]
    stats = {}
    for m in metrics_names:
        values = [r[m] for r in fold_results]
        mean = np.mean(values)
        std = np.std(values, ddof=1)  # sample std
        ci_95 = 1.96 * std / np.sqrt(len(values))  # 95% CI
        stats[m] = {
            "mean": round(float(mean), 4),
            "std": round(float(std), 4),
            "ci_95": round(float(ci_95), 4),
            "min": round(float(np.min(values)), 4),
            "max": round(float(np.max(values)), 4),
            "per_fold": [round(float(v), 4) for v in values],
        }

    output = {
        "n_folds": args.n_folds,
        "seed": args.seed,
        "fold_results": fold_results,
        "statistics": stats,
    }

    with open(args.output, "w") as f:
        json.dump(output, f, indent=2)

    # ── Print summary ──
    print("\n" + "=" * 60)
    print(f"K-FOLD CROSS-VALIDATION RESULTS ({args.n_folds} folds)")
    print("=" * 60)
    for m in metrics_names:
        s = stats[m]
        print(f"  {m:12s}: {s['mean']:.4f} +/- {s['std']:.4f}  (95% CI: +/- {s['ci_95']:.4f})")
    print(f"\n  Per-fold F1: {stats['f1']['per_fold']}")

    # ── Print LaTeX snippet ──
    print("\n% --- LaTeX snippet for paper ---")
    s = stats
    print(f"% F1 = {s['f1']['mean']:.4f} $\\pm$ {s['f1']['std']:.4f}")
    print(f"% Accuracy = {s['accuracy']['mean']:.4f} $\\pm$ {s['accuracy']['std']:.4f}")
    print(f"% Precision = {s['precision']['mean']:.4f} $\\pm$ {s['precision']['std']:.4f}")
    print(f"% Recall = {s['recall']['mean']:.4f} $\\pm$ {s['recall']['std']:.4f}")
    print(f"% 95% CI for F1: [{s['f1']['mean'] - s['f1']['ci_95']:.4f}, {s['f1']['mean'] + s['f1']['ci_95']:.4f}]")

    print(f"\n[DONE] Full results saved to {args.output}")


if __name__ == "__main__":
    main()
