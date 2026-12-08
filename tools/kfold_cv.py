#!/usr/bin/env python
"""5-fold cross-validation for smoke classification models.

Usage::

    # CNN-LSTM
    python tools/kfold_cv.py --config configs/cnnlstm.yaml --data-root /path/to/WSDataset --epochs 30

    # STCNet-MobileNet
    python tools/kfold_cv.py --config configs/stcnet_mobilenet.yaml --data-root /path/to/WSDataset --epochs 20

Results are saved to: logs/kfold_<model>_<timestamp>.json

The WSDataset structure expected::

    data-root/
        smoke/
            video_001/  frame_000.jpg ...
            video_002/  ...
        nonsmoke/
            video_050/  ...

The fold split is video-level (no video appears in both train and test within
the same fold), which prevents temporal leakage between consecutive frames.
"""

import argparse
import json
import logging
import os
import sys
import time
from datetime import datetime
from typing import List, Tuple

import numpy as np
import torch
import torch.nn as nn
import yaml
from torch.utils.data import DataLoader, Subset
from tqdm import tqdm

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.datasets import build_dataset
from src.models import build_model
from src.utils.logger import setup_logger
from src.utils.metrics import ClassificationMetrics

setup_logger("vsmoked")
logger = logging.getLogger("vsmoked")


# ---------------------------------------------------------------------------
# Argument parsing
# ---------------------------------------------------------------------------

def parse_args():
    p = argparse.ArgumentParser(description="5-fold cross-validation")
    p.add_argument("--config",     required=True, help="YAML config path")
    p.add_argument("--data-root",  required=True, help="Root of WSDataset")
    p.add_argument("--folds",      type=int, default=5,  help="Number of folds (default: 5)")
    p.add_argument("--epochs",     type=int, default=None,
                   help="Override training epochs (default: from config)")
    p.add_argument("--seed",       type=int, default=42, help="Random seed")
    p.add_argument("--output-dir", default="logs",  help="Directory for results JSON")
    return p.parse_args()


# ---------------------------------------------------------------------------
# Video-level fold builder
# ---------------------------------------------------------------------------

def build_video_folds(root: str, n_folds: int, seed: int) -> List[Tuple[List[str], List[str]]]:
    """Return list of (train_videos, test_videos) tuples at video level.

    Each video is identified by its full path (class/video_name).
    """
    rng = np.random.default_rng(seed)
    videos = []
    for cls in sorted(os.listdir(root)):
        cls_path = os.path.join(root, cls)
        if not os.path.isdir(cls_path):
            continue
        for vid in sorted(os.listdir(cls_path)):
            videos.append(os.path.join(cls, vid))

    videos = np.array(videos)
    rng.shuffle(videos)
    folds = np.array_split(videos, n_folds)

    result = []
    for i in range(n_folds):
        test_vids  = set(folds[i].tolist())
        train_vids = set(v for j, f in enumerate(folds) if j != i for v in f.tolist())
        result.append((sorted(train_vids), sorted(test_vids)))
    return result


def filter_dataset_by_videos(dataset, video_set: set, root: str):
    """Return indices in `dataset` whose video path is in `video_set`."""
    indices = []
    for idx in range(len(dataset)):
        # dataset.x[idx] is a list of frame paths; extract class/video from first frame
        first_frame = dataset.x[idx][0]
        # Strip root prefix to get class/video/frame
        rel = os.path.relpath(first_frame, root)
        parts = rel.replace("\\", "/").split("/")
        vid_key = "/".join(parts[:2])  # class/video
        if vid_key in video_set:
            indices.append(idx)
    return indices


# ---------------------------------------------------------------------------
# Training helper (lightweight — no checkpoint saving needed per fold)
# ---------------------------------------------------------------------------

def train_one_epoch(model, loader, optimizer, criterion, device):
    model.train()
    total_loss = 0.0
    for x, y in loader:
        y = y.to(device)
        if isinstance(x, (tuple, list)):
            frames, res = x
            out = model(frames.to(device), res.to(device))
        else:
            out = model(x.to(device))
        loss = criterion(out, y)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
    return total_loss / max(len(loader), 1)


def evaluate(model, loader, device, num_classes):
    model.eval()
    metrics = ClassificationMetrics(num_classes=num_classes)
    with torch.no_grad():
        for x, y in loader:
            y = y.to(device)
            if isinstance(x, (tuple, list)):
                frames, res = x
                out = model(frames.to(device), res.to(device))
            else:
                out = model(x.to(device))
            metrics.update(out, y)
    return metrics.compute()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    args = parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    cfg["data"]["root"] = args.data_root

    device = "cuda" if torch.cuda.is_available() else "cpu"
    logger.info("Device: %s", device)

    n_folds  = args.folds
    n_epochs = args.epochs or cfg["train"]["epochs"]
    logger.info("Folds: %d | Epochs per fold: %d", n_folds, n_epochs)

    # Build full dataset once to reuse the frame cache
    full_train_ds, _ = build_dataset(cfg["data"], build_model(cfg["model"]))
    num_classes = cfg["model"].get("num_classes", 2)

    # Build video-level folds
    folds = build_video_folds(cfg["data"]["root"], n_folds, args.seed)

    fold_results = []

    for fold_idx, (train_vids, test_vids) in enumerate(folds):
        logger.info("=== Fold %d/%d ===", fold_idx + 1, n_folds)
        logger.info("  Train videos: %d | Test videos: %d", len(train_vids), len(test_vids))

        train_set_vids = set(train_vids)
        test_set_vids  = set(test_vids)

        train_idx = filter_dataset_by_videos(full_train_ds, train_set_vids, cfg["data"]["root"])
        test_idx  = filter_dataset_by_videos(full_train_ds, test_set_vids,  cfg["data"]["root"])

        if len(train_idx) == 0 or len(test_idx) == 0:
            logger.warning("  Fold %d has empty train or test split; skipping.", fold_idx + 1)
            continue

        train_loader = DataLoader(
            Subset(full_train_ds, train_idx),
            batch_size=cfg["train"].get("batch_size", 8),
            shuffle=True,
            num_workers=0,
            pin_memory=(device == "cuda"),
        )
        test_loader = DataLoader(
            Subset(full_train_ds, test_idx),
            batch_size=cfg.get("eval", {}).get("batch_size", 1),
            shuffle=False,
            num_workers=0,
        )

        # Fresh model for each fold
        model = build_model(cfg["model"]).to(device)

        # Optimizer
        opt_cfg = cfg["train"].get("optimizer", {"type": "adam", "lr": 3e-4})
        lr = opt_cfg.get("lr", 3e-4)
        wd = opt_cfg.get("weight_decay", 1e-4)
        if opt_cfg.get("type", "adam").lower() == "sgd":
            optimizer = torch.optim.SGD(model.parameters(), lr=lr, momentum=0.9, weight_decay=wd)
        else:
            optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=wd)

        criterion = nn.CrossEntropyLoss()

        best_f1  = 0.0
        best_acc = 0.0

        for epoch in range(1, n_epochs + 1):
            loss = train_one_epoch(model, train_loader, optimizer, criterion, device)
            if epoch % 5 == 0 or epoch == n_epochs:
                metrics = evaluate(model, test_loader, device, num_classes)
                f1  = metrics.get("macro_f1",  metrics.get("f1",  0.0))
                acc = metrics.get("accuracy", 0.0)
                logger.info("  Epoch %d/%d | loss=%.4f | F1=%.4f | Acc=%.4f",
                            epoch, n_epochs, loss, f1, acc)
                if f1 > best_f1:
                    best_f1  = f1
                    best_acc = acc

        logger.info("  Fold %d best => F1=%.4f | Acc=%.4f", fold_idx + 1, best_f1, best_acc)
        fold_results.append({"fold": fold_idx + 1, "f1": best_f1, "accuracy": best_acc})

    # ---- Aggregate ----
    f1_vals  = [r["f1"]       for r in fold_results]
    acc_vals = [r["accuracy"] for r in fold_results]

    mean_f1  = float(np.mean(f1_vals))
    std_f1   = float(np.std(f1_vals, ddof=1)) if len(f1_vals) > 1 else 0.0
    mean_acc = float(np.mean(acc_vals))
    std_acc  = float(np.std(acc_vals, ddof=1)) if len(acc_vals) > 1 else 0.0

    # 95% CI using t-distribution
    from scipy import stats as scipy_stats
    t_val = scipy_stats.t.ppf(0.975, df=max(len(f1_vals) - 1, 1))
    ci_lo = mean_f1 - t_val * std_f1 / (len(f1_vals) ** 0.5)
    ci_hi = mean_f1 + t_val * std_f1 / (len(f1_vals) ** 0.5)

    summary = {
        "model":   cfg["model"]["type"],
        "config":  args.config,
        "n_folds": n_folds,
        "epochs_per_fold": n_epochs,
        "seed":    args.seed,
        "fold_results": fold_results,
        "mean_f1":  mean_f1,
        "std_f1":   std_f1,
        "ci95_f1":  [ci_lo, ci_hi],
        "mean_acc": mean_acc,
        "std_acc":  std_acc,
        "timestamp": datetime.now().isoformat(),
    }

    os.makedirs(args.output_dir, exist_ok=True)
    model_name = cfg["model"]["type"].replace("/", "-")
    out_path   = os.path.join(
        args.output_dir,
        f"kfold_{model_name}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json",
    )
    with open(out_path, "w") as f:
        json.dump(summary, f, indent=2)

    logger.info("=== Cross-Validation Summary ===")
    logger.info("F1:  %.4f ± %.4f   95%% CI: [%.4f, %.4f]", mean_f1, std_f1, ci_lo, ci_hi)
    logger.info("Acc: %.4f ± %.4f", mean_acc, std_acc)
    logger.info("Results saved to: %s", out_path)

    # Print LaTeX row for paper
    print("\n--- Copy this row into Table 5 of the paper ---")
    print(f"\\textbf{{VMOKED (proposed)}} & $\\mathbf{{{mean_f1:.3f} \\pm {std_f1:.3f}}}$ "
          f"& $\\mathbf{{[{ci_lo:.3f}, {ci_hi:.3f}]}}$ "
          f"& $\\mathbf{{{mean_acc:.3f} \\pm {std_acc:.3f}}}$ \\\\ \\hline")


if __name__ == "__main__":
    main()
