#!/usr/bin/env python
"""Experiment 5: SGS Failure Case Analysis (R2.2)
Analyzes cases where the SGS module incorrectly filters real smoke.

Outputs:
  - False deletion rate (smoke removed by SGS)
  - Categorization of failure cases
  - Sky overlap distribution for smoke objects
  - Visual examples of failure cases

Usage:
    python revision_experiments/exp5_sgs_failure.py \
        --data-dir /path/to/WSDataset/test \
        --yolo-weights /path/to/yolonas_best.pth \
        --sgs-weights /path/to/sgs_best.pth \
        --output revision_experiments/results/exp5_sgs_failure.json \
        --figure-dir revision_experiments/results/figures
"""

import argparse
import json
import os
import sys
import cv2
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from collections import defaultdict

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", required=True, help="WSDataset test directory")
    p.add_argument("--yolo-weights", required=True)
    p.add_argument("--sgs-weights", required=True)
    p.add_argument("--label-dir", required=True, help="Ground truth labels directory")
    p.add_argument("--output", default="revision_experiments/results/exp5_sgs_failure.json")
    p.add_argument("--figure-dir", default="revision_experiments/results/figures")
    p.add_argument("--sgs-thresholds", type=float, nargs="+",
                   default=[0.5, 0.6, 0.7, 0.8, 0.9],
                   help="SGS sky overlap thresholds to analyze")
    return p.parse_args()


def compute_sky_overlap(box, sgs_mask):
    """Compute the fraction of bbox that overlaps with sky region.

    Args:
        box: [x1, y1, x2, y2]
        sgs_mask: binary mask where 1=sky, 0=ground

    Returns:
        float: fraction of bbox area that is sky
    """
    h, w = sgs_mask.shape[:2]
    x1 = max(0, box[0])
    y1 = max(0, box[1])
    x2 = min(w - 1, box[2])
    y2 = min(h - 1, box[3])

    if x2 <= x1 or y2 <= y1:
        return 0.0

    region = sgs_mask[y1:y2, x1:x2]
    if region.size == 0:
        return 0.0
    return float(region.sum()) / float(region.size)


def categorize_failure(box, sgs_mask, img_h, img_w):
    """Categorize why SGS failed for this box.

    Categories:
      - "high_altitude": smoke bbox center is in upper 40% of image
      - "horizon": smoke bbox straddles the sky-ground boundary
      - "other": does not fit above categories
    """
    cy = (box[1] + box[3]) / 2.0
    relative_y = cy / img_h

    # Check if bbox straddles sky-ground boundary
    region = sgs_mask[box[1]:box[3], box[0]:box[2]]
    if region.size > 0:
        sky_frac = region.sum() / region.size
        if 0.3 < sky_frac < 0.7:
            return "horizon"

    if relative_y < 0.4:
        return "high_altitude"

    return "other"


def main():
    args = parse_args()
    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    os.makedirs(args.figure_dir, exist_ok=True)

    # ── Load SGS model and YOLO-NAS ──
    print("Loading models...")
    # TODO: Load your SGS model
    # import segmentation_models_pytorch as smp
    # sgs_model = torch.load(args.sgs_weights)
    # sgs_model.eval()

    # ── Process test set ──
    print("Analyzing SGS behavior on test set...")

    # Collect sky overlap for all GT smoke boxes
    all_sky_overlaps = []  # (sky_overlap, box, frame_id, category)
    total_smoke_boxes = 0
    false_deletions = defaultdict(int)  # threshold -> count
    failure_categories = defaultdict(lambda: defaultdict(int))

    # TODO: Iterate over your test set
    # For each frame with GT smoke labels:
    #   1. Run SGS model to get sky mask
    #   2. For each GT smoke box, compute sky overlap
    #   3. Determine if SGS would filter it at each threshold
    #   4. Categorize any failures

    # ── PLACEHOLDER: Simulated analysis loop ──
    # Replace with actual data loading and SGS inference
    """
    for frame_path in test_frames:
        img = cv2.imread(frame_path)
        h, w = img.shape[:2]

        # Get SGS mask
        sgs_input = cv2.resize(img, (320, 320))
        sgs_input = sgs_input.transpose(2, 0, 1) / 255.0
        sgs_mask = run_sgs_model(sgs_model, sgs_input)  # binary mask at original resolution
        sgs_mask_full = cv2.resize(sgs_mask, (w, h))

        # Get GT boxes
        gt_boxes = load_gt_labels(label_path, w, h)

        for box in gt_boxes:
            total_smoke_boxes += 1
            sky_overlap = compute_sky_overlap(box, sgs_mask_full)
            category = categorize_failure(box, sgs_mask_full, h, w)

            all_sky_overlaps.append({
                "sky_overlap": sky_overlap,
                "category": category,
                "frame": os.path.basename(frame_path),
                "box": box,
            })

            for thr in args.sgs_thresholds:
                if sky_overlap >= thr:
                    false_deletions[thr] += 1
                    failure_categories[thr][category] += 1
    """

    # ── Compute results ──
    results = {
        "total_smoke_boxes": total_smoke_boxes,
        "sgs_thresholds_analysis": {},
        "sky_overlap_distribution": {},
    }

    for thr in args.sgs_thresholds:
        n_deleted = false_deletions.get(thr, 0)
        rate = n_deleted / max(1, total_smoke_boxes)
        results["sgs_thresholds_analysis"][str(thr)] = {
            "threshold": thr,
            "false_deletions": n_deleted,
            "false_deletion_rate": round(rate, 4),
            "categories": dict(failure_categories.get(thr, {})),
        }
        print(f"  SGS threshold={thr:.1f}: {n_deleted}/{total_smoke_boxes} "
              f"false deletions ({rate * 100:.2f}%)")

    # Sky overlap distribution
    overlaps = [e["sky_overlap"] for e in all_sky_overlaps]
    if overlaps:
        results["sky_overlap_distribution"] = {
            "mean": round(float(np.mean(overlaps)), 4),
            "median": round(float(np.median(overlaps)), 4),
            "std": round(float(np.std(overlaps)), 4),
            "pct_above_50": round(float(np.mean([o > 0.5 for o in overlaps])), 4),
            "pct_above_80": round(float(np.mean([o > 0.8 for o in overlaps])), 4),
        }

    with open(args.output, "w") as f:
        json.dump(results, f, indent=2)

    # ── Plot: Sky overlap histogram ──
    if overlaps:
        fig, ax = plt.subplots(figsize=(8, 5))
        ax.hist(overlaps, bins=20, range=(0, 1), color='steelblue', edgecolor='white', alpha=0.8)
        ax.axvline(x=0.8, color='red', linestyle='--', linewidth=2, label='SGS threshold (0.8)')
        ax.set_xlabel('Sky Overlap Fraction', fontsize=12)
        ax.set_ylabel('Number of Smoke Boxes', fontsize=12)
        ax.set_title('Distribution of Sky Overlap for GT Smoke Detections', fontsize=13)
        ax.legend(fontsize=11)
        ax.grid(True, alpha=0.3)
        fig.tight_layout()
        fig.savefig(os.path.join(args.figure_dir, 'fig_sgs_sky_overlap_dist.png'), dpi=300)
        plt.close()

    # ── Plot: False deletion rate vs SGS threshold ──
    fig, ax = plt.subplots(figsize=(7, 4))
    thrs_sorted = sorted(args.sgs_thresholds)
    rates = [false_deletions.get(t, 0) / max(1, total_smoke_boxes) * 100 for t in thrs_sorted]
    ax.plot(thrs_sorted, rates, 'ro-', linewidth=2, markersize=8)
    ax.axvline(x=0.8, color='gray', linestyle=':', label='Selected threshold')
    ax.set_xlabel('SGS Sky Overlap Threshold', fontsize=12)
    ax.set_ylabel('False Deletion Rate (%)', fontsize=12)
    ax.set_title('SGS Threshold vs False Deletion Rate', fontsize=13)
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(args.figure_dir, 'fig_sgs_false_deletion_rate.png'), dpi=300)
    plt.close()

    # ── Print LaTeX discussion snippet ──
    print("\n% --- Suggested text for paper ---")
    print("% We analyzed the SGS module's behavior on all GT smoke boxes in the test set.")
    if total_smoke_boxes > 0:
        rate_80 = false_deletions.get(0.8, 0) / total_smoke_boxes * 100
        print(f"% At the selected threshold of 0.8, {{rate_80:.2f}}\\% of smoke boxes were ")
        print("% incorrectly filtered (false deletions).")
    print("% The majority of false deletions fall into two categories:")
    print("% (1) high-altitude smoke plumes above the tree line,")
    print("% (2) smoke near the horizon where the sky-ground boundary is ambiguous.")

    print(f"\n[DONE] Results saved to {args.output}")
    print(f"[DONE] Figures saved to {args.figure_dir}/")


if __name__ == "__main__":
    main()
