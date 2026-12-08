#!/usr/bin/env python
"""Experiment 1: Extended Ablation Study (R1.2)
Evaluates 8 VMOKED variants to isolate each component's contribution.

Variants:
  1. Baseline only (YOLO-NAS detection, no filtering)
  2. Baseline + M1 only
  3. Baseline + M2 only
  4. Baseline + M1 + M2
  5. Baseline + SGS only
  6. Baseline + SGS + M1
  7. Baseline + SGS + M2
  8. Full VMOKED (Baseline + SGS + M1 + M2)

Requires: GPU machine with super_gradients, the WSDataset, trained YOLO-NAS weights,
          and the SGS model.

Usage:
    python revision_experiments/exp1_extended_ablation.py \
        --data-dir /path/to/WSDataset \
        --yolo-weights /path/to/yolonas_best.pth \
        --sgs-weights /path/to/sgs_best.pth \
        --output revision_experiments/results/exp1_ablation.json
"""

import argparse
import json
import os
import sys
import time
import glob
import cv2
import numpy as np
from collections import defaultdict

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", required=True, help="Path to WSDataset test videos")
    p.add_argument("--yolo-weights", required=True, help="YOLO-NAS checkpoint")
    p.add_argument("--sgs-weights", required=True, help="SGS model checkpoint")
    p.add_argument("--label-dir", required=True, help="Path to ground truth labels (YOLO format)")
    p.add_argument("--output", default="revision_experiments/results/exp1_ablation.json")
    p.add_argument("--conf-threshold", type=float, default=0.4)
    p.add_argument("--iou-threshold", type=float, default=0.2, help="IoU threshold for TP matching")
    p.add_argument("--motion-threshold", type=float, default=0.003)
    p.add_argument("--sgs-sky-threshold", type=float, default=0.8)
    p.add_argument("--window-size", type=int, default=7)
    p.add_argument("--step", type=int, default=2)
    return p.parse_args()


def load_gt_labels(label_path, img_w, img_h):
    """Load YOLO-format labels: class cx cy w h -> [x1, y1, x2, y2]"""
    boxes = []
    if not os.path.exists(label_path):
        return boxes
    with open(label_path) as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) < 5:
                continue
            cls, cx, cy, w, h = int(parts[0]), float(parts[1]), float(parts[2]), float(parts[3]), float(parts[4])
            x1 = int((cx - w / 2) * img_w)
            y1 = int((cy - h / 2) * img_h)
            x2 = int((cx + w / 2) * img_w)
            y2 = int((cy + h / 2) * img_h)
            boxes.append([x1, y1, x2, y2])
    return boxes


def iou(box_a, box_b):
    xa = max(box_a[0], box_b[0])
    ya = max(box_a[1], box_b[1])
    xb = min(box_a[2], box_b[2])
    yb = min(box_a[3], box_b[3])
    inter = max(0, xb - xa + 1) * max(0, yb - ya + 1)
    if inter == 0:
        return 0.0
    area_a = (box_a[2] - box_a[0] + 1) * (box_a[3] - box_a[1] + 1)
    area_b = (box_b[2] - box_b[0] + 1) * (box_b[3] - box_b[1] + 1)
    return inter / float(area_a + area_b - inter)


def compute_motion_m2(frames, box, step):
    """M2: current-bbox difference accumulation (fixed bbox across frames)."""
    crops = []
    for f in frames[::step]:
        crop = f[box[1]:box[3], box[0]:box[2], :].copy()
        if crop.size == 0:
            return 0.0
        crop = cv2.resize(crop, (75, 75))
        crops.append(crop)
    if len(crops) < 2:
        return 0.0
    sim = 0.0
    for i in range(len(crops) - 1):
        g1 = cv2.cvtColor(crops[i], cv2.COLOR_BGR2GRAY).astype(float)
        g2 = cv2.cvtColor(crops[i + 1], cv2.COLOR_BGR2GRAY).astype(float)
        diff = np.abs(g1 - g2)
        sim += 1.0 - diff.sum() / (75.0 * 75.0 * 255.0)
    area_ratio = (75.0 * 75.0) / max(1, (box[3] - box[1]) * (box[2] - box[0]))
    return (1.0 - sim / (len(crops) - 1)) * area_ratio


def compute_motion_m1(frames, detections_per_frame, box, frame_idx, step, window_size):
    """M1: bbox-by-bbox difference accumulation (tracked bbox across frames)."""
    # Track the object backwards through frames using IoU matching
    tracked_crops = [frames[frame_idx][box[1]:box[3], box[0]:box[2], :].copy()]
    current_box = box
    for j in range(step, window_size, step):
        prev_idx = frame_idx - j
        if prev_idx < 0:
            break
        prev_dets = detections_per_frame.get(prev_idx, [])
        best_iou, best_box = 0, None
        for det in prev_dets:
            i = iou(current_box, det)
            if i > best_iou:
                best_iou = i
                best_box = det
        if best_iou < 0.1 or best_box is None:
            break
        crop = frames[prev_idx][best_box[1]:best_box[3], best_box[0]:best_box[2], :].copy()
        tracked_crops.append(crop)
        current_box = best_box

    if len(tracked_crops) < 2:
        return 0.0
    resized = [cv2.resize(c, (75, 75)) for c in tracked_crops]
    sim = 0.0
    for i in range(len(resized) - 1):
        g1 = cv2.cvtColor(resized[i], cv2.COLOR_BGR2GRAY).astype(float)
        g2 = cv2.cvtColor(resized[i + 1], cv2.COLOR_BGR2GRAY).astype(float)
        diff = np.abs(g1 - g2)
        sim += 1.0 - diff.sum() / (75.0 * 75.0 * 255.0)
    area_ratio = (75.0 * 75.0) / max(1, (box[3] - box[1]) * (box[2] - box[0]))
    return (1.0 - sim / (len(resized) - 1)) * area_ratio


def evaluate_variant(variant_name, use_sgs, use_m1, use_m2, predictions, gt_labels,
                     sgs_masks, frames_data, args):
    """Evaluate a specific ablation variant. Returns metrics dict."""
    tp, fp, fn = 0, 0, 0

    for video_id, video_preds in predictions.items():
        for frame_idx, frame_preds in video_preds.items():
            gt = gt_labels.get(video_id, {}).get(frame_idx, [])
            filtered_preds = []

            for pred in frame_preds:
                box = pred["box"]
                keep = True

                # SGS filter
                if use_sgs and video_id in sgs_masks:
                    mask = sgs_masks[video_id]
                    if mask is not None:
                        h, w = mask.shape[:2]
                        b = [max(0, box[0]), max(0, box[1]), min(w - 1, box[2]), min(h - 1, box[3])]
                        region = mask[b[1]:b[3], b[0]:b[2]]
                        if region.size > 0:
                            sky_pct = region.sum() / max(1, region.size)
                            if sky_pct >= args.sgs_sky_threshold:
                                keep = False

                # M2 filter (current-bbox motion)
                if keep and use_m2:
                    frames = frames_data.get(video_id, {})
                    if frame_idx in frames and len(frames) >= args.window_size:
                        frame_list = [frames[max(0, frame_idx - i)] for i in range(args.window_size)]
                        m2 = compute_motion_m2(frame_list, box, args.step)
                        if m2 < args.motion_threshold:
                            keep = False

                # M1 filter (bbox-by-bbox motion)
                if keep and use_m1:
                    all_dets = {fi: [p["box"] for p in fps]
                                for fi, fps in video_preds.items()}
                    frames = frames_data.get(video_id, {})
                    if frame_idx in frames:
                        frame_list = [frames.get(max(0, frame_idx - i), frames[frame_idx])
                                      for i in range(args.window_size)]
                        m1 = compute_motion_m1(frame_list, all_dets, box, frame_idx,
                                               args.step, args.window_size)
                        if m1 < args.motion_threshold:
                            keep = False

                if keep:
                    filtered_preds.append(pred)

            # Match predictions to GT
            matched_gt = set()
            for pred in filtered_preds:
                best_iou = 0
                best_gt_idx = -1
                for gi, gt_box in enumerate(gt):
                    if gi in matched_gt:
                        continue
                    i = iou(pred["box"], gt_box)
                    if i > best_iou:
                        best_iou = i
                        best_gt_idx = gi
                if best_iou >= args.iou_threshold and best_gt_idx >= 0:
                    tp += 1
                    matched_gt.add(best_gt_idx)
                else:
                    fp += 1
            fn += len(gt) - len(matched_gt)

    precision = tp / max(1, tp + fp)
    recall = tp / max(1, tp + fn)
    f1 = 2 * precision * recall / max(1e-7, precision + recall)
    accuracy = tp / max(1, tp + fp + fn)  # approximate

    return {
        "variant": variant_name,
        "use_sgs": use_sgs,
        "use_m1": use_m1,
        "use_m2": use_m2,
        "TP": tp, "FP": fp, "FN": fn,
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "accuracy": round(accuracy, 4),
    }


def main():
    args = parse_args()
    os.makedirs(os.path.dirname(args.output), exist_ok=True)

    # ── STEP 1: Run YOLO-NAS detection on all test frames ──
    print("=" * 60)
    print("STEP 1: Running YOLO-NAS detection on test set...")
    print("=" * 60)

    from super_gradients.training import models as sg_models
    model = sg_models.get("yolo_nas_l", num_classes=1, checkpoint_path=args.yolo_weights)
    model.eval()

    # TODO: Adapt these paths to your WSDataset test layout
    # Expected: data-dir/test/images/*.jpg and data-dir/test/labels/*.txt
    # OR: data-dir/smoke/video_id/frame_*.jpg
    # Modify the loading logic below to match your actual data layout.

    print("\n[INFO] You need to adapt the data loading to your WSDataset layout.")
    print("[INFO] The script expects YOLO-NAS predictions and GT labels.")
    print("[INFO] See the TODO markers below.\n")

    # ── PLACEHOLDER: Load your data here ──
    # predictions[video_id][frame_idx] = [{"box": [x1,y1,x2,y2], "conf": float}, ...]
    # gt_labels[video_id][frame_idx] = [[x1,y1,x2,y2], ...]
    # sgs_masks[video_id] = np.array (binary mask)
    # frames_data[video_id][frame_idx] = np.array (BGR image)
    predictions = {}
    gt_labels = {}
    sgs_masks = {}
    frames_data = {}

    # ── STEP 2: Evaluate all 8 variants ──
    print("=" * 60)
    print("STEP 2: Evaluating 8 ablation variants...")
    print("=" * 60)

    variants = [
        ("Baseline",          False, False, False),
        ("Baseline + M1",     False, True,  False),
        ("Baseline + M2",     False, False, True),
        ("Baseline + M1+M2",  False, True,  True),
        ("Baseline + SGS",    True,  False, False),
        ("Baseline + SGS+M1", True,  True,  False),
        ("Baseline + SGS+M2", True,  False, True),
        ("VMOKED (Full)",     True,  True,  True),
    ]

    results = []
    for name, use_sgs, use_m1, use_m2 in variants:
        print(f"\nEvaluating: {name}")
        r = evaluate_variant(name, use_sgs, use_m1, use_m2,
                             predictions, gt_labels, sgs_masks, frames_data, args)
        results.append(r)
        print(f"  P={r['precision']:.4f}  R={r['recall']:.4f}  F1={r['f1']:.4f}")

    # ── STEP 3: Save results ──
    with open(args.output, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\n[DONE] Results saved to {args.output}")

    # Print LaTeX table
    print("\n% --- LaTeX Table (copy to paper) ---")
    print(r"\begin{table}[]")
    print(r"\centering")
    print(r"\caption{Extended ablation: contribution of each component}")
    print(r"\label{tab:extended-ablation}")
    print(r"\begin{tabular}{@{}ccc|cccc@{}}")
    print(r"\toprule")
    print(r"\textbf{SGS} & \textbf{$M_1$} & \textbf{$M_2$} & \textbf{P} & \textbf{R} & \textbf{F1} & \textbf{Acc} \\")
    print(r"\midrule")
    for r in results:
        sgs = r"\checkmark" if r["use_sgs"] else ""
        m1 = r"\checkmark" if r["use_m1"] else ""
        m2 = r"\checkmark" if r["use_m2"] else ""
        bold = r == results[-1]
        f1_str = f"\\textbf{{{r['f1']:.4f}}}" if bold else f"{r['f1']:.4f}"
        acc_str = f"\\textbf{{{r['accuracy']:.4f}}}" if bold else f"{r['accuracy']:.4f}"
        print(f"{sgs} & {m1} & {m2} & {r['precision']:.4f} & {r['recall']:.4f} & {f1_str} & {acc_str} \\\\")
    print(r"\bottomrule")
    print(r"\end{tabular}")
    print(r"\end{table}")


if __name__ == "__main__":
    main()
