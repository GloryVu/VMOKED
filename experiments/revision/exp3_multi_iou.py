#!/usr/bin/env python
"""Experiment 3: Multi-IoU Threshold Evaluation (R2.1)
Evaluates ALL methods at IoU thresholds [0.2, 0.3, 0.4, 0.5].

This addresses Reviewer 2's concern about using non-standard IoU=0.2.

Methods evaluated:
  1. YOLO-v5s
  2. YOLO-v5l
  3. YOLO-v5l+TPT
  4. YOLO-v5l+AVT
  5. YOLO-NAS (baseline)
  6. YOLO-v9
  7. CNN-LSTM
  8. STCNet-MobileNet
  9. STCNet-ResNeXt
  10. VMOKED (proposed)

Usage:
    python revision_experiments/exp3_multi_iou.py \
        --results-cache /path/to/cached_predictions.json \
        --gt-dir /path/to/WSDataset/test/labels \
        --output revision_experiments/results/exp3_multi_iou.json

Note: This script assumes you have cached the raw predictions (before IoU
thresholding) from all methods. If not, you need to re-run each method's
inference and save raw predictions first.
"""

import argparse
import json
import os
import sys
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--results-cache", required=True,
                   help="JSON file with raw predictions from all methods. "
                        "Format: {method_name: {frame_id: [{box, conf, gt_boxes}]}}")
    p.add_argument("--output", default="revision_experiments/results/exp3_multi_iou.json")
    return p.parse_args()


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


def evaluate_at_iou(predictions, gt_per_frame, iou_threshold):
    """Evaluate detection predictions at a given IoU threshold.

    Args:
        predictions: dict[frame_id] = list of {"box": [x1,y1,x2,y2], "conf": float}
        gt_per_frame: dict[frame_id] = list of [x1,y1,x2,y2]
        iou_threshold: float

    Returns:
        dict with P, R, F1, Accuracy
    """
    tp, fp, fn = 0, 0, 0
    total_frames = 0
    correct_frames = 0

    all_frame_ids = set(list(predictions.keys()) + list(gt_per_frame.keys()))

    for fid in all_frame_ids:
        preds = predictions.get(fid, [])
        gt = gt_per_frame.get(fid, [])
        total_frames += 1

        # For frame-level accuracy: smoke present or not
        has_pred = len(preds) > 0
        has_gt = len(gt) > 0

        # Match predictions to GT
        matched_gt = set()
        frame_tp = 0
        for pred in sorted(preds, key=lambda x: -x.get("conf", 1.0)):
            best_iou_val = 0
            best_gi = -1
            for gi, gt_box in enumerate(gt):
                if gi in matched_gt:
                    continue
                iv = iou(pred["box"], gt_box)
                if iv > best_iou_val:
                    best_iou_val = iv
                    best_gi = gi
            if best_iou_val >= iou_threshold and best_gi >= 0:
                tp += 1
                frame_tp += 1
                matched_gt.add(best_gi)
            else:
                fp += 1
        fn += len(gt) - len(matched_gt)

        # Frame-level classification accuracy
        if has_pred == has_gt:
            correct_frames += 1
        elif not has_gt and not has_pred:
            correct_frames += 1

    precision = tp / max(1, tp + fp)
    recall = tp / max(1, tp + fn)
    f1 = 2 * precision * recall / max(1e-7, precision + recall)
    accuracy = correct_frames / max(1, total_frames)

    return {
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "accuracy": round(accuracy, 4),
        "tp": tp, "fp": fp, "fn": fn,
    }


def main():
    args = parse_args()
    os.makedirs(os.path.dirname(args.output), exist_ok=True)

    # ── Load cached predictions ──
    # TODO: Create this cache by running each method and saving raw predictions.
    # For methods you've already evaluated, extract predictions from existing eval code.
    #
    # Expected format:
    # {
    #   "YOLO-v5s": {
    #     "predictions": {"frame_001": [{"box": [x1,y1,x2,y2], "conf": 0.85}], ...},
    #     "gt": {"frame_001": [[x1,y1,x2,y2], ...], ...}
    #   },
    #   "VMOKED": {...},
    #   ...
    # }

    if os.path.exists(args.results_cache):
        with open(args.results_cache) as f:
            all_methods = json.load(f)
    else:
        print(f"[ERROR] Cache file not found: {args.results_cache}")
        print("[INFO] You need to create this file by running each method's inference.")
        print("[INFO] See the docstring for the expected format.")
        print("\n[INFO] As a template, here's what to do for each method:")
        print("  1. Run inference on WSDataset test set")
        print("  2. Save raw predictions (box + confidence) per frame")
        print("  3. Save GT labels per frame")
        print("  4. Combine into the JSON format above")
        return

    iou_thresholds = [0.2, 0.3, 0.4, 0.5]
    method_names = [
        "YOLO-v5s", "YOLO-v5l", "YOLO-v5l+TPT", "YOLO-v5l+AVT",
        "YOLO-NAS", "YOLO-v9", "CNN-LSTM",
        "STCNet-MobileNet", "STCNet-ResNeXt", "VMOKED"
    ]

    results = {}
    for method in method_names:
        if method not in all_methods:
            print(f"[WARN] Skipping {method} (not in cache)")
            continue
        results[method] = {}
        for iou_thr in iou_thresholds:
            metrics = evaluate_at_iou(
                all_methods[method]["predictions"],
                all_methods[method]["gt"],
                iou_thr
            )
            results[method][str(iou_thr)] = metrics
            print(f"{method:20s}  IoU={iou_thr}  F1={metrics['f1']:.4f}  "
                  f"P={metrics['precision']:.4f}  R={metrics['recall']:.4f}")

    with open(args.output, "w") as f:
        json.dump(results, f, indent=2)

    # ── Print LaTeX table ──
    print("\n% --- LaTeX Table: Multi-IoU Comparison ---")
    print(r"\begin{table*}")
    print(r"\centering")
    print(r"\caption{Performance comparison at different IoU thresholds}")
    print(r"\label{tab:multi-iou}")
    print(r"\resizebox{0.95\textwidth}{!}{%")
    cols = "l" + "".join([" c c c c" for _ in iou_thresholds])
    print(r"\begin{tabular}{" + cols + "}")
    print(r"\toprule")
    header = r"\textbf{Model}"
    for thr in iou_thresholds:
        header += f" & \\multicolumn{{4}}{{c}}{{\\textbf{{IoU={thr}}}}}"
    header += r" \\"
    print(header)
    subheader = ""
    for _ in iou_thresholds:
        subheader += r" & P & R & F1 & Acc"
    print(subheader + r" \\")
    print(r"\midrule")
    for method in method_names:
        if method not in results:
            continue
        row = f"{method}"
        for thr in iou_thresholds:
            m = results[method].get(str(thr), {})
            row += f" & {m.get('precision', '-')}"
            row += f" & {m.get('recall', '-')}"
            f1_val = m.get('f1', '-')
            if method == "VMOKED" and isinstance(f1_val, float):
                row += f" & \\textbf{{{f1_val}}}"
            else:
                row += f" & {f1_val}"
            row += f" & {m.get('accuracy', '-')}"
        row += r" \\"
        print(row)
    print(r"\bottomrule")
    print(r"\end{tabular}}")
    print(r"\end{table*}")

    print(f"\n[DONE] Results saved to {args.output}")


if __name__ == "__main__":
    main()
