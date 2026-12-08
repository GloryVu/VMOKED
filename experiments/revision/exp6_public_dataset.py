#!/usr/bin/env python
"""Experiment 6: Public Dataset Evaluation (R3.1)
Evaluates VMOKED on a public wildfire smoke detection dataset to demonstrate
cross-dataset generalization.

Recommended public datasets (pick one that fits):
  1. D-Fire: https://github.com/gaiasd/DFireDataset
     - 21,000+ images, fire/smoke/both annotations in YOLO format
     - Good fit: already in YOLO format, can extract smoke-only annotations

  2. HPWREN: http://hpwren.ucsd.edu/HPWREN-FIgLib/
     - Real wildfire camera images from California
     - Needs manual box annotation or use existing annotations

  3. Wildfire Smoke Dataset (IEEE Dataport):
     - Various sources, may need format conversion

This script evaluates using the YOLO-NAS model trained on WSDataset
(zero-shot cross-dataset transfer) on the public dataset.

Usage:
    python revision_experiments/exp6_public_dataset.py \
        --public-dataset-dir /path/to/DFire/test \
        --yolo-weights /path/to/yolonas_best_on_wsdataset.pth \
        --sgs-weights /path/to/sgs_best.pth \
        --dataset-name "D-Fire" \
        --output revision_experiments/results/exp6_public_dataset.json
"""

import argparse
import json
import os
import sys
import glob
import cv2
import numpy as np
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--public-dataset-dir", required=True, help="Public dataset test images dir")
    p.add_argument("--public-labels-dir", required=True, help="Public dataset test labels dir")
    p.add_argument("--yolo-weights", required=True, help="YOLO-NAS trained on WSDataset")
    p.add_argument("--sgs-weights", default=None, help="SGS model (optional for public dataset)")
    p.add_argument("--dataset-name", default="Public", help="Name for reporting")
    p.add_argument("--output", default="revision_experiments/results/exp6_public_dataset.json")
    p.add_argument("--smoke-class-id", type=int, default=1,
                   help="Class ID for smoke in the public dataset (D-Fire: 1=smoke)")
    p.add_argument("--conf-threshold", type=float, default=0.4)
    p.add_argument("--iou-thresholds", type=float, nargs="+", default=[0.2, 0.5])
    return p.parse_args()


def load_yolo_labels(label_path, img_w, img_h, target_class=None):
    """Load YOLO-format labels, optionally filtering by class."""
    boxes = []
    if not os.path.exists(label_path):
        return boxes
    with open(label_path) as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) < 5:
                continue
            cls = int(parts[0])
            if target_class is not None and cls != target_class:
                continue
            cx, cy, w, h = float(parts[1]), float(parts[2]), float(parts[3]), float(parts[4])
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


def evaluate_detections(all_predictions, all_gt, iou_threshold):
    """Compute P, R, F1 at given IoU threshold."""
    tp, fp, fn = 0, 0, 0

    for frame_id in set(list(all_predictions.keys()) + list(all_gt.keys())):
        preds = all_predictions.get(frame_id, [])
        gt = all_gt.get(frame_id, [])
        matched = set()

        for pred in sorted(preds, key=lambda x: -x["conf"]):
            best_iou, best_gi = 0, -1
            for gi, gt_box in enumerate(gt):
                if gi in matched:
                    continue
                iv = iou(pred["box"], gt_box)
                if iv > best_iou:
                    best_iou = iv
                    best_gi = gi
            if best_iou >= iou_threshold and best_gi >= 0:
                tp += 1
                matched.add(best_gi)
            else:
                fp += 1
        fn += len(gt) - len(matched)

    p = tp / max(1, tp + fp)
    r = tp / max(1, tp + fn)
    f1 = 2 * p * r / max(1e-7, p + r)
    return {"precision": round(p, 4), "recall": round(r, 4), "f1": round(f1, 4),
            "tp": tp, "fp": fp, "fn": fn}


def main():
    args = parse_args()
    os.makedirs(os.path.dirname(args.output), exist_ok=True)

    # ── Load YOLO-NAS model ──
    print(f"Loading YOLO-NAS model from {args.yolo_weights}...")
    from super_gradients.training import models as sg_models
    model = sg_models.get("yolo_nas_l", num_classes=1, checkpoint_path=args.yolo_weights)
    model.eval()

    # ── Get image list ──
    image_files = sorted(
        glob.glob(os.path.join(args.public_dataset_dir, "*.jpg")) +
        glob.glob(os.path.join(args.public_dataset_dir, "*.png"))
    )
    print(f"Found {len(image_files)} images in {args.dataset_name}")

    # ── Run inference ──
    all_predictions = {}
    all_gt = {}
    latencies = []

    print("Running inference...")
    for i, img_path in enumerate(image_files):
        if i % 100 == 0:
            print(f"  Processing {i}/{len(image_files)}...")

        img = cv2.imread(img_path)
        if img is None:
            continue
        h, w = img.shape[:2]
        frame_id = os.path.splitext(os.path.basename(img_path))[0]

        # Load GT
        label_path = os.path.join(
            args.public_labels_dir,
            os.path.splitext(os.path.basename(img_path))[0] + ".txt"
        )
        gt_boxes = load_yolo_labels(label_path, w, h, target_class=args.smoke_class_id)
        if gt_boxes:
            all_gt[frame_id] = gt_boxes

        # Run YOLO-NAS
        t0 = time.time()
        # TODO: Run model inference
        # predictions = model.predict(img, conf=args.conf_threshold)
        # Parse predictions into [{"box": [x1,y1,x2,y2], "conf": float}]
        t1 = time.time()
        latencies.append((t1 - t0) * 1000)

        # PLACEHOLDER: parse model output
        preds = []
        # for pred in predictions.prediction:
        #     for bbox, conf, cls in zip(pred.bboxes_xyxy, pred.confidence, pred.labels):
        #         if conf >= args.conf_threshold:
        #             preds.append({"box": bbox.tolist(), "conf": float(conf)})
        if preds:
            all_predictions[frame_id] = preds

    # ── Evaluate at multiple IoU thresholds ──
    results = {
        "dataset": args.dataset_name,
        "n_images": len(image_files),
        "n_images_with_smoke": len(all_gt),
        "n_images_with_predictions": len(all_predictions),
        "avg_latency_ms": round(float(np.mean(latencies)), 2) if latencies else 0,
        "iou_results": {},
    }

    print(f"\nResults on {args.dataset_name}:")
    for iou_thr in args.iou_thresholds:
        metrics = evaluate_detections(all_predictions, all_gt, iou_thr)
        results["iou_results"][str(iou_thr)] = metrics
        print(f"  IoU={iou_thr}: P={metrics['precision']:.4f}  R={metrics['recall']:.4f}  "
              f"F1={metrics['f1']:.4f}")

    with open(args.output, "w") as f:
        json.dump(results, f, indent=2)

    # ── Print LaTeX snippet ──
    print("\n% --- LaTeX snippet ---")
    for iou_thr in args.iou_thresholds:
        m = results["iou_results"][str(iou_thr)]
        print(f"% {args.dataset_name} (IoU={iou_thr}): "
              f"P={m['precision']}, R={m['recall']}, F1={m['f1']}")

    print(f"\n[DONE] Results saved to {args.output}")


if __name__ == "__main__":
    main()
