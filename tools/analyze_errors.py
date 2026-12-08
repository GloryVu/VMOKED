#!/usr/bin/env python
"""Deep error analysis and model behavior visualization for VSMOKED.

Runs one or more trained models over a dataset split, then produces:

  1.  Confusion matrix
  2.  Confidence histogram (TP / FP / TN / FN breakdown)
  3.  PR / ROC curves (with AUC)
  4.  t-SNE feature-space embedding
  5.  Temporal confidence curves (sliding window over full clips)
  6.  Error-case frame grid (visual inspection of mistakes)
  7.  Grad-CAM spatial attention maps
  8.  Calibration (reliability) diagram
  9.  Per-class precision / recall / F1 bar chart
  10. HTML summary report

Usage examples::

    # Both models on demo dataset
    python tools/analyze_errors.py \\
        --configs configs/cnnlstm.yaml configs/stcnet_mobilenet.yaml

    # Single model, custom dataset path, specific output directory
    python tools/analyze_errors.py \\
        --configs configs/cnnlstm.yaml \\
        --data-root path/to/WSDataset \\
        --split test \\
        --out-dir logs/analysis_custom

    # Skip Grad-CAM (fast mode)
    python tools/analyze_errors.py \\
        --configs configs/cnnlstm.yaml \\
        --no-gradcam
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
import time
from datetime import datetime
from typing import Dict, List, Optional

import numpy as np
import torch
import torch.nn.functional as F
import yaml
from PIL import Image
from torch.utils.data import DataLoader
from torchvision import transforms

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.datasets import build_dataset
from src.models import build_model
from src.utils.logger import setup_logger
from src.utils.metrics import ClassificationMetrics
from src.visualization import (
    GradCAMCNNLSTM, GradCAMSTCNet,
    plot_confusion_matrix,
    plot_confidence_hist,
    plot_roc_pr_curves,
    plot_tsne,
    plot_temporal_curves,
    plot_error_grid,
    plot_calibration,
    plot_per_class_metrics,
)
from src.visualization.plots import plot_gradcam_grid, write_html_report
from src.visualization.inference import temporal_confidence

setup_logger("vsmoked")
logger = logging.getLogger("vsmoked")


# ===========================================================================
# Argument parsing
# ===========================================================================

def parse_args():
    p = argparse.ArgumentParser(
        description="Deep error analysis for VSMOKED models",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    p.add_argument("--configs",    nargs="+", required=True,
                   help="One or more YAML config paths")
    p.add_argument("--data-root",  default=None,
                   help="Override data.root in configs")
    p.add_argument("--split",      default="test",
                   choices=["train", "test"],
                   help="Dataset split to evaluate (default: test)")
    p.add_argument("--out-dir",    default=None,
                   help="Output directory (default: logs/analysis_<timestamp>)")
    p.add_argument("--class-names", nargs="+", default=None,
                   help="Class names in label order (default: auto-detected)")
    p.add_argument("--no-gradcam",  action="store_true",
                   help="Skip Grad-CAM computation (faster)")
    p.add_argument("--gradcam-n",   type=int, default=6,
                   help="Number of samples for Grad-CAM grid (default: 6)")
    p.add_argument("--temporal-n",  type=int, default=8,
                   help="Number of clips for temporal curves (default: 8)")
    p.add_argument("--tsne-perp",   type=float, default=15.0,
                   help="t-SNE perplexity (default: 15)")
    p.add_argument("--device",      default=None,
                   help="Force device (cuda/cpu); default: auto")
    p.add_argument("--open-report", action="store_true",
                   help="Open HTML report in browser when done")
    return p.parse_args()


# ===========================================================================
# Helpers
# ===========================================================================

def load_model_and_config(config_path: str, data_root_override: Optional[str], device: str):
    with open(config_path) as f:
        cfg = yaml.safe_load(f)
    if data_root_override:
        cfg["data"]["root"] = data_root_override

    model = build_model(cfg["model"])
    ckpt  = cfg.get("eval", {}).get("checkpoint")
    if ckpt and os.path.isfile(ckpt):
        state = torch.load(ckpt, map_location=device, weights_only=True)
        model.load_state_dict(state)
        logger.info("Loaded checkpoint: %s", ckpt)
    else:
        logger.warning("No checkpoint found for %s — using random weights", config_path)

    model.to(device).eval()
    return model, cfg


def is_dual_stream(cfg: dict) -> bool:
    return "stcnet" in cfg["model"].get("type", cfg["model"].get("name", "")).lower()


def detect_class_names(data_root: str) -> List[str]:
    try:
        names = sorted(
            d for d in os.listdir(data_root)
            if os.path.isdir(os.path.join(data_root, d))
        )
        return names
    except Exception:
        return ["class_0", "class_1"]


def build_hard_transforms(cfg: dict, dual: bool):
    """Build the deterministic (test-time) transforms matching the dataset config."""
    if dual:
        from src.models.stcnet.stcnet_mobilenet import STCNetMobilenet
        mean = STCNetMobilenet.input_mean
        std  = STCNetMobilenet.input_std
    else:
        mean = [0.5, 0.5, 0.5]
        std  = [0.5, 0.5, 0.5]
    return transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])


def collect_video_clips(dataset) -> List[Dict]:
    """Extract video-level clip info (first sequence per video folder)."""
    seen_vids: set = set()
    clips = []
    for idx in range(len(dataset)):
        paths = dataset.x[idx]   # list of frame paths
        # Identify video folder from first frame path
        vid_dir = os.path.dirname(paths[0])
        if vid_dir not in seen_vids:
            seen_vids.add(vid_dir)
            clips.append({
                "frame_dir":  vid_dir,
                "all_frames": sorted(os.listdir(vid_dir)),
                "label":      dataset.y[idx],
                "sample_idx": idx,
            })
    return clips


def _forward_with_embedding(model, x, device, dual: bool):
    """Run model and return (logits, embedding)."""
    if dual:
        rgb, res = x
        with torch.no_grad():
            # Tap embedding before last_fc
            B, T, C, H, W = rgb.shape
            rgb_flat = rgb.to(device).view(B * T, C, H, W)
            res_flat = res.to(device).view(B * T, C, H, W)

            f0 = model.base_model.feature_1(rgb_flat)
            r0 = model.base_model.feature_1(res_flat)
            f0, r0 = f0 + r0, r0 + f0
            f1 = model.base_model.feature_2(f0)
            r1 = model.base_model.feature_2(r0)
            f1, r1 = f1 + r1, r1 + f1
            f2 = model.base_model.feature_4(f1)
            r2 = model.base_model.feature_4(r1)
            f2, r2 = f2 + r2, r2 + f2
            f3 = model.base_model.feature_6(f2)
            r3 = model.branch_model.feature_6(r2)
            fused = F.relu(model.conv_fuse(f3 + r3), inplace=False)
            fused = fused.view(B, T * 256, *fused.shape[-2:])
            out   = model.cls_module(fused)
            embed = out.view(B, 256).cpu().numpy()
            out   = model.dropout_layer(out.view(B, 256))
            logits = model.last_fc(out)
    else:
        clip = x.to(device)
        with torch.no_grad():
            hidden = None
            feat_last = None
            for t in range(clip.size(1)):
                feat = model.cnn(clip[:, t])
                out_lstm, hidden = model.lstm(feat.unsqueeze(0), hidden)
                feat_last = out_lstm
            embed  = F.relu(model.fc1(feat_last[-1])).cpu().numpy()
            logits = model.fc2(F.relu(model.fc1(feat_last[-1])))
    return logits, embed


def run_full_inference(model, loader, device: str, dual: bool):
    """Collect predictions, probs, embeddings for entire loader."""
    all_preds, all_labels, all_probs, all_embeds = [], [], [], []
    model.eval()
    for x, y in loader:
        logits, embed = _forward_with_embedding(model, x, device, dual)
        probs = F.softmax(logits, dim=1).cpu().numpy()
        preds = probs.argmax(axis=1)
        all_preds.extend(preds.tolist())
        all_labels.extend(y.numpy().tolist())
        all_probs.extend(probs.tolist())
        all_embeds.extend(embed.tolist())

    return (
        np.array(all_preds,  dtype=int),
        np.array(all_labels, dtype=int),
        np.array(all_probs),
        np.array(all_embeds),
    )


# ===========================================================================
# Grad-CAM collection
# ===========================================================================

def collect_gradcam_samples(
    model,
    dataset,
    preds: np.ndarray,
    labels: np.ndarray,
    probs:  np.ndarray,
    n_samples: int,
    device: str,
    dual: bool,
    cfg: dict,
) -> List[Dict]:
    """Collect n_samples Grad-CAM visualisations (mix of correct + errors)."""
    indices = list(range(len(preds)))
    # Prioritise errors, then correct
    errors  = [i for i in indices if preds[i] != labels[i]]
    correct = [i for i in indices if preds[i] == labels[i]]
    chosen  = (errors + correct)[:n_samples]
    if not chosen:
        return []

    samples = []
    seq_len = cfg["data"].get("sequence_length", 8)
    hard_t  = build_hard_transforms(cfg, dual)

    if dual:
        cam = GradCAMSTCNet(model, stream="rgb")
    else:
        cam = GradCAMCNNLSTM(model, frame_idx=-1)

    for idx in chosen:
        frame_paths = dataset.x[idx]   # list of T frame paths
        label = labels[idx]
        pred  = preds[idx]
        conf  = float(probs[idx, pred])

        # Load middle frame as PIL for overlay
        mid_path = frame_paths[len(frame_paths) // 2]
        try:
            mid_pil = Image.open(mid_path).convert("RGB")
        except Exception:
            continue

        try:
            if dual:
                # rebuild tensors
                from PIL import ImageChops
                imgs = [Image.open(p).convert("RGB") for p in frame_paths]
                rgb_tensors = torch.stack([hard_t(im) for im in imgs]).unsqueeze(0).to(device)
                alpha = cfg["data"].get("residual_alpha", 10.0)
                res_list = []
                from torchvision import transforms as T_
                to_t = T_.ToTensor()
                padded = imgs + [imgs[-1]]
                for i in range(len(imgs)):
                    diff = ImageChops.difference(padded[i], padded[i+1])
                    scaled = diff.point(lambda x: min(255, int(x * alpha)))
                    res_list.append(to_t(scaled))
                res_tensors = torch.stack(res_list).unsqueeze(0).to(device)
                heatmap = cam(rgb_tensors, res_tensors, class_idx=pred)
            else:
                imgs = [Image.open(p).convert("RGB") for p in frame_paths]
                clip = torch.stack([hard_t(im) for im in imgs]).unsqueeze(0).to(device)
                heatmap = cam(clip, class_idx=pred)

            samples.append({
                "frame":   mid_pil,
                "heatmap": heatmap,
                "label":   label,
                "pred":    pred,
                "conf":    conf,
                "title":   f"sample {idx}",
            })
        except Exception as e:
            logger.warning("Grad-CAM failed for sample %d: %s", idx, e)

    try:
        cam.remove_hooks()
    except Exception:
        pass
    return samples


# ===========================================================================
# Main
# ===========================================================================

def main():
    args   = parse_args()
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    ts     = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = args.out_dir or os.path.join("logs", f"analysis_{ts}")
    os.makedirs(out_dir, exist_ok=True)
    logger.info("Output directory: %s", out_dir)

    all_model_metrics: Dict[str, dict] = {}
    roc_pr_data:       Dict[str, tuple] = {}
    calib_data:        Dict[str, tuple] = {}
    all_image_files:   List[str]        = []

    for config_path in args.configs:
        model, cfg = load_model_and_config(config_path, args.data_root, device)
        dual = is_dual_stream(cfg)

        model_name = cfg["model"].get("type", cfg["model"].get("name", os.path.basename(config_path)))
        logger.info("=== Analysing: %s (dual=%s) ===", model_name, dual)

        # ---- Build dataset ------------------------------------------------
        _train_ds, val_ds = build_dataset(cfg["data"], model)
        use_ds = val_ds   # always evaluate on val/test split
        class_names = args.class_names or detect_class_names(cfg["data"]["root"])

        loader = DataLoader(use_ds, batch_size=1, shuffle=False, num_workers=0)

        # ---- Full inference -----------------------------------------------
        preds, labels, probs, embeds = run_full_inference(model, loader, device, dual)
        n = len(preds)
        pos_probs = probs[:, 1] if probs.shape[1] > 1 else probs[:, 0]

        # Metrics
        metrics_obj = ClassificationMetrics(num_classes=len(class_names))
        metrics_obj.update(
            torch.tensor(probs, dtype=torch.float32),
            torch.tensor(labels, dtype=torch.long),
        )
        metrics = metrics_obj.compute()
        all_model_metrics[model_name] = metrics

        logger.info("\n%s", metrics_obj)

        # Status (TP/FP/TN/FN)
        statuses = []
        for p, l in zip(preds, labels):
            if l == 1:
                statuses.append("TP" if p == 1 else "FN")
            else:
                statuses.append("FP" if p == 1 else "TN")
        statuses = np.array(statuses)

        prefix = os.path.join(out_dir, model_name.replace(" ", "_").replace("/", "-"))

        # ---- 1. Confusion matrix ------------------------------------------
        cm_path = f"{prefix}_01_confusion_matrix.png"
        plot_confusion_matrix(labels, preds, class_names,
                              title=f"{model_name} — Confusion Matrix",
                              save_path=cm_path)
        all_image_files.append(cm_path)
        logger.info("Saved: %s", cm_path)

        # ---- 2. Confidence histogram ---------------------------------------
        ch_path = f"{prefix}_02_confidence_hist.png"
        plot_confidence_hist(probs, labels, preds, class_names,
                             title=f"{model_name} — Confidence Distribution",
                             save_path=ch_path)
        all_image_files.append(ch_path)
        logger.info("Saved: %s", ch_path)

        # ---- 3. PR / ROC (collected; plotted together later) --------------
        roc_pr_data[model_name] = (labels, pos_probs, preds)
        calib_data[model_name]  = (labels, pos_probs)

        # ---- 4. t-SNE -------------------------------------------------------
        if len(embeds) >= 4:
            tsne_path = f"{prefix}_04_tsne.png"
            plot_tsne(embeds, labels, preds, class_names,
                      model_name=model_name,
                      perplexity=args.tsne_perp,
                      save_path=tsne_path)
            all_image_files.append(tsne_path)
            logger.info("Saved: %s", tsne_path)
        else:
            logger.warning("Too few samples for t-SNE (%d); skipping.", len(embeds))

        # ---- 5. Temporal confidence curves ---------------------------------
        video_clips = collect_video_clips(use_ds)
        n_temporal  = min(args.temporal_n, len(video_clips))
        if n_temporal > 0:
            # Pick a mix of correct and error clips
            clip_preds   = [preds[c["sample_idx"]] for c in video_clips if c["sample_idx"] < n]
            clip_labels  = [labels[c["sample_idx"]] for c in video_clips if c["sample_idx"] < n]
            error_clips  = [video_clips[i] for i, (p, l) in enumerate(zip(clip_preds, clip_labels)) if p != l]
            ok_clips     = [video_clips[i] for i, (p, l) in enumerate(zip(clip_preds, clip_labels)) if p == l]
            chosen_clips = (error_clips + ok_clips)[:n_temporal]

            hard_t   = build_hard_transforms(cfg, dual)
            seq_len  = cfg["data"].get("sequence_length", 8)
            alpha    = cfg["data"].get("residual_alpha", 10.0)

            temporal_data = []
            for clip_info in chosen_clips:
                vid_dir   = clip_info["frame_dir"]
                all_f     = sorted([
                    os.path.join(vid_dir, fn) for fn in os.listdir(vid_dir)
                    if fn.lower().endswith((".jpg", ".png", ".jpeg"))
                ])
                if len(all_f) < seq_len:
                    continue
                sample_idx = clip_info["sample_idx"]
                lbl  = labels[sample_idx] if sample_idx < n else clip_info["label"]
                pred = preds[sample_idx]  if sample_idx < n else -1
                positions, confidences = temporal_confidence(
                    model, all_f, seq_len, hard_t, device=device,
                    is_dual_stream=dual, residual_alpha=alpha,
                    class_idx=1, step=1,
                )
                temporal_data.append({
                    "positions":   positions,
                    "confidences": confidences,
                    "label":       lbl,
                    "pred":        pred,
                    "name":        os.path.basename(vid_dir),
                })

            if temporal_data:
                temp_path = f"{prefix}_05_temporal.png"
                plot_temporal_curves(temporal_data, class_names,
                                     title=f"{model_name} — Temporal Confidence",
                                     save_path=temp_path)
                all_image_files.append(temp_path)
                logger.info("Saved: %s", temp_path)

        # ---- 6. Error-case grid --------------------------------------------
        error_indices = [i for i in range(n) if preds[i] != labels[i]]
        error_samples = []
        for idx in error_indices[:12]:
            frame_paths = use_ds.x[idx]
            error_samples.append({
                "frame_paths": frame_paths,
                "label":       int(labels[idx]),
                "pred":        int(preds[idx]),
                "confidence":  float(probs[idx, preds[idx]]),
                "status":      statuses[idx],
            })
        err_path = f"{prefix}_06_errors.png"
        plot_error_grid(error_samples, class_names,
                        title=f"{model_name} — Error Cases",
                        save_path=err_path)
        all_image_files.append(err_path)
        logger.info("Saved: %s", err_path)

        # ---- 7. Grad-CAM ---------------------------------------------------
        if not args.no_gradcam:
            gcam_samples = collect_gradcam_samples(
                model, use_ds, preds, labels, probs,
                n_samples=args.gradcam_n,
                device=device, dual=dual, cfg=cfg,
            )
            if gcam_samples:
                gcam_path = f"{prefix}_07_gradcam.png"
                plot_gradcam_grid(gcam_samples, class_names,
                                  title=f"{model_name} — Grad-CAM Attention",
                                  save_path=gcam_path)
                all_image_files.append(gcam_path)
                logger.info("Saved: %s", gcam_path)
            else:
                logger.warning("No Grad-CAM samples produced for %s.", model_name)

        # ---- 9. Per-class metrics bar chart (per model) --------------------
        pcm_path = f"{prefix}_09_per_class_metrics.png"
        plot_per_class_metrics({model_name: metrics}, class_names,
                               title=f"{model_name} — Per-Class Metrics",
                               save_path=pcm_path)
        all_image_files.append(pcm_path)
        logger.info("Saved: %s", pcm_path)

    # ---- 3. ROC / PR curves (all models together) -------------------------
    if roc_pr_data:
        roc_path = os.path.join(out_dir, "03_roc_pr_curves.png")
        plot_roc_pr_curves(roc_pr_data, title="ROC & PR — All Models",
                           save_path=roc_path)
        all_image_files.insert(2, roc_path)
        logger.info("Saved: %s", roc_path)

    # ---- 8. Calibration diagram (all models together) ---------------------
    if calib_data:
        cal_path = os.path.join(out_dir, "08_calibration.png")
        plot_calibration(calib_data, title="Calibration — All Models",
                         save_path=cal_path)
        all_image_files.append(cal_path)
        logger.info("Saved: %s", cal_path)

    # ---- HTML report -------------------------------------------------------
    html_path = write_html_report(out_dir, all_model_metrics, all_image_files)
    logger.info("HTML report: %s", html_path)

    if args.open_report:
        import webbrowser
        webbrowser.open(f"file://{os.path.abspath(html_path)}")

    # ---- Console summary ---------------------------------------------------
    print("\n" + "=" * 60)
    print("ANALYSIS COMPLETE")
    print("=" * 60)
    for name, m in all_model_metrics.items():
        print(f"  {name:<30}  acc={m['accuracy']:.4f}  macro_f1={m['macro_f1']:.4f}")
    print(f"\nAll outputs saved to: {os.path.abspath(out_dir)}")
    print(f"Report:               {os.path.abspath(html_path)}")


if __name__ == "__main__":
    main()
