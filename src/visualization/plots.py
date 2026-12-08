"""All plotting functions for VSMOKED error analysis.

Every function accepts a `save_path` argument; if provided the figure is saved
there AND closed.  If None, the figure is left open for interactive use.
"""

from __future__ import annotations

import os
from typing import Dict, List, Optional, Sequence, Tuple

import matplotlib
matplotlib.use("Agg")   # headless-safe default; interactive back-ends still work
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np
from PIL import Image

# optional heavy deps — imported lazily
def _sklearn():
    import sklearn.metrics as skm
    import sklearn.manifold as skma
    return skm, skma

PALETTE = {
    "TP": "#2ecc71",   # green
    "TN": "#3498db",   # blue
    "FP": "#e74c3c",   # red
    "FN": "#f39c12",   # orange
}
CLASS_COLORS = ["#3498db", "#e74c3c", "#2ecc71", "#9b59b6"]


# ---------------------------------------------------------------------------
# 1. Confusion Matrix
# ---------------------------------------------------------------------------

def plot_confusion_matrix(
    labels: np.ndarray,
    preds:  np.ndarray,
    class_names: List[str],
    title: str = "Confusion Matrix",
    save_path: Optional[str] = None,
    figsize: Tuple[int, int] = (6, 5),
) -> plt.Figure:
    skm, _ = _sklearn()
    cm  = skm.confusion_matrix(labels, preds)
    cm_norm = cm.astype(float) / cm.sum(axis=1, keepdims=True)

    fig, ax = plt.subplots(figsize=figsize)
    im = ax.imshow(cm_norm, cmap="Blues", vmin=0, vmax=1)
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    n = len(class_names)
    ax.set_xticks(range(n)); ax.set_xticklabels(class_names, rotation=45, ha="right")
    ax.set_yticks(range(n)); ax.set_yticklabels(class_names)
    ax.set_xlabel("Predicted"); ax.set_ylabel("True"); ax.set_title(title)

    for i in range(n):
        for j in range(n):
            color = "white" if cm_norm[i, j] > 0.5 else "black"
            ax.text(j, i, f"{cm[i, j]}\n({cm_norm[i, j]:.1%})",
                    ha="center", va="center", color=color, fontsize=10)

    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        plt.close(fig)
    return fig


# ---------------------------------------------------------------------------
# 2. Confidence Histogram
# ---------------------------------------------------------------------------

def plot_confidence_hist(
    probs:   np.ndarray,      # (N, C)
    labels:  np.ndarray,
    preds:   np.ndarray,
    class_names: List[str],
    pos_class: int = 1,
    title: str = "Prediction Confidence",
    save_path: Optional[str] = None,
    figsize: Tuple[int, int] = (10, 4),
) -> plt.Figure:
    conf = probs[:, pos_class]   # P(positive class)

    tp = conf[(labels == pos_class)  & (preds == pos_class)]
    fp = conf[(labels != pos_class)  & (preds == pos_class)]
    tn = conf[(labels != pos_class)  & (preds != pos_class)]
    fn = conf[(labels == pos_class)  & (preds != pos_class)]

    fig, axes = plt.subplots(1, 2, figsize=figsize)

    # Left: histogram by TP/FP/TN/FN
    ax = axes[0]
    bins = np.linspace(0, 1, 21)
    for arr, label, color in [
        (tp, f"TP (n={len(tp)})", PALETTE["TP"]),
        (fp, f"FP (n={len(fp)})", PALETTE["FP"]),
        (tn, f"TN (n={len(tn)})", PALETTE["TN"]),
        (fn, f"FN (n={len(fn)})", PALETTE["FN"]),
    ]:
        if len(arr) > 0:
            ax.hist(arr, bins=bins, alpha=0.65, label=label, color=color, density=True)
    ax.set_xlabel(f"P({class_names[pos_class]})")
    ax.set_ylabel("Density")
    ax.set_title("Confidence by Outcome")
    ax.legend(fontsize=8)
    ax.axvline(0.5, color="k", ls="--", lw=1, alpha=0.5)

    # Right: correct vs incorrect
    ax = axes[1]
    correct_conf   = conf[preds == labels]
    incorrect_conf = conf[preds != labels]
    ax.hist(correct_conf,   bins=bins, alpha=0.7, label=f"Correct (n={len(correct_conf)})",   color="#2ecc71", density=True)
    ax.hist(incorrect_conf, bins=bins, alpha=0.7, label=f"Incorrect (n={len(incorrect_conf)})", color="#e74c3c", density=True)
    ax.set_xlabel(f"P({class_names[pos_class]})")
    ax.set_ylabel("Density")
    ax.set_title("Confidence: Correct vs Incorrect")
    ax.legend(fontsize=8)
    ax.axvline(0.5, color="k", ls="--", lw=1, alpha=0.5)

    fig.suptitle(title, fontsize=12, fontweight="bold")
    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        plt.close(fig)
    return fig


# ---------------------------------------------------------------------------
# 3. PR / ROC curves
# ---------------------------------------------------------------------------

def plot_roc_pr_curves(
    results_dict: Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray]],
    # {model_name: (labels, probs[:, pos_class], preds)}
    pos_class: int = 1,
    title: str = "ROC & PR Curves",
    save_path: Optional[str] = None,
    figsize: Tuple[int, int] = (12, 5),
) -> plt.Figure:
    skm, _ = _sklearn()
    fig, axes = plt.subplots(1, 2, figsize=figsize)

    for idx, (name, (labels, pos_probs, _preds)) in enumerate(results_dict.items()):
        color = CLASS_COLORS[idx % len(CLASS_COLORS)]

        # ROC
        fpr, tpr, _ = skm.roc_curve(labels, pos_probs, pos_label=pos_class)
        auc_roc     = skm.auc(fpr, tpr)
        axes[0].plot(fpr, tpr, color=color, lw=1.8, label=f"{name} (AUC={auc_roc:.3f})")

        # PR
        prec, rec, _ = skm.precision_recall_curve(labels, pos_probs, pos_label=pos_class)
        ap           = skm.average_precision_score(labels, pos_probs, pos_label=pos_class)
        axes[1].plot(rec, prec, color=color, lw=1.8, label=f"{name} (AP={ap:.3f})")

    axes[0].plot([0, 1], [0, 1], "k--", lw=1, alpha=0.4)
    axes[0].set_xlabel("FPR"); axes[0].set_ylabel("TPR"); axes[0].set_title("ROC Curve")
    axes[0].legend(fontsize=8); axes[0].set_xlim(0, 1); axes[0].set_ylim(0, 1.02)
    axes[0].grid(True, alpha=0.3)

    axes[1].set_xlabel("Recall"); axes[1].set_ylabel("Precision"); axes[1].set_title("Precision-Recall Curve")
    axes[1].legend(fontsize=8); axes[1].set_xlim(0, 1); axes[1].set_ylim(0, 1.02)
    axes[1].grid(True, alpha=0.3)

    fig.suptitle(title, fontsize=12, fontweight="bold")
    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        plt.close(fig)
    return fig


# ---------------------------------------------------------------------------
# 4. t-SNE Feature Space
# ---------------------------------------------------------------------------

def plot_tsne(
    embeddings:  np.ndarray,      # (N, D)
    labels:      np.ndarray,
    preds:       np.ndarray,
    class_names: List[str],
    model_name:  str = "",
    perplexity:  float = 15.0,
    n_iter:      int   = 1000,
    save_path:   Optional[str] = None,
    figsize:     Tuple[int, int] = (13, 5),
) -> plt.Figure:
    skm, skma = _sklearn()
    n = len(labels)
    if n < 4:
        print(f"[t-SNE] Not enough samples ({n}); skipping.")
        return plt.figure()

    perp = min(perplexity, max(2, n - 1))
    tsne = skma.TSNE(n_components=2, perplexity=perp, n_iter=n_iter,
                     random_state=42, init="pca")
    coords = tsne.fit_transform(embeddings)

    fig, axes = plt.subplots(1, 2, figsize=figsize)

    # Left: colour by true label
    ax = axes[0]
    for i, cname in enumerate(class_names):
        mask = labels == i
        ax.scatter(coords[mask, 0], coords[mask, 1],
                   c=CLASS_COLORS[i % len(CLASS_COLORS)], label=cname,
                   s=40, alpha=0.75, edgecolors="none")
    ax.set_title(f"{model_name} — t-SNE by True Label")
    ax.legend(fontsize=8); ax.set_xticks([]); ax.set_yticks([])

    # Right: colour by correctness
    ax = axes[1]
    correct_mask   = preds == labels
    incorrect_mask = ~correct_mask
    ax.scatter(coords[correct_mask, 0],   coords[correct_mask, 1],
               c="#2ecc71", label="Correct",   s=40, alpha=0.7, edgecolors="none")
    ax.scatter(coords[incorrect_mask, 0], coords[incorrect_mask, 1],
               c="#e74c3c", label="Incorrect", s=80, alpha=0.9,
               edgecolors="k", linewidths=0.5, marker="X")
    ax.set_title(f"{model_name} — t-SNE by Prediction")
    ax.legend(fontsize=8); ax.set_xticks([]); ax.set_yticks([])

    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        plt.close(fig)
    return fig


# ---------------------------------------------------------------------------
# 5. Temporal Confidence Curves
# ---------------------------------------------------------------------------

def plot_temporal_curves(
    clips_data: List[Dict],
    # [{"positions": np.ndarray, "confidences": np.ndarray,
    #   "label": int, "pred": int, "name": str}, ...]
    class_names: List[str],
    pos_class:   int = 1,
    title:       str = "Temporal Confidence",
    save_path:   Optional[str] = None,
    figsize:     Optional[Tuple] = None,
) -> plt.Figure:
    n = len(clips_data)
    if n == 0:
        return plt.figure()

    ncols = min(4, n)
    nrows = (n + ncols - 1) // ncols
    figsize = figsize or (ncols * 4, nrows * 3)
    fig, axes = plt.subplots(nrows, ncols, figsize=figsize, squeeze=False)

    for idx, clip in enumerate(clips_data):
        ax    = axes[idx // ncols][idx % ncols]
        pos   = clip["positions"]
        conf  = clip["confidences"]
        label = clip["label"]
        pred  = clip["pred"]
        name  = clip.get("name", f"clip_{idx}")

        color = "#2ecc71" if pred == label else "#e74c3c"
        ax.plot(pos, conf, color=color, lw=1.8, marker="o", markersize=3)
        ax.axhline(0.5, color="k", ls="--", lw=0.8, alpha=0.5)
        ax.fill_between(pos, conf, 0.5, where=(conf >= 0.5), alpha=0.15, color="#2ecc71")
        ax.fill_between(pos, conf, 0.5, where=(conf <  0.5), alpha=0.15, color="#e74c3c")
        ax.set_ylim(0, 1)
        ax.set_title(f"{name}\nTrue:{class_names[label]} | Pred:{class_names[pred]}",
                     fontsize=7, color=color)
        ax.set_xlabel("Frame", fontsize=7)
        ax.set_ylabel(f"P({class_names[pos_class]})", fontsize=7)
        ax.tick_params(labelsize=6)

    # Hide unused axes
    for idx in range(n, nrows * ncols):
        axes[idx // ncols][idx % ncols].axis("off")

    fig.suptitle(title, fontsize=12, fontweight="bold")
    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        plt.close(fig)
    return fig


# ---------------------------------------------------------------------------
# 6. Error Case Grid
# ---------------------------------------------------------------------------

def plot_error_grid(
    error_samples: List[Dict],
    # [{"frame_paths": [...], "label": int, "pred": int,
    #   "confidence": float, "status": str}, ...]
    class_names: List[str],
    frames_per_clip: int = 4,
    max_errors:      int = 8,
    title:           str = "Error Cases",
    save_path:       Optional[str] = None,
) -> plt.Figure:
    samples = error_samples[:max_errors]
    if not samples:
        fig, ax = plt.subplots(1, 1, figsize=(4, 2))
        ax.text(0.5, 0.5, "No errors found!", ha="center", va="center", fontsize=14)
        ax.axis("off")
        return fig

    n_clips = len(samples)
    ncols   = frames_per_clip
    nrows   = n_clips
    fig, axes = plt.subplots(nrows, ncols, figsize=(ncols * 2.5, nrows * 2.5))
    if nrows == 1:
        axes = axes[np.newaxis, :]
    if ncols == 1:
        axes = axes[:, np.newaxis]

    for row, sample in enumerate(samples):
        paths = sample.get("frame_paths", [])
        label = sample["label"]
        pred  = sample["pred"]
        conf  = sample.get("confidence", float("nan"))
        status = sample.get("status", "?")

        # Sample evenly spaced frames
        if paths:
            indices = np.linspace(0, len(paths) - 1, frames_per_clip, dtype=int)
            selected = [paths[i] for i in indices]
        else:
            selected = []

        color = PALETTE.get(status, "grey")
        title_str = (f"{status} | True:{class_names[label]} | "
                     f"Pred:{class_names[pred]} | conf:{conf:.2f}")

        for col in range(ncols):
            ax = axes[row, col]
            if col < len(selected):
                try:
                    img = Image.open(selected[col]).convert("RGB")
                    ax.imshow(img)
                except Exception:
                    ax.set_facecolor("#cccccc")
            else:
                ax.set_facecolor("#eeeeee")
            ax.axis("off")
            if col == 0:
                ax.set_title(title_str, fontsize=7, color=color,
                             fontweight="bold", pad=2, loc="left")

    fig.suptitle(title, fontsize=11, fontweight="bold")
    plt.tight_layout(rect=[0, 0, 1, 0.97])
    if save_path:
        fig.savefig(save_path, dpi=130, bbox_inches="tight")
        plt.close(fig)
    return fig


# ---------------------------------------------------------------------------
# 7. Calibration Diagram
# ---------------------------------------------------------------------------

def plot_calibration(
    results_dict: Dict[str, Tuple[np.ndarray, np.ndarray]],
    # {model_name: (labels, pos_probs)}
    pos_class: int = 1,
    n_bins:    int = 10,
    title:     str = "Calibration (Reliability) Diagram",
    save_path: Optional[str] = None,
    figsize:   Tuple[int, int] = (7, 6),
) -> plt.Figure:
    skm, _ = _sklearn()
    fig, ax = plt.subplots(figsize=figsize)

    ax.plot([0, 1], [0, 1], "k--", lw=1, label="Perfect calibration", alpha=0.6)

    for idx, (name, (labels, pos_probs)) in enumerate(results_dict.items()):
        frac_pos, mean_pred = skm.calibration_curve(
            labels == pos_class, pos_probs, n_bins=n_bins, strategy="uniform"
        )
        ece = np.abs(frac_pos - mean_pred).mean()
        ax.plot(mean_pred, frac_pos,
                color=CLASS_COLORS[idx % len(CLASS_COLORS)],
                lw=1.8, marker="o", markersize=5,
                label=f"{name} (ECE={ece:.3f})")

    ax.set_xlabel("Mean Predicted Probability"); ax.set_ylabel("Fraction Positive")
    ax.set_title(title); ax.legend(fontsize=9)
    ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        plt.close(fig)
    return fig


# ---------------------------------------------------------------------------
# 8. Per-Class Metrics Bar Chart
# ---------------------------------------------------------------------------

def plot_per_class_metrics(
    results_dict: Dict[str, Dict],
    # {model_name: metrics_dict from ClassificationMetrics.compute()}
    class_names: List[str],
    title:       str = "Per-Class Metrics",
    save_path:   Optional[str] = None,
    figsize:     Tuple[int, int] = (10, 5),
) -> plt.Figure:
    metrics_to_show = ["precision", "recall", "f1"]
    n_models  = len(results_dict)
    n_classes = len(class_names)
    n_metrics = len(metrics_to_show)

    fig, axes = plt.subplots(1, n_metrics, figsize=figsize, sharey=True)
    if n_metrics == 1:
        axes = [axes]

    x = np.arange(n_classes)
    width = 0.8 / n_models

    for ax_idx, metric in enumerate(metrics_to_show):
        ax = axes[ax_idx]
        for m_idx, (model_name, metrics) in enumerate(results_dict.items()):
            values = [metrics.get(f"{metric}_{c}", 0.0) for c in range(n_classes)]
            offset = (m_idx - n_models / 2 + 0.5) * width
            bars   = ax.bar(x + offset, values, width * 0.9,
                            label=model_name,
                            color=CLASS_COLORS[m_idx % len(CLASS_COLORS)],
                            alpha=0.8)
            for bar, val in zip(bars, values):
                ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01,
                        f"{val:.2f}", ha="center", va="bottom", fontsize=7)

        ax.set_xticks(x); ax.set_xticklabels(class_names)
        ax.set_ylim(0, 1.15)
        ax.set_title(metric.capitalize())
        ax.grid(axis="y", alpha=0.3)
        ax.set_ylabel("Score")
        if ax_idx == 0:
            ax.legend(fontsize=8, loc="lower right")

    fig.suptitle(title, fontsize=12, fontweight="bold")
    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        plt.close(fig)
    return fig


# ---------------------------------------------------------------------------
# 9. Grad-CAM Grid
# ---------------------------------------------------------------------------

def plot_gradcam_grid(
    samples: List[Dict],
    # [{"frame": PIL, "heatmap": np.ndarray, "label": int, "pred": int,
    #   "conf": float, "title": str}, ...]
    class_names: List[str],
    ncols:      int = 4,
    title:      str = "Grad-CAM Spatial Attention",
    save_path:  Optional[str] = None,
) -> plt.Figure:
    from .gradcam import GradCAM
    n     = len(samples)
    nrows = (n + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols * 2,
                             figsize=(ncols * 4, nrows * 2.5))
    if nrows == 1 and ncols == 1:
        axes = axes[np.newaxis, :]

    for idx, s in enumerate(samples):
        row  = idx // ncols
        col_orig = (idx % ncols) * 2
        col_cam  = col_orig + 1

        frame  = s["frame"]
        heatmap = s["heatmap"]
        label  = s["label"]
        pred   = s["pred"]
        conf   = s.get("conf", float("nan"))

        overlay = GradCAM.overlay(frame, heatmap)
        color   = "#2ecc71" if pred == label else "#e74c3c"
        subtitle = (f"True:{class_names[label]} Pred:{class_names[pred]}\n"
                    f"conf={conf:.2f}")

        ax_orig = axes[row, col_orig]
        ax_cam  = axes[row, col_cam]
        ax_orig.imshow(frame)
        ax_orig.axis("off")
        ax_orig.set_title(s.get("title", f"sample {idx}"), fontsize=7)

        ax_cam.imshow(overlay)
        ax_cam.axis("off")
        ax_cam.set_title(subtitle, fontsize=7, color=color)

    # Hide unused
    for idx in range(n, nrows * ncols):
        row = idx // ncols
        for c in [(idx % ncols) * 2, (idx % ncols) * 2 + 1]:
            axes[row, c].axis("off")

    fig.suptitle(title, fontsize=11, fontweight="bold")
    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        plt.close(fig)
    return fig


# ---------------------------------------------------------------------------
# 10. HTML Summary Report
# ---------------------------------------------------------------------------

def write_html_report(
    out_dir: str,
    model_results: Dict[str, dict],   # {model_name: {metric_name: value}}
    image_files: List[str],           # relative paths within out_dir
    title: str = "VSMOKED Error Analysis Report",
) -> str:
    """Write a self-contained HTML summary with all plots embedded as <img> tags."""
    rows = []
    for name, metrics in model_results.items():
        acc   = metrics.get("accuracy",    "—")
        f1    = metrics.get("macro_f1",    "—")
        prec  = metrics.get("macro_precision", "—")
        rec   = metrics.get("macro_recall",    "—")
        rows.append(
            f"<tr><td><b>{name}</b></td>"
            f"<td>{acc:.4f if isinstance(acc,float) else acc}</td>"
            f"<td>{f1:.4f  if isinstance(f1, float) else f1}</td>"
            f"<td>{prec:.4f if isinstance(prec,float) else prec}</td>"
            f"<td>{rec:.4f if isinstance(rec, float) else rec}</td></tr>"
        )

    imgs_html = "\n".join(
        f'<div style="display:inline-block;margin:8px">'
        f'<img src="{os.path.basename(f)}" style="max-width:700px;border:1px solid #ccc">'
        f'<p style="text-align:center;font-size:12px">{os.path.basename(f)}</p></div>'
        for f in image_files
        if os.path.isfile(os.path.join(out_dir, os.path.basename(f)))
    )

    html = f"""<!DOCTYPE html>
<html><head>
<meta charset="UTF-8">
<title>{title}</title>
<style>
  body {{ font-family: Arial, sans-serif; margin: 30px; background: #f9f9f9; }}
  h1 {{ color: #2c3e50; }} h2 {{ color: #34495e; }}
  table {{ border-collapse: collapse; margin: 10px 0; }}
  th, td {{ border: 1px solid #bdc3c7; padding: 8px 14px; text-align: right; }}
  th {{ background: #34495e; color: white; text-align: center; }}
  td:first-child {{ text-align: left; }}
  .plots {{ background: white; padding: 20px; border-radius: 8px;
             box-shadow: 0 2px 8px rgba(0,0,0,0.1); }}
</style>
</head>
<body>
<h1>{title}</h1>
<h2>Model Summary</h2>
<table>
  <tr><th>Model</th><th>Accuracy</th><th>Macro F1</th>
      <th>Macro P</th><th>Macro R</th></tr>
  {''.join(rows)}
</table>
<h2>Visualizations</h2>
<div class="plots">{imgs_html}</div>
</body></html>"""

    out_path = os.path.join(out_dir, "report.html")
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(html)
    return out_path
