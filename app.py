"""VSMOKED — Interactive Error Analysis Web App.

Run:
    streamlit run app.py

Then open http://localhost:8501 in your browser.
"""

from __future__ import annotations

import os
import sys
import warnings
from pathlib import Path
from typing import Dict, List, Optional

warnings.filterwarnings("ignore")

# ── make repo importable ──────────────────────────────────────────────────────
_REPO = Path(__file__).parent
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

import numpy as np
import torch
import torch.nn.functional as F
import yaml
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import streamlit as st
from PIL import Image, ImageChops
from torch.utils.data import DataLoader
from torchvision import transforms

from src.datasets import build_dataset
from src.models import build_model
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

# ─────────────────────────────────────────────────────────────────────────────
# Page config
# ─────────────────────────────────────────────────────────────────────────────
st.set_page_config(
    layout="wide",
    page_title="VSMOKED Analysis",
    page_icon="🔥",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
    .main .block-container { padding-top: 1.5rem; }
    .stTabs [data-baseweb="tab-list"] { gap: 8px; }
    .stTabs [data-baseweb="tab"] { padding: 6px 16px; border-radius: 6px 6px 0 0; }
    .metric-card { background: #1e1e2e; border-radius: 8px; padding: 12px 18px;
                   border-left: 4px solid #7c3aed; margin-bottom: 8px; }
    .status-tp { color: #2ecc71; font-weight: 600; }
    .status-fp { color: #e74c3c; font-weight: 600; }
    .status-tn { color: #3498db; font-weight: 600; }
    .status-fn { color: #f39c12; font-weight: 600; }
</style>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────

def _is_dual(cfg: dict) -> bool:
    n = cfg["model"].get("type", cfg["model"].get("name", "")).lower()
    return "stcnet" in n


def _model_name(cfg: dict, path: str) -> str:
    return cfg["model"].get("type", cfg["model"].get("name", Path(path).stem))


def _build_transforms(cfg: dict, dual: bool):
    if dual:
        from src.models.stcnet.stcnet_mobilenet import STCNetMobilenet
        mean, std = STCNetMobilenet.input_mean, STCNetMobilenet.input_std
    else:
        mean = std = [0.5, 0.5, 0.5]
    return transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])


def _forward_with_embedding(model, x, device, dual):
    if dual:
        rgb, res = x
        B, T, C, H, W = rgb.shape
        with torch.no_grad():
            rgb_f = rgb.to(device).view(B * T, C, H, W)
            res_f = res.to(device).view(B * T, C, H, W)
            f0 = model.base_model.feature_1(rgb_f)
            r0 = model.base_model.feature_1(res_f)
            f0, r0 = f0 + r0, r0 + f0
            f1 = model.base_model.feature_2(f0)
            r1 = model.base_model.feature_2(r0)
            f1, r1 = f1 + r1, r1 + f1
            f2 = model.base_model.feature_4(f1)
            r2 = model.base_model.feature_4(r1)
            f2, r2 = f2 + r2, r2 + f2
            f3 = model.base_model.feature_6(f2)
            r3 = model.branch_model.feature_6(r2)
            fused  = F.relu(model.conv_fuse(f3 + r3), inplace=False)
            fused  = fused.view(B, T * 256, *fused.shape[-2:])
            out    = model.cls_module(fused)
            embed  = out.view(B, 256).cpu().numpy()
            out2   = model.dropout_layer(out.view(B, 256))
            logits = model.last_fc(out2)
    else:
        clip = x.to(device)
        with torch.no_grad():
            hidden = feat_last = None
            for t in range(clip.size(1)):
                feat = model.cnn(clip[:, t])
                feat_last, hidden = model.lstm(feat.unsqueeze(0), hidden)
            embed  = F.relu(model.fc1(feat_last[-1])).cpu().numpy()
            logits = model.fc2(F.relu(model.fc1(feat_last[-1])))
    return logits, embed


def _make_statuses(preds, labels, pos=1):
    out = []
    for p, l in zip(preds, labels):
        if l == pos: out.append("TP" if p == pos else "FN")
        else:        out.append("FP" if p == pos else "TN")
    return np.array(out)


def _show(fig, key=None):
    """Display matplotlib figure in Streamlit then close it."""
    st.pyplot(fig, use_container_width=True)
    plt.close(fig)


def _show_img(path: str, caption: str = ""):
    """Display a saved PNG file."""
    img = Image.open(path)
    st.image(img, caption=caption, use_container_width=True)


# ─────────────────────────────────────────────────────────────────────────────
# Cache-backed loader
# ─────────────────────────────────────────────────────────────────────────────

@st.cache_resource(show_spinner="Loading model weights…")
def _load_model_cached(config_path: str, data_root_override: str, device: str):
    with open(config_path) as f:
        cfg = yaml.safe_load(f)
    if data_root_override:
        cfg["data"]["root"] = data_root_override

    model = build_model(cfg["model"])
    ckpt  = cfg.get("eval", {}).get("checkpoint")
    loaded = False
    if ckpt and Path(ckpt).is_file():
        state = torch.load(ckpt, map_location=device, weights_only=True)
        model.load_state_dict(state)
        loaded = True
    model.to(device).eval()
    return model, cfg, loaded


@st.cache_data(
    show_spinner="Running inference…",
    hash_funcs={torch.nn.Module: id},
)
def _run_inference_cached(model_id: int, config_path: str,
                          data_root_override: str, device: str):
    """Returns (preds, labels, probs, embeds, dataset_x, dataset_y)."""
    with open(config_path) as f:
        cfg = yaml.safe_load(f)
    if data_root_override:
        cfg["data"]["root"] = data_root_override

    model, _, _ = _load_model_cached(config_path, data_root_override, device)
    dual = _is_dual(cfg)
    _train_ds, val_ds = build_dataset(cfg["data"], model)
    loader = DataLoader(val_ds, batch_size=1, shuffle=False, num_workers=0)

    all_preds, all_labels, all_probs, all_embeds = [], [], [], []
    model.eval()
    for x, y in loader:
        logits, embed = _forward_with_embedding(model, x, device, dual)
        probs = F.softmax(logits, dim=1).cpu().numpy()
        all_preds.extend(probs.argmax(axis=1).tolist())
        all_labels.extend(y.numpy().tolist())
        all_probs.extend(probs.tolist())
        all_embeds.extend(embed.tolist())

    return (
        np.array(all_preds, dtype=int),
        np.array(all_labels, dtype=int),
        np.array(all_probs),
        np.array(all_embeds),
        val_ds.x,    # list of frame-path lists
        val_ds.y,    # list of labels
    )


# ─────────────────────────────────────────────────────────────────────────────
# Sidebar
# ─────────────────────────────────────────────────────────────────────────────

def build_sidebar():
    with st.sidebar:
        st.markdown("## 🔥 VSMOKED Analysis")
        st.caption("Deep error analysis for CNN-LSTM and STCNet.")
        st.divider()

        # ── config files ──────────────────────────────────────────────────────
        config_dir = _REPO / "configs"
        available  = sorted(config_dir.glob("*.yaml")) if config_dir.exists() else []
        avail_strs = [str(p) for p in available]
        avail_names = [p.stem for p in available]

        selected_idx = st.multiselect(
            "Model configs",
            options=list(range(len(avail_strs))),
            default=list(range(min(2, len(avail_strs)))),
            format_func=lambda i: avail_names[i],
            help="Select one or more YAML config files to analyse.",
        )
        selected_configs = [avail_strs[i] for i in selected_idx]

        st.divider()

        # ── data ──────────────────────────────────────────────────────────────
        data_root = st.text_input(
            "Data root override",
            value="",
            placeholder="Leave blank to use config default",
            help="Absolute path to the WSDataset root folder.",
        ).strip() or None

        class_names_raw = st.text_input(
            "Class names (comma-separated)",
            value="nonsmoke,smoke",
            help="Label names in index order.",
        )
        class_names = [c.strip() for c in class_names_raw.split(",") if c.strip()]

        device = st.selectbox(
            "Device",
            options=["cuda", "cpu"],
            index=0 if torch.cuda.is_available() else 1,
        )

        st.divider()

        # ── analysis options ──────────────────────────────────────────────────
        with st.expander("Analysis options", expanded=False):
            run_gradcam  = st.checkbox("Run Grad-CAM", value=True)
            tsne_perp    = st.slider("t-SNE perplexity", 5, 50, 15)
            n_temporal   = st.slider("Temporal clips (max)", 2, 20, 8)

        st.divider()

        run_btn = st.button("▶ Run Analysis", use_container_width=True, type="primary")

    return selected_configs, data_root, class_names, device, run_gradcam, tsne_perp, n_temporal, run_btn


# ─────────────────────────────────────────────────────────────────────────────
# Per-model analysis
# ─────────────────────────────────────────────────────────────────────────────

def compute_analysis(selected_configs, data_root, class_names, device):
    results: Dict[str, dict] = {}

    for cp in selected_configs:
        try:
            model, cfg, loaded = _load_model_cached(cp, data_root or "", device)
            name = _model_name(cfg, cp)
            dual = _is_dual(cfg)

            preds, labels, probs, embeds, ds_x, ds_y = _run_inference_cached(
                id(model), cp, data_root or "", device
            )
            statuses = _make_statuses(preds, labels)

            m_obj = ClassificationMetrics(num_classes=len(class_names))
            m_obj.update(
                torch.tensor(probs, dtype=torch.float32),
                torch.tensor(labels, dtype=torch.long),
            )
            metrics = m_obj.compute()

            results[name] = dict(
                model=model, cfg=cfg, dual=dual, loaded=loaded,
                preds=preds, labels=labels, probs=probs,
                embeds=embeds, statuses=statuses,
                metrics=metrics,
                ds_x=ds_x, ds_y=ds_y,
            )
        except Exception as e:
            st.error(f"Failed to load {Path(cp).stem}: {e}")

    return results


# ─────────────────────────────────────────────────────────────────────────────
# Tab renderers
# ─────────────────────────────────────────────────────────────────────────────

def tab_overview(results, class_names):
    st.subheader("Model Performance Overview")

    # ── metrics table ─────────────────────────────────────────────────────────
    import pandas as pd
    rows = []
    for name, r in results.items():
        m = r["metrics"]
        s = dict(zip(*np.unique(r["statuses"], return_counts=True)))
        rows.append({
            "Model":      name,
            "Checkpoint": "✅" if r["loaded"] else "⚠️ random",
            "Samples":    len(r["preds"]),
            "Accuracy":   f"{m['accuracy']:.4f}",
            "Macro F1":   f"{m['macro_f1']:.4f}",
            "Precision":  f"{m['macro_precision']:.4f}",
            "Recall":     f"{m['macro_recall']:.4f}",
            "TP": s.get("TP", 0), "TN": s.get("TN", 0),
            "FP": s.get("FP", 0), "FN": s.get("FN", 0),
        })
    df = pd.DataFrame(rows).set_index("Model")
    st.dataframe(df, use_container_width=True)

    # ── confusion matrices ────────────────────────────────────────────────────
    st.divider()
    st.subheader("Confusion Matrices")
    cols = st.columns(len(results))
    for col, (name, r) in zip(cols, results.items()):
        with col:
            fig = plot_confusion_matrix(
                r["labels"], r["preds"], class_names,
                title=name, save_path=None,
            )
            _show(fig)


def tab_confidence(results, class_names):
    st.subheader("Prediction Confidence Distribution")
    st.caption(
        "Shows how confident the model is when it's **right** (TP/TN) vs **wrong** (FP/FN). "
        "Errors peaking near 1.0 indicate overconfidence — a calibration problem."
    )
    for name, r in results.items():
        st.markdown(f"#### {name}")
        fig = plot_confidence_hist(
            r["probs"], r["labels"], r["preds"], class_names,
            title=f"{name} — Confidence", save_path=None,
        )
        _show(fig)


def tab_roc_pr(results, class_names):
    st.subheader("ROC & PR Curves")
    st.caption(
        "**ROC AUC** = overall discrimination ability. "
        "**PR AP** = quality of smoke detections (favoured metric on imbalanced data)."
    )
    roc_pr_data = {
        n: (r["labels"], r["probs"][:, 1], r["preds"])
        for n, r in results.items()
    }
    fig = plot_roc_pr_curves(roc_pr_data, title="ROC & PR — All Models", save_path=None)
    _show(fig)


def tab_tsne(results, class_names, perplexity):
    st.subheader("t-SNE Feature Space")
    st.caption(
        "Projects the model's internal embeddings to 2-D. "
        "**Left**: coloured by true class.  **Right**: coloured by correctness (× = error). "
        "Errors at cluster boundaries are expected; errors deep inside the wrong cluster signal systematic confusion."
    )
    for name, r in results.items():
        n = len(r["embeds"])
        if n < 4:
            st.warning(f"{name}: only {n} samples — t-SNE needs at least 4.")
            continue
        perp = min(perplexity, n - 1)
        st.markdown(f"#### {name}  (n={n}, perplexity={perp})")
        with st.spinner("Running t-SNE…"):
            fig = plot_tsne(
                r["embeds"], r["labels"], r["preds"], class_names,
                model_name=name, perplexity=perp, save_path=None,
            )
        _show(fig)


def tab_temporal(results, class_names, n_temporal, device):
    st.subheader("Temporal Confidence Curves")
    st.caption(
        "A sliding window of length `sequence_length` sweeps each video. "
        "Smoke clips should rise quickly; nonsmoke clips should stay flat. "
        "Error clips are shown first."
    )

    def _get_clips(r):
        seen, clips = set(), []
        for idx, paths in enumerate(r["ds_x"]):
            d = os.path.dirname(paths[0])
            if d not in seen:
                seen.add(d)
                clips.append(dict(
                    frame_dir=d,
                    label=r["labels"][idx] if idx < len(r["labels"]) else r["ds_y"][idx],
                    sample_idx=idx,
                ))
        return clips

    for name, r in results.items():
        st.markdown(f"#### {name}")
        clips  = _get_clips(r)
        preds, labels = r["preds"], r["labels"]
        cfg, dual, model = r["cfg"], r["dual"], r["model"]

        err_c  = [c for c in clips if c["sample_idx"] < len(preds)
                  and preds[c["sample_idx"]] != labels[c["sample_idx"]]]
        ok_c   = [c for c in clips if c["sample_idx"] < len(preds)
                  and preds[c["sample_idx"]] == labels[c["sample_idx"]]]
        chosen = (err_c + ok_c)[:n_temporal]

        if not chosen:
            st.info("No video clips found."); continue

        hard_t  = _build_transforms(cfg, dual)
        seq_len = cfg["data"].get("sequence_length", 8)
        alpha   = cfg["data"].get("residual_alpha", 10.0)
        data    = []

        prog = st.progress(0, text="Computing temporal curves…")
        for ci, clip_info in enumerate(chosen):
            vd = clip_info["frame_dir"]
            all_f = sorted([
                os.path.join(vd, fn) for fn in os.listdir(vd)
                if fn.lower().endswith((".jpg", ".png", ".jpeg"))
            ])
            if len(all_f) < seq_len:
                continue
            si   = clip_info["sample_idx"]
            lbl  = labels[si] if si < len(labels) else clip_info["label"]
            pred = preds[si]  if si < len(preds)  else -1

            pos, conf = temporal_confidence(
                model, all_f, seq_len, hard_t,
                device=device, is_dual_stream=dual,
                residual_alpha=alpha, class_idx=1, step=1,
            )
            data.append(dict(
                positions=pos, confidences=conf,
                label=lbl, pred=pred,
                name=os.path.basename(vd),
            ))
            prog.progress((ci + 1) / len(chosen), text=f"Clip {ci+1}/{len(chosen)}")

        prog.empty()
        if data:
            fig = plot_temporal_curves(data, class_names,
                                       title=f"{name} — Temporal Confidence",
                                       save_path=None)
            _show(fig)
        else:
            st.info("Clips too short for temporal analysis.")


def tab_errors(results, class_names):
    st.subheader("Error Cases — Frame Grids")
    st.caption(
        "Visual inspection of misclassified clips.  "
        "**FP** = nonsmoke classified as smoke (false alarm).  "
        "**FN** = real smoke classified as nonsmoke (missed detection)."
    )
    for name, r in results.items():
        preds, labels, probs, statuses = r["preds"], r["labels"], r["probs"], r["statuses"]
        errs = [i for i in range(len(preds)) if preds[i] != labels[i]]
        st.markdown(f"#### {name}  —  {len(errs)} / {len(preds)} errors")

        if not errs:
            st.success("No errors on this split!"); continue

        # Status filter
        status_filter = st.selectbox(
            "Filter by", ["All", "FP", "FN"],
            key=f"err_filter_{name}",
        )
        if status_filter != "All":
            errs = [i for i in errs if statuses[i] == status_filter]
            st.caption(f"{len(errs)} {status_filter} samples")

        samples = []
        for idx in errs[:12]:
            samples.append(dict(
                frame_paths=r["ds_x"][idx],
                label=int(labels[idx]),
                pred=int(preds[idx]),
                confidence=float(probs[idx, preds[idx]]),
                status=statuses[idx],
            ))

        if samples:
            fig = plot_error_grid(samples, class_names,
                                  title=f"{name} — {status_filter} Errors",
                                  save_path=None)
            _show(fig)


def tab_gradcam(results, class_names, device):
    st.subheader("Grad-CAM Spatial Attention")
    st.caption(
        "Highlights image regions that drove the prediction.  "
        "**Red = high influence, blue = low influence.**  "
        "Correct predictions should highlight smoke; errors often highlight background artifacts."
    )

    model_choice = st.selectbox("Model", list(results.keys()), key="gcam_model")
    r = results[model_choice]
    dual, cfg, model = r["dual"], r["cfg"], r["model"]
    preds, labels, probs, statuses = r["preds"], r["labels"], r["probs"], r["statuses"]

    # Filter options
    status_filter = st.selectbox(
        "Show samples with status",
        ["All", "TP", "TN", "FP", "FN"],
        key="gcam_status",
    )
    indices = list(range(len(preds)))
    if status_filter != "All":
        indices = [i for i in indices if statuses[i] == status_filter]

    if not indices:
        st.info("No samples match this filter."); return

    max_idx = len(indices) - 1
    sel_pos = st.slider("Sample position in filtered list", 0, max_idx, 0, key="gcam_slider")
    idx = indices[sel_pos]

    # Show sample info
    true_cls = class_names[labels[idx]] if labels[idx] < len(class_names) else str(labels[idx])
    pred_cls = class_names[preds[idx]]  if preds[idx]  < len(class_names) else str(preds[idx])
    conf     = float(probs[idx, preds[idx]])

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("True class",     true_cls)
    c2.metric("Predicted",      pred_cls)
    c3.metric("Confidence",     f"{conf:.3f}")
    c4.metric("Status",         statuses[idx])

    # Frame preview
    fps = r["ds_x"][idx]
    n_show = min(8, len(fps))
    step   = max(1, len(fps) // n_show)
    preview_cols = st.columns(n_show)
    for ci, col in enumerate(preview_cols):
        fp = fps[ci * step]
        col.image(Image.open(fp).convert("RGB"), use_container_width=True,
                  caption=f"t={ci*step}")

    if st.button("Compute Grad-CAM", type="primary", key="gcam_btn"):
        hard_t = _build_transforms(cfg, dual)
        imgs   = [Image.open(p).convert("RGB") for p in fps]
        mid    = imgs[len(imgs) // 2]

        cam = GradCAMSTCNet(model, "rgb") if dual else GradCAMCNNLSTM(model, frame_idx=-1)

        try:
            with st.spinner("Computing Grad-CAM…"):
                if dual:
                    from torchvision import transforms as T_
                    alpha = cfg["data"].get("residual_alpha", 10.0)
                    rgb_t = torch.stack([hard_t(im) for im in imgs]).unsqueeze(0).to(device)
                    to_t  = T_.ToTensor()
                    padded = imgs + [imgs[-1]]
                    res_list = [
                        to_t(ImageChops.difference(padded[i], padded[i+1]).point(
                            lambda x: min(255, int(x * alpha))
                        ))
                        for i in range(len(imgs))
                    ]
                    res_t   = torch.stack(res_list).unsqueeze(0).to(device)
                    heatmap = cam(rgb_t, res_t, class_idx=int(preds[idx]))
                else:
                    clip    = torch.stack([hard_t(im) for im in imgs]).unsqueeze(0).to(device)
                    heatmap = cam(clip, class_idx=int(preds[idx]))

            from src.visualization.gradcam import GradCAM
            overlay = GradCAM.overlay(mid, heatmap, alpha=0.5)

            fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))
            ax1.imshow(mid);     ax1.set_title("Original frame"); ax1.axis("off")
            ax2.imshow(overlay); ax2.set_title("Grad-CAM overlay"); ax2.axis("off")
            plt.suptitle(
                f"{model_choice}  |  GT: {true_cls}  Pred: {pred_cls}  "
                f"conf={conf:.3f}  [{statuses[idx]}]",
                fontsize=11,
            )
            plt.tight_layout()
            _show(fig)

            # Optionally show all-frame CAMs for CNN-LSTM
            if not dual:
                if st.checkbox("Show Grad-CAM for all frames", key="gcam_all"):
                    clip = torch.stack([hard_t(im) for im in imgs]).unsqueeze(0).to(device)
                    heatmaps = cam.run_all_frames(clip, class_idx=int(preds[idx]))
                    T = len(heatmaps)
                    fig2, axes = plt.subplots(2, T, figsize=(T * 2.5, 5))
                    for ti in range(T):
                        axes[0, ti].imshow(imgs[ti]); axes[0, ti].axis("off")
                        axes[0, ti].set_title(f"t={ti}", fontsize=8)
                        ov = GradCAM.overlay(imgs[ti], heatmaps[ti], alpha=0.5)
                        axes[1, ti].imshow(ov); axes[1, ti].axis("off")
                    plt.suptitle(f"{model_choice} — All-frame Grad-CAM", fontsize=11)
                    plt.tight_layout()
                    _show(fig2)

        except Exception as e:
            st.error(f"Grad-CAM failed: {e}")
        finally:
            try: cam.remove_hooks()
            except Exception: pass


def tab_calibration(results, class_names):
    st.subheader("Calibration — Reliability Diagrams")
    st.caption(
        "A well-calibrated model's confidence equals its empirical accuracy. "
        "**ECE (Expected Calibration Error)** is the area between the diagonal and the reliability curve — lower is better. "
        "This is a direct source of measurement uncertainty ($u_1$) in the GUM analysis."
    )
    calib_data = {n: (r["labels"], r["probs"][:, 1]) for n, r in results.items()}
    fig = plot_calibration(calib_data, title="Calibration — All Models", save_path=None)
    _show(fig)


def tab_per_class(results, class_names):
    st.subheader("Per-Class Precision / Recall / F1")
    st.caption(
        "**Recall for smoke (class 1) is the primary safety metric** — missing a real fire is more costly than a false alarm."
    )
    all_metrics = {n: r["metrics"] for n, r in results.items()}
    fig = plot_per_class_metrics(all_metrics, class_names,
                                 title="Per-Class Metrics", save_path=None)
    _show(fig)


def tab_sample_browser(results, class_names):
    st.subheader("Sample Browser")
    st.caption("Inspect any individual sample: view frames, probabilities, and raw embedding norm.")

    model_choice = st.selectbox("Model", list(results.keys()), key="sb_model")
    r = results[model_choice]
    preds, labels, probs, statuses = r["preds"], r["labels"], r["probs"], r["statuses"]

    col1, col2 = st.columns([1, 2])
    with col1:
        st.markdown("**Filter**")
        status_filter = st.selectbox("Status", ["All", "TP", "TN", "FP", "FN"], key="sb_filter")
        indices = list(range(len(preds)))
        if status_filter != "All":
            indices = [i for i in indices if statuses[i] == status_filter]
        st.caption(f"{len(indices)} samples")

        if not indices:
            st.info("No samples for this filter."); return

        sel = st.number_input("Sample index (in filtered list)",
                              min_value=0, max_value=len(indices)-1, value=0, key="sb_idx")
        idx = indices[sel]

    with col2:
        true_cls = class_names[labels[idx]] if labels[idx] < len(class_names) else str(labels[idx])
        pred_cls = class_names[preds[idx]]  if preds[idx]  < len(class_names) else str(preds[idx])
        conf_    = float(probs[idx, preds[idx]])
        true_p   = float(probs[idx, labels[idx]])

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("True class",    true_cls)
        m2.metric("Predicted",     pred_cls)
        m3.metric("Pred conf",     f"{conf_:.3f}")
        m4.metric("True-cls prob", f"{true_p:.3f}")

        status_color = {"TP": "🟢", "TN": "🔵", "FP": "🔴", "FN": "🟡"}
        st.markdown(f"**Status:** {status_color.get(statuses[idx], '⚪')} {statuses[idx]}")

        # Probability bar
        fig, ax = plt.subplots(figsize=(5, 1.5))
        bars = ax.barh(class_names, probs[idx],
                       color=["#3498db", "#e74c3c"][:len(class_names)])
        ax.set_xlim(0, 1)
        ax.set_xlabel("Probability")
        ax.axvline(0.5, color="grey", linestyle="--", linewidth=0.8)
        for b, v in zip(bars, probs[idx]):
            ax.text(v + 0.01, b.get_y() + b.get_height()/2,
                    f"{v:.3f}", va="center", fontsize=9)
        plt.tight_layout()
        _show(fig)

    # Frame strip
    fps    = r["ds_x"][idx]
    n_show = min(10, len(fps))
    step   = max(1, len(fps) // n_show)
    cols   = st.columns(n_show)
    for ci, col in enumerate(cols):
        col.image(Image.open(fps[ci * step]).convert("RGB"),
                  use_container_width=True, caption=f"t={ci*step}")

    # Embedding norm
    if r["embeds"].ndim == 2 and idx < len(r["embeds"]):
        norm = float(np.linalg.norm(r["embeds"][idx]))
        st.caption(f"Embedding L2 norm: {norm:.3f}  |  dim: {r['embeds'].shape[1]}")


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def main():
    selected_configs, data_root, class_names, device, \
        run_gradcam, tsne_perp, n_temporal, run_btn = build_sidebar()

    st.title("🔥 VSMOKED — Deep Error Analysis")

    if "results" not in st.session_state:
        st.session_state.results = {}

    if run_btn:
        if not selected_configs:
            st.warning("Select at least one config file in the sidebar.")
        else:
            with st.spinner("Loading models and running inference…"):
                st.session_state.results = compute_analysis(
                    selected_configs, data_root, class_names, device
                )

    results = st.session_state.results

    if not results:
        st.info(
            "👈  Select model configs in the sidebar, then click **▶ Run Analysis**.\n\n"
            "The first run loads model weights and runs inference on the test split. "
            "Results are cached — subsequent tab switches are instant."
        )
        return

    # ── tabs ──────────────────────────────────────────────────────────────────
    tabs = st.tabs([
        "📊 Overview",
        "📈 Confidence",
        "📉 ROC / PR",
        "🔵 t-SNE",
        "⏱ Temporal",
        "❌ Errors",
        "🔥 Grad-CAM",
        "⚖️ Calibration",
        "🎯 Per-Class",
        "🔍 Browse",
    ])

    with tabs[0]:  tab_overview(results, class_names)
    with tabs[1]:  tab_confidence(results, class_names)
    with tabs[2]:  tab_roc_pr(results, class_names)
    with tabs[3]:  tab_tsne(results, class_names, tsne_perp)
    with tabs[4]:  tab_temporal(results, class_names, n_temporal, device)
    with tabs[5]:  tab_errors(results, class_names)
    with tabs[6]:
        if run_gradcam:
            tab_gradcam(results, class_names, device)
        else:
            st.info("Grad-CAM is disabled. Enable it in **Analysis options** in the sidebar.")
    with tabs[7]:  tab_calibration(results, class_names)
    with tabs[8]:  tab_per_class(results, class_names)
    with tabs[9]:  tab_sample_browser(results, class_names)


if __name__ == "__main__":
    main()
