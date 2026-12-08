#!/usr/bin/env python
"""Experiment 2: Parameter Sensitivity Analysis (R1.2, R3.3)
Varies key VMOKED parameters and measures F1 sensitivity.

Sweeps:
  A. Motion threshold: [0.001, 0.002, 0.003, 0.004, 0.005, 0.006, 0.007, 0.008, 0.009, 0.01]
  B. Window size (ws): [3, 5, 7, 9, 11]  (with s adjusted so l is integer)
  C. Step size (s): [1, 2, 3, 4]  (with ws=7 fixed)

Usage:
    python revision_experiments/exp2_parameter_sensitivity.py \
        --data-dir /path/to/WSDataset \
        --yolo-weights /path/to/yolonas_best.pth \
        --sgs-weights /path/to/sgs_best.pth \
        --output revision_experiments/results/exp2_sensitivity.json
"""

import argparse
import json
import os
import sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

# Reuse evaluation logic from exp1
# In practice, import from exp1 or duplicate the core evaluation function


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", required=True)
    p.add_argument("--yolo-weights", required=True)
    p.add_argument("--sgs-weights", required=True)
    p.add_argument("--label-dir", required=True)
    p.add_argument("--output", default="revision_experiments/results/exp2_sensitivity.json")
    p.add_argument("--figure-dir", default="revision_experiments/results/figures")
    return p.parse_args()


def run_vmoked_eval(predictions, gt_labels, sgs_masks, frames_data,
                    motion_threshold, window_size, step, sgs_threshold=0.8, iou_threshold=0.2):
    """Run full VMOKED pipeline with given parameters. Returns metrics dict.

    This is a self-contained evaluation function. Adapt the filtering logic
    from exp1_extended_ablation.py or your existing codebase.
    """
    # ── PLACEHOLDER: Implement using your actual VMOKED pipeline ──
    # Copy the evaluate_variant function from exp1 with use_sgs=True, use_m1=True, use_m2=True
    # but parameterized by motion_threshold, window_size, step
    #
    # Return: {"precision": float, "recall": float, "f1": float, "accuracy": float}
    raise NotImplementedError(
        "Implement this using your VMOKED pipeline. "
        "See exp1_extended_ablation.py evaluate_variant() for reference."
    )


def main():
    args = parse_args()
    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    os.makedirs(args.figure_dir, exist_ok=True)

    # ── Load data (adapt to your layout) ──
    print("Loading data and running YOLO-NAS predictions...")
    # TODO: Load predictions, gt_labels, sgs_masks, frames_data
    # Same data loading as exp1
    predictions, gt_labels, sgs_masks, frames_data = {}, {}, {}, {}

    results = {"sweep_A_threshold": [], "sweep_B_ws": [], "sweep_C_step": []}

    # ── Sweep A: Motion threshold ──
    print("\n=== Sweep A: Motion threshold ===")
    thresholds = [0.001, 0.002, 0.003, 0.004, 0.005, 0.006, 0.007, 0.008, 0.009, 0.01]
    for thr in thresholds:
        metrics = run_vmoked_eval(predictions, gt_labels, sgs_masks, frames_data,
                                  motion_threshold=thr, window_size=7, step=2)
        entry = {"threshold": thr, **metrics}
        results["sweep_A_threshold"].append(entry)
        print(f"  threshold={thr:.3f}  F1={metrics['f1']:.4f}  P={metrics['precision']:.4f}  R={metrics['recall']:.4f}")

    # ── Sweep B: Window size ──
    print("\n=== Sweep B: Window size (ws) ===")
    ws_values = [3, 5, 7, 9, 11]
    for ws in ws_values:
        # Choose step so l = (ws+1)/s is integer and >= 2
        s = 2 if ws >= 5 else 1
        metrics = run_vmoked_eval(predictions, gt_labels, sgs_masks, frames_data,
                                  motion_threshold=0.003, window_size=ws, step=s)
        entry = {"ws": ws, "step": s, "l": (ws + 1) // s, **metrics}
        results["sweep_B_ws"].append(entry)
        print(f"  ws={ws}, s={s}, l={entry['l']}  F1={metrics['f1']:.4f}")

    # ── Sweep C: Step size ──
    print("\n=== Sweep C: Step size (s) ===")
    step_values = [1, 2, 3, 4]
    for s in step_values:
        metrics = run_vmoked_eval(predictions, gt_labels, sgs_masks, frames_data,
                                  motion_threshold=0.003, window_size=7, step=s)
        l = (7 + 1) // s
        entry = {"step": s, "ws": 7, "l": l, **metrics}
        results["sweep_C_step"].append(entry)
        print(f"  s={s}, l={l}  F1={metrics['f1']:.4f}")

    # ── Save results ──
    with open(args.output, "w") as f:
        json.dump(results, f, indent=2)

    # ── Plot figures ──
    # Figure A: Motion threshold vs F1/P/R
    fig, ax = plt.subplots(figsize=(8, 5))
    thrs = [e["threshold"] for e in results["sweep_A_threshold"]]
    f1s = [e["f1"] for e in results["sweep_A_threshold"]]
    ps = [e["precision"] for e in results["sweep_A_threshold"]]
    rs = [e["recall"] for e in results["sweep_A_threshold"]]
    ax.plot(thrs, f1s, 'ro-', label='F1', linewidth=2, markersize=6)
    ax.plot(thrs, ps, 'bs--', label='Precision', linewidth=1.5)
    ax.plot(thrs, rs, 'g^--', label='Recall', linewidth=1.5)
    ax.axvline(x=0.003, color='gray', linestyle=':', label='Selected (0.003)')
    ax.set_xlabel('Motion Threshold', fontsize=12)
    ax.set_ylabel('Score', fontsize=12)
    ax.set_title('(a) Sensitivity to Motion Threshold', fontsize=13)
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)
    ax.set_ylim([0.5, 1.0])
    fig.tight_layout()
    fig.savefig(os.path.join(args.figure_dir, 'fig_sensitivity_threshold.png'), dpi=300)
    plt.close()

    # Figure B: Window size vs F1
    fig, ax = plt.subplots(figsize=(6, 4))
    wss = [e["ws"] for e in results["sweep_B_ws"]]
    f1s = [e["f1"] for e in results["sweep_B_ws"]]
    ax.bar(range(len(wss)), f1s, tick_label=[str(w) for w in wss], color='steelblue', width=0.6)
    ax.set_xlabel('Window Size (ws)', fontsize=12)
    ax.set_ylabel('F1 Score', fontsize=12)
    ax.set_title('(b) Sensitivity to Window Size', fontsize=13)
    ax.set_ylim([0.8, 1.0])
    ax.grid(True, alpha=0.3, axis='y')
    fig.tight_layout()
    fig.savefig(os.path.join(args.figure_dir, 'fig_sensitivity_ws.png'), dpi=300)
    plt.close()

    # Figure C: Step size vs F1
    fig, ax = plt.subplots(figsize=(6, 4))
    ss = [e["step"] for e in results["sweep_C_step"]]
    f1s = [e["f1"] for e in results["sweep_C_step"]]
    ax.bar(range(len(ss)), f1s, tick_label=[str(s) for s in ss], color='coral', width=0.6)
    ax.set_xlabel('Step Size (s)', fontsize=12)
    ax.set_ylabel('F1 Score', fontsize=12)
    ax.set_title('(c) Sensitivity to Step Size', fontsize=13)
    ax.set_ylim([0.8, 1.0])
    ax.grid(True, alpha=0.3, axis='y')
    fig.tight_layout()
    fig.savefig(os.path.join(args.figure_dir, 'fig_sensitivity_step.png'), dpi=300)
    plt.close()

    print(f"\n[DONE] Results saved to {args.output}")
    print(f"[DONE] Figures saved to {args.figure_dir}/")


if __name__ == "__main__":
    main()
