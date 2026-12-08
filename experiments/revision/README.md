# Revision Experiments for Measurement Journal Major Revision

## Overview

6 experiment scripts addressing reviewer comments. Run on your GPU machine (the one with super_gradients, PyTorch, and WSDataset).

## Quick Start

```bash
cd /path/to/VSMOKED
pip install super_gradients segmentation-models-pytorch matplotlib
mkdir -p revision_experiments/results/figures
```

## Experiments

| # | Script | Reviewer | What it does | Estimated time |
|---|--------|----------|-------------|----------------|
| 1 | `exp1_extended_ablation.py` | R1.2 | 8-variant ablation table | ~1 hour |
| 2 | `exp2_parameter_sensitivity.py` | R1.2, R3.3 | Threshold/ws/step sweep + plots | ~2 hours |
| 3 | `exp3_multi_iou.py` | R2.1 | All methods at IoU 0.2-0.5 | ~3 hours (all methods) |
| 4 | `exp4_kfold_cv.py` | R3.2 | 5-fold CV with CI | ~8 hours (5x training) |
| 5 | `exp5_sgs_failure.py` | R2.2 | SGS false deletion analysis | ~30 min |
| 6 | `exp6_public_dataset.py` | R3.1 | Cross-dataset evaluation | ~1 hour |

## What You Need to Adapt

Each script has `# TODO` markers where you need to plug in your data loading.
The main things to adapt:

1. **Data paths**: Point to your WSDataset location
2. **Model loading**: The scripts use `super_gradients` API for YOLO-NAS and
   `segmentation_models_pytorch` for SGS — same as your existing notebooks
3. **Prediction caching**: For exp3 (multi-IoU), you need raw predictions from
   all 10 methods. Extract these from your existing evaluation runs.

## Priority Order

Run in this order (matches paper revision priority):

1. **exp1** + **exp2** (P0: ablation + sensitivity — addresses R1.2, R3.3)
2. **exp3** (P0: multi-IoU — addresses R2.1)
3. **exp5** (P1: SGS failure — addresses R2.2, quick to run)
4. **exp4** (P1: k-fold CV — addresses R3.2, takes longest)
5. **exp6** (P1: public dataset — addresses R3.1)

## Output Format

All scripts save JSON results to `results/` and generate LaTeX table/figure
snippets printed to stdout. Copy the LaTeX output directly into the revised paper.

Figures are saved as 300dpi PNG to `results/figures/`.

## After Running

Send me the JSON files from `results/` and I will:
1. Fill in the TODO placeholders in the revised LaTeX
2. Update the revision analysis Excel table
3. Finalize the response-to-reviewers letter with actual numbers
