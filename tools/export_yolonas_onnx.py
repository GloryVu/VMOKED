"""Export the trained YOLO-NAS L smoke detector to ONNX with a TensorRT
EfficientNMS head, in the format the customised Frigate TensorRT detector
(deploy/frigate/frigate/detectors/plugins/tensorrt.py) expects:

    input  : images      [1, 3, H, W]  float32, RGB, 0..1
    outputs: num_dets    [1, 1]        int32
             det_boxes   [1, K, 4]     float32 (x0, y0, x1, y1 in input pixels)
             det_scores  [1, K]        float32
             det_classes [1, K]        int32

Ported from notebooks/export_onnx.ipynb.

Usage:
    python tools/export_yolonas_onnx.py \
        --ckpt weight/results/checkpoints/smoke_detection/RUN_20240421_063919_253885/ckpt_best.pth \
        --out deploy/models/yolonas_l_smoke_640.onnx
"""
import argparse
import os
import sys

import onnx
import torch
import torch.nn as nn
from super_gradients.common.object_names import Models
from super_gradients.training import models


class TRT_NMS(torch.autograd.Function):
    """Placeholder op exported as the TensorRT EfficientNMS_TRT plugin."""

    @staticmethod
    def forward(ctx, boxes, scores, background_class=-1, box_coding=0, iou_threshold=0.45,
                max_output_boxes=100, plugin_version="1", score_activation=0, score_threshold=0.25,
                class_agnostic=1):
        batch_size, _, num_classes = scores.shape
        num_det = torch.randint(0, max_output_boxes, (batch_size, 1), dtype=torch.int32)
        det_boxes = torch.randn(batch_size, max_output_boxes, 4)
        det_scores = torch.randn(batch_size, max_output_boxes)
        det_classes = torch.randint(0, num_classes, (batch_size, max_output_boxes), dtype=torch.int32)
        return num_det, det_boxes, det_scores, det_classes

    @staticmethod
    def symbolic(g, boxes, scores, background_class=-1, box_coding=0, iou_threshold=0.45,
                 max_output_boxes=100, plugin_version="1", score_activation=0, score_threshold=0.25,
                 class_agnostic=1):
        return g.op("TRT::EfficientNMS_TRT", boxes, scores,
                    background_class_i=background_class, box_coding_i=box_coding,
                    iou_threshold_f=iou_threshold, max_output_boxes_i=max_output_boxes,
                    plugin_version_s=plugin_version, class_agnostic_i=class_agnostic,
                    score_activation_i=score_activation, score_threshold_f=score_threshold,
                    outputs=4)


class ONNX_TRT(nn.Module):
    def __init__(self, max_obj=100, iou_thres=0.45, score_thres=0.25):
        super().__init__()
        self.max_obj, self.iou_thres, self.score_thres = max_obj, iou_thres, score_thres

    def forward(self, x):
        boxes, scores = x
        return TRT_NMS.apply(boxes, scores, -1, 0, self.iou_thres, self.max_obj, "1", 0, self.score_thres)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--size", type=int, default=640)
    ap.add_argument("--num-classes", type=int, default=1)
    ap.add_argument("--topk", type=int, default=100)
    ap.add_argument("--iou", type=float, default=0.45)
    ap.add_argument("--score", type=float, default=0.1)
    a = ap.parse_args()

    net = models.get(Models.YOLO_NAS_L, num_classes=a.num_classes, checkpoint_path=a.ckpt)
    net.eval()
    net.prep_model_for_conversion(input_size=(1, 3, a.size, a.size))

    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    models.convert_to_onnx(
        model=net, input_shape=(3, a.size, a.size), out_path=a.out,
        post_process=ONNX_TRT(a.topk, a.iou, a.score).eval(),
        # opset 13: the Frigate image runs TensorRT 8.4 (Pascal GPUs), whose parser
        # predates torch 2.x's default opset 17
        torch_onnx_export_kwargs={"opset_version": 13,
                                  "input_names": ["images"],
                                  "output_names": ["num_dets", "det_boxes", "det_scores", "det_classes"]})

    # label output dims (cosmetic, helps when inspecting with netron)
    shapes = [1, 1, 1, a.topk, 4, 1, a.topk, 1, a.topk]
    m = onnx.load(a.out)
    for o in m.graph.output:
        for d in o.type.tensor_type.shape.dim:
            d.dim_param = str(shapes.pop(0))
    onnx.save(m, a.out)
    # super-gradients swallows stdout after import, report on stderr
    print("saved", a.out, os.path.getsize(a.out) // (1 << 20), "MB", file=sys.stderr)


if __name__ == "__main__":
    main()
