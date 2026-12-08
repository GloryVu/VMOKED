"""MobileNetV2 backbone with intermediate feature extraction.

Adapted from:
  Mark Sandler et al. MobileNetV2: Inverted Residuals and Linear Bottlenecks.
  arXiv:1801.04381
  https://github.com/tonylins/pytorch-mobilenet-v2
"""

import math
from collections import OrderedDict

import torch
import torch.nn as nn

__all__ = ["mobilenetv2"]


def _make_divisible(v, divisor, min_value=None):
    if min_value is None:
        min_value = divisor
    new_v = max(min_value, int(v + divisor / 2) // divisor * divisor)
    if new_v < 0.9 * v:
        new_v += divisor
    return new_v


def conv_3x3_bn(inp, oup, stride):
    return nn.Sequential(
        nn.Conv2d(inp, oup, 3, stride, 1, bias=False),
        nn.BatchNorm2d(oup),
        nn.ReLU6(inplace=True),
    )


def conv_1x1_bn(inp, oup):
    return nn.Sequential(
        nn.Conv2d(inp, oup, 1, 1, 0, bias=False),
        nn.BatchNorm2d(oup),
        nn.ReLU6(inplace=True),
    )


class InvertedResidual(nn.Module):
    def __init__(self, inp, oup, stride, expand_ratio):
        super().__init__()
        assert stride in [1, 2]

        hidden_dim = round(inp * expand_ratio)
        self.identity = stride == 1 and inp == oup

        if expand_ratio == 1:
            self.conv = nn.Sequential(
                nn.Conv2d(hidden_dim, hidden_dim, 3, stride, 1, groups=hidden_dim, bias=False),
                nn.BatchNorm2d(hidden_dim),
                nn.ReLU6(inplace=True),
                nn.Conv2d(hidden_dim, oup, 1, 1, 0, bias=False),
                nn.BatchNorm2d(oup),
            )
        else:
            self.conv = nn.Sequential(
                nn.Conv2d(inp, hidden_dim, 1, 1, 0, bias=False),
                nn.BatchNorm2d(hidden_dim),
                nn.ReLU6(inplace=True),
                nn.Conv2d(hidden_dim, hidden_dim, 3, stride, 1, groups=hidden_dim, bias=False),
                nn.BatchNorm2d(hidden_dim),
                nn.ReLU6(inplace=True),
                nn.Conv2d(hidden_dim, oup, 1, 1, 0, bias=False),
                nn.BatchNorm2d(oup),
            )

    def forward(self, x):
        if self.identity:
            return x + self.conv(x)
        return self.conv(x)


class MobileNetV2(nn.Module):
    def __init__(self, num_classes=1000, width_mult=1.0):
        super().__init__()
        self.cfgs = [
            # t,  c,  n, s
            [1,  16, 1, 1],
            [6,  24, 2, 2],
            [6,  32, 3, 2],
            [6,  64, 4, 2],
            [6,  96, 3, 1],
            [6, 160, 3, 2],
            [6, 320, 1, 1],
        ]
        self.feat_id = [1, 2, 4, 6]
        self.feat_channel = []

        input_channel = _make_divisible(32 * width_mult, 4 if width_mult == 0.1 else 8)
        layers = [conv_3x3_bn(3, input_channel, 2)]
        block = InvertedResidual
        for id_, (t, c, n, s) in enumerate(self.cfgs):
            output_channel = _make_divisible(c * width_mult, 4 if width_mult == 0.1 else 8)
            for i in range(n):
                layers.append(block(input_channel, output_channel, s if i == 0 else 1, t))
                input_channel = output_channel
            if id_ in self.feat_id:
                self.__setattr__(f"feature_{id_}", nn.Sequential(*layers))
                self.feat_channel.append(output_channel)
                layers = []

        self._initialize_weights()

    def forward(self, x):
        out = []
        for id_ in self.feat_id:
            x = self.__getattr__(f"feature_{id_}")(x)
            out.append(x)
        return out

    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                n = m.kernel_size[0] * m.kernel_size[1] * m.out_channels
                m.weight.data.normal_(0, math.sqrt(2.0 / n))
                if m.bias is not None:
                    m.bias.data.zero_()
            elif isinstance(m, nn.BatchNorm2d):
                m.weight.data.fill_(1)
                m.bias.data.zero_()
            elif isinstance(m, nn.Linear):
                m.weight.data.normal_(0, 0.01)
                m.bias.data.zero_()


def _load_state_dict(model, state_dict):
    new_model = model.state_dict()
    new_keys = list(new_model.keys())
    old_keys = list(state_dict.keys())
    restore_dict = OrderedDict()
    for i in range(len(new_keys)):
        restore_dict[new_keys[i]] = state_dict[old_keys[i]]
    model.load_state_dict(restore_dict)


def mobilenetv2(pretrained_path: str = "pretrained_weight/mobilenetv2_1.0-0c6065bc.pth", **kwargs):
    """Construct MobileNetV2 and optionally load ImageNet pretrained weights.

    If *pretrained_path* does not exist the model is returned with random
    initialisation (useful for unit tests and environments without the weight
    file).
    """
    import logging, os
    model = MobileNetV2(**kwargs)
    if os.path.exists(pretrained_path):
        state_dict = torch.load(pretrained_path, map_location="cpu", weights_only=True)
        _load_state_dict(model, state_dict)
    else:
        logging.getLogger(__name__).warning(
            "Pretrained weight not found at '%s'; using random init.", pretrained_path
        )
    return model
