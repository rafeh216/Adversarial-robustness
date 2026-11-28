"""
ResNet-18 adapted for CIFAR-10 (32×32 images).

Key modifications compared to the ImageNet variant:
  1. First conv is 3×3 with stride 1 and padding 1 (instead of 7×7 / stride 2).
  2. The initial MaxPool is removed.
  3. A Normalize layer is prepended so inputs stay in [0, 1].

Reference:
  He et al., "Deep Residual Learning for Image Recognition", CVPR 2016.
"""

from __future__ import annotations

from typing import List, Optional, Type

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..data.cifar10 import CIFAR10_MEAN, CIFAR10_STD
from .normalize import Normalize


# ──────────────────────────────────────────────────────────────────────
# Basic residual block (two 3×3 convolutions)
# ──────────────────────────────────────────────────────────────────────

class BasicBlock(nn.Module):
    expansion: int = 1

    def __init__(
        self,
        in_planes: int,
        planes: int,
        stride: int = 1,
        downsample: Optional[nn.Module] = None,
    ) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(
            in_planes, planes, 3, stride=stride, padding=1, bias=False,
        )
        self.bn1 = nn.BatchNorm2d(planes)
        self.conv2 = nn.Conv2d(
            planes, planes, 3, stride=1, padding=1, bias=False,
        )
        self.bn2 = nn.BatchNorm2d(planes)
        self.downsample = downsample

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = x

        out = F.relu(self.bn1(self.conv1(x)), inplace=True)
        out = self.bn2(self.conv2(out))

        if self.downsample is not None:
            identity = self.downsample(x)

        out += identity
        out = F.relu(out, inplace=True)
        return out


# ──────────────────────────────────────────────────────────────────────
# CIFAR ResNet
# ──────────────────────────────────────────────────────────────────────

class CIFARResNet(nn.Module):
    """ResNet adapted for 32×32 inputs with built-in normalization."""

    def __init__(
        self,
        block: Type[BasicBlock],
        layers: List[int],
        num_classes: int = 10,
    ) -> None:
        super().__init__()
        self.in_planes = 64

        # ── Normalize inputs from [0, 1] to zero-mean / unit-var ──────
        self.normalize = Normalize(CIFAR10_MEAN, CIFAR10_STD)

        # ── CIFAR stem: 3×3 conv, stride 1, no max pool ──────────────
        self.conv1 = nn.Conv2d(3, 64, 3, stride=1, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(64)

        # ── Residual stages ───────────────────────────────────────────
        self.layer1 = self._make_layer(block, 64,  layers[0], stride=1)
        self.layer2 = self._make_layer(block, 128, layers[1], stride=2)
        self.layer3 = self._make_layer(block, 256, layers[2], stride=2)
        self.layer4 = self._make_layer(block, 512, layers[3], stride=2)

        # ── Classifier head ───────────────────────────────────────────
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(512 * block.expansion, num_classes)

        # ── Weight initialization ─────────────────────────────────────
        self._init_weights()

    # ----------------------------------------------------------------
    def _make_layer(
        self,
        block: Type[BasicBlock],
        planes: int,
        num_blocks: int,
        stride: int,
    ) -> nn.Sequential:
        downsample = None
        if stride != 1 or self.in_planes != planes * block.expansion:
            downsample = nn.Sequential(
                nn.Conv2d(
                    self.in_planes, planes * block.expansion,
                    1, stride=stride, bias=False,
                ),
                nn.BatchNorm2d(planes * block.expansion),
            )

        layers: List[nn.Module] = [
            block(self.in_planes, planes, stride, downsample),
        ]
        self.in_planes = planes * block.expansion
        for _ in range(1, num_blocks):
            layers.append(block(self.in_planes, planes))

        return nn.Sequential(*layers)

    # ----------------------------------------------------------------
    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(
                    m.weight, mode="fan_out", nonlinearity="relu",
                )
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

    # ----------------------------------------------------------------
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Normalize [0,1] → standardised
        x = self.normalize(x)

        x = F.relu(self.bn1(self.conv1(x)), inplace=True)

        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)

        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.fc(x)
        return x


# ──────────────────────────────────────────────────────────────────────
# Public constructors
# ──────────────────────────────────────────────────────────────────────

def resnet18_cifar(num_classes: int = 10) -> CIFARResNet:
    """ResNet-18 for CIFAR-10 (32×32)."""
    return CIFARResNet(BasicBlock, [2, 2, 2, 2], num_classes=num_classes)
