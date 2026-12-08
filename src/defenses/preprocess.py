"""
Input-preprocessing defenses with BPDA / straight-through gradients.

All preprocessing modules accept and return float tensors in [0, 1] of
shape (B, 3, H, W).
"""

from __future__ import annotations

import io
from typing import List, Optional, Tuple

import numpy as np
from PIL import Image
import torch
import torch.nn as nn
import torch.nn.functional as F


class BitDepth(nn.Module):
    """Uniform bit-depth reduction with straight-through gradient estimator."""

    def __init__(self, bits: int) -> None:
        super().__init__()
        if bits < 1 or bits > 8:
            raise ValueError(f"bits must be in [1, 8], got {bits}")
        self.bits = int(bits)
        self.levels = float((1 << self.bits) - 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_clamped = x.clamp(0.0, 1.0)
        x_q = torch.round(x_clamped * self.levels) / self.levels
        # Straight-through estimator (STE)
        return (x_clamped + (x_q - x_clamped).detach()).clamp(0.0, 1.0)


class GaussianBlur(nn.Module):
    """Differentiable depthwise Gaussian blur with reflect padding."""

    def __init__(self, sigma: float, kernel_size: int = 3) -> None:
        super().__init__()
        if kernel_size % 2 == 0 or kernel_size < 1:
            raise ValueError(f"kernel_size must be a positive odd int, got {kernel_size}")
        if sigma <= 0.0:
            raise ValueError(f"sigma must be > 0, got {sigma}")

        self.sigma = float(sigma)
        self.kernel_size = int(kernel_size)
        self.pad = self.kernel_size // 2

        coords = torch.arange(self.kernel_size, dtype=torch.float32) - self.pad
        grid_y, grid_x = torch.meshgrid(coords, coords, indexing="ij")
        kernel_2d = torch.exp(-(grid_x ** 2 + grid_y ** 2) / (2.0 * self.sigma ** 2))
        kernel_2d = kernel_2d / kernel_2d.sum()
        # Depthwise conv weight shape: (3, 1, kH, kW)
        weight = kernel_2d.view(1, 1, self.kernel_size, self.kernel_size).repeat(3, 1, 1, 1)
        self.register_buffer("weight", weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_pad = F.pad(x, (self.pad, self.pad, self.pad, self.pad), mode="reflect")
        out = F.conv2d(x_pad, self.weight.to(dtype=x.dtype), groups=3)
        return out.clamp(0.0, 1.0)


class _JPEGFunction(torch.autograd.Function):
    """PIL JPEG compression in forward pass; identity gradient (BPDA) in backward."""

    @staticmethod
    def forward(ctx, x: torch.Tensor, quality: int) -> torch.Tensor:
        orig_device = x.device
        orig_dtype = x.dtype

        x_cpu = x.detach().clamp(0.0, 1.0).cpu()
        arr_uint8 = (x_cpu.permute(0, 2, 3, 1).numpy() * 255.0).round().clip(0, 255).astype(np.uint8)

        out_list = []
        for img_np in arr_uint8:
            buf = io.BytesIO()
            Image.fromarray(img_np, mode="RGB").save(buf, format="JPEG", quality=int(quality))
            buf.seek(0)
            decoded = np.asarray(Image.open(buf).convert("RGB"), dtype=np.float32) / 255.0
            out_list.append(decoded)

        out_np = np.stack(out_list, axis=0)
        out_tensor = torch.from_numpy(out_np).permute(0, 3, 1, 2).to(device=orig_device, dtype=orig_dtype)
        return out_tensor.clamp(0.0, 1.0)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        return grad_output, None


class JPEG(nn.Module):
    """JPEG compression preprocessing with BPDA identity backward pass."""

    def __init__(self, quality: int) -> None:
        super().__init__()
        if quality < 1 or quality > 100:
            raise ValueError(f"quality must be in [1, 100], got {quality}")
        self.quality = int(quality)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return _JPEGFunction.apply(x, self.quality)


class DefendedModel(nn.Module):
    """Wrapper applying optional preprocessing before the base classifier."""

    def __init__(self, preprocess: Optional[nn.Module], base_model: nn.Module) -> None:
        super().__init__()
        self.preprocess = preprocess
        self.base_model = base_model

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.preprocess is not None:
            x = self.preprocess(x)
        return self.base_model(x)


def get_defense_grid() -> List[Tuple[str, str, Optional[nn.Module]]]:
    """Return the preprocessing defense grid as (defense_name, param_str, module)."""
    return [
        ("none", "none", None),
        ("bitdepth", "5", BitDepth(5)),
        ("bitdepth", "4", BitDepth(4)),
        ("bitdepth", "3", BitDepth(3)),
        ("gaussian_blur", "0.5", GaussianBlur(sigma=0.5, kernel_size=3)),
        ("gaussian_blur", "1.0", GaussianBlur(sigma=1.0, kernel_size=3)),
        ("jpeg", "75", JPEG(quality=75)),
        ("jpeg", "50", JPEG(quality=50)),
        ("jpeg", "30", JPEG(quality=30)),
    ]
