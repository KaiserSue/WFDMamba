from typing import NamedTuple

import numpy as np
import torch

from .model_adapter import get_last_feature


class ERFResult(NamedTuple):
    sample_count: int
    a20: float
    a50: float
    a75: float
    a95: float


def evaluate_erf(prepared, validation, erf_samples: int) -> ERFResult:
    if type(erf_samples) is not int or not 1 <= erf_samples <= validation.sample_count:
        raise ValueError(f"Invalid ERF sample count: {erf_samples}")
    model = prepared.model
    if model.training or next(model.parameters()).dtype != torch.float32:
        raise ValueError("ERF requires an FP32 eval model")
    model.requires_grad_(False)
    total = np.zeros((224, 224), dtype=np.float32)
    for i in range(erf_samples):
        image, _ = validation.dataset[i]
        contribution = _input_contribution(prepared, image)
        if not np.isfinite(contribution).all():
            raise ValueError(f"Non-finite ERF contribution at index {i}")
        total += contribution
    return ERFResult(erf_samples, *_area_ratios(total / erf_samples))


@torch.enable_grad()
def _input_contribution(prepared, image):
    device = next(prepared.model.parameters()).device
    with torch.autocast("cuda", enabled=False):
        x = image.detach().unsqueeze(0).to(device).requires_grad_()
        feature = get_last_feature(prepared, x)
        h, w = feature.shape[-2:]
        score = feature[:, :, h // 2, w // 2].relu().sum()
        gradient, = torch.autograd.grad(score, x)
        return gradient.relu().sum(dim=(0, 1)).detach().cpu().numpy()


def _area_ratios(mean_contribution):
    if mean_contribution.shape != (224, 224) or mean_contribution.dtype != np.float32:
        raise ValueError("Expected a 224x224 float32 ERF map")
    if not np.isfinite(mean_contribution).all() or (mean_contribution < 0).any():
        raise ValueError("ERF contributions must be finite and non-negative")
    values = np.log10(mean_contribution + 1)
    peak = values.max()
    if not np.isfinite(peak) or peak <= 0:
        raise ValueError("Invalid ERF peak after log transform")
    values /= peak
    total = values.sum()
    if not np.isfinite(total) or total <= 0:
        raise ValueError("Invalid ERF total")
    h, w = values.shape
    cy, cx = h // 2, w // 2
    areas = []
    thresholds = (0.20, 0.50, 0.75, 0.95)
    for r in range(1, cy):
        ratio = values[cy-r:cy+r+1, cx-r:cx+r+1].sum() / total
        while ratio > thresholds[len(areas)]:
            side = 2 * r + 1
            areas.append(100 * side / h * side / w)
            if len(areas) == len(thresholds):
                return tuple(areas)
    raise ValueError(f"ERF never exceeded {thresholds[len(areas)]:.0%}")
