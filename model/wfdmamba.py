import torch
from torch import nn

from ._wfdmamba_blocks import Downsample, Stem, wfdmamba_block


def _build_stage(channels: int, height: int, width: int, depth: int) -> nn.Module:
    if depth == 1:
        return wfdmamba_block(channels, height, width)
    return nn.Sequential(*(wfdmamba_block(channels, height, width) for _ in range(depth)))


class WFDMamba(nn.Module):
    """Three-stage classifier for 224x224 RGB images that returns logits."""

    def __init__(
        self,
        num_classes: int,
        *,
        stage_depths: tuple[int, int, int] | list[int] = (1, 1, 1),
    ) -> None:
        super().__init__()
        if isinstance(num_classes, bool) or not isinstance(num_classes, int) or num_classes < 1:
            raise ValueError("num_classes must be a positive integer")
        if not isinstance(stage_depths, (tuple, list)) or len(stage_depths) != 3:
            raise ValueError("stage_depths must be a tuple or list of three positive integers")
        if any(isinstance(depth, bool) or not isinstance(depth, int) or depth < 1 for depth in stage_depths):
            raise ValueError("stage_depths must contain three positive integers")
        self.stage_depths = tuple(stage_depths)
        depth1, depth2, depth3 = self.stage_depths

        self.stem = Stem()
        self.b1 = _build_stage(64, 56, 56, depth1)
        self.down1 = Downsample(64, 128)
        self.b2 = _build_stage(128, 28, 28, depth2)
        self.down2 = Downsample(128, 256)
        self.b3 = _build_stage(256, 14, 14, depth3)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Linear(256, num_classes, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not isinstance(x, torch.Tensor) or not x.is_floating_point():
            raise ValueError("x must be a floating-point torch.Tensor")
        if x.ndim != 4 or x.shape[1] != 3:
            raise ValueError("x must have shape [N, 3, H, W]")
        if x.numel() == 0:
            raise ValueError("x must have positive batch, height, and width")

        x = self.stem(x)
        x = self.b1(x)
        x = self.down1(x)
        x = self.b2(x)
        x = self.down2(x)
        x = self.b3(x)
        return self.classifier(self.pool(x).flatten(1))
