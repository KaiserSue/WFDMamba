from numbers import Real

import torch
from torch import Tensor, nn

from ._wfdmamba_blocks import Downsample, FFN, FrequencyGuidedSS2D, RepConv, Stem


class WFDMambaChannelSplit(nn.Module):
    """Allocate disjoint channels to the frequency and local branches per stage."""

    def __init__(
        self,
        num_classes: int = 100,
        *,
        stage_depths: tuple[int, ...] | list[int] = (1, 2, 1),
        global_ratio: tuple[float, ...] | list[float] = (0.25, 0.5, 0.75),
        global_branch: type[nn.Module] = FrequencyGuidedSS2D,
    ) -> None:
        super().__init__()
        if type(num_classes) is not int or num_classes < 1:
            raise ValueError("num_classes must be a positive integer")
        if (not isinstance(stage_depths, (tuple, list)) or len(stage_depths) != 3
                or any(type(d) is not int or d < 1 for d in stage_depths)):
            raise ValueError("stage_depths must contain three positive integers")
        if not isinstance(global_ratio, (tuple, list)) or len(global_ratio) != 3:
            raise ValueError("global_ratio must contain three channel fractions")

        self.stage_depths = tuple(stage_depths)
        self.global_ratio = tuple(global_ratio)
        specs = ((64, 56, 4), (128, 28, 3), (256, 14, 2))
        widths = []
        for i, ((channels, _, _), ratio) in enumerate(zip(specs, global_ratio), 1):
            if not isinstance(ratio, Real) or not 0 < ratio < 1:
                raise ValueError(f"stage {i} global_ratio must be between 0 and 1, got {ratio!r}")
            width = int(channels * ratio)
            if not 0 < width < channels:
                raise ValueError(f"stage {i} global_ratio={ratio} leaves an empty branch")
            widths.append(width)

        self.stem = Stem()
        stages = []
        for (channels, size, layers), width, depth in zip(specs, widths, stage_depths):
            stages.append(nn.Sequential(*(
                _ChannelSplitBlock(channels, size, width, layers, global_branch)
                for _ in range(depth)
            )))
        self.b1, self.b2, self.b3 = stages
        self.down1 = Downsample(64, 128)
        self.down2 = Downsample(128, 256)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Linear(256, num_classes)

    def forward(self, images: Tensor) -> Tensor:
        if not isinstance(images, Tensor) or not images.is_floating_point():
            raise ValueError("images must be a floating-point torch.Tensor")
        if images.ndim != 4 or images.shape[1:] != (3, 224, 224) or images.shape[0] == 0:
            raise ValueError("images must have shape [B, 3, 224, 224] with B > 0")
        x = self.b1(self.stem(images))
        x = self.b2(self.down1(x))
        x = self.b3(self.down2(x))
        return self.classifier(self.pool(x).flatten(1))


class _ChannelSplitBlock(nn.Module):
    def __init__(self, channels: int, size: int, global_channels: int,
                 rep_layers: int, global_branch: type[nn.Module]) -> None:
        super().__init__()
        self.global_channels = global_channels
        self.local_channels = channels - global_channels
        self.global_branch = global_branch(global_channels, size, size)
        self.rep_layers = rep_layers
        layers = [RepConv(self.local_channels)]
        for _ in range(rep_layers - 1):
            layers.extend((nn.ReLU(), RepConv(self.local_channels)))
        self.local_branch = nn.Sequential(*layers)
        self.ffn = FFN(channels)

    def forward(self, x: Tensor) -> Tensor:
        x_global, x_local = x.split((self.global_channels, self.local_channels), dim=1)
        g = self.global_branch(x_global)
        local = self.local_branch(x_local).to(g.dtype)
        residual = x + torch.cat((g, local), dim=1)
        return residual + self.ffn(residual)
