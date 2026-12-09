from torch import Tensor, nn

from ._wfdmamba_blocks import Downsample, FFN, FrequencyGuidedSS2D, RepConv, Stem


class WFDMambaRepLocal(nn.Module):
    """Classify 224x224 RGB images using FFT-guided scans and local RepConv stacks."""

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
        self.b1 = _build_rep_stage(64, 56, 56, depth1, 4)
        self.down1 = Downsample(64, 128)
        self.b2 = _build_rep_stage(128, 28, 28, depth2, 3)
        self.down2 = Downsample(128, 256)
        self.b3 = _build_rep_stage(256, 14, 14, depth3, 2)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Linear(256, num_classes, bias=True)

    def forward(self, images: Tensor) -> Tensor:
        if not isinstance(images, Tensor) or not images.is_floating_point():
            raise ValueError("images must be a floating-point torch.Tensor")
        if images.ndim != 4 or images.shape[1:] != (3, 224, 224) or images.shape[0] == 0:
            raise ValueError("images must have shape [B, 3, 224, 224] with B > 0")

        x = self.stem(images)
        x = self.b1(x)
        x = self.down1(x)
        x = self.b2(x)
        x = self.down2(x)
        x = self.b3(x)
        return self.classifier(self.pool(x).flatten(1))


def _build_rep_stage(channels: int, height: int, width: int, depth: int, rep_layers: int) -> nn.Module:
    if depth == 1:
        return _RepLocalBlock(channels, height, width, rep_layers)
    return nn.Sequential(*(
        _RepLocalBlock(channels, height, width, rep_layers) for _ in range(depth)
    ))


class _RepLocalBlock(nn.Module):
    def __init__(self, channels: int, height: int, width: int, rep_layers: int) -> None:
        super().__init__()
        self.global_branch = FrequencyGuidedSS2D(channels, height, width)
        self.rep_layers = rep_layers
        layers = [RepConv(channels)]
        for _ in range(rep_layers - 1):
            layers.extend((nn.ReLU(), RepConv(channels)))
        self.local_branch = nn.Sequential(*layers)
        self.ffn = FFN(channels)

    def forward(self, x: Tensor) -> Tensor:
        global_features = self.global_branch(x)
        local_features = self.local_branch(x).to(global_features.dtype)
        residual = x + (global_features + local_features)
        return residual + self.ffn(residual)
