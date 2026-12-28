import torch
from torch import Tensor, nn

from mamba.vmamba import SS2DScan

from . import wfdmamba_rep_local
from ._wfdmamba_blocks import FrequencyDeltaScale, RepConv
from .wfdmamba_rep_local import WFDMambaRepLocal


class AdditiveFrequencyResponse(FrequencyDeltaScale):
    """Return the projected FFT features for addition after the scan."""

    def forward(self, x: Tensor) -> Tensor:
        return self.frequency_proj(self._reconstruct(x).to(x.dtype))


class AdditiveFrequencySS2D(nn.Module):
    """Add projected FFT features to a four-way scan with base step sizes."""

    def __init__(self, channels: int, height: int, width: int, *, d_state: int = 16) -> None:
        super().__init__()
        for name, value in (
            ("channels", channels), ("height", height), ("width", width), ("d_state", d_state),
        ):
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"{name} must be a positive integer")

        self.feature_shape = (channels, height, width)
        self.rep_conv = RepConv(channels)
        self.frequency_scale = AdditiveFrequencyResponse(channels, height, width, alpha=0.2, tau=1.0)
        self.frequency_scale.query_proj.requires_grad_(False)
        self.scan = SS2DScan(channels, d_state)

    def forward(self, x: Tensor) -> Tensor:
        if not isinstance(x, Tensor) or not x.is_floating_point():
            raise TypeError("x must be a floating-point torch.Tensor")
        channels, height, width = self.feature_shape
        if x.ndim != 4 or x.shape[0] == 0 or x.shape[1:] != self.feature_shape:
            raise ValueError(
                f"x must have shape [B, {channels}, {height}, {width}] with B > 0, "
                f"got {tuple(x.shape)}"
            )

        u = self.rep_conv(x).relu()
        delta_scale = x.new_ones((x.shape[0], 1, height, width), dtype=torch.float32)
        scanned = self.scan(u, delta_scale=delta_scale)
        frequency = self.frequency_scale(x)
        return (scanned + frequency.to(scanned.dtype)).to(x.dtype)


def build_fft_add_rep_model(
    num_classes: int,
    *,
    stage_depths: tuple[int, int, int] | list[int] = (1, 1, 1),
) -> WFDMambaRepLocal:
    """Build the RepConv backbone with post-scan FFT addition in every block."""
    original_branch = wfdmamba_rep_local.FrequencyGuidedSS2D
    wfdmamba_rep_local.FrequencyGuidedSS2D = AdditiveFrequencySS2D
    try:
        return WFDMambaRepLocal(num_classes, stage_depths=stage_depths)
    finally:
        wfdmamba_rep_local.FrequencyGuidedSS2D = original_branch
