from numbers import Real
from sys import float_info
from typing import Tuple

import pywt
import torch
from torch import Tensor, nn, zeros_like
from torch.nn import functional as F
from torch.nn.utils.fusion import fuse_conv_bn_weights

from mamba.vmamba import SS2DScan


class Stem(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.GELU(),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.GELU(),
        )

    def forward(self, x: Tensor) -> Tensor:
        return self.layers(x)


class Downsample(nn.Module):
    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv2d(
                in_channels,
                in_channels,
                kernel_size=3,
                stride=2,
                padding=1,
                groups=in_channels,
                bias=False,
            ),
            nn.BatchNorm2d(in_channels),
            nn.GELU(),
            nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_channels),
        )

    def forward(self, x: Tensor) -> Tensor:
        return self.layers(x)


class FFN(nn.Sequential):
    """Expand and project channels with pointwise convolutions."""

    def __init__(self, channels: int) -> None:
        hidden_channels = 2 * channels
        super().__init__(
            nn.Conv2d(channels, hidden_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(hidden_channels),
            nn.ReLU(),
            nn.Conv2d(hidden_channels, channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(channels),
        )


class wfdmamba_block(nn.Module):
    """Fuse frequency-guided and wavelet features before the residual FFN."""

    def __init__(self, channels: int, height: int, width: int) -> None:
        super().__init__()
        self.global_branch = FrequencyGuidedSS2D(channels, height, width)
        self.wavelet_branch = WaveletSSM(channels)
        self.fusion = _DualInformationFusion(channels)
        self.ffn = FFN(channels)

    def forward(self, x: Tensor) -> Tensor:
        global_features = self.global_branch(x)
        wavelet_features = self.wavelet_branch(x)
        residual = x + self.fusion(global_features, wavelet_features)
        return residual + self.ffn(residual)


class _DualInformationFusion(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        self.spatial_proj = nn.Conv2d(channels, 1, kernel_size=1)
        self.channel_proj = nn.Conv2d(channels, channels, kernel_size=1)
        self.refine = nn.Sequential(
            nn.Conv2d(2 * channels, channels, kernel_size=1),
            nn.SiLU(),
            nn.Conv2d(channels, channels, kernel_size=1),
        )

    def forward(self, f: Tensor, w: Tensor) -> Tensor:
        spatial_logits = self.spatial_proj(f)
        spatial_attention = spatial_logits.flatten(2).softmax(dim=2).reshape_as(spatial_logits)
        pooled = (spatial_attention * w).sum(dim=(2, 3), keepdim=True)
        channel_attention = self.channel_proj(pooled).sigmoid()
        attention = torch.cat((spatial_attention.expand_as(f), channel_attention.expand_as(w)), dim=1)
        return f + w + self.refine(attention)


class WaveletSSM(nn.Module):
    """Scan the low-frequency Haar band and locally process the detail bands."""

    def __init__(self, channels: int, *, d_state: int = 16) -> None:
        super().__init__()
        for name, value in (("channels", channels), ("d_state", d_state)):
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"{name} must be a positive integer")

        self.channels = channels
        self.haar = _HaarWavelet2D(channels)
        self.ll_rep_conv = RepConv(channels)
        self.hl_rep_conv = RepConv(channels)
        self.lh_rep_conv = RepConv(channels)
        self.hh_rep_conv = RepConv(channels)
        self.scan = SS2DScan(channels, d_state)

    def forward(self, x: Tensor) -> Tensor:
        if not isinstance(x, Tensor) or not x.is_floating_point():
            raise TypeError("x must be a floating-point torch.Tensor")
        if x.ndim != 4 or x.shape[1] != self.channels or x.numel() == 0:
            raise ValueError(
                f"x must have nonempty shape [B, {self.channels}, H, W], got {tuple(x.shape)}"
            )
        height, width = x.shape[-2:]
        band_height, band_width = (height + 1) // 2, (width + 1) // 2
        if self.training and x.shape[0] * band_height * band_width <= 1:
            raise ValueError("training requires more than one sample per subband channel")

        ll, hl, lh, hh = self.haar.decompose(x).unbind(dim=2)
        processed_bands = torch.stack(
            (
                self.scan(self.ll_rep_conv(ll).relu()),
                self.hl_rep_conv(hl),
                self.lh_rep_conv(lh),
                self.hh_rep_conv(hh),
            ),
            dim=2,
        )
        return self.haar.reconstruct(processed_bands, (height, width)).to(x.dtype)


class _HaarWavelet2D(nn.Module):
    """Pack Haar coefficients per channel in LL, HL, LH, HH order."""

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.channels = channels
        haar = pywt.Wavelet("haar")
        self.register_buffer(
            "dec_filters",
            self._make_filters(haar.dec_lo[::-1], haar.dec_hi[::-1]),
            persistent=False,
        )
        self.register_buffer(
            "rec_filters",
            self._make_filters(haar.rec_lo, haar.rec_hi),
            persistent=False,
        )

    def _make_filters(self, low, high) -> Tensor:
        low = torch.tensor(low, dtype=torch.float64)
        high = torch.tensor(high, dtype=torch.float64)
        # Each outer product takes the height coefficients first.
        filters = torch.stack(
            (
                torch.outer(low, low),
                torch.outer(high, low),
                torch.outer(low, high),
                torch.outer(high, high),
            ),
            dim=0,
        ).to(torch.get_default_dtype())
        return filters.unsqueeze(1).repeat(self.channels, 1, 1, 1)

    def decompose(self, x: Tensor) -> Tensor:
        height, width = x.shape[-2:]
        pad_bottom, pad_right = height % 2, width % 2
        if pad_bottom or pad_right:
            x = F.pad(x, (0, pad_right, 0, pad_bottom))
        bands = F.conv2d(x, self.dec_filters.to(x.dtype), stride=2, groups=self.channels)
        return bands.unflatten(1, (self.channels, 4))

    def reconstruct(self, bands: Tensor, output_size: Tuple[int, int]) -> Tensor:
        height, width = output_size
        x = F.conv_transpose2d(
            bands.flatten(1, 2), self.rec_filters.to(bands.dtype),
            stride=2, groups=self.channels,
        )
        return x[..., :height, :width]


class FrequencyGuidedSS2D(nn.Module):
    """Modulate a four-way spatial scan with a fixed-resolution frequency filter."""

    def __init__(
        self, channels: int, height: int, width: int, *,
        d_state: int = 16, alpha: float = 0.2, tau: float = 1.0,
    ) -> None:
        super().__init__()
        for name, value in (
            ("channels", channels), ("height", height), ("width", width), ("d_state", d_state),
        ):
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        if (
            isinstance(alpha, bool) or not isinstance(alpha, Real)
            or not 0 < alpha < 1 or not 0 < float(alpha) < 1
        ):
            raise ValueError("alpha must be finite and satisfy 0 < alpha < 1")
        if (
            isinstance(tau, bool) or not isinstance(tau, Real)
            or not 0 < tau <= float_info.max or float(tau) == 0
        ):
            raise ValueError("tau must be finite and positive")

        self.feature_shape = (channels, height, width)
        self.rep_conv = RepConv(channels)
        self.frequency_scale = FrequencyDeltaScale(channels, height, width, float(alpha), float(tau))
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
        delta_scale = self.frequency_scale(x)
        return self.scan(u, delta_scale=delta_scale).to(x.dtype)


class RepConv(nn.Module):
    """Sum three linear branches or run their fused convolution."""

    def __init__(self, channels: int, *, deploy: bool = False) -> None:
        super().__init__()
        if isinstance(channels, bool) or not isinstance(channels, int) or channels < 1:
            raise ValueError("channels must be a positive integer")
        if not isinstance(deploy, bool):
            raise ValueError("deploy must be a bool")

        self.deploy = deploy
        if self.deploy:
            # Construct the fused layout for loading deployed weights.
            self.reparam = nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=True)
            return

        self.conv3 = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(channels),
        )
        self.conv1 = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(channels),
        )
        self.identity = nn.BatchNorm2d(channels)

    def forward(self, x: Tensor) -> Tensor:
        if self.deploy:
            return self.reparam(x)
        return self.conv3(x) + self.conv1(x) + self.identity(x)

    @torch.no_grad()
    def get_equivalent_kernel_bias(self) -> Tuple[Tensor, Tensor]:
        """Compute the fused parameters from the evaluation-mode BN statistics."""
        if self.deploy:
            return self.reparam.weight, self.reparam.bias
        if self.training:
            raise ValueError("RepConv fusion requires eval()")

        weight3, bias3 = self._fold_bn(self.conv3[0].weight, self.conv3[1])
        weight1, bias1 = self._fold_bn(self.conv1[0].weight, self.conv1[1])
        identity_kernel = nn.init.dirac_(zeros_like(weight3))
        weight_id, bias_id = self._fold_bn(identity_kernel, self.identity)
        weight = weight3 + F.pad(weight1, (1, 1, 1, 1)) + weight_id
        return weight, bias3 + bias1 + bias_id

    @torch.no_grad()
    def switch_to_deploy(self) -> None:
        """Replace the evaluation-mode branches in place with a single convolution."""
        if self.deploy:
            return

        weight, bias = self.get_equivalent_kernel_bias()
        channels = weight.shape[0]
        reparam = nn.Conv2d(
            channels, channels, kernel_size=3, padding=1, bias=True,
            device=weight.device, dtype=weight.dtype,
        ).eval()
        reparam.weight.copy_(weight)
        reparam.bias.copy_(bias)

        self.reparam = reparam
        del self.conv3, self.conv1, self.identity
        self.deploy = True

    @staticmethod
    def _fold_bn(weight: Tensor, bn: nn.BatchNorm2d) -> Tuple[Tensor, Tensor]:
        if bn.training or bn.running_mean is None or bn.running_var is None:
            raise ValueError("RepConv fusion requires fixed BN running statistics")
        return fuse_conv_bn_weights(
            weight, None, bn.running_mean, bn.running_var, bn.eps, bn.weight, bn.bias,
        )


class FrequencyDeltaScale(nn.Module):
    def __init__(self, channels: int, height: int, width: int, alpha: float, tau: float) -> None:
        super().__init__()
        self.spatial_shape = (height, width)
        self.alpha = alpha
        self.tau = tau
        self.filter_weight = nn.Parameter(torch.empty(channels, height, width // 2 + 1, 2))
        nn.init.normal_(self.filter_weight, std=0.02)
        # One real/imaginary bias pair per channel, shared across frequency bins.
        self.filter_bias = nn.Parameter(torch.zeros(channels, 1, 1, 2))
        self.query_proj = nn.Conv2d(channels, channels, kernel_size=1, bias=False)
        self.frequency_proj = nn.Conv2d(channels, channels, kernel_size=1, bias=False)

    def forward(self, x: Tensor) -> Tensor:
        query = self.query_proj(x)
        frequency = self.frequency_proj(self._reconstruct(x).to(x.dtype))
        similarity = F.cosine_similarity(query.float(), frequency.float(), dim=1)
        return _positive_scale(similarity, self.alpha, self.tau).unsqueeze(1)

    def _reconstruct(self, x: Tensor) -> Tensor:
        spectrum = torch.fft.rfft2(x.float(), norm="ortho")
        weight = torch.view_as_complex(self.filter_weight.float().contiguous())
        bias = torch.view_as_complex(self.filter_bias.float().contiguous())
        return torch.fft.irfft2(spectrum * weight + bias, s=self.spatial_shape, norm="ortho")


def _positive_scale(similarity: Tensor, alpha: float, tau: float) -> Tensor:
    min_normal = torch.finfo(torch.float32).tiny
    if tau < min_normal:
        # Factor the divisor so a zero similarity stays zero at very small temperatures.
        similarity = similarity / min_normal
        tau = max(tau / min_normal, min_normal)
    # Preserve the positive lower bound when alpha rounds to 1 in FP32.
    return (1 - alpha) + alpha * (1 + torch.tanh(similarity / tau))
