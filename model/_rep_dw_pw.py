import torch
from torch import Tensor, nn
from torch.nn import functional as F
from torch.nn.utils.fusion import fuse_conv_bn_weights


class RepDWPW(nn.Module):
    """Sum three depthwise branches before pointwise channel mixing."""

    def __init__(self, channels: int) -> None:
        super().__init__()
        if isinstance(channels, bool) or not isinstance(channels, int) or channels < 1:
            raise ValueError("channels must be a positive integer")

        self.channels = channels
        self.deploy = False
        self.dw3 = nn.Conv2d(channels, channels, 3, padding=1, groups=channels, bias=False)
        self.bn3 = nn.BatchNorm2d(channels)
        self.dw1 = nn.Conv2d(channels, channels, 1, groups=channels, bias=False)
        self.bn1 = nn.BatchNorm2d(channels)
        self.bn_id = nn.BatchNorm2d(channels)
        self.pw = nn.Conv2d(channels, channels, 1, bias=False)

    def forward(self, x: Tensor) -> Tensor:
        if self.deploy:
            return self.pw(self.reparam(x))
        depthwise = self.bn3(self.dw3(x)) + self.bn1(self.dw1(x)) + self.bn_id(x)
        return self.pw(depthwise)

    @torch.no_grad()
    def switch_to_deploy(self) -> None:
        """Fuse the evaluation-mode depthwise branches in place."""
        if self.training:
            raise ValueError("RepDWPW fusion requires eval()")
        if self.deploy:
            return

        channels = self.channels
        identity = nn.init.dirac_(torch.zeros_like(self.dw3.weight), groups=channels)
        weight3, bias3 = self._fold_bn(self.dw3.weight, self.bn3)
        weight1, bias1 = self._fold_bn(self.dw1.weight, self.bn1)
        weight_id, bias_id = self._fold_bn(identity, self.bn_id)

        reparam = nn.Conv2d(
            channels, channels, 3, padding=1, groups=channels, bias=True,
            device=weight3.device, dtype=weight3.dtype,
        ).eval()
        reparam.weight.copy_(weight3 + F.pad(weight1, (1, 1, 1, 1)) + weight_id)
        reparam.bias.copy_(bias3 + bias1 + bias_id)
        self.reparam = reparam
        del self.dw3, self.bn3, self.dw1, self.bn1, self.bn_id
        self.deploy = True

    @staticmethod
    def _fold_bn(weight: Tensor, bn: nn.BatchNorm2d) -> tuple[Tensor, Tensor]:
        if bn.training or bn.running_mean is None or bn.running_var is None:
            raise ValueError("RepDWPW fusion requires fixed BN running statistics")
        return fuse_conv_bn_weights(
            weight, None, bn.running_mean, bn.running_var, bn.eps, bn.weight, bn.bias,
        )
