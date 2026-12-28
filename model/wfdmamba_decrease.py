import torch
from torch import Tensor
from torch.nn import functional as F

from ._wfdmamba_blocks import FrequencyDeltaScale, FrequencyGuidedSS2D, _positive_scale
from .wfdmamba_channel_split import WFDMambaChannelSplit
from .wfdmamba_rep_local import WFDMambaRepLocal


class DecreaseDeltaScale(FrequencyDeltaScale):
    """Reverse the cosine response while keeping the scan multiplier positive."""

    def forward(self, x: Tensor) -> Tensor:
        query = self.query_proj(x)
        frequency = self.frequency_proj(self._reconstruct(x).to(x.dtype))
        similarity = F.cosine_similarity(query.float(), frequency.float(), dim=1)
        return _positive_scale(-similarity, self.alpha, self.tau).unsqueeze(1)


def _copy_scale(branch: FrequencyGuidedSS2D) -> DecreaseDeltaScale:
    source = branch.frequency_scale
    scale = DecreaseDeltaScale(*branch.feature_shape, alpha=source.alpha, tau=source.tau)
    scale.load_state_dict(source.state_dict(), strict=True)
    scale.train(source.training)
    for name, parameter in scale.named_parameters():
        parameter.requires_grad_(source.get_parameter(name).requires_grad)
    return scale


def apply_decrease(
    net: WFDMambaRepLocal | WFDMambaChannelSplit,
) -> WFDMambaRepLocal | WFDMambaChannelSplit:
    """Convert a freshly constructed CPU RepConv model before optimizer creation."""
    if not isinstance(net, (WFDMambaRepLocal, WFDMambaChannelSplit)):
        raise TypeError("Expected WFDMambaRepLocal or WFDMambaChannelSplit")
    branches = [module for module in net.modules() if type(module) is FrequencyGuidedSS2D]
    if len(branches) != sum(net.stage_depths):
        raise ValueError("Expected one FrequencyGuidedSS2D per RepConv block")
    if any(type(branch.frequency_scale) is not FrequencyDeltaScale for branch in branches):
        raise ValueError("All branches must use the original FrequencyDeltaScale")

    # Prepare every replacement before modifying the model or advancing the caller's RNG.
    with torch.random.fork_rng(devices=[]):
        scales = [_copy_scale(branch) for branch in branches]
    for branch, scale in zip(branches, scales):
        branch.frequency_scale = scale
    return net
