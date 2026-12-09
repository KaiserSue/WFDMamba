from torch import nn

from ._rep_dw_pw import RepDWPW
from ._wfdmamba_blocks import RepConv


def fold_reparameterized_layers(model: nn.Module) -> int:
    """Fold the Rep layers of an evaluation model in place."""
    rep_layers = [
        layer for layer in model.modules()
        if isinstance(layer, (RepConv, RepDWPW)) and not layer.deploy
    ]
    for layer in rep_layers:
        layer.switch_to_deploy()
    return len(rep_layers)
