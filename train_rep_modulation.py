import logging
import os
from collections.abc import Sequence
from functools import partial
from pathlib import Path

from torch import nn

import train
from model._wfdmamba_blocks import FrequencyGuidedSS2D
from model.wfdmamba_channel_split import WFDMambaChannelSplit
from model.wfdmamba_rep_fft_add import AdditiveFrequencySS2D, build_fft_add_rep_model
from model.wfdmamba_rep_local import WFDMambaRepLocal
from train_rep_local import log_rep_model_configuration
from trainer import _base_trainer
from util.util import log_msg


def build_rep_network(cfg, *, mode: str, split: str) -> WFDMambaRepLocal | WFDMambaChannelSplit:
    kwargs = cfg.model_kwargs
    classes, depths = kwargs["num_classes"], kwargs["stage_depths"]
    if split == "on":
        return WFDMambaChannelSplit(
            classes, stage_depths=depths, global_ratio=cfg.global_ratio,
            global_branch=FrequencyGuidedSS2D if mode == "on" else AdditiveFrequencySS2D,
        )
    factory = WFDMambaRepLocal if mode == "on" else build_fft_add_rep_model
    return factory(classes, stage_depths=depths)


def log_model_configuration(
    logger: logging.Logger | None,
    net: WFDMambaRepLocal | WFDMambaChannelSplit,
    cfg_path: Path,
    input_size: int,
) -> None:
    log_rep_model_configuration(logger, net, cfg_path, input_size)
    if isinstance(net, WFDMambaChannelSplit):
        log_msg(logger, f"if_spilt: on\nglobal_ratio: {net.global_ratio}")
    else:
        log_msg(logger, "if_spilt: off")
    first_block = net.b1[0] if isinstance(net.b1, nn.Sequential) else net.b1
    if isinstance(first_block.global_branch, AdditiveFrequencySS2D):
        mode, integration = "off", "post_scan_add"
    else:
        mode, integration = "on", "delta_modulation"
    log_msg(logger, f"fft_modulation: {mode}\nfft_integration: {integration}")


def main(argv: Sequence[str] | None = None) -> None:
    """Run the shared training CLI with the selected RepConv model."""
    mode = os.environ.get("FFT_MODULATION", "on")
    if mode not in ("on", "off"):
        raise ValueError(f"FFT_MODULATION must be on or off, got {mode!r}")

    split = os.environ.get("if_spilt", "off")
    if split not in ("on", "off"):
        raise ValueError(f"if_spilt must be on or off, got {split!r}")

    original_network = _base_trainer.build_network
    original_log = _base_trainer.log_model_configuration
    _base_trainer.build_network = partial(build_rep_network, mode=mode, split=split)
    _base_trainer.log_model_configuration = log_model_configuration
    try:
        train.main(argv)
    finally:
        _base_trainer.build_network = original_network
        _base_trainer.log_model_configuration = original_log


if __name__ == "__main__":
    main()
