import logging
import sys
from collections.abc import Sequence
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from torch import nn

from trainer import train
from model.wfdmamba_rep_local import WFDMambaRepLocal
from trainer import _base_trainer
from util.util import log_msg


def log_rep_model_configuration(
    logger: logging.Logger | None,
    net: WFDMambaRepLocal,
    cfg_path: Path,
    input_size: int,
) -> None:
    parameters = list(net.parameters())
    lines = [
        "==> MODEL CONFIGURATION",
        f"config_file: {cfg_path}",
        f"model: {type(net).__name__}",
        "wt_branch: rep",
        f"input_shape: {(1, 3, input_size, input_size)}",
        f"classes: {net.classifier.out_features}",
        f"stage_depths: {net.stage_depths}",
        f"parameters: {sum(p.numel() for p in parameters):,}",
        f"trainable_parameters: {sum(p.numel() for p in parameters if p.requires_grad):,}",
    ]
    for stage_index, stage in enumerate((net.b1, net.b2, net.b3), 1):
        blocks = stage if isinstance(stage, nn.Sequential) else (stage,)
        for block_index, block in enumerate(blocks, 1):
            global_branch = block.global_branch
            lines.append(
                f"stage{stage_index}.block{block_index}: "
                f"global={type(global_branch).__name__}, "
                f"local={type(block.local_branch[0]).__name__}, "
                f"feature_shape={global_branch.feature_shape}, "
                f"global_d_state={global_branch.scan.d_state}, "
                f"rep_layers={block.rep_layers}"
            )
    log_msg(logger, "\n".join(lines))


def main(argv: Sequence[str] | None = None) -> None:
    """Run the original CLI with the RepConv local model in this process."""
    original_model = _base_trainer.WFDMamba
    original_log = _base_trainer.log_model_configuration
    _base_trainer.WFDMamba = WFDMambaRepLocal
    _base_trainer.log_model_configuration = log_rep_model_configuration
    try:
        train.main(argv)
    finally:
        _base_trainer.WFDMamba = original_model
        _base_trainer.log_model_configuration = original_log


if __name__ == "__main__":
    main()
