from functools import partial

import torch
from fvcore.nn import FlopCountAnalysis, flop_count_table
from torch import nn

from mamba.csms6s import selective_scan_flop_jit
from util.util import log_msg


def log_model_configuration(logger, net, cfg_path, input_size):
    parameters = list(net.parameters())
    lines = [
        '==> MODEL CONFIGURATION',
        f'config_file: {cfg_path}',
        f'model: {type(net).__name__}',
        f'input_shape: {(1, 3, input_size, input_size)}',
        f'classes: {net.classifier.out_features}',
        f'stage_depths: {net.stage_depths}',
        f"parameters: {sum(parameter.numel() for parameter in parameters):,}",
        f"trainable_parameters: {sum(p.numel() for p in parameters if p.requires_grad):,}",
    ]
    for stage_index, stage in enumerate((net.b1, net.b2, net.b3), 1):
        blocks = stage if isinstance(stage, nn.Sequential) else (stage,)
        for block_index, block in enumerate(blocks, 1):
            global_branch, wavelet = block.global_branch, block.wavelet_branch
            lines.append(
                f'stage{stage_index}.block{block_index}: '
                f'global={type(global_branch).__name__}, wavelet={type(wavelet).__name__}, '
                f'feature_shape={global_branch.feature_shape}, '
                f'global_d_state={global_branch.scan.d_state}, '
                f'wavelet_d_state={wavelet.scan.d_state}'
            )
    log_msg(logger, '\n'.join(lines))


@torch.no_grad()
def log_model_stats(logger, net, input_size):
    log_msg(logger, '==> MODEL STATS (one image, FP32, eval)')
    sample = next(net.parameters()).new_zeros((1, 3, input_size, input_size))
    analysis = FlopCountAnalysis(net, sample)
    analysis.set_op_handle(
        'prim::PythonOp.SelectiveScanCuda', partial(selective_scan_flop_jit, verbose=False),
    )
    analysis.tracer_warnings('none').unsupported_ops_warnings(False).uncalled_modules_warnings(False)
    log_msg(logger, '\n' + flop_count_table(analysis, max_depth=5))
    unsupported = analysis.unsupported_ops()
    if unsupported:
        names = ', '.join(sorted(unsupported))
        log_msg(logger, f'FLOP estimate excludes unsupported operators: {names}')
