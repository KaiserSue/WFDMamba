import argparse
from contextlib import contextmanager, nullcontext
from datetime import datetime
from functools import partial
import logging
import os
from pathlib import Path
import sys
import traceback

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
from torch import nn

from configs import get_cfg
from model._wfdmamba_blocks import FrequencyGuidedSS2D
from model.wfdmamba_channel_split import WFDMambaChannelSplit
from model.wfdmamba_rep_fft_add import AdditiveFrequencySS2D, build_fft_add_rep_model
from model.wfdmamba_rep_local import WFDMambaRepLocal
from model.wfdmamba_decrease import DecreaseDeltaScale, apply_decrease
from trainer import _base_trainer, get_trainer
from util.net import init_training
from util.util import get_run_log_path, init_checkpoint, log_msg


class _RunFailureLog:
    """Append worker failures to the run log before distributed cleanup."""

    def __init__(self, cfg):
        path = [str(get_run_log_path(cfg)) if cfg.master else None]
        if cfg.dist:
            torch.distributed.broadcast_object_list(path, src=cfg.logger_rank)
        self.path = Path(path[0])
        self.rank = cfg.rank
        self.mode = cfg.mode

    def __enter__(self):
        return self

    def __exit__(self, exc_type, error, tb):
        if not isinstance(error, (Exception, KeyboardInterrupt)):
            return
        timestamp = datetime.now().isoformat(sep=' ', timespec='milliseconds')
        header = f'{timestamp} - Run failed (mode={self.mode}, rank {self.rank})\n'
        traceback_text = ''.join(traceback.format_exception(exc_type, error, tb))
        try:
            with self.path.open('a', encoding='utf-8', errors='backslashreplace') as log:
                log.write(header + traceback_text)
        except OSError as log_error:
            print(f'Could not append the failure to {self.path}: {log_error}', file=sys.stderr)


def build_rep_network(
    cfg, *, mode: str, split: bool, decrease: bool,
) -> WFDMambaRepLocal | WFDMambaChannelSplit:
    kwargs = cfg.model_kwargs
    classes, depths = kwargs["num_classes"], kwargs["stage_depths"]
    if split:
        net = WFDMambaChannelSplit(
            classes, stage_depths=depths, global_ratio=cfg.global_ratio,
            global_branch=FrequencyGuidedSS2D if mode == "on" else AdditiveFrequencySS2D,
        )
    elif mode == "off":
        return build_fft_add_rep_model(classes, stage_depths=depths)
    else:
        net = WFDMambaRepLocal(classes, stage_depths=depths)
    return apply_decrease(net) if mode == "on" and decrease else net


def log_model_configuration(
    logger: logging.Logger | None,
    net: WFDMambaRepLocal | WFDMambaChannelSplit,
    cfg_path: Path,
    input_size: int,
) -> None:
    from trainer.train_rep_local import log_rep_model_configuration

    log_rep_model_configuration(logger, net, cfg_path, input_size)
    if isinstance(net, WFDMambaChannelSplit):
        log_msg(logger, f"if_spilt: true\nglobal_ratio: {net.global_ratio}")
    else:
        log_msg(logger, "if_spilt: false")
    first_block = net.b1[0] if isinstance(net.b1, nn.Sequential) else net.b1
    branch = first_block.global_branch
    if isinstance(branch, AdditiveFrequencySS2D):
        mode, integration, direction = "off", "post_scan_add", "inactive"
    else:
        mode, integration = "on", "delta_modulation"
        direction = "decrease" if isinstance(branch.frequency_scale, DecreaseDeltaScale) else "increase"
    log_msg(logger, f"fft_modulation: {mode}\nfft_integration: {integration}\nmodulation_direction: {direction}")


def _boolean(env, name: str) -> bool:
    value = env.get(name, "false")
    if value not in ("true", "false"):
        raise ValueError(f"{name} must be true or false, got {value!r}")
    return value == "true"


def _experiment(env) -> tuple[str, str, bool, bool]:
    split = _boolean(env, "if_spilt")
    decrease = _boolean(env, "if_use_decrease")
    branch = env.get("WT_BRANCH", "rep" if split else "ssm")
    if branch not in ("ssm", "conv", "rep"):
        raise ValueError(f"WT_BRANCH must be ssm, conv, or rep, got {branch!r}")
    if split and branch != "rep":
        raise ValueError(f"if_spilt=true requires WT_BRANCH=rep, got {branch!r}")
    if branch != "rep" and "FFT_MODULATION" in env:
        raise ValueError(f"FFT_MODULATION requires WT_BRANCH=rep, got {branch!r}")
    mode = env.get("FFT_MODULATION", "on")
    if mode not in ("on", "off"):
        raise ValueError(f"FFT_MODULATION must be on or off, got {mode!r}")
    return branch, mode, split, decrease


@contextmanager
def _rep_callbacks(mode: str, split: bool, decrease: bool):
    original_network = _base_trainer.build_network
    original_log = _base_trainer.log_model_configuration
    _base_trainer.build_network = partial(build_rep_network, mode=mode, split=split, decrease=decrease)
    _base_trainer.log_model_configuration = log_model_configuration
    try:
        yield
    finally:
        _base_trainer.build_network = original_network
        _base_trainer.log_model_configuration = original_log


def main(argv=None):
    branch, fft_mode, split, decrease = _experiment(os.environ)
    parser = argparse.ArgumentParser(description='Train or validate WFDMamba.')
    parser.add_argument('-c', '--cfg-path', default='configs/wfdmamba/wfdmamba_tiny.py')
    parser.add_argument('-m', '--mode', choices=('train', 'test'), default='train')
    parser.add_argument('--fft-alpha', type=float, default=0.2,
                        help='FFT step modulation strength, 0 < alpha < 1 (default: 0.2).')
    parser.add_argument('--weights', type=Path, help='Initialize from a WFDMamba checkpoint.')
    parser.add_argument('--dist-url', default='env://')
    parser.add_argument('--logger-rank', type=int, default=0)
    parser.add_argument('opts', nargs=argparse.REMAINDER, metavar='path.key=value')
    cfg = get_cfg(parser.parse_args(argv))
    if not isinstance(cfg.fft_alpha, float) or not 0 < cfg.fft_alpha < 1:
        parser.error('--fft-alpha must satisfy 0 < alpha < 1')
    if cfg.weights is not None and cfg.trainer.resume_dir:
        parser.error('--weights and trainer.resume_dir cannot be combined')
    if cfg.mode == 'test' and cfg.weights is None and not cfg.trainer.resume_dir:
        parser.error('test mode requires --weights or trainer.resume_dir')
    if not torch.cuda.is_available():
        parser.exit(1, 'CUDA is unavailable in this Python environment.\n')
    init_training(cfg)
    init_checkpoint(cfg)
    try:
        callbacks = _rep_callbacks(fft_mode, split, decrease) if branch == "rep" else nullcontext()
        with _RunFailureLog(cfg), callbacks:
            get_trainer(cfg).run()
    finally:
        if cfg.writer is not None:
            cfg.writer.close()
        if cfg.dist:
            torch.distributed.destroy_process_group()


if __name__ == '__main__':
    main()
