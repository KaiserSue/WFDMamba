import argparse
from pathlib import Path

import torch

from configs import get_cfg
from trainer_fmobile import get_trainer
from util.net import init_training
from util.util import init_checkpoint


def main(argv=None):
    parser = argparse.ArgumentParser(description='Train WFDMamba with the FMobileMamba pipeline.')
    parser.add_argument('-c', '--cfg-path', default='configs/wfdmamba/wfdmamba_tiny_fmobile.py')
    parser.add_argument('-m', '--mode', choices=('train', 'test'), default='train')
    parser.add_argument('--weights', type=Path, help='Initialize from a WFDMamba checkpoint.')
    parser.add_argument('--dist-url', default='env://')
    parser.add_argument('--logger-rank', type=int, default=0)
    parser.add_argument('opts', nargs=argparse.REMAINDER, metavar='path.key=value')
    cfg = get_cfg(parser.parse_args(argv))
    if cfg.weights is not None and cfg.trainer.resume_dir:
        parser.error('--weights and trainer.resume_dir cannot be combined')
    if cfg.mode == 'test' and cfg.weights is None and not cfg.trainer.resume_dir:
        parser.error('test mode requires --weights or trainer.resume_dir')
    if not torch.cuda.is_available():
        parser.exit(1, 'CUDA is unavailable in this Python environment.\n')
    init_training(cfg)
    init_checkpoint(cfg)
    try:
        get_trainer(cfg).run()
    finally:
        if cfg.writer is not None:
            cfg.writer.close()
        if cfg.dist:
            torch.distributed.destroy_process_group()


if __name__ == '__main__':
    main()
