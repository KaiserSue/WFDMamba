import argparse
from datetime import datetime
from pathlib import Path
import sys
import traceback

import torch

from configs import get_cfg
from trainer import get_trainer
from util.net import init_training
from util.util import get_run_log_path, init_checkpoint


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


def main(argv=None):
    parser = argparse.ArgumentParser(description='Train or validate WFDMamba.')
    parser.add_argument('-c', '--cfg-path', default='configs/wfdmamba/wfdmamba_tiny.py')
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
        with _RunFailureLog(cfg):
            get_trainer(cfg).run()
    finally:
        if cfg.writer is not None:
            cfg.writer.close()
        if cfg.dist:
            torch.distributed.destroy_process_group()


if __name__ == '__main__':
    main()
