from argparse import Namespace
from ast import literal_eval
from copy import deepcopy
from pathlib import Path
from runpy import run_path

from util.net import get_timepc


def get_cfg(options):
    path = Path(options.cfg_path)
    values = run_path(str(path))
    cfg = Namespace(**{
        name: deepcopy(value)
        for name, value in values.items()
        if not name.startswith('_')
    })
    for name, value in vars(options).items():
        setattr(cfg, name, value)
    cfg.cfg_path = path
    for override in options.opts:
        key, separator, raw = override.partition('=')
        if not separator or not key:
            raise ValueError(f'Expected path.key=value: {override}')
        try:
            value = literal_eval(raw)
        except (ValueError, SyntaxError):
            value = raw
        target = vars(cfg)
        *parents, leaf = key.split('.')
        for parent in parents:
            child = target[parent]
            target = child if isinstance(child, dict) else vars(child)
        if leaf not in target:
            raise ValueError(f'Unknown configuration option: {key}')
        target[leaf] = value
    cfg.task_start_time = get_timepc()
    return cfg
