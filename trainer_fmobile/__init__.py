from util.registry import Registry

TRAINER = Registry('FMobileMambaTrainer')

from . import cls


def get_trainer(cfg):
    return TRAINER.get_module(cfg.trainer.name)(cfg)
