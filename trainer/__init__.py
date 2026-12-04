from util.registry import Registry

TRAINER = Registry("Trainer")


def load_trainers():
    from . import cls


def get_trainer(cfg, *, logger=None):
    if cfg.trainer.name == "CLSTrainer":
        load_trainers()
    trainer = TRAINER.get_module(cfg.trainer.name)
    return trainer(cfg) if logger is None else trainer(cfg, logger=logger)
