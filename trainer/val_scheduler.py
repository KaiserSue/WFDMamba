def get_val_epochs(cfg) -> set[int]:
    interval = getattr(cfg.trainer, "val_interval", 1)
    if type(interval) is not int or interval < 1:
        raise ValueError("trainer.val_interval must be a positive integer")

    epochs = cfg.trainer.epochs
    val_epochs = set(range(interval, epochs + 1, interval))
    val_epochs.add(epochs)
    return val_epochs
