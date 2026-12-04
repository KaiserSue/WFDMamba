from dataclasses import dataclass
from importlib.util import find_spec
from time import perf_counter


def require_tensorboard() -> None:
    if find_spec("tensorboard") is None:
        raise ModuleNotFoundError(
            "Training requires TensorBoard. Install it in this Python environment with "
            "python -m pip install tensorboard",
            name="tensorboard",
        )


@dataclass(frozen=True)
class StepSample:
    epoch: int
    batch: int
    total_batches: int
    global_step: int
    loss: float
    lr: float
    data_seconds: float
    optim_seconds: float


class TrainingProgress:
    def __init__(self, logger, run_dir, train_log_per, val_log_per):
        self.logger = logger
        self.run_dir = run_dir
        self.train_log_per = train_log_per
        self.val_log_per = val_log_per
        self.writer = None
        self.last_event = "startup"
        self._data_seconds = 0.
        self._optim_seconds = 0.
        self._epochs = 0
        self._started = perf_counter()

    def open(self, restored_iter: int | None) -> None:
        require_tensorboard()
        from torch.utils.tensorboard import SummaryWriter

        purge_step = None if restored_iter is None else restored_iter + 1
        self.writer = SummaryWriter(str(self.run_dir / "tensorboard"), purge_step=purge_step)
        self._started = perf_counter()

    def event(self, stage: str, **fields) -> None:
        self.last_event = stage
        details = " ".join(f"{key}={value}" for key, value in fields.items())
        self.logger.info("%s", f"{stage} {details}" if details else stage)

    def train_step(self, sample: StepSample) -> None:
        step = sample.global_step
        self.writer.add_scalar("Train/step_loss", sample.loss, step)
        self.writer.add_scalar("Train/lr", sample.lr, step)
        self.writer.add_scalar("Timing/data_seconds", sample.data_seconds, step)
        self.writer.add_scalar("Timing/optim_seconds", sample.optim_seconds, step)
        self._data_seconds += sample.data_seconds
        self._optim_seconds += sample.optim_seconds
        if sample.batch == 1 or sample.batch == sample.total_batches or step % self.train_log_per == 0:
            self.event(
                "training progress",
                epoch=sample.epoch, global_step=step, batch=f"{sample.batch}/{sample.total_batches}",
                loss=f"{sample.loss:.6f}", lr=f"{sample.lr:.6g}",
                data_seconds=f"{self._data_seconds:.3f}", optim_seconds=f"{self._optim_seconds:.3f}",
            )
            self._data_seconds = 0.
            self._optim_seconds = 0.

    def validation_step(self, epoch, batch, total_batches, elapsed, samples) -> None:
        if batch == total_batches or batch % self.val_log_per == 0:
            self.event(
                "validation progress", epoch=epoch, batch=f"{batch}/{total_batches}",
                samples=samples, elapsed_seconds=f"{elapsed:.3f}",
            )

    def completed_epoch(self, record, best, *, target_epochs=None) -> None:
        self._epochs += 1
        elapsed = perf_counter() - self._started
        fields = dict(
            epoch=record.epoch, global_step=record.global_step, train_batches=record.train_batches,
            train_loss=f"{record.train_loss:.6f}", elapsed_seconds=f"{elapsed:.3f}",
        )
        if target_epochs is not None:
            fields["eta_seconds"] = f"{elapsed / self._epochs * (target_epochs - record.epoch):.3f}"
        self.writer.add_scalar("Train/epoch_loss", record.train_loss, record.global_step)
        if record.validation is not None:
            val = record.validation
            fields.update(
                val_batches=val.batches, val_samples=val.samples, val_loss=f"{val.loss:.6f}",
                top1=f"{val.top1:.2f}%", top5=f"{val.top5:.2f}%", top5_k=val.top5_k,
            )
            self.writer.add_scalar("Val/loss", val.loss, record.global_step)
            self.writer.add_scalar("Val/top1", val.top1, record.global_step)
            self.writer.add_scalar("Val/top5", val.top5, record.global_step)
        if best is not None:
            fields.update(best_epoch=best.epoch, best_top1=f"{best.top1:.2f}%")
        self.event("epoch completed", **fields)
        self.writer.flush()

    def close(self) -> None:
        if self.writer is not None:
            writer = self.writer
            self.writer = None
            writer.close()
