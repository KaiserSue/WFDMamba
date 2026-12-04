import logging
from itertools import islice
from pathlib import Path
from time import perf_counter

import torch

from data import get_loader
from model import WFDMamba

from ._run_artifacts import EpochRecord, RunState, ValidationMetrics
from ._training_progress import StepSample
from .run_session import training_session
from .val_scheduler import get_val_epochs


_LOGGER = logging.getLogger(__name__)


class BaseTrainer:
    def __init__(self, cfg, *, logger=None):
        self.cfg = cfg
        self.val_epochs = get_val_epochs(cfg)
        logger = _LOGGER if logger is None else logger
        logger.info("CUDA check started device=%s", cfg.trainer.device)
        device_type, _, device_index = cfg.trainer.device.partition(":")
        if cfg.mode != "train" or cfg.dist or device_type != "cuda":
            raise ValueError("WFDMamba training requires train mode and one CUDA device")
        if not torch.cuda.is_available():
            raise RuntimeError(f"CUDA is unavailable for {cfg.trainer.device}")
        if device_index and not 0 <= int(device_index) < torch.cuda.device_count():
            raise ValueError(f"CUDA device is not visible: {cfg.trainer.device}")
        self.device = torch.device(cfg.trainer.device)
        logger.info("CUDA check completed device=%s", self.device)

        logger.info("dataset and loader construction started root=%s", cfg.data.root)
        self.train_loader, self.val_loader = get_loader(cfg)
        self.train_batches_planned = self._planned_batches(self.train_loader, cfg.trainer.train_batches)
        self.val_batches_planned = self._planned_batches(self.val_loader, cfg.trainer.val_batches)
        if not self.train_batches_planned or not self.val_batches_planned:
            raise ValueError("The training and validation loaders must each provide at least one batch")
        logger.info(
            "dataset and loader construction completed train_samples=%d val_samples=%d "
            "train_batches=%d val_batches=%d train_workers=%d val_workers=%d",
            len(self.train_loader.dataset), len(self.val_loader.dataset),
            self.train_batches_planned, self.val_batches_planned,
            self.train_loader.num_workers, self.val_loader.num_workers,
        )

        self.num_classes = cfg.data.nb_classes
        logger.info("model initialization started num_classes=%d", self.num_classes)
        if "model" in vars(cfg):
            net = WFDMamba(self.num_classes, stage_depths=cfg.model.model_kwargs["stage_depths"])
        else:
            net = WFDMamba(self.num_classes)
        logger.info("model initialization completed stage_depths=%s", net.stage_depths)
        logger.info("model transfer started device=%s dtype=float32", self.device)
        self.net = net.to(device=self.device, dtype=torch.float32)
        logger.info("model transfer completed device=%s", self.device)
        self.optim = torch.optim.AdamW(
            self.net.parameters(), lr=cfg.optim.lr, weight_decay=cfg.optim.weight_decay,
        )
        self.output_dir = Path(cfg.logdir)
        self.checkpoint_path = self.output_dir / "latest_ckpt.pth"
        self.epoch = 0
        self.iter = 0

    @staticmethod
    def _planned_batches(loader, limit: int | None) -> int:
        if limit is None:
            return len(loader)
        if type(limit) is not int or limit < 1:
            raise ValueError("Batch limits must be positive integers")
        return min(len(loader), limit)

    def run(self, artifacts=None, progress=None, resume_checkpoint=None) -> None:
        if (artifacts is None) != (progress is None):
            raise ValueError("artifacts and progress must be supplied together")
        if artifacts is None:
            with training_session(self.cfg, resume_checkpoint=resume_checkpoint) as (
                run_dir, artifacts, progress, checkpoint,
            ):
                self.output_dir = run_dir
                self.checkpoint_path = artifacts.latest_path
                self.run(artifacts, progress, checkpoint)
            return

        state = RunState()
        if resume_checkpoint is not None:
            progress.event("checkpoint restore started", path=resume_checkpoint)
            state = artifacts.restore(resume_checkpoint, self.net, self.optim, self.cfg.trainer.epochs)
            progress.event(
                "checkpoint restore completed", epoch=state.epoch, global_step=state.iter,
                lr=self.optim.param_groups[0]["lr"],
            )
        self.epoch, self.iter = state.epoch, state.iter
        artifacts.synchronize_history(state)
        progress.open(None if resume_checkpoint is None else state.iter)
        if state.epoch == self.cfg.trainer.epochs:
            progress.event("target epochs already completed", epoch=state.epoch, global_step=state.iter)
            return
        self.train(artifacts, progress, state)

    def train(self, artifacts, progress, state: RunState) -> None:
        target = self.cfg.trainer.epochs
        for epoch in range(state.epoch + 1, target + 1):
            train_batches, train_loss = self._train_epoch(epoch, progress)
            validation = self._validate_epoch(epoch, progress) if epoch in self.val_epochs else None
            record = EpochRecord(epoch, self.iter, train_batches, train_loss, validation)
            progress.event("checkpoint save started", epoch=epoch, path=artifacts.latest_path)
            state = artifacts.commit_epoch(self.net, self.optim, state, record)
            self.epoch = state.epoch
            progress.event("checkpoint save completed", epoch=epoch, path=artifacts.latest_path)
            progress.completed_epoch(record, state.best, target_epochs=target)

    def _train_epoch(self, epoch: int, progress) -> tuple[int, float]:
        self.net.train()
        loss_sum = 0.0
        batches = 0
        planned = self.train_batches_planned
        progress.event("waiting for first training batch", epoch=epoch, total_batches=planned)
        data_started = perf_counter()
        for batches, batch in enumerate(islice(self.train_loader, planned), 1):
            wait_seconds = perf_counter() - data_started
            if batches == 1:
                progress.event(
                    "first training batch ready", epoch=epoch,
                    data_seconds=f"{wait_seconds:.3f}",
                )
            transfer_started = perf_counter()
            self.set_input(batch)
            data_seconds = wait_seconds + (perf_counter() - transfer_started)
            if batches == 1:
                progress.event("first optimizer step started", epoch=epoch, global_step=self.iter + 1)
            optim_started = perf_counter()
            loss = self.optimize_parameters()
            optim_seconds = perf_counter() - optim_started
            self.iter += 1
            loss_sum += loss
            if batches == 1:
                progress.event(
                    "first optimizer step completed", epoch=epoch, global_step=self.iter,
                    optim_seconds=f"{optim_seconds:.3f}",
                )
            progress.train_step(StepSample(
                epoch, batches, planned, self.iter, loss, self.optim.param_groups[0]["lr"],
                data_seconds, optim_seconds,
            ))
            data_started = perf_counter()
        if batches != planned:
            raise RuntimeError(f"Training loader yielded {batches} batches, expected {planned}")
        return batches, loss_sum / batches

    @torch.no_grad()
    def _validate_epoch(self, epoch: int, progress) -> ValidationMetrics:
        self.net.eval()
        loss_sum = 0.0
        top1_correct = top5_correct = samples = 0
        self.val_batches = 0
        planned = self.val_batches_planned
        if progress is not None:
            progress.event("validation started", epoch=epoch, total_batches=planned)
        started = perf_counter()
        for self.val_batches, batch in enumerate(islice(self.val_loader, planned), 1):
            self.set_input(batch)
            stats = self._measure_validation_batch(self.forward())
            loss_sum += stats.loss_sum
            top1_correct += stats.top1_correct
            top5_correct += stats.top5_correct
            samples += stats.samples
            if progress is not None:
                progress.validation_step(epoch, self.val_batches, planned, perf_counter() - started, samples)
        if not samples:
            raise ValueError("Validation processed no samples")
        if self.val_batches != planned:
            raise RuntimeError(f"Validation loader yielded {self.val_batches} batches, expected {planned}")
        metrics = ValidationMetrics(
            loss_sum / samples, 100.0 * top1_correct / samples, 100.0 * top5_correct / samples,
            min(5, self.num_classes), samples, self.val_batches,
        )
        if progress is not None:
            progress.event(
                "validation completed", epoch=epoch, samples=samples, batches=self.val_batches,
                elapsed_seconds=f"{perf_counter() - started:.3f}",
            )
        return metrics

    def test_net(self) -> tuple[float, float]:
        metrics = self._validate_epoch(self.epoch, None)
        return metrics.loss, metrics.top1
