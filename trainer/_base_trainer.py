import logging
import os
import tempfile
from itertools import islice
from pathlib import Path

import torch

from data import get_loader
from model import WFDMamba

from .loss_recorder import LossRecorder


_LOGGER = logging.getLogger(__name__)


class BaseTrainer:
    def __init__(self, cfg):
        self.cfg = cfg
        device_type, _, device_index = cfg.trainer.device.partition(":")
        if cfg.mode != "train" or cfg.dist or device_type != "cuda":
            raise ValueError("WFDMamba training requires train mode and one CUDA device")
        if not torch.cuda.is_available():
            raise RuntimeError(f"CUDA is unavailable for {cfg.trainer.device}")
        if device_index and not 0 <= int(device_index) < torch.cuda.device_count():
            raise ValueError(f"CUDA device is not visible: {cfg.trainer.device}")
        self.device = torch.device(cfg.trainer.device)

        self.train_loader, self.val_loader = get_loader(cfg)
        if not len(self.train_loader) or not len(self.val_loader):
            raise ValueError("The training and validation loaders must each provide at least one batch")

        self.output_dir = Path(cfg.logdir)
        self.checkpoint_path = self.output_dir / "latest_ckpt.pth"
        self._check_output()
        self.num_classes = cfg.data.nb_classes
        if "model" in vars(cfg):
            net = WFDMamba(self.num_classes, stage_depths=cfg.model.model_kwargs["stage_depths"])
        else:
            net = WFDMamba(self.num_classes)
        self.net = net.to(device=self.device, dtype=torch.float32)
        self.optim = torch.optim.AdamW(
            self.net.parameters(), lr=cfg.optim.lr, weight_decay=cfg.optim.weight_decay,
        )
        self.epoch = 0
        self.iter = 0
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.loss_recorder = LossRecorder(str(self.output_dir))

    def _check_output(self) -> None:
        for name in ("latest_ckpt.pth", "train_loss.json", "train_loss.meta.json"):
            path = self.output_dir / name
            if os.path.lexists(path):
                raise FileExistsError(f"Training output already exists: {path}")

    def run(self) -> None:
        lock_path = self.output_dir / ".training.lock"
        with lock_path.open("x"):
            try:
                self._check_output()
                self.train()
            finally:
                lock_path.unlink()

    def train(self) -> None:
        self.loss_recorder.prepare_training_history(completed_epoch=0)
        for epoch in range(1, self.cfg.trainer.epochs + 1):
            self.net.train()
            loss_sum = 0.0
            train_batches = 0
            for batch in islice(self.train_loader, self.cfg.trainer.train_batches):
                self.set_input(batch)
                loss_sum += self.optimize_parameters()
                self.iter += 1
                train_batches += 1

            train_loss = loss_sum / train_batches
            val_loss, top1 = self.test()
            self.epoch = epoch
            self.loss_recorder.append(epoch, train_loss)
            self.save_checkpoint()
            _LOGGER.info(
                "epoch=%d train_batches=%d val_batches=%d train_loss=%.6f val_loss=%.6f top1=%.2f%%",
                epoch, train_batches, self.val_batches, train_loss, val_loss, top1,
            )

    @torch.no_grad()
    def test_net(self) -> tuple[float, float]:
        self.net.eval()
        loss_sum = 0.0
        correct_count = 0
        sample_count = 0
        self.val_batches = 0
        for batch in islice(self.val_loader, self.cfg.trainer.val_batches):
            self.set_input(batch)
            batch_loss, batch_correct, batch_samples = self.get_val_loss(self.forward())
            loss_sum += batch_loss
            correct_count += batch_correct
            sample_count += batch_samples
            self.val_batches += 1
        if not sample_count:
            raise ValueError("Validation processed no samples")
        return loss_sum / sample_count, 100.0 * correct_count / sample_count

    def save_checkpoint(self) -> Path:
        checkpoint = {
            "net": self.net.state_dict(),
            "optimizer": self.optim.state_dict(),
            "num_classes": self.num_classes,
            "stage_depths": self.net.stage_depths,
            "epoch": self.epoch,
            "iter": self.iter,
        }
        with tempfile.NamedTemporaryFile(dir=self.output_dir, prefix=".checkpoint-", delete=False) as stream:
            temporary_path = Path(stream.name)
            try:
                torch.save(checkpoint, stream)
                stream.close()
                temporary_path.replace(self.checkpoint_path)
            finally:
                temporary_path.unlink(missing_ok=True)
        return self.checkpoint_path
