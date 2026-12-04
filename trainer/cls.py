import math
from collections.abc import Mapping

import torch
from torch.nn.functional import cross_entropy
from torch.optim import Optimizer

from . import TRAINER
from ._base_trainer import BaseTrainer
from ._run_artifacts import ValidationBatch


@TRAINER.register_module
class CLSTrainer(BaseTrainer):
    def set_input(self, batch: Mapping[str, torch.Tensor]) -> None:
        self.imgs = batch["img"].to(self.device, dtype=torch.float32, non_blocking=True)
        self.targets = batch["target"].to(self.device, non_blocking=True)

    def forward(self) -> torch.Tensor:
        logits = self.net(self.imgs)
        expected_shape = (self.imgs.size(0), self.num_classes)
        if logits.shape != expected_shape:
            raise ValueError(f"Expected logits shape {expected_shape}, got {tuple(logits.shape)}")
        if not torch.isfinite(logits).all().item():
            raise FloatingPointError("WFDMamba produced non-finite logits")
        return logits

    def backward_term(self, loss: torch.Tensor, optim: Optimizer) -> None:
        optim.zero_grad(set_to_none=True)
        loss.backward()
        optim.step()

    def optimize_parameters(self) -> float:
        loss = cross_entropy(self.forward(), self.targets)
        value = loss.item()
        if not math.isfinite(value):
            raise FloatingPointError(f"Non-finite training loss: {value}")
        self.backward_term(loss, self.optim)
        return value

    def _measure_validation_batch(self, logits: torch.Tensor) -> ValidationBatch:
        samples = self.targets.numel()
        if samples < 1 or logits.shape != (samples, self.num_classes):
            raise ValueError("Validation logits must contain one row per sample and one column per class")
        loss = cross_entropy(logits, self.targets, reduction="sum").item()
        if not math.isfinite(loss):
            raise FloatingPointError(f"Non-finite validation loss: {loss}")
        topk = logits.argsort(dim=1, descending=True, stable=True)[:, :min(5, self.num_classes)]
        matches = topk.eq(self.targets[:, None])
        correct = torch.stack((matches[:, 0].sum(), matches.any(dim=1).sum())).tolist()
        return ValidationBatch(loss, correct[0], correct[1], samples)

    def get_val_loss(self, logits: torch.Tensor) -> tuple[float, int, int]:
        batch = self._measure_validation_batch(logits)
        return batch.loss_sum, batch.top1_correct, batch.samples

    def test(self) -> tuple[float, float]:
        return self.test_net()
