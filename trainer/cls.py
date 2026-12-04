import math
from collections.abc import Mapping

import torch
from torch.nn.functional import cross_entropy
from torch.optim import Optimizer

from . import TRAINER
from ._base_trainer import BaseTrainer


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

    def get_val_loss(self, logits: torch.Tensor) -> tuple[float, int, int]:
        loss = cross_entropy(logits, self.targets, reduction="sum").item()
        if not math.isfinite(loss):
            raise FloatingPointError(f"Non-finite validation loss: {loss}")
        correct = (logits.argmax(dim=1) == self.targets).sum().item()
        return loss, correct, self.targets.numel()

    def test(self) -> tuple[float, float]:
        return self.test_net()
