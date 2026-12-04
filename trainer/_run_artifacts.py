import math
import re
import shutil
from collections.abc import Mapping
from dataclasses import asdict, dataclass, field
from pathlib import Path

import torch

from ._atomic_io import atomic_file, write_json
from .loss_recorder import LossRecorder


@dataclass(frozen=True)
class ValidationBatch:
    loss_sum: float
    top1_correct: int
    top5_correct: int
    samples: int


@dataclass(frozen=True)
class ValidationMetrics:
    loss: float
    top1: float
    top5: float
    top5_k: int
    samples: int
    batches: int


@dataclass(frozen=True)
class EpochRecord:
    epoch: int
    global_step: int | None
    train_batches: int | None
    train_loss: float
    validation: ValidationMetrics | None


@dataclass(frozen=True)
class BestRecord:
    epoch: int
    top1: float


@dataclass(frozen=True)
class RunState:
    epoch: int = 0
    iter: int = 0
    history: list[EpochRecord] = field(default_factory=list)
    best: BestRecord | None = None


_PERIODIC = re.compile(r"ckpt_([1-9][0-9]*)\.pth")
_BEST = re.compile(r"best_epoch([0-9]{3,})\.pth")
_TEMPORARY = re.compile(
    r"\.wfdmamba-(?:latest_ckpt\.pth|ckpt_[1-9][0-9]*\.pth|best_epoch[0-9]{3,}\.pth|"
    r"metrics\.json|train_loss(?:\.meta)?\.json)-[a-z0-9_]+\.tmp"
)


def _integer(value, minimum=1):
    return type(value) is int and value >= minimum


def _number(value):
    return type(value) in (int, float) and math.isfinite(value)


def _next_best(best, record):
    val = record.validation
    if val is not None and (best is None or val.top1 > best.top1):
        return BestRecord(record.epoch, val.top1)
    return best


def _validate_record(record, max_topk):
    if not _integer(record.epoch) or not _number(record.train_loss):
        raise ValueError(f"Invalid epoch or train_loss in checkpoint history: {record.epoch}")
    if record.global_step is None and record.train_batches is None and record.validation is None:
        return
    if not _integer(record.train_batches) or not _integer(record.global_step, record.train_batches):
        raise ValueError(f"Invalid step or batch count in checkpoint history: epoch {record.epoch}")
    val = record.validation
    if val is not None and (
        not all(_number(value) for value in (val.loss, val.top1, val.top5))
        or not 0 <= val.top1 <= val.top5 <= 100
        or not _integer(val.top5_k) or val.top5_k != max_topk
        or not _integer(val.batches) or not _integer(val.samples, val.batches)
    ):
        raise ValueError(f"Invalid validation metrics in checkpoint history: epoch {record.epoch}")


def _read_state(checkpoint):
    epoch, step = checkpoint.get("epoch"), checkpoint.get("iter")
    if not _integer(epoch) or not _integer(step, epoch):
        raise ValueError("Checkpoint epoch and iter must describe a completed epoch")
    if "format_version" not in checkpoint:
        return RunState(epoch, step)
    if type(checkpoint["format_version"]) is not int or checkpoint["format_version"] != 1:
        raise ValueError(f"Unsupported checkpoint format_version: {checkpoint['format_version']}")
    rows = checkpoint.get("history")
    if not isinstance(rows, list) or not rows or "best" not in checkpoint:
        raise ValueError("Checkpoint must contain history and best")

    history = []
    best = None
    previous_epoch, previous_step = 0, None
    for row in rows:
        if not isinstance(row, dict) or set(row) != {
            "epoch", "global_step", "train_batches", "train_loss", "validation",
        }:
            raise ValueError("Invalid checkpoint history row")
        val = row["validation"]
        if val is not None:
            if not isinstance(val, dict) or set(val) != {"loss", "top1", "top5", "top5_k", "samples", "batches"}:
                raise ValueError("Invalid checkpoint validation record")
            val = ValidationMetrics(**val)
        record = EpochRecord(row["epoch"], row["global_step"], row["train_batches"], row["train_loss"], val)
        _validate_record(record, min(5, checkpoint["num_classes"]))
        if not previous_epoch < record.epoch <= epoch:
            raise ValueError("Checkpoint history epochs must be ordered and within the completed epoch")
        if record.global_step is not None:
            earliest_step = record.epoch - 1 + record.train_batches
            if not earliest_step <= record.global_step <= step:
                raise ValueError("Checkpoint history has an invalid global_step")
            if record.epoch == 1 and record.global_step != record.train_batches:
                raise ValueError("First epoch global_step must match its training batch count")
        if previous_step is not None and (
            record.global_step is None or record.epoch != previous_epoch + 1
            or record.global_step != previous_step + record.train_batches
        ):
            raise ValueError("Checkpoint history contains an inconsistent epoch or step sequence")
        previous_epoch, previous_step = record.epoch, record.global_step
        best = _next_best(best, record)
        history.append(record)

    if (previous_epoch, previous_step) != (epoch, step):
        raise ValueError("Checkpoint history does not end at the committed epoch and step")
    raw_best = checkpoint["best"]
    if raw_best is not None and (
        not isinstance(raw_best, dict) or not _integer(raw_best.get("epoch")) or not _number(raw_best.get("top1"))
    ):
        raise ValueError("Invalid checkpoint best record")
    if raw_best != (asdict(best) if best is not None else None):
        raise ValueError("Checkpoint best does not match the validation history")
    return RunState(epoch, step, history, best)


class RunArtifacts:
    def __init__(self, run_dir: Path, save_per_epoch: int):
        if not _integer(save_per_epoch):
            raise ValueError("save_per_epoch must be a positive integer")
        self.run_dir = run_dir
        self.save_per_epoch = save_per_epoch
        self.latest_path = run_dir / "latest_ckpt.pth"
        self.loss_recorder = LossRecorder(str(run_dir), load_existing=False)

    def restore(self, path: Path, model, optimizer, target_epochs: int) -> RunState:
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        if not isinstance(checkpoint, Mapping):
            raise ValueError(f"Invalid training checkpoint: {path}")
        num_classes = checkpoint.get("num_classes")
        depths = checkpoint.get("stage_depths")
        if not _integer(num_classes) or num_classes != model.classifier.out_features:
            raise ValueError(f"Checkpoint num_classes does not match the model: {path}")
        if (not isinstance(depths, (list, tuple)) or any(not _integer(depth) for depth in depths)
                or tuple(depths) != model.stage_depths):
            raise ValueError(f"Checkpoint stage_depths do not match the model: {path}")
        if not isinstance(checkpoint.get("net"), Mapping) or not isinstance(checkpoint.get("optimizer"), Mapping):
            raise ValueError(f"Checkpoint must contain model and optimizer state: {path}")
        state = _read_state(checkpoint)
        if target_epochs < state.epoch:
            raise ValueError(f"Configured epochs={target_epochs} is below checkpoint epoch={state.epoch}: {path}")
        if "format_version" not in checkpoint:
            loss_by_epoch = self.loss_recorder.committed_history(state.epoch)
            history = [EpochRecord(epoch, None, None, loss, None) for epoch, loss in sorted(loss_by_epoch.items())]
            state = RunState(state.epoch, state.iter, history)
        groups = checkpoint["optimizer"].get("param_groups")
        if (not isinstance(groups, list) or len(groups) != len(optimizer.param_groups)
                or not isinstance(checkpoint["optimizer"].get("state"), Mapping)):
            raise ValueError(f"Invalid optimizer parameter groups or state: {path}")
        for saved, actual in zip(groups, optimizer.param_groups):
            if (not isinstance(saved, dict) or not isinstance(saved.get("params"), list)
                    or len(saved["params"]) != len(actual["params"])
                    or not _number(saved.get("lr")) or saved["lr"] < 0):
                raise ValueError(f"Incompatible optimizer parameter group: {path}")
        model.load_state_dict(checkpoint["net"], strict=True)
        optimizer.load_state_dict(checkpoint["optimizer"])
        return state

    def commit_epoch(self, model, optimizer, state: RunState, record: EpochRecord) -> RunState:
        classes = model.classifier.out_features
        _validate_record(record, min(5, classes))
        if (record.epoch != state.epoch + 1 or record.train_batches is None
                or record.global_step != state.iter + record.train_batches):
            raise ValueError("Epoch record must extend the committed epoch and step")
        best = _next_best(state.best, record)
        candidate = RunState(record.epoch, record.global_step, [*state.history, record], best)
        checkpoint = dict(
            format_version=1, net=model.state_dict(), optimizer=optimizer.state_dict(),
            num_classes=classes, stage_depths=model.stage_depths, **asdict(candidate),
        )
        snapshots = []
        if best != state.best:
            snapshots.append(self._best_path(best))
        if record.epoch % self.save_per_epoch == 0:
            snapshots.append(self.run_dir / f"ckpt_{record.epoch}.pth")

        # Publish snapshots before latest so a committed state always has its referenced best.
        with atomic_file(self.latest_path, "wb") as stream:
            torch.save(checkpoint, stream)
            stream.flush()
            for path in snapshots:
                with open(stream.name, "rb") as source, atomic_file(path, "wb") as target:
                    shutil.copyfileobj(source, target)

        try:
            self.synchronize_history(candidate)
        except (OSError, ValueError) as exc:
            raise OSError(
                f"Checkpoint epoch {record.epoch} was committed to {self.latest_path}, "
                f"but history synchronization failed. Resume from that checkpoint to repair it: {exc}"
            ) from exc
        return candidate

    def synchronize_history(self, state: RunState) -> None:
        best_path = None if state.best is None else self._best_path(state.best)
        if best_path is not None and not best_path.is_file():
            raise FileNotFoundError(f"Committed best checkpoint is missing: {best_path}")
        self.loss_recorder.synchronize_committed({r.epoch: r.train_loss for r in state.history})
        write_json(self.run_dir / "metrics.json", {
            "schema_version": 1, "epochs": [asdict(r) for r in state.history],
            "best": None if state.best is None else asdict(state.best),
        })
        for path in self.run_dir.iterdir():
            if path == best_path:
                continue
            periodic = _PERIODIC.fullmatch(path.name)
            best = _BEST.fullmatch(path.name)
            if (_TEMPORARY.fullmatch(path.name)
                    or (periodic and int(periodic[1]) > state.epoch)
                    or (best and int(best[1]) > 0 and best[1] == f"{int(best[1]):03d}")):
                path.unlink()

    def _best_path(self, best: BestRecord) -> Path:
        return self.run_dir / f"best_epoch{best.epoch:03d}.pth"
