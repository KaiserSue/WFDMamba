import json
import math
import tempfile
from collections.abc import Mapping
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Literal


_SCHEMA_VERSION = 1


@dataclass(frozen=True)
class EpochValidation:
    top1: float
    top5: float
    loss: float | None = None
    ema_top1: float | None = None
    ema_top5: float | None = None


@dataclass(frozen=True)
class BestTop1:
    epoch: int
    top1: float


@dataclass(frozen=True)
class EpochMetrics:
    epoch: int
    train_loss: float | None = None
    val_top1: float | None = None
    val_top5: float | None = None
    val_loss: float | None = None
    ema_top1: float | None = None


class MetricsHistory:
    def __init__(self):
        self._epochs: list[EpochMetrics] = []

    @classmethod
    def restore(
        cls,
        completed_epoch: int,
        checkpoint_metrics: dict | None,
        legacy_topk: dict,
        legacy_train_losses: Mapping[int, float],
    ) -> 'MetricsHistory':
        if type(completed_epoch) is not int or completed_epoch < 0:
            raise ValueError('completed_epoch must be a non-negative integer')
        history = cls()
        if checkpoint_metrics is None:
            net = _legacy_accuracies(legacy_topk, 'net', completed_epoch)
            ema = _legacy_accuracies(legacy_topk, 'net_E', completed_epoch)
            for epoch, (top1, top5), (ema_top1, _) in zip(range(1, completed_epoch + 1), net, ema):
                history.record(EpochMetrics(
                    epoch=epoch, train_loss=legacy_train_losses.get(epoch),
                    val_top1=top1, val_top5=top5, ema_top1=ema_top1,
                ))
            return history

        if (not isinstance(checkpoint_metrics, dict)
                or type(checkpoint_metrics.get('schema_version')) is not int
                or checkpoint_metrics['schema_version'] != _SCHEMA_VERSION):
            raise ValueError('Invalid epoch_metrics schema version')
        epochs = checkpoint_metrics.get('epochs')
        if not isinstance(epochs, list) or len(epochs) != completed_epoch:
            raise ValueError('epoch_metrics must contain one record per completed epoch')
        field_names = {field.name for field in fields(EpochMetrics)}
        for row in epochs:
            if not isinstance(row, dict) or row.keys() != field_names:
                raise ValueError('Invalid epoch_metrics record fields')
            history.record(EpochMetrics(**row))
        return history

    def record(self, row: EpochMetrics) -> None:
        next_epoch = len(self._epochs) + 1
        if type(row.epoch) is not int or row.epoch != next_epoch:
            raise ValueError(f'Expected epoch {next_epoch}, got {row.epoch!r}')
        for name in ('train_loss', 'val_loss'):
            value = getattr(row, name)
            if value is not None and not _is_finite_number(value):
                raise ValueError(f'Invalid {name} for epoch {row.epoch}: {value!r}')
        for name in ('val_top1', 'val_top5', 'ema_top1'):
            value = getattr(row, name)
            if value is not None and not _is_accuracy(value):
                raise ValueError(f'Invalid {name} for epoch {row.epoch}: {value!r}')
        if (row.val_top1 is None) != (row.val_top5 is None):
            raise ValueError(f'Validation accuracies must be paired for epoch {row.epoch}')
        if row.val_loss is not None and row.val_top1 is None:
            raise ValueError(f'Validation loss requires accuracies for epoch {row.epoch}')
        self._epochs.append(row)

    def best_top1(self, series: Literal['net', 'ema']) -> BestTop1 | None:
        field = {'net': 'val_top1', 'ema': 'ema_top1'}[series]
        best = None
        for row in self._epochs:
            top1 = getattr(row, field)
            if top1 is not None and (best is None or top1 > best.top1):
                best = BestTop1(row.epoch, top1)
        return best

    def checkpoint_payload(self) -> dict:
        return {'schema_version': _SCHEMA_VERSION, 'epochs': [asdict(row) for row in self._epochs]}

    def export(self, run_dir: Path) -> Path:
        path = run_dir / 'metrics.json'
        payload = self.checkpoint_payload()
        for row in payload['epochs']:
            del row['ema_top1']
        handle = tempfile.NamedTemporaryFile(
            mode='w', encoding='utf-8', dir=run_dir, prefix='.metrics-', delete=False,
        )
        temporary = Path(handle.name)
        try:
            with handle:
                json.dump(payload, handle, indent=2, allow_nan=False)
                handle.write('\n')
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)
        return path


def _is_finite_number(value) -> bool:
    return type(value) in (int, float) and math.isfinite(value)


def _is_accuracy(value) -> bool:
    return _is_finite_number(value) and 0 <= value <= 100


def _legacy_accuracies(topk: dict, prefix: str, completed_epoch: int) -> list[tuple]:
    top1 = topk.get(f'{prefix}_top1', [])
    top5 = topk.get(f'{prefix}_top5', [])
    if len(top1) != completed_epoch or len(top5) != completed_epoch:
        return [(None, None)] * completed_epoch
    return [
        (first, fifth) if _is_accuracy(first) and _is_accuracy(fifth) and (first or fifth)
        else (None, None)
        for first, fifth in zip(top1, top5)
    ]
