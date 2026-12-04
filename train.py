import re
import runpy
from argparse import ArgumentParser, Namespace
from collections.abc import Sequence
from pathlib import Path

from trainer.run_session import RunConfigurationError, run_training, validate_logdir


_PROJECT_ROOT = Path(__file__).resolve().parent
_CONFIG_FIELDS = ("mode", "dist", "size", "logdir", "data", "model", "optim", "trainer")


def _load_config(path: Path) -> Namespace:
    path = _PROJECT_ROOT / path
    if not path.is_file():
        raise FileNotFoundError(f"Configuration file does not exist: {path}")
    values = runpy.run_path(str(path))
    for name in _CONFIG_FIELDS:
        if name not in values:
            raise ValueError(f"Missing required field {name}")
    return Namespace(**{name: values[name] for name in _CONFIG_FIELDS})


def _validate_config(cfg: Namespace) -> None:
    fields = vars(cfg)
    if fields.get("mode") != "train" or fields.get("dist") is not False:
        raise ValueError("mode must be 'train' and dist must be False")
    if type(fields.get("size")) is not int or cfg.size != 224:
        raise ValueError("size must be 224")
    validate_logdir(fields.get("logdir"))

    for name in ("data", "model", "optim", "trainer"):
        if not isinstance(fields.get(name), Namespace):
            raise ValueError(f"{name} must be a Namespace")
    _validate_data(cfg.data, cfg.size)

    if vars(cfg.model).get("name") != "WFDMamba":
        raise ValueError("model.name must be 'WFDMamba'")
    kwargs = vars(cfg.model).get("model_kwargs")
    if not isinstance(kwargs, dict):
        raise ValueError("model.model_kwargs must be a dict")
    depths = kwargs.get("stage_depths")
    if (
        not isinstance(depths, (tuple, list))
        or len(depths) != 3
        or any(type(depth) is not int or depth < 1 for depth in depths)
    ):
        raise ValueError("model.model_kwargs.stage_depths must contain three positive integers")

    lr = vars(cfg.optim).get("lr")
    if type(lr) not in (int, float) or not 0 < lr < float("inf"):
        raise ValueError("optim.lr must be positive and finite")
    weight_decay = vars(cfg.optim).get("weight_decay")
    if type(weight_decay) not in (int, float) or not 0 <= weight_decay < float("inf"):
        raise ValueError("optim.weight_decay must be non-negative and finite")

    _validate_trainer(cfg.trainer)


def _validate_data(data: Namespace, size: int) -> None:
    fields = vars(data)
    if fields.get("type") != "DefaultCLS" or fields.get("loader_type") != "pil":
        raise ValueError("data.type must be 'DefaultCLS' and data.loader_type must be 'pil'")
    if not isinstance(fields.get("root"), str) or not data.root.strip():
        raise ValueError("data.root must be a non-empty path")
    if type(fields.get("nb_classes")) is not int or data.nb_classes < 1:
        raise ValueError("data.nb_classes must be a positive integer")

    for name in ("train_transforms", "test_transforms"):
        transforms = fields.get(name)
        if not isinstance(transforms, list) or len(transforms) != 2:
            raise ValueError(f"data.{name} must contain Resize followed by ToTensor")
        resize, to_tensor = transforms
        if not isinstance(resize, dict) or resize.get("type") != "Resize" or to_tensor != {"type": "ToTensor"}:
            raise ValueError(f"data.{name} must contain Resize followed by ToTensor")
        resize_size = resize.get("size")
        if (
            not isinstance(resize_size, (tuple, list))
            or tuple(resize_size) != (size, size)
            or any(type(dimension) is not int for dimension in resize_size)
        ):
            raise ValueError(f"data.{name} Resize size must be ({size}, {size})")


def _validate_trainer(trainer: Namespace) -> None:
    fields = vars(trainer)
    if fields.get("name") != "CLSTrainer":
        raise ValueError("trainer.name must be 'CLSTrainer'")
    device = fields.get("device")
    if not isinstance(device, str) or re.fullmatch(r"cuda(?::(?:0|[1-9][0-9]*))?", device) is None:
        raise ValueError("trainer.device must name one CUDA device, such as cuda:0")
    for name in ("epochs", "train_batches", "val_batches"):
        if name not in fields:
            raise ValueError(f"Missing required field trainer.{name}")
        value = fields[name]
        if name != "epochs" and value is None:
            continue
        if type(value) is not int or value < 1:
            raise ValueError(f"trainer.{name} must be a positive integer")

    if not isinstance(fields.get("data"), Namespace):
        raise ValueError("trainer.data must be a Namespace")
    loader = vars(trainer.data)
    for name in ("batch_size_per_gpu", "batch_size_per_gpu_test"):
        value = loader.get(name)
        if type(value) is not int or value < 1:
            raise ValueError(f"trainer.data.{name} must be a positive integer")
    workers = loader.get("num_workers_per_gpu")
    if type(workers) is not int or workers < 0:
        raise ValueError("trainer.data.num_workers_per_gpu must be a non-negative integer")
    for name in ("pin_memory", "drop_last", "persistent_workers"):
        if type(loader.get(name)) is not bool:
            raise ValueError(f"trainer.data.{name} must be a boolean")
    if trainer.data.persistent_workers and workers == 0:
        raise ValueError("trainer.data.persistent_workers requires num_workers_per_gpu > 0")


def main(argv: Sequence[str] | None = None) -> None:
    parser = ArgumentParser(description="Train WFDMamba with a Python configuration file.")
    parser.add_argument("-c", "--config", required=True, type=Path)
    parser.add_argument("--data-root")
    output = parser.add_mutually_exclusive_group()
    output.add_argument("--output-dir")
    output.add_argument("--resume", type=Path, help="Resume from the original run's latest_ckpt.pth.")
    parser.add_argument("--device")
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--train-batches", type=int, help="Maximum training batches per epoch.")
    parser.add_argument("--val-batches", type=int, help="Maximum validation batches per epoch.")
    args = parser.parse_args(argv)

    try:
        cfg = _load_config(args.config)
    except Exception as exc:
        parser.error(f"{_PROJECT_ROOT / args.config}: {exc}")

    if isinstance(cfg.data, Namespace) and args.data_root is not None:
        cfg.data.root = args.data_root
        if "root_dir" in vars(cfg.data):
            cfg.data.root_dir = args.data_root
    if isinstance(cfg.trainer, Namespace):
        for name in ("device", "epochs", "train_batches", "val_batches"):
            value = vars(args)[name]
            if value is not None:
                setattr(cfg.trainer, name, value)
    try:
        _validate_config(cfg)
        if args.output_dir is not None and not args.output_dir.strip():
            raise ValueError("--output-dir must be a non-empty path")
    except ValueError as exc:
        parser.error(f"{_PROJECT_ROOT / args.config}: {exc}")

    try:
        run_training(
            cfg, config_path=(_PROJECT_ROOT / args.config).resolve(),
            exact_output_dir=None if args.output_dir is None else _PROJECT_ROOT / args.output_dir,
            resume_checkpoint=args.resume,
        )
    except RunConfigurationError as exc:
        parser.error(f"{_PROJECT_ROOT / args.config}: {exc}")


if __name__ == "__main__":
    main()
