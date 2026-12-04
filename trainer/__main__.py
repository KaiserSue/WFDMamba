import argparse
import math
import re
from collections.abc import Sequence
from pathlib import Path

from .run_session import run_training


def _parse_config(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train WFDMamba on a directory classification dataset.")
    parser.add_argument("--data-root", required=True, help="Directory containing train/ and val/.")
    parser.add_argument("--num-classes", required=True, type=int)
    output = parser.add_mutually_exclusive_group(required=True)
    output.add_argument("--output-dir")
    output.add_argument("--resume", type=Path, help="Resume from the original run's latest_ckpt.pth.")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--train-batches", type=int, help="Maximum training batches per epoch.")
    parser.add_argument("--val-batches", type=int, help="Maximum validation batches per epoch.")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    args = parser.parse_args(argv)

    if args.output_dir is not None and not args.output_dir.strip():
        parser.error("--output-dir must be a non-empty path")
    for name in ("num_classes", "batch_size", "epochs", "train_batches", "val_batches"):
        value = getattr(args, name)
        if value is not None and value < 1:
            parser.error(f"--{name.replace('_', '-')} must be a positive integer")
    if args.workers < 0:
        parser.error("--workers must be a non-negative integer")
    if not math.isfinite(args.lr) or args.lr <= 0:
        parser.error("--lr must be positive and finite")
    if not math.isfinite(args.weight_decay) or args.weight_decay < 0:
        parser.error("--weight-decay must be non-negative and finite")
    if re.fullmatch(r"cuda(?::(?:0|[1-9][0-9]*))?", args.device) is None:
        parser.error("--device must name one CUDA device, such as cuda:0")

    size = 224
    transforms = [dict(type="Resize", size=(size, size)), dict(type="ToTensor")]
    data = argparse.Namespace(
        root=args.data_root,
        nb_classes=args.num_classes,
        type="DefaultCLS",
        loader_type="pil",
        train_transforms=transforms,
        test_transforms=transforms,
    )
    loader = argparse.Namespace(
        batch_size_per_gpu=args.batch_size,
        batch_size_per_gpu_test=args.batch_size,
        num_workers_per_gpu=args.workers,
        pin_memory=True,
        drop_last=False,
        persistent_workers=False,
    )
    trainer = argparse.Namespace(
        name="CLSTrainer",
        data=loader,
        epochs=args.epochs,
        train_batches=args.train_batches,
        val_batches=args.val_batches,
        device=args.device,
    )
    optim = argparse.Namespace(lr=args.lr, weight_decay=args.weight_decay)
    return argparse.Namespace(
        mode="train", dist=False, size=size, logdir=args.output_dir, data=data, trainer=trainer, optim=optim,
        resume_checkpoint=args.resume,
    )


def main(argv: Sequence[str] | None = None) -> None:
    cfg = _parse_config(argv)
    run_training(cfg, exact_output_dir=cfg.logdir, resume_checkpoint=cfg.resume_checkpoint)


if __name__ == "__main__":
    main()
