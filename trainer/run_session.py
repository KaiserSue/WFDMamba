import fcntl
import logging
import os
import tempfile
from argparse import Namespace
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path

from . import get_trainer
from ._training_progress import TrainingProgress, require_tensorboard
from .val_scheduler import get_val_epochs


_PROJECT_ROOT = Path(__file__).resolve().parents[1]
LATEST_NAME = "latest_ckpt.pth"
_LOCK_VERSION = b"wfdmamba-flock-v1\n"


class RunConfigurationError(ValueError):
    pass


def validate_logdir(logdir):
    if not isinstance(logdir, str) or not logdir.strip():
        raise RunConfigurationError("logdir must be a non-empty path; set logdir in the configuration")


def _run_options(cfg):
    options = vars(cfg.trainer)
    timestamp = options.get("timestamp_logdir", False)
    if type(timestamp) is not bool:
        raise RunConfigurationError("trainer.timestamp_logdir must be a boolean")
    frequencies = {}
    for name, default in (("train_log_per", 50), ("val_log_per", 50), ("save_per_epoch", 20)):
        value = options.get(name, default)
        if type(value) is not int or value < 1:
            raise RunConfigurationError(f"trainer.{name} must be a positive integer")
        frequencies[name] = value
    try:
        get_val_epochs(cfg)
    except ValueError as exc:
        raise RunConfigurationError(str(exc)) from exc
    return frequencies


def _resolve_run_dir(cfg, exact_output_dir: Path | None, resume_checkpoint: Path | None) -> Path:
    if resume_checkpoint is not None:
        if exact_output_dir is not None:
            raise ValueError("--resume and --output-dir cannot be used together")
        if resume_checkpoint.name != LATEST_NAME or resume_checkpoint.is_symlink():
            raise ValueError(f"--resume must point to the original run's {LATEST_NAME}: {resume_checkpoint}")
        if not resume_checkpoint.is_file():
            raise FileNotFoundError(f"No checkpoint from a completed epoch: {resume_checkpoint}")
        return resume_checkpoint.parent.resolve()

    if exact_output_dir is not None:
        return exact_output_dir.resolve()

    validate_logdir(vars(cfg).get("logdir"))
    root = (_PROJECT_ROOT / cfg.logdir).resolve()
    if not vars(cfg.trainer).get("timestamp_logdir", False):
        return root

    root.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    suffix = 0
    while True:
        path = root / (stamp if suffix == 0 else f"{stamp}-{suffix}")
        try:
            path.mkdir()
        except FileExistsError:
            suffix += 1
            continue
        return path


def _create_lock_file(path: Path) -> None:
    if os.path.lexists(path):
        return
    # Publish an initialized inode so a competing opener never sees an empty new lock.
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=".training-lock-") as temporary:
        temporary.write(_LOCK_VERSION)
        temporary.flush()
        try:
            os.link(temporary.name, path)
        except FileExistsError:
            pass


def _check_new_run(run_dir: Path) -> None:
    for name in (LATEST_NAME, "metrics.json", "train_loss.json", "train_loss.meta.json", "log_train.txt"):
        path = run_dir / name
        if os.path.lexists(path):
            raise FileExistsError(f"Training output already exists: {path}; use --resume {run_dir / LATEST_NAME}")
    for pattern in ("ckpt_*.pth", "best_epoch*.pth", "tensorboard/events.out.tfevents.*"):
        for path in run_dir.glob(pattern):
            raise FileExistsError(f"Training output already exists: {path}")


@contextmanager
def _open_run(run_dir: Path, resume_checkpoint: Path | None):
    run_dir.mkdir(parents=True, exist_ok=True)
    lock_path = run_dir / ".training.lock"
    _create_lock_file(lock_path)
    with lock_path.open("rb") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError(f"Training directory is in use: {run_dir} (lock: {lock_path})") from exc
        if lock.read() != _LOCK_VERSION:
            raise RuntimeError(f"Legacy or invalid training lock: {lock_path}; check for the original process")
        if resume_checkpoint is None:
            _check_new_run(run_dir)
        elif not resume_checkpoint.is_file():
            raise FileNotFoundError(f"No checkpoint from a completed epoch: {resume_checkpoint}")

        logger = logging.Logger(__name__, level=logging.INFO)
        formatter = logging.Formatter("%(asctime)s %(levelname)s %(message)s")
        handlers = (
            logging.StreamHandler(),
            logging.FileHandler(run_dir / "log_train.txt", mode="a", encoding="utf-8"),
        )
        for handler in handlers:
            handler.setFormatter(formatter)
            logger.addHandler(handler)
        try:
            yield logger
        finally:
            for handler in handlers:
                logger.removeHandler(handler)
                handler.close()


@contextmanager
def training_session(cfg, *, config_path=None, exact_output_dir=None, resume_checkpoint=None):
    if config_path is not None or resume_checkpoint is None:
        validate_logdir(vars(cfg).get("logdir"))
    options = _run_options(cfg)
    exact = None if exact_output_dir is None else Path(exact_output_dir)
    requested = None if resume_checkpoint is None else Path(resume_checkpoint)
    run_dir = _resolve_run_dir(cfg, exact, requested)
    checkpoint = None if requested is None else run_dir / LATEST_NAME

    with _open_run(run_dir, checkpoint) as logger:
        progress = TrainingProgress(logger, run_dir, options["train_log_per"], options["val_log_per"])
        try:
            progress.event(
                "training startup", config=config_path, run_dir=run_dir, resume=checkpoint,
                device=cfg.trainer.device, epochs=cfg.trainer.epochs,
            )
            progress.event("module import started")
            require_tensorboard()
            from ._run_artifacts import RunArtifacts
            from . import load_trainers

            load_trainers()
            progress.event("module import completed")
            yield run_dir, RunArtifacts(run_dir, options["save_per_epoch"]), progress, checkpoint
            progress.close()
        except (Exception, KeyboardInterrupt):
            logger.exception("Training failed in %s after event '%s'", run_dir, progress.last_event)
            latest = run_dir / LATEST_NAME
            if latest.is_file():
                logger.error("Resume from the latest committed epoch with --resume %s", latest)
            else:
                logger.error("No completed epoch is available to resume in %s", run_dir)
            try:
                progress.close()
            except Exception:
                logger.exception("TensorBoard cleanup failed in %s", run_dir)
            raise


def run_training(cfg, *, config_path=None, exact_output_dir=None, resume_checkpoint=None):
    with training_session(
        cfg, config_path=config_path, exact_output_dir=exact_output_dir, resume_checkpoint=resume_checkpoint,
    ) as (run_dir, artifacts, progress, checkpoint):
        run_cfg = Namespace(**(vars(cfg) | {"logdir": str(run_dir)}))
        progress.event("trainer initialization started")
        trainer = get_trainer(run_cfg, logger=progress.logger)
        progress.event("trainer initialization completed")
        trainer.run(artifacts, progress, checkpoint)
