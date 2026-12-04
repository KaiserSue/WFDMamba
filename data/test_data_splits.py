import tempfile
import unittest
from argparse import Namespace
from pathlib import Path

import torch
from PIL import Image

from data import get_loader


def _build_cfg(root, mode):
    data = Namespace(
        type="DefaultCLS",
        root=root,
        loader_type="pil",
        nb_classes=2,
        train_transforms=[dict(type="RandomHorizontalFlip", p=0.0), dict(type="ToTensor")],
        test_transforms=[dict(type="ToTensor")],
    )
    loader = Namespace(
        batch_size_per_gpu=1,
        batch_size_per_gpu_test=1,
        num_workers_per_gpu=0,
        pin_memory=False,
        drop_last=False,
        persistent_workers=False,
    )
    return Namespace(data=data, trainer=Namespace(data=loader), dist=False, mode=mode, size=224)


def _write_split(root, split, classes=("class0", "class1")):
    for name in classes:
        directory = root / split / name
        directory.mkdir(parents=True)
        Image.new("L", (2, 2)).save(directory / "img.png")


class TestGetLoader(unittest.TestCase):
    def test_get_loader_train_and_test(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for split in ("train", "val", "test"):
                _write_split(root, split)

            for mode, eval_split in (("train", "val"), ("test", "test")):
                with self.subTest(mode=mode):
                    train_loader, eval_loader = get_loader(_build_cfg(root, mode))
                    self.assertEqual(Path(train_loader.dataset.root), root / "train")
                    self.assertEqual(Path(eval_loader.dataset.root), root / eval_split)
                    self.assertEqual(train_loader.dataset.class_to_idx, {"class0": 0, "class1": 1})
                    self.assertEqual(eval_loader.dataset.class_to_idx, train_loader.dataset.class_to_idx)
                    self.assertEqual(len(train_loader.dataset.transform.transforms), 2)
                    self.assertEqual(len(eval_loader.dataset.transform.transforms), 1)
                    batch = next(iter(eval_loader))
                    self.assertEqual(set(batch), {"img", "target"})
                    self.assertEqual(batch["img"].shape, (1, 3, 2, 2))
                    self.assertEqual(batch["target"].dtype, torch.int64)

    def test_explicit_test_falls_back_to_val(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            _write_split(root, "train")
            _write_split(root, "val")
            _, eval_loader = get_loader(_build_cfg(root, "test"))
            self.assertEqual(Path(eval_loader.dataset.root), root / "val")

    def test_invalid_training_splits(self):
        cases = [
            ("missing_train", FileNotFoundError, "train"),
            ("empty_train", FileNotFoundError, "train"),
            ("missing", FileNotFoundError, "val"),
            ("empty", FileNotFoundError, "val"),
            ("different_classes", ValueError, "Validation class mapping differs"),
            ("wrong_count", ValueError, "Training class count 2 does not match configured 3"),
        ]
        for scenario, error, message in cases:
            with self.subTest(scenario=scenario), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                if scenario == "empty_train":
                    (root / "train").mkdir()
                elif scenario != "missing_train":
                    _write_split(root, "train")
                _write_split(root, "test")
                cfg = _build_cfg(root, "train")
                if scenario == "empty":
                    (root / "val").mkdir()
                if scenario == "different_classes":
                    _write_split(root, "val", ("class0", "class2"))
                if scenario == "wrong_count":
                    _write_split(root, "val")
                    cfg.data.nb_classes = 3
                with self.assertRaisesRegex(error, message):
                    get_loader(cfg)
