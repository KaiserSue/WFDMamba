from collections import Counter
from pathlib import Path
from typing import NamedTuple

import torch
from torch.utils.data import DataLoader, Subset
from torchvision import transforms
from torchvision.datasets import ImageFolder
from . import CLASSIFICATION_BATCH_SIZE


class ValidationData(NamedTuple):
    dataset: Subset
    loader: DataLoader
    sample_count: int


def build_validation(data_root: Path, workers: int) -> ValidationData:
    if workers < 0:
        raise ValueError("workers must be non-negative")
    transform = transforms.Compose([
        transforms.Resize(256, interpolation=transforms.InterpolationMode.BICUBIC),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
    ])
    folder = ImageFolder(data_root / "val", transform=transform)
    if Counter(folder.targets) != {label: 100 for label in range(100)}:
        raise ValueError("Expected 100 CIFAR-100 classes with 100 images each")
    lookup = {Path(path).relative_to(data_root): i for i, (path, _) in enumerate(folder.samples)}
    indices = []
    for line in (data_root / "val.txt").read_text(encoding="utf-8").splitlines():
        path, label = line.split()
        index = lookup.pop(Path(path))
        if folder.targets[index] != int(label):
            raise ValueError(f"Incorrect val.txt label: {line}")
        indices.append(index)
    if lookup or len(indices) != 10000:
        raise ValueError(f"Expected 10000 unique validation images, got {len(indices)}")
    dataset = Subset(folder, indices)
    image, _ = dataset[0]
    if image.shape != (3, 224, 224) or image.dtype != torch.float32:
        raise ValueError("Invalid validation image")
    loader = DataLoader(dataset, batch_size=CLASSIFICATION_BATCH_SIZE, shuffle=False, drop_last=False,
                        pin_memory=True, num_workers=workers)
    return ValidationData(dataset, loader, len(dataset))
