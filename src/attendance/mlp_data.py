
"""MNIST dataset loading and validation."""

from pathlib import Path

import torch
from torch.utils.data import DataLoader
from torchvision import datasets, transforms


def load_mnist(data_dir, batch_size=128, num_workers=0):
    """Load MNIST training and test datasets."""

    if batch_size <= 0:
        raise ValueError("Batch size must be positive.")

    if num_workers < 0:
        raise ValueError("Workers cannot be negative.")

    data_path = Path(data_dir)
    data_path.mkdir(parents=True, exist_ok=True)

    transform = transforms.ToTensor()

    try:
        train_dataset = datasets.MNIST(
            root=str(data_path),
            train=True,
            download=True,
            transform=transform,
        )

        test_dataset = datasets.MNIST(
            root=str(data_path),
            train=False,
            download=True,
            transform=transform,
        )

    except (OSError, RuntimeError) as exc:
        raise RuntimeError(
            f"Unable to load MNIST dataset: {exc}"
        ) from exc

    if len(train_dataset) != 60000:
        raise RuntimeError("Expected 60,000 training records.")

    if len(test_dataset) != 10000:
        raise RuntimeError("Expected 10,000 test records.")

    generator = torch.Generator()
    generator.manual_seed(42)

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        generator=generator,
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
    )

    return train_loader, test_loader
