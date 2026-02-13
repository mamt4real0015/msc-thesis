"""
Dataset Loading Utilities
Based on thesis Section 3.4 - Data Sources

Loads and preprocesses:
1. MNIST - Baseline benchmark for verification
2. GTSRB - Safety-critical traffic sign recognition

Key preprocessing considerations for verification:
- Normalization to [0, 1] range (deterministic bounds for interval arithmetic)
- Standard resolution for GTSRB
- No random augmentation during verification
"""

import torch
from torch.utils.data import DataLoader, Dataset, Subset
from torchvision import datasets, transforms
from typing import Tuple, Optional, Dict
import numpy as np
from pathlib import Path
import urllib.request
import zipfile
import os


def get_mnist_loaders(
    data_dir: str = "./data/mnist",
    batch_size: int = 64,
    num_workers: int = 4,
    normalize_to_01: bool = True,
) -> Tuple[DataLoader, DataLoader]:
    """
    Load MNIST dataset.

    MNIST is used as baseline for verification due to:
    - Low dimensionality (28x28 = 784 features)
    - Well-understood classification task
    - Allows complete verification methods

    Args:
        data_dir: Directory to store/load data
        batch_size: Batch size for training
        num_workers: DataLoader workers
        normalize_to_01: If True, normalize to [0,1] for verification

    Returns:
        Tuple of (train_loader, test_loader)
    """
    if normalize_to_01:
        # Normalize to [0, 1] - required for L-infinity verification
        transform = transforms.Compose([
            transforms.ToTensor(),
            # No additional normalization - ToTensor scales to [0,1]
        ])
    else:
        # Standard ML normalization
        transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.1307,), (0.3081,)),
        ])

    train_dataset = datasets.MNIST(
        root=data_dir,
        train=True,
        download=True,
        transform=transform,
    )

    test_dataset = datasets.MNIST(
        root=data_dir,
        train=False,
        download=True,
        transform=transform,
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
    )

    return train_loader, test_loader


def get_gtsrb_loaders(
    data_dir: str = "./data/gtsrb",
    batch_size: int = 64,
    num_workers: int = 4,
    image_size: int = 32,
) -> Tuple[DataLoader, DataLoader]:
    """
    Load German Traffic Sign Recognition Benchmark (GTSRB).

    GTSRB is used for safety-critical evaluation:
    - 43 traffic sign classes
    - Real-world relevance (autonomous driving)
    - High stakes for misclassification

    Args:
        data_dir: Directory to store/load data
        batch_size: Batch size
        num_workers: DataLoader workers
        image_size: Resize images to this size (standardization)

    Returns:
        Tuple of (train_loader, test_loader)
    """
    # Transforms: resize to standard size, normalize to [0,1]
    transform = transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        # No additional normalization for verification compatibility
    ])

    train_dataset = datasets.GTSRB(
        root=data_dir,
        split="train",
        download=True,
        transform=transform,
    )

    test_dataset = datasets.GTSRB(
        root=data_dir,
        split="test",
        download=True,
        transform=transform,
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
    )

    return train_loader, test_loader


def get_verification_subset(
    dataset: Dataset,
    num_samples: int = 1000,
    seed: int = 42,
    correct_only: bool = True,
    model: Optional[torch.nn.Module] = None,
    device: Optional[torch.device] = None,
) -> DataLoader:
    """
    Get subset of data for verification experiments.

    Verification is computationally expensive, so we use a subset.
    Optionally filter to only correctly classified samples.

    Args:
        dataset: Full dataset
        num_samples: Number of samples for verification
        seed: Random seed for reproducibility
        correct_only: If True, only include correctly classified samples
        model: Trained model (required if correct_only=True)
        device: Computation device

    Returns:
        DataLoader with verification subset
    """
    np.random.seed(seed)

    if correct_only and model is not None:
        # Find correctly classified samples
        model.eval()
        correct_indices = []

        temp_loader = DataLoader(dataset, batch_size=100, shuffle=False)
        idx = 0

        with torch.no_grad():
            for data, target in temp_loader:
                if device:
                    data, target = data.to(device), target.to(device)

                output = model(data)
                pred = output.argmax(dim=1)

                for i, (p, t) in enumerate(zip(pred, target)):
                    if p == t:
                        correct_indices.append(idx + i)

                idx += len(target)

                if len(correct_indices) >= num_samples:
                    break

        indices = correct_indices[:num_samples]
    else:
        # Random subset
        all_indices = list(range(len(dataset)))
        indices = np.random.choice(all_indices, size=min(num_samples, len(dataset)), replace=False)

    subset = Subset(dataset, indices)
    return DataLoader(subset, batch_size=1, shuffle=False)


def get_single_sample(
    dataset: Dataset,
    index: int,
) -> Tuple[torch.Tensor, int]:
    """Get a single sample from dataset."""
    data, label = dataset[index]
    return data.unsqueeze(0), label


def get_dataset_info(dataset_name: str) -> Dict:
    """Get dataset information for configuration."""
    info = {
        "mnist": {
            "name": "MNIST",
            "input_channels": 1,
            "input_size": 28,
            "num_classes": 10,
            "class_names": [str(i) for i in range(10)],
        },
        "gtsrb": {
            "name": "GTSRB",
            "input_channels": 3,
            "input_size": 32,
            "num_classes": 43,
            "class_names": [
                "Speed limit 20", "Speed limit 30", "Speed limit 50",
                "Speed limit 60", "Speed limit 70", "Speed limit 80",
                "End of speed limit 80", "Speed limit 100", "Speed limit 120",
                "No passing", "No passing for vehicles over 3.5t",
                "Right-of-way at intersection", "Priority road",
                "Yield", "Stop", "No vehicles",
                "Vehicles over 3.5t prohibited", "No entry",
                "General caution", "Dangerous curve left",
                "Dangerous curve right", "Double curve",
                "Bumpy road", "Slippery road", "Road narrows",
                "Road work", "Traffic signals", "Pedestrians",
                "Children crossing", "Bicycles crossing",
                "Beware of ice/snow", "Wild animals crossing",
                "End of all speed and passing limits", "Turn right ahead",
                "Turn left ahead", "Ahead only", "Go straight or right",
                "Go straight or left", "Keep right", "Keep left",
                "Roundabout mandatory", "End of no passing",
                "End of no passing for vehicles over 3.5t",
            ],
        },
    }
    return info.get(dataset_name.lower(), {})


def create_perturbation_dataset(
    original_data: torch.Tensor,
    epsilon: float,
    num_perturbations: int = 10,
) -> torch.Tensor:
    """
    Create perturbed versions of input for robustness testing.

    Generates random perturbations within L-infinity epsilon ball.

    Args:
        original_data: Original input tensor (batch, channels, height, width)
        epsilon: Perturbation magnitude
        num_perturbations: Number of perturbed copies per input

    Returns:
        Tensor with shape (batch * num_perturbations, channels, height, width)
    """
    batch_size = original_data.shape[0]
    perturbed = []

    for i in range(batch_size):
        sample = original_data[i:i+1]
        for _ in range(num_perturbations):
            # Random perturbation within epsilon ball
            noise = torch.empty_like(sample).uniform_(-epsilon, epsilon)
            perturbed_sample = torch.clamp(sample + noise, 0.0, 1.0)
            perturbed.append(perturbed_sample)

    return torch.cat(perturbed, dim=0)
