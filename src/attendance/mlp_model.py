
"""Lightweight PyTorch MLP for MNIST digit classification."""

import torch
from torch import nn


class AttendanceMLP(nn.Module):
    """Three-layer MLP for classifying handwritten digits."""

    def __init__(
        self,
        input_size=784,
        hidden_sizes=(128, 64),
        num_classes=10,
        dropout=0.1,
    ):
        super().__init__()

        if input_size <= 0 or num_classes <= 1:
            raise ValueError("Invalid input or class size.")

        if len(hidden_sizes) != 2 or any(
            not isinstance(size, int) or size <= 0
            for size in hidden_sizes
        ):
            raise ValueError("Two positive hidden layer sizes are required.")

        if not 0 <= dropout < 1:
            raise ValueError("Dropout must be between 0 and 1.")

        self.network = nn.Sequential(
            nn.Flatten(),
            nn.Linear(input_size, hidden_sizes[0]),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_sizes[0], hidden_sizes[1]),
            nn.ReLU(),
            nn.Linear(hidden_sizes[1], num_classes),
        )

    def forward(self, images):
        """Return class logits for input images."""
        if not isinstance(images, torch.Tensor):
            raise TypeError("Input must be a PyTorch tensor.")

        if images.ndim < 2:
            raise ValueError("Input must contain a batch dimension.")

        if images.shape[0] == 0:
            raise ValueError("Empty batches are not supported.")

        return self.network(images)
