
"""Training and evaluation engine for MNIST MLP."""

import random
import time

import torch
from torch import nn


def set_seed(seed=42):
    if seed < 0:
        raise ValueError("Seed cannot be negative.")

    random.seed(seed)
    torch.manual_seed(seed)


def train_model(model, train_loader, epochs=5, learning_rate=0.001):
    if epochs <= 0:
        raise ValueError("Epochs must be positive.")

    if learning_rate <= 0:
        raise ValueError("Learning rate must be positive.")

    device = torch.device("cpu")
    model.to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(
        model.parameters(), lr=learning_rate
    )

    start_time = time.perf_counter()
    history = []

    for epoch in range(epochs):
        model.train()
        total_loss = 0.0
        correct = 0
        total = 0

        for images, labels in train_loader:
            images = images.to(device)
            labels = labels.to(device)

            optimizer.zero_grad(set_to_none=True)

            outputs = model(images)
            loss = criterion(outputs, labels)

            loss.backward()
            optimizer.step()

            total_loss += loss.item() * labels.size(0)
            predictions = outputs.argmax(dim=1)
            correct += (predictions == labels).sum().item()
            total += labels.size(0)

        if total == 0:
            raise ValueError("Training loader is empty.")

        history.append({
            "epoch": epoch + 1,
            "loss": total_loss / total,
            "accuracy": correct / total,
        })

        print(
            f"Epoch {epoch + 1}/{epochs} "
            f"Loss: {history[-1]['loss']:.4f} "
            f"Accuracy: {history[-1]['accuracy']:.4f}"
        )

    training_time = time.perf_counter() - start_time

    return {
        "history": history,
        "training_seconds": training_time,
        "records_per_second": (
            len(train_loader.dataset) * epochs / training_time
        ),
    }


def evaluate_model(model, test_loader):
    model.eval()

    correct = 0
    total = 0
    start_time = time.perf_counter()

    with torch.inference_mode():
        for images, labels in test_loader:
            outputs = model(images)
            predictions = outputs.argmax(dim=1)

            correct += (predictions == labels).sum().item()
            total += labels.size(0)

    evaluation_time = time.perf_counter() - start_time

    if total == 0:
        raise ValueError("Test loader is empty.")

    return {
        "correct": correct,
        "total": total,
        "accuracy": correct / total,
        "evaluation_seconds": evaluation_time,
        "records_per_second": total / evaluation_time,
    }
