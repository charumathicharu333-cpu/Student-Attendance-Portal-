
"""Run the complete MNIST MLP pipeline."""

import json
import time
from pathlib import Path

import torch

from src.attendance.mlp_data import load_mnist
from src.attendance.mlp_model import AttendanceMLP
from src.attendance.mlp_training import (
    evaluate_model,
    set_seed,
    train_model,
)


def main():
    project_root = Path(__file__).resolve().parents[2]
    config_path = project_root / "configs" / "mlp_config.json"

    with config_path.open(encoding="utf-8") as file:
        config = json.load(file)

    training = config["training"]
    model_config = config["model"]
    paths = config["paths"]

    set_seed(training["seed"])

    data_dir = project_root / paths["data_dir"]
    model_path = project_root / paths["model_path"]
    report_path = project_root / paths["report_path"]

    model_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.parent.mkdir(parents=True, exist_ok=True)

    print("Loading MNIST dataset...")

    train_loader, test_loader = load_mnist(
        data_dir,
        batch_size=training["batch_size"],
        num_workers=training["num_workers"],
    )

    model = AttendanceMLP(
        input_size=model_config["input_size"],
        hidden_sizes=tuple(model_config["hidden_sizes"]),
        num_classes=model_config["num_classes"],
        dropout=model_config["dropout"],
    )

    print("Training records:", len(train_loader.dataset))
    print("Test records:", len(test_loader.dataset))
    print("Model parameters:", sum(
        parameter.numel() for parameter in model.parameters()
    ))

    start_time = time.perf_counter()

    training_results = train_model(
        model,
        train_loader,
        epochs=training["epochs"],
        learning_rate=training["learning_rate"],
    )

    evaluation_results = evaluate_model(model, test_loader)

    total_time = time.perf_counter() - start_time

    torch.save(model.state_dict(), model_path)

    report = {
        "dataset": "MNIST",
        "training_records": len(train_loader.dataset),
        "test_records": len(test_loader.dataset),
        "model": "PyTorch MLP",
        "parameters": sum(
            parameter.numel() for parameter in model.parameters()
        ),
        "epochs": training["epochs"],
        "training": training_results,
        "evaluation": evaluation_results,
        "total_pipeline_seconds": total_time,
        "device": "CPU",
        "model_path": str(model_path.relative_to(project_root)),
    }

    with report_path.open("w", encoding="utf-8") as file:
        json.dump(report, file, indent=4)

    print("\nTRAINING COMPLETED")
    print(f"Test accuracy: {evaluation_results['accuracy']:.4%}")
    print(f"Training time: {training_results['training_seconds']:.2f}s")
    print(f"Total pipeline time: {total_time:.2f}s")
    print("Report:", report_path)
    print("Saved model:", model_path)


if __name__ == "__main__":
    main()
