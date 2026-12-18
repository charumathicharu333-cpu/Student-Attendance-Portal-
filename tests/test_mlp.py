
import pytest
import torch

from src.attendance.mlp_model import AttendanceMLP
from src.attendance.mlp_data import load_mnist
from src.attendance.mlp_training import (
    evaluate_model,
    set_seed,
    train_model,
)


def test_model_output_shape():
    model = AttendanceMLP()
    outputs = model(torch.randn(8, 1, 28, 28))
    assert outputs.shape == (8, 10)


def test_model_parameter_count():
    model = AttendanceMLP()
    assert sum(p.numel() for p in model.parameters()) == 109386


def test_invalid_model_input():
    with pytest.raises(TypeError):
        AttendanceMLP()("invalid")


def test_empty_model_batch():
    with pytest.raises(ValueError):
        AttendanceMLP()(torch.empty(0, 1, 28, 28))


def test_invalid_dropout():
    with pytest.raises(ValueError):
        AttendanceMLP(dropout=1.5)


def test_invalid_batch_size(tmp_path):
    with pytest.raises(ValueError):
        load_mnist(tmp_path, batch_size=0)


def test_invalid_workers(tmp_path):
    with pytest.raises(ValueError):
        load_mnist(tmp_path, num_workers=-1)


def test_invalid_epochs():
    with pytest.raises(ValueError):
        train_model(AttendanceMLP(), [], epochs=0)


def test_invalid_learning_rate():
    with pytest.raises(ValueError):
        train_model(AttendanceMLP(), [], learning_rate=0)


def test_negative_seed():
    with pytest.raises(ValueError):
        set_seed(-1)


def test_training_and_evaluation():
    model = AttendanceMLP(dropout=0)

    images = torch.randn(16, 1, 28, 28)
    labels = torch.randint(0, 10, (16,))

    loader = torch.utils.data.DataLoader(
        torch.utils.data.TensorDataset(images, labels),
        batch_size=8,
    )

    result = train_model(model, loader, epochs=1)
    evaluation = evaluate_model(model, loader)

    assert len(result["history"]) == 1
    assert result["training_seconds"] > 0
    assert 0 <= evaluation["accuracy"] <= 1
    assert evaluation["total"] == 16


def test_empty_evaluation():
    dataset = torch.utils.data.TensorDataset(
        torch.empty(0, 1, 28, 28),
        torch.empty(0, dtype=torch.long),
    )

    loader = torch.utils.data.DataLoader(dataset, batch_size=8)

    with pytest.raises(ValueError):
        evaluate_model(AttendanceMLP(), loader)
