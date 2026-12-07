import numpy as np
import pytest
import torch

from exercise_rep_counter.models.gru import GRUClassifier
from exercise_rep_counter.training.dataset import WindowDataset
from exercise_rep_counter.training.train import train


def test_gru_output_shape():
    model = GRUClassifier(input_dim=6, num_classes=3)

    logits = model(torch.zeros((4, 10, 6)))

    assert logits.shape == (4, 3)


def test_window_dataset_uses_shared_label_mapping(tmp_path):
    path = tmp_path / "windows.npz"
    np.savez(
        path,
        features=np.zeros((2, 4, 3), dtype=np.float32),
        labels=np.array(["m02", "m01"]),
    )

    dataset = WindowDataset(path, {"m01": 0, "m02": 1})

    assert dataset.labels.tolist() == [1, 0]


def test_train_supports_phase_dataset_prefix(tmp_path):
    for split in ("train", "validation", "test"):
        labels = (
            ["down", "down", "down", "up"]
            if split == "train"
            else ["down", "up", "down", "up"]
        )
        np.savez(
            tmp_path / f"phase_{split}_w4.npz",
            features=np.zeros((4, 4, 2), dtype=np.float32),
            labels=np.array(labels),
        )

    checkpoint = tmp_path / "phase_gru.pt"
    metrics = train(
        data_root=tmp_path,
        checkpoint_path=checkpoint,
        window_length=4,
        dataset_prefix="phase_",
        class_weighting=True,
        epochs=1,
        batch_size=2,
        device="cpu",
    )

    assert checkpoint.is_file()
    assert set(metrics) == {
        "loss",
        "accuracy",
        "macro_precision",
        "macro_recall",
        "macro_f1",
    }
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    assert saved["dataset_prefix"] == "phase_"
    assert saved["label_to_id"] == {"down": 0, "up": 1}
    assert saved["class_weighting"] is True
    assert saved["test_metrics"] is None
    assert saved["class_weights"]["down"] == pytest.approx(2 / 3)
    assert saved["class_weights"]["up"] == pytest.approx(2.0)
