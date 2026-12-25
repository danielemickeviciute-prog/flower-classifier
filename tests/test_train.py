from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock

from src import train


def test_training_experiment(cfg, monkeypatch):
    """Verified training, experiment logging and model saving."""
    tracker = MagicMock()
    monkeypatch.setattr(train, "mlflow", tracker)

    model = Mock()
    model.evaluate.return_value = (0.25, 0.92)
    model.save.side_effect = lambda path: Path(path).write_bytes(b"test model")

    history = SimpleNamespace(history={
        "accuracy": [0.80, 0.90],
        "val_accuracy": [0.78, 0.92],
        "loss": [0.50, 0.25],
        "val_loss": [0.55, 0.25],
    })

    monkeypatch.setattr(train, "build_model", Mock(return_value=model))
    monkeypatch.setattr(train, "train_model", Mock(return_value=history))

    monkeypatch.setattr(
        train, "load_datasets",
        Mock(return_value=(None, None, None, ["daisy", "dandelion"]))
    )

    train.main.__wrapped__(cfg)

    output_dir = Path(cfg.paths.model_dir)

    assert (output_dir / cfg.paths.model_name).exists()
    assert (output_dir / cfg.paths.labels_name).exists()

    tracker.set_tracking_uri.assert_called_once_with(cfg.mlflow.tracking_uri)
    tracker.set_experiment.assert_called_once_with(cfg.mlflow.experiment_name)
    tracker.start_run.assert_called_once_with(run_name="baseline")

    assert tracker.log_figure.call_count == 2
    assert tracker.log_artifact.call_count == 2
    assert tracker.log_metrics.call_count == 3