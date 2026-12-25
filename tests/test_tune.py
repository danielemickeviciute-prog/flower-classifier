import json
from pathlib import Path
from unittest.mock import MagicMock, Mock

import pytest

from src import tune


@pytest.mark.parametrize(
    "trial_scores, expected_model",
    [
        ([0.80, 0.90], "optuna_trial_1"),
        ([0.60, 0.70], "baseline"),
    ]
)
def test_hyperparameter_tuning(cfg, monkeypatch, trial_scores, expected_model):
    """Verified that tuning selects the best model or preserves the baseline."""
    output_dir = Path(cfg.paths.model_dir)
    output_dir.mkdir(parents=True)

    (output_dir / cfg.paths.model_name).write_bytes(b"baseline model")
    (output_dir / cfg.paths.labels_name).write_text(
        json.dumps(["daisy", "dandelion"])
    )

    tracker = MagicMock()
    monkeypatch.setattr(tune, "mlflow", tracker)
    monkeypatch.setattr(tune, "configure_mlflow", Mock())

    monkeypatch.setattr(
        tune, "load_datasets",
        Mock(return_value=(None, None, None, ["daisy", "dandelion"]))
    )

    baseline_model = Mock()
    baseline_model.evaluate.return_value = (0.5, 0.75)

    monkeypatch.setattr(
        tune.keras.models, "load_model",
        Mock(return_value=baseline_model)
    )

    def fake_training(trial_cfg, train_set, validation_set, class_names, run_name, output_dir):
        """Simulate model training without expensive computation."""
        output_dir.mkdir(parents=True, exist_ok=True)

        trial_number = int(run_name.split("_")[-1])

        (output_dir / trial_cfg.paths.model_name).write_bytes(run_name.encode())
        (output_dir / trial_cfg.paths.labels_name).write_text(json.dumps(class_names))

        return trial_scores[trial_number]

    monkeypatch.setattr(tune, "run_training", fake_training)

    tune.main.__wrapped__(cfg)

    results = json.loads((output_dir / "tuning_results.json").read_text())

    assert results["selected_model"] == expected_model
    assert results["selected_accuracy"] == pytest.approx(max(0.75, *trial_scores))
    assert (output_dir / "tuning_trials.csv").exists()
    assert (output_dir / "baseline" / cfg.paths.model_name).exists()

    expected_content = b"baseline model" if expected_model == "baseline" else expected_model.encode()

    assert (output_dir / cfg.paths.model_name).read_bytes() == expected_content

    tracker.log_figure.assert_called_once()