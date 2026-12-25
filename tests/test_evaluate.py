import json
import shutil
from pathlib import Path
from unittest.mock import MagicMock, Mock

import numpy as np
import pytest

from src import evaluate


def test_final_evaluation(cfg, raw_dataset, monkeypatch):
    """Verified independent test evaluation and report generation."""
    test_dir = Path(cfg.data.output_dir) / "test"
    shutil.copytree(raw_dataset, test_dir)

    model_dir = Path(cfg.paths.model_dir)
    model_dir.mkdir(parents=True)

    (model_dir / cfg.paths.labels_name).write_text(
        json.dumps(["daisy", "dandelion"])
    )

    (model_dir / "tuning_results.json").write_text(
        json.dumps({"selected_model": "optuna_trial_0"})
    )

    model = Mock()
    model.evaluate.return_value = (0.5, 0.5)
    model.predict.return_value = np.tile([0.9, 0.1], (40, 1))

    monkeypatch.setattr(
        evaluate.keras.models, "load_model",
        Mock(return_value=model)
    )

    tracker = MagicMock()
    monkeypatch.setattr(evaluate, "mlflow", tracker)
    monkeypatch.setattr(evaluate, "configure_mlflow", Mock())

    evaluate.main.__wrapped__(cfg)

    report_dir = Path(cfg.paths.report_dir)

    assert (report_dir / "test_metrics.json").exists()
    assert (report_dir / "classification_report.txt").exists()
    assert (report_dir / "classification_report.json").exists()
    assert (report_dir / "confusion_matrix.png").exists()
    assert (report_dir / "tuning_results.json").exists()

    metrics = json.loads((report_dir / "test_metrics.json").read_text())

    assert metrics["test_accuracy"] == pytest.approx(0.5)
    assert metrics["macro_recall"] == pytest.approx(0.5)

    tracker.log_metrics.assert_called_once()
    tracker.log_artifacts.assert_called_once()
    tracker.set_tag.assert_called_once_with("selected_model", "optuna_trial_0")