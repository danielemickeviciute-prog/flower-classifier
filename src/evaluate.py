import json
import shutil
from pathlib import Path

import hydra
import matplotlib.pyplot as plt
import mlflow
import numpy as np
from hydra.utils import to_absolute_path
from omegaconf import DictConfig
from sklearn.metrics import ConfusionMatrixDisplay, classification_report
from tensorflow import keras

from src.train import configure_mlflow


def load_test_dataset(cfg: DictConfig, class_names: list):
    """Loaded unseen test images without shuffling."""
    data_dir = Path(to_absolute_path(cfg.data.output_dir))

    return keras.utils.image_dataset_from_directory(
        data_dir / "test",
        image_size=(cfg.data.height, cfg.data.width),
        batch_size=cfg.data.batch_size,
        class_names=class_names,
        shuffle=False
    ).prefetch(1)


def generate_predictions(model: keras.Model, test_set):
    """Generated predicted and actual class labels."""
    probabilities = model.predict(test_set, verbose=0)
    predictions = np.argmax(probabilities, axis=1)
    actual = np.concatenate([labels.numpy() for _, labels in test_set])

    return actual, predictions


def save_confusion_matrix(actual, predictions, class_names: list, output_path: Path) -> None:
    """Generated and save the confusion matrix."""
    fig, ax = plt.subplots(figsize=(8, 6))

    ConfusionMatrixDisplay.from_predictions(
        actual,
        predictions,
        labels=list(range(len(class_names))),
        display_labels=class_names,
        cmap="Blues",
        xticks_rotation=45,
        ax=ax
    )

    ax.set_title("Flower Classifier – Test Confusion Matrix")
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


@hydra.main(version_base=None, config_path="../conf", config_name="config")
def main(cfg: DictConfig) -> None:
    """Evaluated the selected model on the independent test dataset."""
    configure_mlflow(cfg)

    model_dir = Path(to_absolute_path(cfg.paths.model_dir))
    report_dir = Path(to_absolute_path(cfg.paths.report_dir))
    report_dir.mkdir(parents=True, exist_ok=True)

    model = keras.models.load_model(model_dir / cfg.paths.model_name)
    class_names = json.loads((model_dir / cfg.paths.labels_name).read_text())

    test_set = load_test_dataset(cfg, class_names)

    test_loss, test_accuracy = model.evaluate(test_set, verbose=0)
    actual, predictions = generate_predictions(model, test_set)

    report = classification_report(
        actual,
        predictions,
        labels=list(range(len(class_names))),
        target_names=class_names,
        output_dict=True,
        zero_division=0
    )

    report_text = classification_report(
        actual,
        predictions,
        labels=list(range(len(class_names))),
        target_names=class_names,
        zero_division=0
    )

    metrics = {
        "test_accuracy": float(test_accuracy),
        "test_loss": float(test_loss),
        "macro_precision": float(report["macro avg"]["precision"]),
        "macro_recall": float(report["macro avg"]["recall"]),
        "macro_f1": float(report["macro avg"]["f1-score"]),
        "weighted_f1": float(report["weighted avg"]["f1-score"]),
    }

    (report_dir / "test_metrics.json").write_text(json.dumps(metrics, indent=2))
    (report_dir / "classification_report.txt").write_text(report_text)
    (report_dir / "classification_report.json").write_text(json.dumps(report, indent=2))

    save_confusion_matrix(
        actual, predictions, class_names,
        report_dir / "confusion_matrix.png"
    )

    tuning_path = model_dir / "tuning_results.json"

    if tuning_path.exists():
        shutil.copy2(tuning_path, report_dir / tuning_path.name)

    with mlflow.start_run(run_name="final_test_evaluation"):
        mlflow.log_metrics(metrics)
        mlflow.log_artifacts(str(report_dir), artifact_path="evaluation")

        if tuning_path.exists():
            tuning_results = json.loads(tuning_path.read_text())
            mlflow.set_tag("selected_model", tuning_results["selected_model"])

    print("\nFinal test results:")
    print(json.dumps(metrics, indent=2))
    print("\nClassification report:")
    print(report_text)


if __name__ == "__main__":
    main()