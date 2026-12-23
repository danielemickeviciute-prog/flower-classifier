import json
from pathlib import Path

import hydra
import matplotlib.pyplot as plt
import mlflow
from hydra.utils import to_absolute_path
from omegaconf import DictConfig, OmegaConf
from tensorflow import keras

from src.flower_model import build_model, load_datasets, train_model


def configure_mlflow(cfg: DictConfig) -> None:
    """Connected to MLflow and select the experiment."""
    mlflow.set_tracking_uri(cfg.mlflow.tracking_uri)
    mlflow.set_experiment(cfg.mlflow.experiment_name)


def log_training_history(history) -> None:
    """Logged training and validation metrics for every epoch."""
    for epoch in range(len(history.history["loss"])):
        metrics = {
            name: float(values[epoch])
            for name, values in history.history.items()
        }

        mlflow.log_metrics(metrics, step=epoch + 1)


def log_training_plots(history) -> None:
    """Generated and log accuracy and loss plots."""
    for metric in ["accuracy", "loss"]:
        fig, ax = plt.subplots()

        ax.plot(history.history[metric], label="Training")
        ax.plot(history.history[f"val_{metric}"], label="Validation")
        ax.set_title(f"Model {metric}")
        ax.set_xlabel("Epoch")
        ax.set_ylabel(metric.capitalize())
        ax.legend()
        fig.tight_layout()

        mlflow.log_figure(fig, f"plots/{metric}.png")
        plt.close(fig)


def run_training(cfg: DictConfig, train_set, validation_set, class_names: list,
                 run_name: str, output_dir: Path) -> float:
    """Trained, evaluate and record a model experiment."""
    keras.backend.clear_session()
    keras.utils.set_random_seed(cfg.seed)
    output_dir.mkdir(parents=True, exist_ok=True)

    with mlflow.start_run(run_name=run_name):
        mlflow.log_params(OmegaConf.to_container(cfg.model, resolve=True))
        mlflow.log_params({
            "batch_size": cfg.data.batch_size,
            "image_height": cfg.data.height,
            "image_width": cfg.data.width,
            "seed": cfg.seed,
        })

        mlflow.log_text(OmegaConf.to_yaml(cfg), "config.yaml")

        model = build_model(cfg, len(class_names))
        history = train_model(model, train_set, validation_set, cfg)

        log_training_history(history)
        log_training_plots(history)

        val_loss, val_accuracy = model.evaluate(validation_set, verbose=0)

        mlflow.log_metrics({
            "selected_val_loss": float(val_loss),
            "selected_val_accuracy": float(val_accuracy),
        })

        model_path = output_dir / cfg.paths.model_name
        labels_path = output_dir / cfg.paths.labels_name

        model.save(model_path)
        labels_path.write_text(json.dumps(class_names, indent=2))

        mlflow.log_artifact(str(model_path), artifact_path="model")
        mlflow.log_artifact(str(labels_path), artifact_path="model")

        print(f"Validation accuracy: {val_accuracy:.4f}")
        print(f"Model saved to: {model_path}")

        return float(val_accuracy)


@hydra.main(version_base=None, config_path="../conf", config_name="config")
def main(cfg: DictConfig) -> None:
    """Executed the baseline training experiment."""
    configure_mlflow(cfg)
    keras.utils.set_random_seed(cfg.seed)

    train_set, validation_set, _, class_names = load_datasets(cfg)
    output_dir = Path(to_absolute_path(cfg.paths.model_dir))

    run_training(cfg, train_set, validation_set, class_names, "baseline", output_dir)


if __name__ == "__main__":
    main()