import json
import shutil
from pathlib import Path

import hydra
import matplotlib.pyplot as plt
import mlflow
import optuna
from hydra.utils import to_absolute_path
from omegaconf import DictConfig, OmegaConf
from tensorflow import keras

from src.flower_model import load_datasets
from src.train import configure_mlflow, run_training


def create_trial_config(cfg: DictConfig, trial: optuna.Trial) -> DictConfig:
    """Created a model configuration for an Optuna trial."""
    trial_cfg = OmegaConf.create(OmegaConf.to_container(cfg, resolve=True))

    trial_cfg.model.dense_units = trial.suggest_categorical(
        "dense_units", list(cfg.tuning.dense_units)
    )

    trial_cfg.model.dropout = trial.suggest_float(
        "dropout", cfg.tuning.dropout_min, cfg.tuning.dropout_max
    )

    trial_cfg.model.learning_rate = trial.suggest_float(
        "learning_rate",
        cfg.tuning.learning_rate_min,
        cfg.tuning.learning_rate_max,
        log=True
    )

    trial_cfg.model.epochs = cfg.tuning.epochs

    return trial_cfg


def preserve_baseline(output_dir: Path, cfg: DictConfig) -> Path:
    """Preserved the original baseline model before tuning."""
    baseline_dir = output_dir / "baseline"
    baseline_dir.mkdir(parents=True, exist_ok=True)

    for filename in [cfg.paths.model_name, cfg.paths.labels_name]:
        destination = baseline_dir / filename

        if not destination.exists():
            shutil.copy2(output_dir / filename, destination)

    return baseline_dir


def log_study_plot(study: optuna.Study) -> None:
    """Logged the hyperparameter optimization history."""
    trials = [trial for trial in study.trials if trial.value is not None]

    fig, ax = plt.subplots()
    ax.plot(
        [trial.number for trial in trials],
        [trial.value for trial in trials],
        marker="o"
    )
    ax.set_xlabel("Trial")
    ax.set_ylabel("Validation accuracy")
    ax.set_title("Optuna optimization history")
    fig.tight_layout()

    mlflow.log_figure(fig, "plots/optimization_history.png")
    plt.close(fig)


@hydra.main(version_base=None, config_path="../conf", config_name="config")
def main(cfg: DictConfig) -> None:
    """Run hyperparameter optimization and select the best model."""
    configure_mlflow(cfg)
    keras.utils.set_random_seed(cfg.seed)

    train_set, validation_set, _, class_names = load_datasets(cfg)

    output_dir = Path(to_absolute_path(cfg.paths.model_dir))
    trials_dir = output_dir / "trials"
    baseline_dir = preserve_baseline(output_dir, cfg)

    baseline_model = keras.models.load_model(baseline_dir / cfg.paths.model_name)
    _, baseline_accuracy = baseline_model.evaluate(validation_set, verbose=0)
    del baseline_model

    def objective(trial: optuna.Trial) -> float:
        """Trained a trial and return its validation accuracy."""
        trial_cfg = create_trial_config(cfg, trial)
        trial_dir = trials_dir / f"trial_{trial.number}"

        return run_training(
            trial_cfg, train_set, validation_set, class_names,
            f"optuna_trial_{trial.number}", trial_dir
        )

    sampler = optuna.samplers.TPESampler(
        seed=cfg.seed,
        n_startup_trials=cfg.tuning.startup_trials
    )

    study = optuna.create_study(direction="maximize", sampler=sampler)
    study.optimize(objective, n_trials=cfg.tuning.n_trials)

    if study.best_value > baseline_accuracy:
        selected_dir = trials_dir / f"trial_{study.best_trial.number}"
        selected_name = f"optuna_trial_{study.best_trial.number}"
        selected_accuracy = study.best_value
        selected_params = study.best_params
    else:
        selected_dir = baseline_dir
        selected_name = "baseline"
        selected_accuracy = float(baseline_accuracy)
        selected_params = OmegaConf.to_container(cfg.model, resolve=True)

    for filename in [cfg.paths.model_name, cfg.paths.labels_name]:
        shutil.copy2(selected_dir / filename, output_dir / filename)

    results = {
        "baseline_accuracy": float(baseline_accuracy),
        "best_trial_accuracy": study.best_value,
        "best_trial_parameters": study.best_params,
        "selected_model": selected_name,
        "selected_accuracy": selected_accuracy,
        "selected_parameters": selected_params,
    }

    results_path = output_dir / "tuning_results.json"
    results_path.write_text(json.dumps(results, indent=2))

    trials_path = output_dir / "tuning_trials.csv"
    study.trials_dataframe().to_csv(trials_path, index=False)

    with mlflow.start_run(run_name="optuna_summary"):
        mlflow.log_metrics({
            "baseline_accuracy": float(baseline_accuracy),
            "best_trial_accuracy": study.best_value,
            "selected_accuracy": selected_accuracy,
        })

        mlflow.log_params(study.best_params)
        mlflow.set_tag("selected_model", selected_name)

        mlflow.log_artifact(str(results_path))
        mlflow.log_artifact(str(trials_path))
        log_study_plot(study)

    print("\nHyperparameter tuning completed!")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()