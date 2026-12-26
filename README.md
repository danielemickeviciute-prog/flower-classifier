# Flower Classifier — MLOps Portfolio

## Overview

This project implements an end-to-end machine learning workflow for flower image classification as part of the Data & AI 6 MLOps portfolio exercise.

It uses MobileNetV2 transfer learning to classify five flower categories: daisies, dandelions, roses, sunflowers and tulips.

The trained model is accessible through a FastAPI web application, packaged using Docker and deployed to Google Cloud Run.

## Links

- [GitHub Repository](https://github.com/danielemickeviciute-prog/flower-classifier)
- [Docker Hub](https://hub.docker.com/r/dynce/flower-classifier)
- [Deployed Application](https://flower-web-629206147359.europe-west1.run.app)
- [Trained Model](https://github.com/danielemickeviciute-prog/flower-classifier/releases/tag/model-v1)
- [GitHub Actions](https://github.com/danielemickeviciute-prog/flower-classifier/actions)

## Technologies

| Technology | Purpose |
|---|---|
| Python 3.12 and uv | Language and dependency management |
| TensorFlow / Keras | Model training and inference |
| MobileNetV2 | Transfer learning |
| Hydra | Configuration management |
| DVC | Dataset versioning |
| MLflow | Experiment tracking |
| Optuna | Hyperparameter optimization |
| FastAPI | Web application and REST API |
| Pytest and Ruff | Testing and static code analysis |
| Docker and Docker Hub | Containerization and distribution |
| GitHub Actions | CI/CD |
| Google Cloud Run | Cloud deployment |

## Dataset Preparation

The original flower dataset is divided into stratified training, validation and test sets using an approximate 70/15/15 split.

The following augmentation techniques are applied exclusively to the training set:

- Horizontal flipping.
- Random rotation.
- Random zoom.
- Random contrast.

Two augmented copies are generated for each original training image.

| Split | Number of images |
|---|---:|
| Training | 7,707 |
| Validation | 550 |
| Test | 551 |
| Total | 8,808 |

Validation and test images are not augmented to prevent data leakage.

The prepared dataset is tracked locally using DVC. Dataset metadata is committed to Git through `data/flowers.dvc`, while the image files are managed outside Git.

## Model Architecture and Optimization

The classifier uses MobileNetV2 pretrained on ImageNet as a frozen feature extraction backbone, followed by a classification head.

Early stopping is used to reduce overfitting.

Optuna performs five hyperparameter optimization trials using validation accuracy as the optimization objective.

| Parameter | Baseline | Optimized |
|---|---:|---:|
| Dense units | 256 | 128 |
| Dropout | 0.30 | 0.3654 |
| Learning rate | 0.001 | 0.00027475 |
| Validation accuracy | 85.82% | 88.91% |

Hyperparameter optimization improved validation accuracy by 3.09 percentage points.

Model selection is performed using the validation dataset. The independent test dataset is reserved for final evaluation.

## Final Model Evaluation

The selected model was evaluated on 551 independent test images.

| Metric | Result |
|---|---:|
| Test accuracy | 87.66% |
| Test loss | 0.3315 |
| Macro precision | 87.43% |
| Macro recall | 87.51% |
| Macro F1-score | 87.42% |
| Weighted F1-score | 87.73% |

### Per-class Performance

| Class | Precision | Recall | F1-score |
|---|---:|---:|---:|
| Daisy | 0.84 | 0.88 | 0.86 |
| Dandelion | 0.97 | 0.90 | 0.93 |
| Roses | 0.84 | 0.84 | 0.84 |
| Sunflowers | 0.89 | 0.88 | 0.88 |
| Tulips | 0.83 | 0.88 | 0.85 |

### Confusion Matrix

![Confusion matrix](reports/confusion_matrix.png)

### Evaluation Reports

- [Test metrics](reports/test_metrics.json)
- [Classification report](reports/classification_report.txt)
- [Classification report JSON](reports/classification_report.json)
- [Hyperparameter tuning results](reports/tuning_results.json)
- [Individual Optuna trials](reports/tuning_trials.csv)

## Configuration and Experiment Tracking

Hydra manages configuration through `conf/config.yaml`, including dataset paths, augmentation parameters, image dimensions, model hyperparameters, training settings and output paths.

MLflow tracks:

- Baseline and Optuna experiments.
- Training and validation metrics.
- Hyperparameters and configuration.
- Trained model artifacts and class labels.
- Accuracy, loss and optimization history plots.
- Final evaluation metrics and reports.

Experiment tracking is performed locally.

## Project Structure

```text
flower-classifier/
├── .dvc/
├── .github/
│   └── workflows/
│       ├── test.yml
│       ├── docker.yml
│       └── deploy.yml
├── conf/
│   └── config.yaml
├── data/
│   └── flowers.dvc
├── reports/
├── src/
│   ├── flower_data.py
│   ├── flower_model.py
│   ├── train.py
│   ├── tune.py
│   ├── evaluate.py
│   ├── predict.py
│   └── flower_web.py
├── static/
│   └── style.css
├── templates/
│   └── index.html
├── tests/
├── .dockerignore
├── .gitignore
├── Dockerfile
├── pyproject.toml
├── uv.lock
└── README.md
```

## Local Installation

Requires Python 3.12, Git and uv.

```bash
git clone https://github.com/danielemickeviciute-prog/flower-classifier.git
cd flower-classifier
uv sync --locked
```

### Run the Web Application

Download `flower_classifier.keras` and `classes.json` from the [model-v1 GitHub Release](https://github.com/danielemickeviciute-prog/flower-classifier/releases/tag/model-v1).

Place both files inside the `models/` directory:

```text
models/
├── flower_classifier.keras
└── classes.json
```

Start the application:

```bash
uv run uvicorn src.flower_web:app --host 0.0.0.0 --port 8000
```

Open `http://localhost:8000`.

The application returns the predicted flower class, model confidence and probabilities for all five classes. It validates uploaded images and enforces a maximum upload size of 5 MB.

### API Endpoints

| Method | Endpoint | Purpose |
|---|---|---|
| GET | `/` | Web application |
| GET | `/health` | Health check |
| GET | `/docs` | Swagger documentation |
| POST | `/predict` | Web prediction |
| POST | `/api/predict` | JSON prediction |

The training dataset and MLflow server are not required for inference.

## Reproducing the Experiments

Retraining is optional because the trained model is already available through GitHub Releases.

### Dataset Preparation

If the dataset is available in the local DVC cache:

```bash
uv run dvc checkout
```

Otherwise, generate the dataset:

```bash
uv run python -m src.flower_data
```

Skip dataset generation if `data/flowers/` already exists.

Check dataset versioning:

```bash
uv run dvc status
```

### MLflow

Start MLflow in a separate terminal:

```bash
uv run mlflow server --host 127.0.0.1 --port 5000
```

Dashboard: `http://127.0.0.1:5000`.

Keep MLflow running during training, tuning and evaluation.

If port 5000 is unavailable, use another port and update `mlflow.tracking_uri` in the Hydra configuration accordingly.

### Training, Tuning and Evaluation

Run the following commands in order, waiting for each to complete successfully:

```bash
uv run python -m src.train paths.model_dir=models/reproduction

uv run python -m src.tune paths.model_dir=models/reproduction

uv run python -m src.evaluate paths.model_dir=models/reproduction paths.report_dir=models/reproduction/reports
```

A separate output directory protects the original trained model and evaluation reports from being overwritten.

Use a new output directory for each independent reproduction experiment. Results may vary across environments.

## Testing and Code Quality

The test suite covers dataset preparation, model training, hyperparameter optimization, evaluation, image prediction and FastAPI endpoints.

Run the tests:

```bash
uv run pytest -v
```

Run the tests with coverage:

```bash
uv run pytest --cov=src --cov-report=term-missing --cov-fail-under=75
```

Run static code analysis:

```bash
uv run ruff check src tests
```

### Test Results

| Metric | Result |
|---|---:|
| Tests passed | 25 |
| Code coverage | 98.69% |
| Required coverage | 75% |

## Docker

The published Docker image includes the application, trained model and required dependencies. No retraining is required.

Pull and run the image:

```bash
docker pull --platform linux/amd64 dynce/flower-classifier:latest

docker run --rm --platform linux/amd64 -p 8000:8000 dynce/flower-classifier:latest
```

Open `http://localhost:8000`.

Alternatively, after downloading the trained model files, build the image locally:

```bash
docker build -t flower-classifier:local .
docker run --rm -p 8000:8000 flower-classifier:local
```

## CI/CD

GitHub Actions provides three workflows:

| Workflow | Purpose |
|---|---|
| `test.yml` | Ruff, Pytest and minimum coverage verification |
| `docker.yml` | Build, test and publish the Docker image |
| `deploy.yml` | Deploy the published image to Google Cloud Run |

The Docker publishing workflow runs after successful code quality checks and tests on the main branch, excluding pull request runs.

The cloud deployment workflow is manually triggered.

```mermaid
flowchart TD
    A[Push to main] --> B[Static Code Analysis]
    B --> C[Tests and Coverage]
    C --> D[Download Model Artifacts]
    D --> E[Build and Test Docker Image]
    E --> F[Publish to Docker Hub]
    F --> G[Manual Cloud Deployment]
    G --> H[Google Cloud Run]
```

Authentication credentials are stored in GitHub Actions secrets and are not committed to the repository.

## Cloud Deployment

The application is deployed to Google Cloud Run using the published Docker image.

| Setting | Value |
|---|---|
| Service | flower-web |
| Region | europe-west1 |
| Memory | 4 GiB |
| CPU | 2 |
| Container port | 8000 |
| Minimum instances | 0 |
| Maximum instances | 2 |

The service can scale down to zero instances when unused.

**Public application:** [Flower Classifier](https://flower-web-629206147359.europe-west1.run.app)

## Conclusion

The project demonstrates the complete MLOps lifecycle, from dataset preparation and model optimization to automated testing, containerization and cloud deployment.

The optimized model achieved 87.66% accuracy on the independent test dataset, while automated test coverage reached 98.69%, exceeding the required threshold of 75%.