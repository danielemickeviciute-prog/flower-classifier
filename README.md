# Flower Classifier — MLOps Portfolio

## Overview

This project implements an end-to-end machine learning workflow for flower image classification as part of the Data & AI 6 MLOps portfolio exercise.

The application uses a MobileNetV2 transfer learning model and provides a FastAPI web interface where users can upload flower photographs and receive predictions with confidence scores.

The project includes dataset versioning, configurable model training, experiment tracking, hyperparameter optimization, automated testing, containerization and cloud deployment.

## Supported Flower Classes

- Daisy
- Dandelion
- Roses
- Sunflowers
- Tulips

## Links

- [GitHub Repository](https://github.com/danielemickeviciute-prog/flower-classifier)
- [Docker Hub](https://hub.docker.com/r/dynce/flower-classifier)
- [Deployed Application](https://flower-web-629206147359.europe-west1.run.app)
- [Trained Model](https://github.com/danielemickeviciute-prog/flower-classifier/releases/tag/model-v1)
- [GitHub Actions](https://github.com/danielemickeviciute-prog/flower-classifier/actions)

## Technologies

| Technology | Purpose |
|---|---|
| Python 3.12 | Programming language |
| TensorFlow / Keras | Model training and inference |
| MobileNetV2 | Transfer learning |
| Hydra | Configuration management |
| MLflow | Experiment tracking |
| Optuna | Hyperparameter optimization |
| DVC | Dataset versioning |
| FastAPI | Web application and REST API |
| Pytest | Automated testing |
| Ruff | Static code analysis |
| uv | Dependency management |
| Docker | Containerization |
| Docker Hub | Container registry |
| GitHub Actions | CI/CD |
| Google Cloud Run | Cloud deployment |

## Dataset Preparation

The original flower image dataset contains five flower categories.

The dataset preparation pipeline includes:

- Downloading and extracting the original dataset.
- Collecting images and their class labels.
- Creating training, validation and test splits.
- Applying data augmentation to training images.
- Versioning the prepared dataset using DVC.

The prepared dataset contains:

| Split | Number of images |
|---|---:|
| Training | 7,707 |
| Validation | 550 |
| Test | 551 |
| Total | 8,808 |

The validation and test sets are kept separate from augmented training data to support reliable evaluation.

## Configuration Management

Hydra is used to manage configuration through `conf/config.yaml`.

Configuration includes dataset paths, image dimensions, training parameters and model hyperparameters.

This allows experiments to be performed without hardcoding configuration values into the training code.

## Model Architecture

The classifier uses MobileNetV2 pretrained on ImageNet as its feature extraction backbone.

A classification head is added for predicting the five flower categories.

Transfer learning reduces the amount of training required compared with training a convolutional neural network from scratch.

## Experiment Tracking

MLflow records training experiments, hyperparameters, training metrics and validation metrics.

The baseline and hyperparameter optimization experiments are tracked separately, allowing their results to be compared.

Final evaluation results are also logged to MLflow.

Evaluation reports are available in the `reports/`directory.

## Hyperparameter Optimization

Optuna is used to optimize the model hyperparameters based on validation accuracy.

| Parameter | Baseline | Selected model |
|---|---:|---:|
| Dense units | 256 | 128 |
| Dropout | 0.30 | 0.3654 |
| Learning rate | 0.001 | 0.00027475 |
| Validation accuracy | 85.82% | 88.91% |

The selected model improved validation accuracy by 3.09 percentage points compared with the baseline.

## Final Model Evaluation

The selected model was evaluated on a separate test set of 551 images.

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

### Evaluation Artifacts

- [Test metrics](reports/test_metrics.json)
- [Classification report](reports/classification_report.txt)
- [Classification report JSON](reports/classification_report.json)
- [Hyperparameter tuning results](reports/tuning_results.json)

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
├── Dockerfile
├── .dockerignore
├── pyproject.toml
├── uv.lock
└── README.md
```

## Local Installation

Clone the repository:

```bash
git clone https://github.com/danielemickeviciute-prog/flower-classifier.git
cd flower-classifier
```

Install the project dependencies:

```bash
uv sync --locked
```

### Download the Trained Model

Download `flower_classifier.keras` and `classes.json` from the `model-v1` GitHub Release.

Place both files inside a local `models/` directory.

```text
models/
├── flower_classifier.keras
└── classes.json
```

The trained model is distributed separately from the source code so the application can be deployed without retraining.

### Dataset Versioning

The prepared dataset is tracked locally using DVC. The dataset metadata is committed to Git, while the image files are managed outside Git.

Check the dataset status:

```bash
uv run dvc status
```

### Experiment Tracking

Start the local MLflow tracking server:

```bash
uv run mlflow server --host 127.0.0.1 --port 5000
```

Open:

```text
http://127.0.0.1:5000
```

### Model Training and Evaluation

With the dataset prepared and MLflow running, execute the training, tuning and evaluation modules:

```bash
uv run python -m src.train
uv run python -m src.tune
uv run python -m src.evaluate
```

## Running the Web Application

```bash
uv run uvicorn src.flower_web:app --host 0.0.0.0 --port 8000
```

Open:

```text
http://localhost:8000
```

Upload a flower photograph to receive a predicted class, confidence score and probabilities for all five classes.

### API Endpoints

| Method | Endpoint | Purpose |
|---|---|---|
| GET | `/` | Web application |
| GET | `/health` | Application health check |
| GET | `/docs` | Interactive API documentation |
| POST | `/predict` | Web-based prediction |
| POST | `/api/predict` | JSON prediction response |

The application validates uploaded images and enforces a maximum upload size of 5 MB.

## Automated Testing

The test suite covers dataset preparation, model construction, training, tuning, evaluation, prediction and web application functionality.

Run the tests:

```bash
uv run pytest -v
```

Run the tests with coverage:

```bash
uv run pytest --cov=src --cov-report=term-missing --cov-fail-under=75
```

Final local test results:

- 25 tests passed.
- Total code coverage: 98.69%.
- Required coverage threshold: 75%.

## Static Code Analysis

Ruff is used to check Python code quality.

```bash
uv run ruff check src tests
```

## Docker

The application is packaged as a Docker container.

The published image is available at:

```text
dynce/flower-classifier:latest
```

Pull and run the published image:

```bash
docker pull --platform linux/amd64 dynce/flower-classifier:latest

docker run --rm --platform linux/amd64 -p 8000:8000 dynce/flower-classifier:latest
```

Open `http://localhost:8000`.

## CI/CD

Three GitHub Actions workflows automate testing, container publishing and cloud deployment.

### Code Quality and Tests

Triggered by pushes and pull requests to `main`.

- Configure the Python environment.
- Install project dependencies.
- Run Ruff.
- Execute pytest.
- Enforce a minimum test coverage of 75%.

### Build and Publish Docker Image

Triggered after successful CI execution for changes
on the main branch.

- Download the trained model from GitHub Releases.
- Build the Docker image.
- Start the container.
- Verify the health endpoint.
- Authenticate with Docker Hub.
- Publish the Docker image.

### Deploy to Cloud Run

Triggered manually through GitHub Actions.

- Authenticate with Google Cloud.
- Deploy the published Docker image.
- Verify the deployed health endpoint.

Authentication credentials are stored in GitHub Actions secrets and are not committed to the repository.

## Cloud Deployment

The application is deployed to Google Cloud Run.

| Setting | Value |
|---|---|
| Service | flower-web |
| Region | europe-west1 |
| Memory | 4 GiB |
| CPU | 2 |
| Container port | 8000 |
| Minimum instances | 0 |
| Maximum instances | 2 |
| Public access | Enabled |

The service can scale down when unused to reduce unnecessary resource consumption.

## Conclusion

The project demonstrates the complete machine learning lifecycle, starting with dataset preparation and ending with a publicly accessible cloud application.

Hyperparameter optimization improved the baseline validation accuracy from 85.82% to 88.91%, while the selected model achieved 87.66% accuracy on the independent test set.

The use of automated testing, configuration management, experiment tracking, data versioning and CI/CD supports a reproducible and maintainable MLOps workflow.
