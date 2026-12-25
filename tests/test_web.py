from unittest.mock import Mock

import pytest
from fastapi.testclient import TestClient

from src.flower_web import create_app
from src.predict import Prediction


@pytest.fixture
def classifier():
    """Provided a classifier without loading a real model."""
    classifier = Mock()

    classifier.predict.return_value = Prediction(
        label="dandelion",
        confidence=0.9,
        probabilities={"daisy": 0.1, "dandelion": 0.9}
    )

    return classifier


@pytest.fixture
def client(classifier):
    """Provided a test client with an isolated classifier."""
    with TestClient(create_app(classifier)) as client:
        yield client


def test_home(client):
    """Verified that the upload page is available."""
    response = client.get("/")

    assert response.status_code == 200
    assert "Flower Classifier" in response.text


def test_health(client):
    """Verified the health endpoint."""
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_api_prediction(client, image_bytes):
    """Verified JSON classification results."""
    response = client.post(
        "/api/predict",
        files={"file": ("flower.png", image_bytes, "image/png")}
    )

    assert response.status_code == 200
    assert response.json()["label"] == "dandelion"
    assert response.json()["confidence"] == pytest.approx(0.9)


def test_web_prediction(client, image_bytes):
    """Verified classification results on the HTML page."""
    response = client.post(
        "/predict",
        files={"file": ("flower.png", image_bytes, "image/png")}
    )

    assert response.status_code == 200
    assert "Dandelion" in response.text


def test_invalid_image(client, classifier):
    """Verified invalid image handling."""
    classifier.predict.side_effect = ValueError("Invalid image")

    response = client.post(
        "/api/predict",
        files={"file": ("invalid.png", b"invalid", "image/png")}
    )

    assert response.status_code == 400


def test_invalid_web_upload(client, classifier):
    """Verified that upload errors appear on the website."""
    classifier.predict.side_effect = ValueError("Invalid image")

    response = client.post(
        "/predict",
        files={"file": ("invalid.png", b"invalid", "image/png")}
    )

    assert response.status_code == 400
    assert "Invalid or oversized image" in response.text


def test_empty_file(client):
    """Verified that empty uploads are rejected."""
    response = client.post(
        "/api/predict",
        files={"file": ("empty.png", b"", "image/png")}
    )

    assert response.status_code == 400


def test_large_file(client):
    """Verified that oversized uploads are rejected."""
    response = client.post(
        "/api/predict",
        files={"file": ("large.png", b"x" * 5242881, "image/png")}
    )

    assert response.status_code == 413


def test_missing_file(client):
    """Verified that a file is required."""
    response = client.post("/api/predict")

    assert response.status_code == 422