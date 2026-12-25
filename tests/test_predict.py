import json
from unittest.mock import Mock

import numpy as np
import pytest

from src import predict


@pytest.fixture
def classifier(tmp_path, monkeypatch):
    """Created a classifier with a mocked TensorFlow model."""
    labels_path = tmp_path / "classes.json"
    labels_path.write_text(json.dumps(["daisy", "dandelion"]))

    model = Mock()
    model.input_shape = (None, 32, 32, 3)
    model.predict.return_value = np.array([[0.1, 0.9]])

    monkeypatch.setattr(predict.keras.models, "load_model", lambda *args, **kwargs: model)

    return predict.FlowerClassifier(
        tmp_path / "model.keras",
        labels_path,
        max_image_pixels=20000000
    )


def test_preprocess_image(classifier, image_bytes):
    """Verified image shape and pixel data type."""
    image = classifier.preprocess_image(image_bytes)

    assert image.shape == (1, 32, 32, 3)
    assert image.dtype == np.float32


def test_prediction(classifier, image_bytes):
    """Verified label, confidence and class probabilities."""
    result = classifier.predict(image_bytes)

    assert result.label == "dandelion"
    assert result.confidence == pytest.approx(0.9)
    assert sum(result.probabilities.values()) == pytest.approx(1.0)


def test_invalid_image(classifier):
    """Verified that corrupted images are rejected."""
    with pytest.raises(OSError):
        classifier.predict(b"invalid image")


def test_oversized_image(classifier, image_bytes):
    """Verified that excessively large image dimensions are rejected."""
    classifier.max_image_pixels = 10

    with pytest.raises(ValueError):
        classifier.preprocess_image(image_bytes)