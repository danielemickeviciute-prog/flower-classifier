import json
from collections.abc import Mapping
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path

import numpy as np
from PIL import Image
from tensorflow import keras


@dataclass
class Prediction:
    """Represent a flower classification result."""

    label: str
    confidence: float
    probabilities: Mapping[str, float]


class FlowerClassifier:
    """Loaded a trained model and classify flower photographs."""

    def __init__(self, model_path: Path, labels_path: Path, max_image_pixels: int):
        """Loaded the model and its class labels."""
        self.model = keras.models.load_model(model_path, compile=False)
        self.class_names: list[str] = json.loads(labels_path.read_text())
        self.height = self.model.input_shape[1]
        self.width = self.model.input_shape[2]
        self.max_image_pixels = max_image_pixels

    def preprocess_image(self, image_bytes: bytes) -> np.ndarray:
        """Decoded and resize an uploaded image."""
        with Image.open(BytesIO(image_bytes)) as image:
            if image.width * image.height > self.max_image_pixels:
                raise ValueError("Image dimensions are too large.")

            image = image.convert("RGB")
            image = image.resize((self.width, self.height), Image.Resampling.BILINEAR)

            return np.expand_dims(np.asarray(image, dtype=np.float32), axis=0)

    def predict(self, image_bytes: bytes) -> Prediction:
        """Predicted the flower class and its confidence."""
        image = self.preprocess_image(image_bytes)
        probabilities = self.model.predict(image, verbose=0)[0]
        index = int(np.argmax(probabilities))

        return Prediction(
            label=self.class_names[index],
            confidence=float(probabilities[index]),
            probabilities={
                label: float(probability)
                for label, probability in zip(self.class_names, probabilities)
            }
        )