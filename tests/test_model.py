from pathlib import Path

import numpy as np
import tensorflow as tf
from tensorflow import keras

from src.flower_data import collect_images, save_dataset, split_dataset
from src.flower_model import build_model, load_datasets, train_model


def test_load_datasets(raw_dataset, cfg):
    """Verified that prepared datasets can be loaded."""
    images, labels = collect_images(raw_dataset)
    splits = split_dataset(images, labels, cfg)

    save_dataset(splits, Path(cfg.data.output_dir), cfg)

    train, validation, test, classes = load_datasets(cfg)

    assert classes == ["daisy", "dandelion"]
    assert train.cardinality().numpy() > 0
    assert validation.cardinality().numpy() > 0
    assert test.cardinality().numpy() > 0


def test_build_model(cfg):
    """Verified model input and output dimensions."""
    model = build_model(cfg, 5)

    assert model.input_shape == (None, 32, 32, 3)
    assert model.output_shape == (None, 5)


def test_model_prediction(cfg):
    """Verified that model probabilities sum to one."""
    model = build_model(cfg, 5)

    image = np.zeros((1, 32, 32, 3), dtype=np.float32)
    probabilities = model(image, training=False).numpy()

    assert probabilities.shape == (1, 5)
    assert np.isclose(probabilities.sum(), 1.0)


def test_train_model(cfg):
    """Verified that the training function records accuracy and loss."""
    model = keras.Sequential([
        keras.Input(shape=(4,)),
        keras.layers.Dense(2, activation="softmax"),
    ])

    model.compile(
        optimizer="adam",
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )

    dataset = tf.data.Dataset.from_tensor_slices((
        np.zeros((8, 4), dtype=np.float32),
        np.array([0, 1, 0, 1, 0, 1, 0, 1])
    )).batch(4)

    history = train_model(model, dataset, dataset, cfg)

    assert "accuracy" in history.history
    assert "val_accuracy" in history.history
    assert "loss" in history.history