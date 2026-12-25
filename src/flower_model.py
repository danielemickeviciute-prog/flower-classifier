import tensorflow as tf
from hydra.utils import to_absolute_path
from omegaconf import DictConfig
from pathlib import Path
from tensorflow import keras
from tensorflow.keras import layers


def load_datasets(cfg: DictConfig):
    """Loaded the prepared training, validation and test datasets."""
    data_dir = Path(to_absolute_path(cfg.data.output_dir))
    image_size = (cfg.data.height, cfg.data.width)

    train_set = keras.utils.image_dataset_from_directory(
        data_dir / "train",
        image_size=image_size,
        batch_size=cfg.data.batch_size,
        shuffle=True,
        seed=cfg.seed
    )

    class_names = train_set.class_names

    validation_set = keras.utils.image_dataset_from_directory(
        data_dir / "validation",
        image_size=image_size,
        batch_size=cfg.data.batch_size,
        class_names=class_names,
        shuffle=False
    )

    test_set = keras.utils.image_dataset_from_directory(
        data_dir / "test",
        image_size=image_size,
        batch_size=cfg.data.batch_size,
        class_names=class_names,
        shuffle=False
    )

    return (
        train_set.prefetch(1),
        validation_set.prefetch(1),
        test_set.prefetch(1),
        class_names
    )


def build_model(cfg: DictConfig, num_classes: int) -> keras.Model:
    """Built a flower classifier using MobileNetV2 transfer learning."""
    input_shape = (cfg.data.height, cfg.data.width, 3)

    backbone = keras.applications.MobileNetV2(
        include_top=False,
        input_shape=input_shape,
        pooling="avg",
        weights=cfg.model.weights
    )

    backbone.trainable = False

    inputs = keras.Input(shape=input_shape)
    x = layers.Rescaling(1 / 127.5, offset=-1)(inputs)
    x = backbone(x, training=False)
    x = layers.Dense(cfg.model.dense_units, activation="relu")(x)
    x = layers.Dropout(cfg.model.dropout)(x)
    outputs = layers.Dense(num_classes, activation="softmax")(x)

    model = keras.Model(inputs, outputs, name="flower_classifier")

    model.compile(
        optimizer=keras.optimizers.Adam(
            learning_rate=cfg.model.learning_rate
        ),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )

    return model


def train_model(model: keras.Model, train_set, validation_set, cfg: DictConfig):
    """Trained the model with early stopping."""
    early_stopping = keras.callbacks.EarlyStopping(
        monitor="val_loss",
        patience=cfg.model.patience,
        restore_best_weights=True
    )

    return model.fit(
        train_set,
        validation_data=validation_set,
        epochs=cfg.model.epochs,
        callbacks=[early_stopping],
        shuffle=False
    )