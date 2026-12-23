import shutil
import tarfile
import tempfile
from pathlib import Path
from urllib.request import urlretrieve

import hydra
import tensorflow as tf
from hydra.utils import to_absolute_path
from omegaconf import DictConfig
from sklearn.model_selection import train_test_split
from tensorflow import keras
from tensorflow.keras import layers


def download_flowers_data(url: str, download_dir: Path) -> Path:
    """Downloaded and extracted the original flower dataset."""
    archive = download_dir / "flower_photos.tgz"
    urlretrieve(url, archive)

    with tarfile.open(archive, "r:gz") as file:
        file.extractall(download_dir, filter="data")

    return download_dir / "flower_photos"


def collect_images(dataset_dir: Path) -> tuple[list[Path], list[str]]:
    """Collected image paths and their corresponding class labels."""
    images = []
    labels = []

    for class_dir in sorted(dataset_dir.iterdir()):
        if not class_dir.is_dir():
            continue

        for image_path in sorted(class_dir.iterdir()):
            if image_path.suffix.lower() in {".jpg", ".jpeg", ".png"}:
                images.append(image_path)
                labels.append(class_dir.name)

    return images, labels


def split_dataset(images: list[Path], labels: list[str], cfg: DictConfig) -> dict:
    """Split original images into training, validation and test sets."""
    holdout_size = cfg.data.validation_size + cfg.data.test_size

    train_images, holdout_images, train_labels, holdout_labels = train_test_split(
        images, labels, test_size=holdout_size, random_state=cfg.seed, stratify=labels
    )

    test_ratio = cfg.data.test_size / holdout_size

    val_images, test_images, val_labels, test_labels = train_test_split(
        holdout_images, holdout_labels, test_size=test_ratio,
        random_state=cfg.seed, stratify=holdout_labels
    )

    return {
        "train": (train_images, train_labels),
        "validation": (val_images, val_labels),
        "test": (test_images, test_labels),
    }


def build_augmentation(cfg: DictConfig) -> keras.Sequential:
    """Created the image augmentation pipeline."""
    return keras.Sequential([
        layers.RandomFlip(cfg.augmentation.flip),
        layers.RandomRotation(cfg.augmentation.rotation),
        layers.RandomZoom(cfg.augmentation.zoom),
        layers.RandomContrast(cfg.augmentation.contrast),
    ], name="data_augmentation")


def save_dataset(splits: dict, output_dir: Path, cfg: DictConfig) -> None:
    """Saved original images and augment only the training dataset."""
    augmentation = build_augmentation(cfg)
    image_size = (cfg.data.height, cfg.data.width)

    for split_name, (images, labels) in splits.items():
        for image_path, label in zip(images, labels):
            class_dir = output_dir / split_name / label
            class_dir.mkdir(parents=True, exist_ok=True)

            shutil.copy2(image_path, class_dir / image_path.name)

            if split_name != "train":
                continue

            image = keras.utils.load_img(image_path, target_size=image_size)
            image_array = keras.utils.img_to_array(image)
            batch = tf.expand_dims(image_array, axis=0)

            for i in range(cfg.data.copies_per_image):
                augmented = augmentation(batch, training=True)[0]
                augmented = tf.clip_by_value(augmented, 0, 255)
                filename = f"{image_path.stem}_aug{i}.jpg"

                keras.utils.save_img(class_dir / filename, augmented.numpy(), scale=False)


@hydra.main(version_base=None, config_path="../conf", config_name="config")
def main(cfg: DictConfig) -> None:
    """Downloaded, split and augment the flower dataset."""
    keras.utils.set_random_seed(cfg.seed)
    output_dir = Path(to_absolute_path(cfg.data.output_dir))

    if output_dir.exists():
        raise FileExistsError(f"Dataset already exists: {output_dir}")

    with tempfile.TemporaryDirectory() as temp_dir:
        dataset_dir = download_flowers_data(cfg.data.url, Path(temp_dir))
        images, labels = collect_images(dataset_dir)
        splits = split_dataset(images, labels, cfg)
        save_dataset(splits, output_dir, cfg)

    print("\nDataset preparation completed!")

    for split_name in splits:
        count = sum(1 for path in (output_dir / split_name).rglob("*") if path.is_file())
        print(f"{split_name}: {count} images")


if __name__ == "__main__":
    main()