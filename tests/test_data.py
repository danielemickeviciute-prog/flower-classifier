import shutil
import tarfile
from pathlib import Path

import pytest

from src import flower_data


def test_download_dataset(tmp_path, monkeypatch):
    """Verified dataset extraction without an internet connection."""
    source = tmp_path / "flower_photos"
    source.mkdir()

    archive = tmp_path / "source.tgz"

    with tarfile.open(archive, "w:gz") as file:
        file.add(source, arcname="flower_photos")

    destination = tmp_path / "download"
    destination.mkdir()

    monkeypatch.setattr(
        flower_data,
        "urlretrieve",
        lambda url, path: shutil.copy2(archive, path)
    )

    result = flower_data.download_flowers_data("test-url", destination)

    assert result.is_dir()


def test_collect_images(raw_dataset):
    """Verified that images and labels are collected."""
    images, labels = flower_data.collect_images(raw_dataset)

    assert len(images) == 40
    assert len(labels) == 40
    assert set(labels) == {"daisy", "dandelion"}


def test_split_dataset(raw_dataset, cfg):
    """Verified that the dataset splits do not overlap."""
    images, labels = flower_data.collect_images(raw_dataset)
    splits = flower_data.split_dataset(images, labels, cfg)

    train = set(splits["train"][0])
    validation = set(splits["validation"][0])
    test = set(splits["test"][0])

    assert len(train) == 28
    assert len(validation) == 6
    assert len(test) == 6

    assert train.isdisjoint(validation)
    assert train.isdisjoint(test)
    assert validation.isdisjoint(test)


def test_dataset_preparation(raw_dataset, cfg, monkeypatch):
    """Verified that augmentation is applied only to training images."""
    monkeypatch.setattr(
        flower_data,
        "download_flowers_data",
        lambda url, directory: raw_dataset
    )

    flower_data.main.__wrapped__(cfg)

    output = Path(cfg.data.output_dir)

    assert len(list((output / "train").rglob("*.jpg"))) == 56
    assert len(list((output / "validation").rglob("*.jpg"))) == 6
    assert len(list((output / "test").rglob("*.jpg"))) == 6

    assert not list((output / "validation").rglob("*_aug*.jpg"))
    assert not list((output / "test").rglob("*_aug*.jpg"))

    with pytest.raises(FileExistsError):
        flower_data.main.__wrapped__(cfg)