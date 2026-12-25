from io import BytesIO

import pytest
from omegaconf import OmegaConf
from PIL import Image


@pytest.fixture
def cfg(tmp_path):
    """Provided an isolated configuration for tests."""
    config = OmegaConf.load("conf/config.yaml")

    config.data.output_dir = str(tmp_path / "flowers")
    config.data.height = 32
    config.data.width = 32
    config.data.batch_size = 4
    config.data.copies_per_image = 1

    config.model.weights = None
    config.model.epochs = 1

    config.paths.model_dir = str(tmp_path / "models")
    config.paths.report_dir = str(tmp_path / "reports")

    config.tuning.n_trials = 2
    config.tuning.startup_trials = 1

    return config


@pytest.fixture
def image_bytes():
    """Created a small test image in memory."""
    buffer = BytesIO()
    Image.new("RGB", (32, 32), color="yellow").save(buffer, format="PNG")
    return buffer.getvalue()


@pytest.fixture
def raw_dataset(tmp_path):
    """Created a small synthetic dataset with two classes."""
    dataset = tmp_path / "raw"

    for label, color in [("daisy", "white"), ("dandelion", "yellow")]:
        directory = dataset / label
        directory.mkdir(parents=True)

        for i in range(20):
            Image.new("RGB", (40, 40), color=color).save(directory / f"{i}.jpg")

    return dataset