"""Integration tests for the SVHN data loading and preprocessing pipeline."""

from pathlib import Path

import numpy as np

from svhn.data import (
    EXPECTED_IMAGE_SHAPE,
    EXPECTED_LABEL_RANGE,
    EXPECTED_PARTITIONS,
    SVHNDataset,
)
from svhn.preprocessing import SVHNPreprocessor


DATASET_PATH = Path("data/SVHN_single_grey1.h5")


def test_dataset_can_be_inspected() -> None:
    """The approved SVHN dataset should expose all expected partitions."""
    dataset = SVHNDataset(DATASET_PATH)

    information = dataset.inspect()

    assert tuple(information) == EXPECTED_PARTITIONS

    for partition in EXPECTED_PARTITIONS:
        info = information[partition]

        assert info.image_shape[1:] == EXPECTED_IMAGE_SHAPE
        assert info.label_shape[0] == info.image_shape[0]
        assert np.issubdtype(
            info.image_dtype,
            np.floating,
        )
        assert np.issubdtype(
            info.label_dtype,
            np.integer,
        )


def test_dataset_passes_validation() -> None:
    """The approved SVHN dataset should pass structural and value validation."""
    dataset = SVHNDataset(DATASET_PATH)

    dataset.validate()


def test_training_data_pipeline() -> None:
    """Load and preprocess the complete training partition."""
    dataset = SVHNDataset(DATASET_PATH)
    preprocessor = SVHNPreprocessor()

    (
        images,
        labels,
        _,
        _,
        _,
        _,
    ) = dataset.load()

    processed_images = preprocessor.transform_images(images)

    assert processed_images.shape == (
        42000,
        32,
        32,
        1,
    )
    assert labels.shape == (42000,)

    assert processed_images.dtype == np.float32
    assert processed_images.min() >= 0.0
    assert processed_images.max() <= 1.0

    assert labels.min() >= EXPECTED_LABEL_RANGE[0]
    assert labels.max() <= EXPECTED_LABEL_RANGE[1]


def test_all_dataset_partitions_can_be_loaded() -> None:
    """Loading should return every validated SVHN partition."""
    dataset = SVHNDataset(DATASET_PATH)

    (
        x_train,
        y_train,
        x_val,
        y_val,
        x_test,
        y_test,
    ) = dataset.load()

    assert x_train.shape == (42000, 32, 32)
    assert y_train.shape == (42000,)

    assert x_val.shape[1:] == (32, 32)
    assert y_val.shape == (x_val.shape[0],)

    assert x_test.shape[1:] == (32, 32)
    assert y_test.shape == (x_test.shape[0],)

    for images, labels in (
        (x_train, y_train),
        (x_val, y_val),
        (x_test, y_test),
    ):
        assert images.shape[0] == labels.shape[0]
        assert np.issubdtype(
            images.dtype,
            np.floating,
        )
        assert np.issubdtype(
            labels.dtype,
            np.integer,
        )
