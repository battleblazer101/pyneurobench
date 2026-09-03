"""Unit tests for the SVHN data-loading module."""

from pathlib import Path

import h5py
import numpy as np
import pytest

from svhn.data import (
    EXPECTED_IMAGE_SHAPE,
    EXPECTED_LABEL_RANGE,
    EXPECTED_PARTITIONS,
    SVHNDataset,
)
from svhn.exceptions import (
    DatasetNotFoundError,
    DatasetStructureError,
    DatasetValidationError,
)


DATASET_PATH = Path("data/SVHN_single_grey1.h5")


@pytest.fixture
def dataset() -> SVHNDataset:
    """Return an SVHN dataset loader for the approved dataset."""
    return SVHNDataset(DATASET_PATH)


def create_valid_dataset(
    path: Path,
    *,
    samples: int = 10,
    image_dtype: np.dtype = np.dtype(np.float32),
    label_dtype: np.dtype = np.dtype(np.uint8),
) -> None:
    """Create a small structurally valid SVHN-style HDF5 dataset."""
    with h5py.File(path, "w") as hdf:
        for partition in EXPECTED_PARTITIONS:
            hdf.create_dataset(
                f"X_{partition}",
                data=np.zeros(
                    (samples, *EXPECTED_IMAGE_SHAPE),
                    dtype=image_dtype,
                ),
            )
            hdf.create_dataset(
                f"y_{partition}",
                data=np.zeros(
                    samples,
                    dtype=label_dtype,
                ),
            )


def test_dataset_file_exists(
    dataset: SVHNDataset,
) -> None:
    """The approved SVHN dataset must exist."""
    assert dataset.file_path.is_file()


def test_dataset_structure(
    dataset: SVHNDataset,
) -> None:
    """Inspection should return all expected partitions."""
    information = dataset.inspect()

    assert set(information) == set(EXPECTED_PARTITIONS)


def test_dataset_inspection_returns_partition_metadata(
    dataset: SVHNDataset,
) -> None:
    """Inspection should expose shapes and dtypes for every partition."""
    information = dataset.inspect()

    for partition in EXPECTED_PARTITIONS:
        partition_info = information[partition]

        assert partition_info.image_shape[1:] == EXPECTED_IMAGE_SHAPE
        assert partition_info.label_shape == (
            partition_info.image_shape[0],
        )
        assert np.issubdtype(
            partition_info.image_dtype,
            np.floating,
        )
        assert np.issubdtype(
            partition_info.label_dtype,
            np.integer,
        )


def test_training_dataset_shape(
    dataset: SVHNDataset,
) -> None:
    """The training partition must contain the expected images and labels."""
    information = dataset.inspect()

    assert information["train"].image_shape == (42000, 32, 32)
    assert information["train"].label_shape == (42000,)


def test_validation_dataset_shape(
    dataset: SVHNDataset,
) -> None:
    """The validation partition must contain the expected images and labels."""
    information = dataset.inspect()

    assert information["val"].image_shape == (60000, 32, 32)
    assert information["val"].label_shape == (60000,)


def test_test_dataset_shape(
    dataset: SVHNDataset,
) -> None:
    """The test partition must contain the expected images and labels."""
    information = dataset.inspect()

    assert information["test"].image_shape == (18000, 32, 32)
    assert information["test"].label_shape == (18000,)


def test_dataset_full_validation(
    dataset: SVHNDataset,
) -> None:
    """The approved dataset must pass complete validation."""
    dataset.validate()


def test_missing_dataset_raises_error(
    tmp_path: Path,
) -> None:
    """A missing dataset file must raise DatasetNotFoundError."""
    missing_file = tmp_path / "missing.h5"

    with pytest.raises(DatasetNotFoundError):
        SVHNDataset(missing_file)


def test_dataset_path_must_be_regular_file(
    tmp_path: Path,
) -> None:
    """A directory must not be accepted as a dataset file."""
    dataset_directory = tmp_path / "dataset"
    dataset_directory.mkdir()

    with pytest.raises(DatasetNotFoundError):
        SVHNDataset(dataset_directory)


def test_missing_hdf5_dataset_raises_structure_error(
    tmp_path: Path,
) -> None:
    """Missing required HDF5 datasets must raise DatasetStructureError."""
    dataset_path = tmp_path / "invalid.h5"

    with h5py.File(dataset_path, "w") as hdf:
        hdf.create_dataset(
            "X_train",
            data=np.zeros(
                (10, 32, 32),
                dtype=np.float32,
            ),
        )

    dataset = SVHNDataset(dataset_path)

    with pytest.raises(DatasetStructureError):
        dataset.inspect()


def test_invalid_image_rank_raises_structure_error(
    tmp_path: Path,
) -> None:
    """Images without three dimensions must be rejected."""
    dataset_path = tmp_path / "invalid_image_rank.h5"
    create_valid_dataset(dataset_path)

    with h5py.File(dataset_path, "r+") as hdf:
        del hdf["X_train"]
        hdf.create_dataset(
            "X_train",
            data=np.zeros(
                (10, 32),
                dtype=np.float32,
            ),
        )

    dataset = SVHNDataset(dataset_path)

    with pytest.raises(DatasetStructureError):
        dataset.inspect()


def test_invalid_image_shape_raises_structure_error(
    tmp_path: Path,
) -> None:
    """Images with dimensions other than 32x32 must be rejected."""
    dataset_path = tmp_path / "invalid_shape.h5"
    create_valid_dataset(dataset_path)

    with h5py.File(dataset_path, "r+") as hdf:
        del hdf["X_train"]
        hdf.create_dataset(
            "X_train",
            data=np.zeros(
                (10, 28, 28),
                dtype=np.float32,
            ),
        )

    dataset = SVHNDataset(dataset_path)

    with pytest.raises(DatasetStructureError):
        dataset.inspect()


def test_invalid_label_rank_raises_structure_error(
    tmp_path: Path,
) -> None:
    """Labels that are not one-dimensional must be rejected."""
    dataset_path = tmp_path / "invalid_label_shape.h5"
    create_valid_dataset(dataset_path)

    with h5py.File(dataset_path, "r+") as hdf:
        del hdf["y_train"]
        hdf.create_dataset(
            "y_train",
            data=np.zeros(
                (10, 1),
                dtype=np.uint8,
            ),
        )

    dataset = SVHNDataset(dataset_path)

    with pytest.raises(DatasetStructureError):
        dataset.inspect()


def test_mismatched_sample_counts_raise_structure_error(
    tmp_path: Path,
) -> None:
    """Images and labels must contain the same number of samples."""
    dataset_path = tmp_path / "mismatched_samples.h5"
    create_valid_dataset(dataset_path)

    with h5py.File(dataset_path, "r+") as hdf:
        del hdf["y_train"]
        hdf.create_dataset(
            "y_train",
            data=np.zeros(
                9,
                dtype=np.uint8,
            ),
        )

    dataset = SVHNDataset(dataset_path)

    with pytest.raises(DatasetStructureError):
        dataset.inspect()


def test_invalid_pixel_value_raises_validation_error(
    tmp_path: Path,
) -> None:
    """Pixel values outside 0-255 must be rejected."""
    dataset_path = tmp_path / "invalid_pixels.h5"
    create_valid_dataset(dataset_path)

    with h5py.File(dataset_path, "r+") as hdf:
        hdf["X_train"][0, 0, 0] = 300.0

    dataset = SVHNDataset(dataset_path)

    with pytest.raises(DatasetValidationError):
        dataset.validate()


def test_negative_pixel_value_raises_validation_error(
    tmp_path: Path,
) -> None:
    """Negative pixel values must be rejected."""
    dataset_path = tmp_path / "negative_pixels.h5"
    create_valid_dataset(dataset_path)

    with h5py.File(dataset_path, "r+") as hdf:
        hdf["X_train"][0, 0, 0] = -1.0

    dataset = SVHNDataset(dataset_path)

    with pytest.raises(DatasetValidationError):
        dataset.validate()


def test_non_finite_pixel_value_raises_validation_error(
    tmp_path: Path,
) -> None:
    """Non-finite image values must be rejected."""
    dataset_path = tmp_path / "non_finite_pixels.h5"
    create_valid_dataset(dataset_path)

    with h5py.File(dataset_path, "r+") as hdf:
        hdf["X_train"][0, 0, 0] = np.nan

    dataset = SVHNDataset(dataset_path)

    with pytest.raises(DatasetValidationError):
        dataset.validate()


def test_infinite_pixel_value_raises_validation_error(
    tmp_path: Path,
) -> None:
    """Infinite image values must be rejected."""
    dataset_path = tmp_path / "infinite_pixels.h5"
    create_valid_dataset(dataset_path)

    with h5py.File(dataset_path, "r+") as hdf:
        hdf["X_train"][0, 0, 0] = np.inf

    dataset = SVHNDataset(dataset_path)

    with pytest.raises(DatasetValidationError):
        dataset.validate()


def test_invalid_label_raises_validation_error(
    tmp_path: Path,
) -> None:
    """Labels outside the expected 0-9 range must be rejected."""
    dataset_path = tmp_path / "invalid_label.h5"
    create_valid_dataset(dataset_path)

    with h5py.File(dataset_path, "r+") as hdf:
        hdf["y_train"][0] = EXPECTED_LABEL_RANGE[1] + 1

    dataset = SVHNDataset(dataset_path)

    with pytest.raises(DatasetValidationError):
        dataset.validate()


def test_negative_label_raises_validation_error(
    tmp_path: Path,
) -> None:
    """Negative labels must be rejected."""
    dataset_path = tmp_path / "negative_label.h5"

    create_valid_dataset(
        dataset_path,
        label_dtype=np.dtype(np.int8),
    )

    with h5py.File(dataset_path, "r+") as hdf:
        hdf["y_train"][0] = -1

    dataset = SVHNDataset(dataset_path)

    with pytest.raises(DatasetValidationError):
        dataset.validate()


def test_invalid_image_dtype_raises_validation_error(
    tmp_path: Path,
) -> None:
    """Non-floating-point image data must be rejected."""
    dataset_path = tmp_path / "invalid_image_dtype.h5"

    create_valid_dataset(
        dataset_path,
        image_dtype=np.dtype(np.uint8),
    )

    dataset = SVHNDataset(dataset_path)

    with pytest.raises(DatasetValidationError):
        dataset.validate()


def test_invalid_label_dtype_raises_validation_error(
    tmp_path: Path,
) -> None:
    """Non-integer label data must be rejected."""
    dataset_path = tmp_path / "invalid_label_dtype.h5"

    create_valid_dataset(
        dataset_path,
        label_dtype=np.dtype(np.float32),
    )

    dataset = SVHNDataset(dataset_path)

    with pytest.raises(DatasetValidationError):
        dataset.validate()


def test_load_returns_all_partitions(
    tmp_path: Path,
) -> None:
    """load should return train, validation and test arrays in order."""
    dataset_path = tmp_path / "valid.h5"

    with h5py.File(dataset_path, "w") as hdf:
        for partition, value in (
            ("train", 1.0),
            ("val", 2.0),
            ("test", 3.0),
        ):
            hdf.create_dataset(
                f"X_{partition}",
                data=np.full(
                    (4, 32, 32),
                    value,
                    dtype=np.float32,
                ),
            )
            hdf.create_dataset(
                f"y_{partition}",
                data=np.full(
                    4,
                    int(value),
                    dtype=np.uint8,
                ),
            )

    dataset = SVHNDataset(dataset_path)

    (
        x_train,
        y_train,
        x_val,
        y_val,
        x_test,
        y_test,
    ) = dataset.load()

    assert x_train.shape == (4, 32, 32)
    assert y_train.shape == (4,)
    assert x_val.shape == (4, 32, 32)
    assert y_val.shape == (4,)
    assert x_test.shape == (4, 32, 32)
    assert y_test.shape == (4,)

    assert np.all(x_train == 1.0)
    assert np.all(x_val == 2.0)
    assert np.all(x_test == 3.0)

    assert np.all(y_train == 1)
    assert np.all(y_val == 2)
    assert np.all(y_test == 3)


def test_load_validates_dataset_before_loading(
    tmp_path: Path,
) -> None:
    """load should reject invalid data rather than returning it."""
    dataset_path = tmp_path / "invalid.h5"
    create_valid_dataset(dataset_path)

    with h5py.File(dataset_path, "r+") as hdf:
        hdf["X_train"][0, 0, 0] = 999.0

    dataset = SVHNDataset(dataset_path)

    with pytest.raises(DatasetValidationError):
        dataset.load()
