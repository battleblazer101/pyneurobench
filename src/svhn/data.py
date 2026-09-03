"""SVHN dataset loading, inspection, and validation."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import h5py
import numpy as np

from .exceptions import (
    DatasetNotFoundError,
    DatasetStructureError,
    DatasetValidationError,
)


EXPECTED_PARTITIONS = ("train", "val", "test")
EXPECTED_IMAGE_SHAPE = (32, 32)
EXPECTED_LABEL_RANGE = (0, 9)


@dataclass(frozen=True)
class DatasetPartitionInfo:
    """Describe the structure of one SVHN dataset partition."""

    image_shape: tuple[int, ...]
    label_shape: tuple[int, ...]
    image_dtype: np.dtype
    label_dtype: np.dtype


class SVHNDataset:
    """Load and validate the approved SVHN HDF5 dataset."""

    def __init__(
        self,
        file_path: str | Path,
    ) -> None:
        """Initialise the dataset loader.

        Args:
            file_path: Path to the SVHN HDF5 file.

        Raises:
            DatasetNotFoundError: If the file does not exist or is not
                a regular file.
        """
        self.file_path = Path(file_path)

        if not self.file_path.is_file():
            raise DatasetNotFoundError(
                f"SVHN dataset was not found: {self.file_path}"
            )

    def inspect(self) -> dict[str, DatasetPartitionInfo]:
        """Inspect the structure and metadata of every partition.

        Returns:
            Partition information keyed by ``train``, ``val`` and
            ``test``.

        Raises:
            DatasetStructureError: If required datasets are missing or
                have invalid shapes.
        """
        with h5py.File(self.file_path, "r") as hdf:
            self._validate_partition_names(hdf)

            information: dict[str, DatasetPartitionInfo] = {}

            for partition in EXPECTED_PARTITIONS:
                images = hdf[f"X_{partition}"]
                labels = hdf[f"y_{partition}"]

                self._validate_shapes(
                    partition=partition,
                    images=images,
                    labels=labels,
                )

                information[partition] = DatasetPartitionInfo(
                    image_shape=tuple(images.shape),
                    label_shape=tuple(labels.shape),
                    image_dtype=np.dtype(images.dtype),
                    label_dtype=np.dtype(labels.dtype),
                )

            return information

    def validate(self) -> None:
        """Perform complete structural and value validation.

        Raises:
            DatasetStructureError: If the HDF5 structure is invalid.
            DatasetValidationError: If image or label values are invalid.
        """
        with h5py.File(self.file_path, "r") as hdf:
            self._validate_partition_names(hdf)

            for partition in EXPECTED_PARTITIONS:
                images = hdf[f"X_{partition}"]
                labels = hdf[f"y_{partition}"]

                self._validate_shapes(
                    partition=partition,
                    images=images,
                    labels=labels,
                )

                self._validate_values(
                    partition=partition,
                    images=images,
                    labels=labels,
                )

    def load(
        self,
    ) -> tuple[
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
    ]:
        """Load all dataset partitions into NumPy arrays.

        Returns:
            ``x_train, y_train, x_val, y_val, x_test, y_test``.

        Raises:
            DatasetStructureError: If the dataset structure is invalid.
            DatasetValidationError: If dataset values are invalid.
        """
        self.validate()

        with h5py.File(self.file_path, "r") as hdf:
            return (
                np.asarray(hdf["X_train"]),
                np.asarray(hdf["y_train"]),
                np.asarray(hdf["X_val"]),
                np.asarray(hdf["y_val"]),
                np.asarray(hdf["X_test"]),
                np.asarray(hdf["y_test"]),
            )

    @staticmethod
    def _validate_partition_names(
        hdf: h5py.File,
    ) -> None:
        """Verify that all required partition datasets exist."""
        missing = [
            dataset_name
            for partition in EXPECTED_PARTITIONS
            for dataset_name in (
                f"X_{partition}",
                f"y_{partition}",
            )
            if dataset_name not in hdf
        ]

        if missing:
            raise DatasetStructureError(
                "SVHN dataset is missing required datasets: "
                f"{', '.join(missing)}."
            )

    @staticmethod
    def _validate_shapes(
        partition: str,
        images: h5py.Dataset,
        labels: h5py.Dataset,
    ) -> None:
        """Validate image and label dimensions."""
        if images.ndim != 3:
            raise DatasetStructureError(
                f"{partition} images must have three dimensions "
                f"(samples, 32, 32), got {images.shape}."
            )

        if tuple(images.shape[1:]) != EXPECTED_IMAGE_SHAPE:
            raise DatasetStructureError(
                f"{partition} images must have shape "
                f"(samples, 32, 32), got {images.shape}."
            )

        if labels.ndim != 1:
            raise DatasetStructureError(
                f"{partition} labels must be one-dimensional, "
                f"got {labels.shape}."
            )

        if images.shape[0] != labels.shape[0]:
            raise DatasetStructureError(
                f"{partition} images and labels must contain the "
                f"same number of samples, got "
                f"{images.shape[0]} and {labels.shape[0]}."
            )

    @staticmethod
    def _validate_values(
        partition: str,
        images: h5py.Dataset,
        labels: h5py.Dataset,
    ) -> None:
        """Validate image dtype, pixel values, and label values."""
        if not np.issubdtype(images.dtype, np.floating):
            raise DatasetValidationError(
                f"{partition} image data must use a floating-point "
                f"dtype, got {images.dtype}."
            )

        if not np.all(np.isfinite(images)):
            raise DatasetValidationError(
                f"{partition} image data contains non-finite values."
            )

        image_min = float(np.min(images))
        image_max = float(np.max(images))

        if image_min < 0.0 or image_max > 255.0:
            raise DatasetValidationError(
                f"{partition} image pixels must be within "
                f"0-255, got range {image_min}-{image_max}."
            )

        if not np.issubdtype(labels.dtype, np.integer):
            raise DatasetValidationError(
                f"{partition} labels must use an integer dtype, "
                f"got {labels.dtype}."
            )

        label_min = int(np.min(labels))
        label_max = int(np.max(labels))

        if (
            label_min < EXPECTED_LABEL_RANGE[0]
            or label_max > EXPECTED_LABEL_RANGE[1]
        ):
            raise DatasetValidationError(
                f"{partition} labels must be integers from 0 to 9, "
                f"got range {label_min}-{label_max}."
            )
