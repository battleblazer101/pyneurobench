"""Preprocessing utilities for the SVHN grayscale image dataset."""

from __future__ import annotations

import numpy as np


class SVHNPreprocessor:
    """Prepare SVHN images and labels for model training."""

    IMAGE_HEIGHT = 32
    IMAGE_WIDTH = 32
    IMAGE_CHANNELS = 1
    NUM_CLASSES = 10

    def transform_images(
        self,
        images: np.ndarray,
    ) -> np.ndarray:
        """Convert SVHN images to normalized channel-last arrays.

        Args:
            images: Grayscale images with shape
                ``(samples, 32, 32)`` or already channelled images
                with shape ``(samples, 32, 32, 1)``.

        Returns:
            Float32 images with shape ``(samples, 32, 32, 1)``,
            normalized to the range ``[0.0, 1.0]``.

        Raises:
            ValueError: If the input has an unsupported shape or
                contains values outside the expected pixel range.
        """
        images = np.asarray(images)

        if images.ndim == 3:
            if images.shape[1:] != (
                self.IMAGE_HEIGHT,
                self.IMAGE_WIDTH,
            ):
                raise ValueError(
                    "Images must have shape "
                    "(samples, 32, 32) or "
                    "(samples, 32, 32, 1)."
                )

            images = images[..., np.newaxis]

        elif images.ndim == 4:
            if images.shape[1:] != (
                self.IMAGE_HEIGHT,
                self.IMAGE_WIDTH,
                self.IMAGE_CHANNELS,
            ):
                raise ValueError(
                    "Images must have shape "
                    "(samples, 32, 32) or "
                    "(samples, 32, 32, 1)."
                )

        else:
            raise ValueError(
                "Images must be three-dimensional or "
                "four-dimensional, got shape "
                f"{images.shape}."
            )

        if not np.issubdtype(images.dtype, np.number):
            raise ValueError(
                "Images must contain numeric pixel values."
            )

        if not np.all(np.isfinite(images)):
            raise ValueError(
                "Images must contain only finite pixel values."
            )

        if np.any(images < 0) or np.any(images > 255):
            raise ValueError(
                "Image pixel values must be between 0 and 255."
            )

        return (
            images.astype(np.float32, copy=False) / 255.0
        )

    def transform_labels(
        self,
        labels: np.ndarray,
    ) -> np.ndarray:
        """Convert SVHN labels to one-dimensional integer classes.

        Args:
            labels: Integer class labels or one-hot encoded labels.

        Returns:
            One-dimensional int32 class labels in the range 0-9.

        Raises:
            ValueError: If the labels have an unsupported shape or
                contain invalid class values.
        """
        labels = np.asarray(labels)

        if labels.ndim == 1:
            class_labels = labels

        elif labels.ndim == 2:
            if labels.shape[1] != self.NUM_CLASSES:
                raise ValueError(
                    "One-hot labels must contain exactly "
                    f"{self.NUM_CLASSES} classes."
                )

            class_labels = np.argmax(
                labels,
                axis=1,
            )

        else:
            raise ValueError(
                "Labels must be one-dimensional integer labels "
                "or two-dimensional one-hot encoded labels, "
                f"got shape {labels.shape}."
            )

        if not np.issubdtype(class_labels.dtype, np.number):
            raise ValueError(
                "Labels must contain numeric class values."
            )

        if not np.all(np.isfinite(class_labels)):
            raise ValueError(
                "Labels must contain only finite values."
            )

        class_labels = class_labels.astype(
            np.int32,
            copy=False,
        )

        if np.any(class_labels < 0) or np.any(
            class_labels >= self.NUM_CLASSES
        ):
            raise ValueError(
                "SVHN labels must be between 0 and 9."
            )

        return class_labels

    def prepare(
        self,
        images: np.ndarray,
        labels: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Preprocess images and labels together.

        Args:
            images: Raw SVHN images.
            labels: Corresponding integer or one-hot labels.

        Returns:
            A tuple containing normalized images and integer labels.

        Raises:
            ValueError: If the image and label sample counts differ
                or either input is invalid.
        """
        processed_images = self.transform_images(images)
        processed_labels = self.transform_labels(labels)

        if len(processed_images) != len(processed_labels):
            raise ValueError(
                "The number of images must match the number of labels."
            )

        return processed_images, processed_labels
