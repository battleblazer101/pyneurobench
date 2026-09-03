"""Unit tests for the SVHN preprocessing module."""

import numpy as np
import pytest

from svhn.preprocessing import SVHNPreprocessor


@pytest.fixture
def preprocessor() -> SVHNPreprocessor:
    """Return an SVHN preprocessor."""
    return SVHNPreprocessor()


def test_transform_images_converts_grayscale_to_channel_last(
    preprocessor: SVHNPreprocessor,
) -> None:
    """Three-dimensional grayscale images should gain one channel."""
    images = np.zeros(
        (5, 32, 32),
        dtype=np.float32,
    )

    result = preprocessor.transform_images(images)

    assert result.shape == (5, 32, 32, 1)
    assert result.dtype == np.float32


def test_transform_images_preserves_existing_channel(
    preprocessor: SVHNPreprocessor,
) -> None:
    """Already channel-last grayscale images should keep their shape."""
    images = np.zeros(
        (5, 32, 32, 1),
        dtype=np.float32,
    )

    result = preprocessor.transform_images(images)

    assert result.shape == images.shape
    assert result.dtype == np.float32


def test_transform_images_normalises_pixel_values(
    preprocessor: SVHNPreprocessor,
) -> None:
    """Pixel values should be scaled from 0-255 into 0-1."""
    images = np.zeros(
        (1, 32, 32),
        dtype=np.float32,
    )

    images[0, 0, 0] = 0.0
    images[0, 0, 1] = 127.5
    images[0, 0, 2] = 255.0

    result = preprocessor.transform_images(images)

    assert result[0, 0, 0, 0] == pytest.approx(0.0)
    assert result[0, 0, 1, 0] == pytest.approx(0.5)
    assert result[0, 0, 2, 0] == pytest.approx(1.0)

    assert result.min() >= 0.0
    assert result.max() <= 1.0


@pytest.mark.parametrize(
    "dtype",
    [
        np.uint8,
        np.int32,
        np.float32,
        np.float64,
    ],
)
def test_transform_images_returns_float32(
    preprocessor: SVHNPreprocessor,
    dtype: type,
) -> None:
    """Image preprocessing should always return float32."""
    images = np.zeros(
        (2, 32, 32),
        dtype=dtype,
    )

    result = preprocessor.transform_images(images)

    assert result.dtype == np.float32


@pytest.mark.parametrize(
    "shape",
    [
        (32, 32),
        (5, 28, 28),
        (5, 32, 32, 3),
        (5, 32, 32, 2),
        (5, 32, 32, 1, 1),
    ],
)
def test_transform_images_rejects_invalid_shapes(
    preprocessor: SVHNPreprocessor,
    shape: tuple[int, ...],
) -> None:
    """Images with unsupported dimensions or shapes should be rejected."""
    images = np.zeros(
        shape,
        dtype=np.float32,
    )

    with pytest.raises(ValueError):
        preprocessor.transform_images(images)


@pytest.mark.parametrize(
    "value",
    [
        -1.0,
        256.0,
        np.nan,
        np.inf,
        -np.inf,
    ],
)
def test_transform_images_rejects_invalid_pixel_values(
    preprocessor: SVHNPreprocessor,
    value: float,
) -> None:
    """Images containing invalid pixel values should be rejected."""
    images = np.zeros(
        (2, 32, 32),
        dtype=np.float32,
    )
    images[0, 0, 0] = value

    with pytest.raises(ValueError):
        preprocessor.transform_images(images)


def test_transform_labels_converts_integer_labels(
    preprocessor: SVHNPreprocessor,
) -> None:
    """Integer labels should be returned as int32 class indices."""
    labels = np.array(
        [0, 1, 5, 9],
        dtype=np.int64,
    )

    result = preprocessor.transform_labels(labels)

    assert result.shape == (4,)
    assert result.dtype == np.int32

    np.testing.assert_array_equal(
        result,
        [0, 1, 5, 9],
    )


def test_transform_labels_converts_one_hot_labels(
    preprocessor: SVHNPreprocessor,
) -> None:
    """One-hot labels should be converted to class indices."""
    labels = np.eye(
        10,
        dtype=np.float32,
    )

    result = preprocessor.transform_labels(labels)

    assert result.shape == (10,)
    assert result.dtype == np.int32

    np.testing.assert_array_equal(
        result,
        np.arange(10),
    )


def test_transform_labels_accepts_valid_boundary_classes(
    preprocessor: SVHNPreprocessor,
) -> None:
    """The complete SVHN class range from 0 through 9 should be valid."""
    labels = np.arange(
        10,
        dtype=np.int32,
    )

    result = preprocessor.transform_labels(labels)

    np.testing.assert_array_equal(
        result,
        labels,
    )


@pytest.mark.parametrize(
    "labels",
    [
        np.array(
            [[0, 1, 2]],
            dtype=np.int32,
        ),
        np.zeros(
            (5, 9),
            dtype=np.float32,
        ),
        np.zeros(
            (5, 11),
            dtype=np.float32,
        ),
        np.zeros(
            (2, 10, 1),
            dtype=np.float32,
        ),
    ],
)
def test_transform_labels_rejects_invalid_shapes(
    preprocessor: SVHNPreprocessor,
    labels: np.ndarray,
) -> None:
    """Labels with unsupported shapes should be rejected."""
    with pytest.raises(ValueError):
        preprocessor.transform_labels(labels)


@pytest.mark.parametrize(
    "labels",
    [
        np.array([10], dtype=np.int32),
        np.array([-1], dtype=np.int32),
        np.array([0, 10, 5], dtype=np.int32),
        np.array([0, -1, 5], dtype=np.int32),
    ],
)
def test_transform_labels_rejects_out_of_range_classes(
    preprocessor: SVHNPreprocessor,
    labels: np.ndarray,
) -> None:
    """Class indices outside the SVHN range should be rejected."""
    with pytest.raises(ValueError):
        preprocessor.transform_labels(labels)


@pytest.mark.parametrize(
    "labels",
    [
        np.array([0.0, np.nan], dtype=np.float32),
        np.array([0.0, np.inf], dtype=np.float32),
        np.array([0.0, -np.inf], dtype=np.float32),
    ],
)
def test_transform_labels_rejects_non_finite_values(
    preprocessor: SVHNPreprocessor,
    labels: np.ndarray,
) -> None:
    """Non-finite label values should be rejected."""
    with pytest.raises(ValueError):
        preprocessor.transform_labels(labels)


def test_prepare_transforms_images_and_labels(
    preprocessor: SVHNPreprocessor,
) -> None:
    """prepare should transform images and labels together."""
    images = np.zeros(
        (5, 32, 32),
        dtype=np.float32,
    )
    labels = np.array(
        [0, 1, 2, 3, 4],
        dtype=np.int64,
    )

    processed_images, processed_labels = preprocessor.prepare(
        images,
        labels,
    )

    assert processed_images.shape == (
        5,
        32,
        32,
        1,
    )
    assert processed_images.dtype == np.float32

    assert processed_labels.shape == (5,)
    assert processed_labels.dtype == np.int32

    np.testing.assert_array_equal(
        processed_labels,
        labels,
    )


def test_prepare_normalises_image_values(
    preprocessor: SVHNPreprocessor,
) -> None:
    """prepare should apply the same image normalisation as transform_images."""
    images = np.zeros(
        (2, 32, 32),
        dtype=np.float32,
    )
    images[0, 0, 0] = 127.5
    images[1, 0, 0] = 255.0

    labels = np.array(
        [0, 9],
        dtype=np.int32,
    )

    processed_images, processed_labels = preprocessor.prepare(
        images,
        labels,
    )

    assert processed_images[0, 0, 0, 0] == pytest.approx(0.5)
    assert processed_images[1, 0, 0, 0] == pytest.approx(1.0)

    np.testing.assert_array_equal(
        processed_labels,
        labels,
    )


def test_prepare_rejects_mismatched_sample_counts(
    preprocessor: SVHNPreprocessor,
) -> None:
    """prepare should reject images and labels with different lengths."""
    images = np.zeros(
        (5, 32, 32),
        dtype=np.float32,
    )
    labels = np.array(
        [0, 1, 2],
        dtype=np.int32,
    )

    with pytest.raises(ValueError):
        preprocessor.prepare(
            images,
            labels,
        )


def test_prepare_rejects_invalid_images(
    preprocessor: SVHNPreprocessor,
) -> None:
    """prepare should propagate image validation failures."""
    images = np.zeros(
        (5, 28, 28),
        dtype=np.float32,
    )
    labels = np.arange(
        5,
        dtype=np.int32,
    )

    with pytest.raises(ValueError):
        preprocessor.prepare(
            images,
            labels,
        )


def test_prepare_rejects_invalid_labels(
    preprocessor: SVHNPreprocessor,
) -> None:
    """prepare should propagate label validation failures."""
    images = np.zeros(
        (5, 32, 32),
        dtype=np.float32,
    )
    labels = np.array(
        [0, 1, 2, 3, 10],
        dtype=np.int32,
    )

    with pytest.raises(ValueError):
        preprocessor.prepare(
            images,
            labels,
        )
